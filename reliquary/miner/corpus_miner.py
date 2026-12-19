"""A corpus miner: walk the job's prompts in this hotkey's order, generate with
the job's sampling, prove every completion from its own decode activations,
sign, submit.

The loop is written against three small seams (generator, client, signer) so
it is tested without a GPU; ``VllmGenerator`` is the real generator. A
``CorpusClient`` may raise ``CorpusTransientFailure`` (502/503/504, a
timeout, a transport error) -- the signed body is idempotent, so the loop
retries the identical submission rather than paying for a fresh generation --
or ``CorpusPermanentFailure`` (any other HTTP error, or a body this client
cannot make sense of); a run of ``max_consecutive_failures`` of the latter
raises ``CorpusMinerHalted`` rather than spinning forever on a route that
will never answer.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import logging
import secrets
import time
from typing import Protocol

from reliquary.corpus.encoding import completion_text, prompt_token_ids
from reliquary.corpus.walk import job_walk_index

logger = logging.getLogger(__name__)

# Reasons after which the cursor on the validator is the truth, not ours.
_RESYNC = frozenset({"prompt_full", "bad_cursor", "prompt_mismatch"})
# Refusals no retry can change: generating on would only burn the card.
# ``dtype_mismatch``: this build computes in another dtype than the job's (an older miner on a float16 order).
_HALT = frozenset({"hotkey_not_registered", "miner_banned", "dtype_mismatch"})
# Skip refusals that only say the read was stale: read `next` again.
_SKIP_REREAD = frozenset({"bad_cursor", "prompt_not_full"})
# How many stale skips in a row before generating anyway; submit then settles it.
_MAX_STALE_SKIPS = 3

# Backoff delays for a retried request, in seconds; the last value repeats.
# Bounded so a long outage does not turn into an ever-growing sleep.
_TRANSIENT_BACKOFF_SECONDS = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)

# How many consecutive permanent failures (or reason-less answers) the loop
# tolerates on one call before giving up on it entirely.
_MAX_CONSECUTIVE_FAILURES = 5

# Statuses that say "not now" rather than "never": ledger contention or a store
# outage (503), and a proxy in front of the validator timing out or losing it
# (502/504). A short outage must not count toward the permanent-failure halt.
TRANSIENT_STATUSES = frozenset({502, 503, 504})
# How long the read of a job's open prompts may take.
OPEN_READ_TIMEOUT_SECONDS = 15.0


def retry_after_seconds(value) -> float | None:
    """A `Retry-After` header in whole seconds, rounded up and at least 1; None when
    absent or not a number of seconds (an HTTP date is not honoured, the caller's
    own backoff applies)."""
    import math

    try:
        seconds = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds):
        return None
    return float(max(1, math.ceil(seconds)))


_SECRET_KEYS = frozenset({"token", "transcript", "signature", "episode_key"})
MAX_LOGGED_DETAIL_CHARS = 500


def loggable_detail(detail) -> str:
    """A refusal's detail for a log line: keys that can carry a session token or a
    signed transcript are dropped, and the rest is truncated."""
    def scrub(value, depth=0):
        if depth > 4:
            return "..."
        if isinstance(value, dict):
            return {key: ("<redacted>" if key in _SECRET_KEYS else scrub(item, depth + 1))
                    for key, item in value.items()}
        if isinstance(value, list):
            return [scrub(item, depth + 1) for item in value[:20]]
        return value

    if not detail:
        return ""
    text = str(scrub(detail))
    return text if len(text) <= MAX_LOGGED_DETAIL_CHARS else text[:MAX_LOGGED_DETAIL_CHARS] + "..."


class CorpusTransientFailure(Exception):
    """Ledger contention (HTTP 503) or a transport-level failure (timeout,
    connection error). The request that failed is idempotent -- it is either
    a cursor read or a signed, already-built submission -- so the caller
    retries the SAME request rather than building a new one, never before the
    answer's `Retry-After` (`retry_after`)."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class CorpusPermanentFailure(Exception):
    """An HTTP error this client has no reason to expect will clear on retry
    (404/422/500/...), or a response this client could not parse. Counted by
    the loop rather than left to crash it outright."""

    def __init__(self, message: str, *, status: int | None = None, detail=None) -> None:
        super().__init__(message)
        self.status = status
        self.detail = detail


class CorpusJobRetired(Exception):
    """The validator answered 410 ``job_retired``: the job admits nothing more.
    A job end, not a failure: the miner stops it without retrying."""


class CorpusMinerHalted(Exception):
    """Raised out of ``mine_steps`` after too many consecutive permanent
    failures on one call, so the CLI can report why and exit non-zero
    instead of the process looping on a job or route that will never
    answer."""

    def __init__(self, message: str, *, counts: dict[str, int], failed_call: bool = False) -> None:
        super().__init__(message)
        self.counts = dict(counts)
        # One call failed again and again (``_retry``), against a refusal of the hotkey or the job's end: the
        # validator may be restarting, so an agentic miner keeps the episodes it is running.
        self.failed_call = failed_call


def _error_detail(response):
    try:
        return response.json()
    except ValueError:
        return response.text[:500]


def _error_object(response) -> dict:
    detail = _error_detail(response)
    return detail if isinstance(detail, dict) else {}


def issue_corpus_request(request_call):
    """Run one httpx request against the corpus validator, translating its
    outcome into the two exceptions ``mine_steps`` understands. A status in
    ``TRANSIENT_STATUSES`` and a transport failure (timeout, connection error)
    are transient -- the caller retries the SAME idempotent request; every other
    error status, or a body this client cannot parse as JSON, is permanent."""
    import httpx

    try:
        response = request_call()
    except httpx.TransportError as exc:
        raise CorpusTransientFailure(f"transport error: {exc}") from exc
    if response.status_code == 410 and _error_object(response).get("detail") == "job_retired":
        raise CorpusJobRetired(f"410 job_retired from {response.request.url}")
    if response.status_code == 409 and _error_object(response).get("detail") == "job_paused":
        raise CorpusTransientFailure(f"409 job_paused from {response.request.url}")
    if response.status_code in TRANSIENT_STATUSES:
        raise CorpusTransientFailure(
            f"{response.status_code} from {response.request.url}",
            retry_after=retry_after_seconds(response.headers.get("Retry-After")))
    if response.status_code >= 400:
        raise CorpusPermanentFailure(
            f"{response.status_code} from {response.request.url}",
            status=response.status_code,
            detail=_error_detail(response),
        )
    try:
        return response.json()
    except ValueError as exc:
        raise CorpusPermanentFailure(
            f"non-JSON body from {response.request.url}: {exc}",
            status=response.status_code,
        ) from exc


class CorpusJobSelectionError(Exception):
    """This miner named a job the validator does not serve: pass ``--job-id``
    with one of the listed jobs."""


class HttpCorpusClient:
    """The ``CorpusClient`` over HTTP: the legacy paths (the validator's default
    job), or with ``job_id`` that job's own paths on a validator serving several."""

    def __init__(self, http, *, job_id: str | None = None) -> None:
        self._http = http
        self._job_id = job_id
        # Set from the job's manifest (`submits_scoped`): every other job keeps
        # the legacy /corpus/submit, which deployed corpus controls answer.
        self.scoped_submit = False

    def served_jobs(self) -> list:
        """Every job the validator serves; empty when it cannot say."""
        try:
            return list(self._http.get("/corpus/jobs").json()["jobs"])
        except Exception:
            return []

    def _refuse_unserved(self, response) -> None:
        """A job-scoped 404: a job this validator does not serve, or a validator
        from before several jobs, which has no job-scoped routes at all."""
        if response.status_code != 404:
            return
        if _error_object(response).get("detail") == "corpus_job_not_served":
            raise CorpusJobSelectionError(
                f"the validator does not serve job {self._job_id!r}; it serves {self.served_jobs()}"
            )
        raise CorpusJobSelectionError(
            "this validator serves a single job and has no job-scoped routes; "
            "drop --job-id, or ask its operator to update it"
        )

    def job(self) -> dict:
        if self._job_id is None:
            response = self._http.get("/corpus/job")
        else:
            response = self._http.get(f"/corpus/jobs/{self._job_id}/job")
            self._refuse_unserved(response)
        response.raise_for_status()
        return response.json()

    def contract(self) -> dict:
        """The task contract the validator serves for this job (or its only one)."""
        if self._job_id is None:
            response = self._http.get("/corpus/contract")
        else:
            response = self._http.get(f"/corpus/jobs/{self._job_id}/contract")
            self._refuse_unserved(response)
        response.raise_for_status()
        return response.json()

    def cursor(self, hotkey: str) -> int:
        path = (f"/corpus/cursor/{hotkey}" if self._job_id is None
                else f"/corpus/jobs/{self._job_id}/cursor/{hotkey}")
        return int(issue_corpus_request(lambda: self._http.get(path))["cursor"])

    def submit(self, body: dict) -> dict:
        path = (f"/corpus/jobs/{self._job_id}/submit"
                if self._job_id is not None and self.scoped_submit else "/corpus/submit")
        return issue_corpus_request(lambda: self._http.post(path, json=body))

    def eval_prompts(self) -> bytes:
        """An eval job's prompt lines, which the job's manifest hashes."""
        response = self._http.get(f"/corpus/jobs/{self._job_id}/eval-prompts")
        self._refuse_unserved(response)
        response.raise_for_status()
        return response.content

    def _path(self, tail: str) -> str:
        return (f"/corpus/{tail}" if self._job_id is None
                else f"/corpus/jobs/{self._job_id}/{tail}")

    def next_prompt(self, hotkey: str) -> dict | None:
        """Where this hotkey's walk stands and the slots left there, or None
        from a validator that predates the route (404) or a job that has no
        walk (409)."""
        return _unless_absent(lambda: self._http.get(self._path(f"next/{hotkey}")))

    def skip(self, body: dict) -> dict | None:
        """Step over a full prompt, or None from a validator without the route."""
        return _unless_absent(lambda: self._http.post(self._path("skip"), json=body))

    def lease(self, body: dict) -> dict | None:
        """A light lease on a draw job's free slot (``corpus.draw_leases``), or None from a validator that predates
        leases (404, 405)."""
        return _unless_absent(lambda: self._http.post(self._path("lease"), json=body), absent=(404, 405))

    def release_lease(self, body: dict) -> dict | None:
        return _unless_absent(lambda: self._http.post(self._path("lease/release"), json=body), absent=(404, 405))

    def ask(self, body: dict) -> dict | None:
        """Post this hotkey's ask on a job priced by auction (``corpus.token_auction``), or None from a validator
        without the route (404, 405)."""
        return _unless_absent(lambda: self._http.post(self._path("ask"), json=body), absent=(404, 405))

    def standing_ask(self, body: dict) -> dict | None:
        """Post this hotkey's standing offer on a market of jobs priced by contract (``POST /corpus/asks``). None
        when no contract job serves the market, or from a validator without the route (404, 405); a 409 (an offer
        not newer than the one kept) answers ``stale_ask``."""
        try:
            return issue_corpus_request(lambda: self._http.post("/corpus/asks", json=body))
        except CorpusPermanentFailure as exc:
            if exc.status in (404, 405):
                return None
            if exc.status == 409:
                return {"accepted": False, "reason": "stale_ask"}
            raise

    def exit(self, body: dict) -> dict:
        """Leave this hotkey's contract on the job, with notice (``POST /corpus/jobs/{job_id}/exit``)."""
        return issue_corpus_request(lambda: self._http.post(f"/corpus/jobs/{body['job_id']}/exit", json=body))

    def open_prompts(self) -> dict | None:
        """Which prompts still have a slot (``slots.parse_open_map`` reads it),
        or None from a validator without the route (404, 405) or a job too
        large for a map (409). Its own short timeout: it is an optimisation,
        and must not hold an episode back as long as a submit may take."""
        return _unless_absent(
            lambda: self._http.get(self._path("open"), timeout=OPEN_READ_TIMEOUT_SECONDS),
            absent=(404, 405, 409))


def _unless_absent(request_call, *, absent=(404, 409)):
    try:
        return issue_corpus_request(request_call)
    except CorpusPermanentFailure as exc:
        # 404: a validator from before the routes. 409: a job with no walk.
        if exc.status in absent:
            return None
        raise


@dataclass(frozen=True)
class Generation:
    tokens: list[int]
    proofs: list[str]


class Generator(Protocol):
    def generate(self, prompt_ids: list[int], n: int) -> list[Generation]: ...


class CorpusClient(Protocol):
    def job(self) -> dict: ...

    def cursor(self, hotkey: str) -> int: ...

    def submit(self, body: dict) -> dict: ...


def build_submission(*, job, hotkey, cursor, prompt_index, rendered_prompt, generations,
                     tokenizer, sign) -> dict:
    body = {
        "job_id": job.job_id,
        "miner_hotkey": hotkey,
        "cursor": cursor,
        "prompt_index": prompt_index,
        "checkpoint_sha256": job.checkpoint_sha256,
        "rendered_prompt": rendered_prompt,
        "completions": [
            {"tokens": list(g.tokens), "text": completion_text(tokenizer, g.tokens, job.eos_token_id),
             "proofs": list(g.proofs)}
            for g in generations
        ],
        "signature": "",
    }
    body["signature"] = sign(body)
    return body


def build_skip(*, job, hotkey, cursor, prompt_index, to_cursor, sign) -> dict:
    body = {
        "job_id": job.job_id,
        "miner_hotkey": hotkey,
        "cursor": cursor,
        "prompt_index": prompt_index,
        "to_cursor": to_cursor,
        "signature": "",
    }
    body["signature"] = sign(body)
    return body


def _retry(call, *, sleep, counts, max_consecutive_failures):
    """Run ``call`` (a zero-argument callable bound to one idempotent
    request), retrying on failure.

    A transient failure always retries with bounded exponential backoff --
    nothing is lost by trying the same request again. A permanent failure is
    counted, and after ``max_consecutive_failures`` in a row this call is not
    worth retrying further: raises ``CorpusMinerHalted``. The count resets
    whenever a transient failure or a success intervenes, so it measures a
    genuine consecutive run against this one call.
    """
    attempt = 0
    consecutive_permanent = 0
    while True:
        try:
            return call()
        except CorpusTransientFailure as exc:
            consecutive_permanent = 0
            delay = _TRANSIENT_BACKOFF_SECONDS[min(attempt, len(_TRANSIENT_BACKOFF_SECONDS) - 1)]
            delay = max(delay, getattr(exc, "retry_after", None) or 0.0)
            logger.warning("corpus request hit a transient failure: %s; retrying in %.0fs", exc, delay)
            sleep(delay)
            attempt += 1
        except CorpusPermanentFailure as exc:
            consecutive_permanent += 1
            counts["permanent_failure"] += 1
            logger.error("corpus request failed (status=%s): %s", exc.status,
                         loggable_detail(exc.detail) or exc)
            if consecutive_permanent >= max_consecutive_failures:
                raise CorpusMinerHalted(
                    f"{consecutive_permanent} consecutive permanent failures: {exc}",
                    counts=counts, failed_call=True,
                ) from exc
            delay = _TRANSIENT_BACKOFF_SECONDS[min(attempt, len(_TRANSIENT_BACKOFF_SECONDS) - 1)]
            sleep(delay)
            attempt += 1


def mine_steps(*, job, hotkey, client, generator, tokenizer, render, sign,
               max_steps: int | None = None, sleep=time.sleep,
               max_consecutive_failures: int = _MAX_CONSECUTIVE_FAILURES,
               sign_skip=None, sign_lease=None, ask_alpha_per_mtoken: float | None = None,
               ask_capacity: int | None = None, leave_uncontracted: bool = False) -> dict[str, int]:
    """``_mine_steps``, ended cleanly (one log line, no retry) when the
    validator says the job is retired."""
    counts: Counter[str] = Counter()
    refusal = engine_dtype_refusal(job, getattr(generator, "dtype", None))
    if refusal is not None:
        # Before any ask, lease or submission: nothing is ever signed in a dtype the engine does not compute in.
        logger.error("%s", refusal)
        counts["engine_dtype_mismatch"] += 1
        raise CorpusMinerHalted(refusal, counts=dict(counts))
    try:
        if getattr(job.sampling, "draw", None) is not None:
            return _mine_draw_steps(job=job, hotkey=hotkey, client=client, generator=generator,
                                    tokenizer=tokenizer, render=render, sign=sign, max_steps=max_steps,
                                    sleep=sleep, max_consecutive_failures=max_consecutive_failures,
                                    counts=counts, sign_lease=sign_lease,
                                    ask_alpha_per_mtoken=ask_alpha_per_mtoken, ask_capacity=ask_capacity,
                                    leave_uncontracted=leave_uncontracted)
        return _mine_steps(job=job, hotkey=hotkey, client=client, generator=generator,
                           tokenizer=tokenizer, render=render, sign=sign, max_steps=max_steps,
                           sleep=sleep, max_consecutive_failures=max_consecutive_failures,
                           sign_skip=sign_skip, counts=counts)
    except CorpusJobRetired as exc:
        counts["job_retired"] += 1
        logger.info("corpus job %s is retired; stopping it (%s)", job.job_id, exc)
        return dict(counts)


def pick_draw_slot(job, open_body, taken: dict[int, set[int]], closed: set[int], rng) -> tuple[int, int] | None:
    """A (prompt, draw slot) no one filled, on a prompt the validator says is open: a random open prompt, its
    lowest free slot. None when nothing is left. The validator's map is a hint (``taken`` adds what this miner
    learnt since); an unreadable or absent one leaves every prompt a candidate."""
    from reliquary.corpus.eval_draw import slot_count
    from reliquary.corpus.slots import parse_open_map

    open_map, remote, extra = None, {}, {}
    if open_body is not None:
        try:
            open_map = parse_open_map(open_body)
            hint = open_body.get("draw_slots") or {}
            remote = {int(k): set(v) for k, v in (hint.get("taken") or {}).items()}
            extra = {int(k): int(v) for k, v in (hint.get("cursors") or {}).items()}
        except (ValueError, TypeError, AttributeError):
            open_map, remote, extra = None, {}, {}
        if open_map is not None and open_map.open_count == 0:
            return None
    slots = slot_count(job)
    candidates = []
    for prompt in range(job.prompt_start, job.prompt_end):
        if prompt in closed or (open_map is not None and not open_map.is_open(prompt)):
            continue
        free = [k for k in range(max(slots, extra.get(prompt, 0)))
                if k not in taken.get(prompt, ()) and k not in remote.get(prompt, ())]
        if free:
            candidates.append((prompt, free[0]))
    return rng.choice(candidates) if candidates else None


def engine_dtype_refusal(job, engine_dtype: str | None) -> str | None:
    """Why this process's engine cannot serve ``job``, or None. An engine computes in one dtype for its life (vLLM
    frees nothing in-process), and a job is bid on, leased and signed only in its own dtype: a miner whose engine is
    in another one must restart on the job. ``engine_dtype`` None: an engine that names none, bfloat16."""
    from reliquary.corpus.job import DEFAULT_DTYPE, job_dtype

    engine = engine_dtype or DEFAULT_DTYPE
    if engine == job_dtype(job):
        return None
    return (f"job {getattr(job, 'job_id', '?')} computes in {job_dtype(job)}, this engine in {engine}: "
            f"restart the miner on the job to serve it")


def _with_dtype(body: dict, dtype: str | None) -> dict:
    """The dtype this miner computes the job in (signed with the body); left out for bfloat16, so a bfloat16 job's
    request is the one an older miner sends."""
    from reliquary.corpus.job import DEFAULT_DTYPE

    if dtype is not None and dtype != DEFAULT_DTYPE:
        body["dtype"] = dtype
    return body


def lease_body(job_id: str, hotkey: str, sign_lease, dtype: str | None = None) -> dict:
    """A fresh signed lease request (``CorpusLeaseRequest``) for a job computed in ``dtype``."""
    body = _with_dtype({"job_id": job_id, "miner_hotkey": hotkey, "issued_at": int(time.time()),
                        "nonce": secrets.token_hex(16)}, dtype)
    body["signature"] = sign_lease(body)
    return body


def ask_body(job_id: str, hotkey: str, alpha_per_mtoken: float, sign_lease, capacity: int | None = None,
             swap: bool = False, dtype: str | None = None) -> dict:
    """A fresh signed offer (``CorpusAskRequest``): ``alpha_per_mtoken`` in micro-alpha and the samples this hotkey
    holds at once (``capacity``, left out for 1), signed as a lease is. ``swap``: its next leases come in its
    accepted submissions' answers. ``dtype``: what this miner computes the job in."""
    body = {"job_id": job_id, "miner_hotkey": hotkey,
            "micro_alpha_per_mtoken": max(1, round(float(alpha_per_mtoken) * 1e6)),
            "issued_at": int(time.time()), "nonce": secrets.token_hex(16)}
    if capacity is not None:
        body["capacity"] = int(capacity)
    if swap:
        body["swap"] = True
    _with_dtype(body, dtype)
    body["signature"] = sign_lease(body)
    return body


def standing_ask_body(market: str, hotkey: str, alpha_per_mtoken: float, capacity: int, sign_lease) -> dict:
    """A fresh signed standing offer (``CorpusStandingAskRequest``) on ``market`` (``token_auction.market_key``)."""
    body = {"miner_hotkey": hotkey, "market": market,
            "micro_alpha_per_mtoken": max(1, round(float(alpha_per_mtoken) * 1e6)), "capacity": int(capacity),
            "issued_at": int(time.time()), "nonce": secrets.token_hex(16)}
    body["signature"] = sign_lease(body)
    return body


def exit_body(job_id: str, hotkey: str, sign_exit) -> dict:
    """A fresh signed exit (``CorpusExitRequest``); ``sign_exit`` signs its ``build_contract_exit_binding``."""
    body = {"job_id": job_id, "miner_hotkey": hotkey, "issued_at": int(time.time()), "nonce": secrets.token_hex(16)}
    body["signature"] = sign_exit(body)
    return body


# A job priced by contract (``corpus.order_contracts``): the standing offer is posted at start and this often; a
# hotkey holding no contract there looks again after NOT_CONTRACTED_WAIT_SECONDS; a stale offer (409) waits a second.
STANDING_REPOST_SECONDS = 600.0
NOT_CONTRACTED_WAIT_SECONDS = 60.0
STALE_ASK_WAIT_SECONDS = 1.0
CONTRACT_WINDOW_PHASES = ("bidding", "topup")
# The shortest and longest waits for a window to close.
WINDOW_WAIT_MIN_SECONDS, WINDOW_WAIT_MAX_SECONDS = 1.0, 600.0


class ContractBids:
    """A hotkey's offers on a job that may be priced by contract: its standing offer on the job's market at start
    and every ``STANDING_REPOST_SECONDS`` (until the validator says no contract job serves the market), and its bid
    for the task once per window (``bidding`` or ``topup``) while it holds no contract there. ``post_bid`` posts
    that bid (the miner's ask); ``priced`` turns on once an answer shows the job is priced by contract."""

    def __init__(self, *, client, job, hotkey: str, alpha_per_mtoken: float | None, capacity: int | None,
                 sign_lease, post_bid, sleep, clock=time.monotonic, wall=time.time, counts=None) -> None:
        from reliquary.corpus.token_auction import market_key

        self._client, self._hotkey, self._alpha, self._sign = client, hotkey, alpha_per_mtoken, sign_lease
        self._capacity = 1 if capacity is None else int(capacity)
        self._post_bid, self._sleep, self._clock, self._wall = post_bid, sleep, clock, wall
        self._counts = counts if counts is not None else Counter()
        self.market = market_key(job)
        self.priced = False
        self._standing = (self.market is not None and alpha_per_mtoken is not None and sign_lease is not None
                          and callable(getattr(client, "standing_ask", None)))
        self._standing_at: float | None = None
        self._bid_window: tuple | None = None
        self._ended_by: str | None = None

    def post_standing(self) -> None:
        if not self._standing:
            return
        now = self._clock()
        if self._standing_at is not None and now - self._standing_at < STANDING_REPOST_SECONDS:
            return
        self._standing_at = now
        try:
            answer = self._client.standing_ask(standing_ask_body(self.market, self._hotkey, self._alpha,
                                                                 self._capacity, self._sign))
        except (CorpusTransientFailure, CorpusPermanentFailure) as exc:
            logger.warning("posting the standing offer on %s failed (%s); next try in %d s", self.market, exc,
                           STANDING_REPOST_SECONDS)
            return
        if answer is None:
            logger.info("no job priced by contract serves %s: no standing offer posted", self.market)
            self._standing = False
        elif answer.get("reason") == "stale_ask":
            # Not newer than the offer kept (two posts in one second): never posted again at once.
            self._counts["standing_stale_ask"] += 1
            self._sleep(STALE_ASK_WAIT_SECONDS)
        elif not answer.get("accepted"):
            self._counts[f"standing_{answer.get('reason')}"] += 1
            logger.warning("the validator refused this hotkey's standing offer: %s", answer.get("reason"))

    def withdraw(self) -> None:
        """Withdraw the standing offer on the market (capacity 0), once: this hotkey is leaving its contract here,
        and an offer left standing would count as its bid in the next window of the market (a top-up included).
        A post in the same second as the last one kept (409) is sent again a second later."""
        if self.market is None or self._sign is None or not callable(getattr(self._client, "standing_ask", None)):
            return
        self._standing = False
        for attempt in range(2):
            try:
                answer = self._client.standing_ask(standing_ask_body(self.market, self._hotkey, self._alpha or 0.0,
                                                                     0, self._sign))
            except (CorpusTransientFailure, CorpusPermanentFailure) as exc:
                logger.warning("withdrawing the standing offer on %s failed (%s)", self.market, exc)
                return
            if answer is None or answer.get("reason") != "stale_ask" or attempt:
                break
            self._sleep(STALE_ASK_WAIT_SECONDS)
        if not (isinstance(answer, dict) and answer.get("accepted")):
            logger.warning("withdrawing the standing offer on %s was not accepted (%s)", self.market,
                           None if not isinstance(answer, dict) else answer.get("reason"))
            return
        self._counts["standing_withdrawn"] += 1
        logger.info("standing offer on %s withdrawn: this hotkey is leaving its contract", self.market)

    @staticmethod
    def _window(view) -> tuple:
        return view.get("phase"), view.get("window_ends_at")

    def note(self, view, *, bid: bool = False) -> None:
        """Read a job's contract view (an ask's or a lease refusal's detail). ``bid``: it answers this window's
        bid. Otherwise, in a window this hotkey has not bid in and holding no contract, bid now (once)."""
        if not isinstance(view, dict) or view.get("pricing") != "contract":
            return
        self.priced = True
        ended = view.get("ended_by") if view.get("contract") is None else None
        if ended and ended != self._ended_by:
            # The validator ended this hotkey's contract: no-show (no lease within ``arrival_seconds``), rate or lapses.
            logger.warning("this hotkey's contract on %s was ended by the validator: %s", self.market, ended)
        self._ended_by = ended
        if view.get("phase") not in CONTRACT_WINDOW_PHASES:
            return
        if bid:
            self._bid_window = self._window(view)
        elif view.get("contract") is None and self._window(view) != self._bid_window:
            self._bid_window = self._window(view)
            self._post_bid()

    def window_wait(self, view) -> float:
        """Seconds until the view's window closes, bounded by ``WINDOW_WAIT_MIN_SECONDS`` and ``..._MAX_SECONDS``."""
        ends = view.get("window_ends_at") if isinstance(view, dict) else None
        if not isinstance(ends, (int, float)):
            return NOT_CONTRACTED_WAIT_SECONDS
        return min(WINDOW_WAIT_MAX_SECONDS, max(WINDOW_WAIT_MIN_SECONDS, float(ends) - self._wall()))

    def refusal_wait(self, reason: str, view) -> float | None:
        """How long to wait after a contract lease refusal (``bidding`` or ``not_contracted``), having bid first
        when a window is open; None for any other refusal."""
        if reason == "bidding":
            self.note(view)
            return self.window_wait(view)
        if reason == "not_contracted":
            self.note(view)
            if isinstance(view, dict) and view.get("phase") in CONTRACT_WINDOW_PHASES:
                return self.window_wait(view)
            return NOT_CONTRACTED_WAIT_SECONDS
        return None


# A base job's lease refusal (``corpus.base_order``): a contract still needs this coldkey's GPUs.
CONTRACTED_ELSEWHERE = "contracted_elsewhere"
# A base job that leases nothing more (its prompts exhausted, or retired).
BASE_ENDED = "ended"
# An ask refusal on a job priced by contract that is no error: no window open, or a contract already held.
CONTRACT_ASK_QUIET = frozenset({"window_closed", "contracted"})


def _detail_of(answer) -> dict:
    """An answer's ``detail`` when it is a mapping (an HTTP error's may be a bare string), else {}."""
    detail = answer.get("detail") if isinstance(answer, dict) else None
    return detail if isinstance(detail, dict) else {}


def release_body(job_id: str, hotkey: str, lease_id: str, sign_lease) -> dict:
    body = {"job_id": job_id, "miner_hotkey": hotkey, "lease_id": lease_id}
    body["signature"] = sign_lease(body)
    return body


# A lease refusal after which the miner picks slots from the open map as before (an older validator's answer).
_LEASE_FALLBACK = frozenset({"signature_unverifiable", "not_a_draw_job", "job_not_served",
                             # This host's clock or key does not suit the validator: slots from the map as before.
                             "stale_request", "bad_signature"})
# Every slot leased or pending its audit: ask again after this many seconds.
LEASE_WAIT_SECONDS = 30.0


def _mine_draw_steps(*, job, hotkey, client, generator, tokenizer, render, sign,
                     max_steps: int | None, sleep, max_consecutive_failures: int,
                     counts: Counter, sign_lease=None,
                     ask_alpha_per_mtoken: float | None = None, ask_capacity: int | None = None,
                     leave_uncontracted: bool = False) -> dict[str, int]:
    """A forced-draw job (``corpus.eval_draw``): each step fills one draw slot of an open prompt, its
    completions the draw's samples, the slot sent as the cursor. Whatever they score, they are submitted.

    With ``sign_lease``, each step first leases its slot (``corpus.draw_leases``) so no other miner decodes it;
    a validator without leases is mined from the open map as before. On a job priced by auction
    (``corpus.token_auction``), ``ask_alpha_per_mtoken`` is posted before the first lease, every
    ``ASK_REPOST_SECONDS`` after, and again when the validator says it holds no ask."""
    import random

    from reliquary.corpus.eval_draw import REASON_DRAW_SLOT_TAKEN, draw_context
    from reliquary.corpus.job import job_dtype
    from reliquary.miner.forced_draw import TakenSlots

    retry_kwargs = dict(sleep=sleep, counts=counts, max_consecutive_failures=max_consecutive_failures)
    rng = random.Random(secrets.randbits(64))
    taken = TakenSlots()
    closed: set[int] = set()
    steps = 0
    generation_failures = 0
    leasing = sign_lease is not None and callable(getattr(client, "lease", None))
    asking = leasing and ask_alpha_per_mtoken is not None and callable(getattr(client, "ask", None))
    asked_at = [None]
    # The offer swaps: each accepted submission's answer carries the next leases (``next_leases``), kept here
    # and used before asking for one. A validator that predates it refuses the field (422): asked without.
    swapping = [asking]
    ready: list[dict] = []

    def ask_call():
        try:
            return client.ask(ask_body(job.job_id, hotkey, ask_alpha_per_mtoken, sign_lease, ask_capacity,
                                       swap=swapping[0], dtype=job_dtype(job)))
        except CorpusPermanentFailure as exc:
            if not (swapping[0] and exc.status == 422):
                raise
            swapping[0] = False
            logger.info("the validator predates swapped leases: leasing by request")
            return client.ask(ask_body(job.job_id, hotkey, ask_alpha_per_mtoken, sign_lease, ask_capacity,
                                       dtype=job_dtype(job)))

    def post_ask(force: bool = False) -> None:
        from reliquary.corpus.token_auction import ASK_REPOST_SECONDS

        now = time.monotonic()
        if not asking or (not force and asked_at[0] is not None and now - asked_at[0] < ASK_REPOST_SECONDS):
            return
        if not force and bids.priced:
            return                          # priced by contract: a bid once per window, never on a timer
        answer = _retry(ask_call, **retry_kwargs)
        asked_at[0] = now
        if answer is None:
            return
        bids.note(answer.get("detail"), bid=True)
        if not answer.get("accepted"):
            counts[f"ask_{answer.get('reason')}"] += 1
            if not (bids.priced and answer.get("reason") in CONTRACT_ASK_QUIET):
                logger.warning("the validator refused this hotkey's ask: %s", answer.get("reason"))

    bids = ContractBids(client=client, job=job, hotkey=hotkey, alpha_per_mtoken=ask_alpha_per_mtoken,
                        capacity=ask_capacity, sign_lease=sign_lease if asking else None,
                        post_bid=lambda: post_ask(force=True), sleep=sleep, counts=counts)

    def release_failed_lease(lease_id: str | None) -> None:
        if lease_id is None:
            return
        for attempt in range(max_consecutive_failures):
            try:
                client.release_lease(release_body(job.job_id, hotkey, lease_id, sign_lease))
                return
            except (CorpusTransientFailure, CorpusPermanentFailure) as exc:
                if attempt + 1 >= max_consecutive_failures:
                    logger.exception("could not release a corpus lease after a generation failure")
                    return
                delay = max(_TRANSIENT_BACKOFF_SECONDS[min(attempt, len(_TRANSIENT_BACKOFF_SECONDS) - 1)],
                            getattr(exc, "retry_after", None) or 0.0)
                if delay > _TRANSIENT_BACKOFF_SECONDS[-1]:
                    logger.warning("could not release a corpus lease: retry delay exceeds the cleanup bound")
                    return
                sleep(delay)
            except Exception:
                logger.exception("could not release a corpus lease after a generation failure")
                return

    def release_abandoned_leases(lease_id: str | None) -> None:
        release_failed_lease(lease_id)
        for lease in ready:
            release_failed_lease(str(lease["lease_id"]))

    while max_steps is None or steps < max_steps:
        steps += 1
        lease_id = None
        choice = None
        bids.post_standing()
        post_ask()
        if leasing and ready:
            given = ready.pop(0)
            choice, lease_id = (int(given["prompt_index"]), int(given["slot"])), str(given["lease_id"])
            counts["lease_swapped"] += 1
        elif leasing:
            answer = _retry(lambda: client.lease(lease_body(job.job_id, hotkey, sign_lease, job_dtype(job))),
                            **retry_kwargs)
            reason = None if answer is None else str(answer.get("reason"))
            if answer is not None and answer.get("leased"):
                choice, lease_id = (int(answer["prompt_index"]), int(answer["slot"])), str(answer["lease_id"])
            elif reason in ("job_complete", BASE_ENDED):
                counts["job_complete"] += 1                 # a base order ended (exhausted or retired) too
                break
            elif reason in _HALT:
                raise CorpusMinerHalted(f"the validator refused this hotkey: {reason}", counts=dict(counts))
            elif answer is None or reason in _LEASE_FALLBACK:
                logger.info("the validator leases no slot (%s): mining from the open map", reason or "no route")
                leasing = False
            elif reason == "miner_suspect":
                # Its audits just failed: no new work until the suspicion ends (its miner page says why).
                counts["lease_miner_suspect"] += 1
                until = float(_detail_of(answer).get("suspect_until") or 0)
                logger.warning("the validator holds this hotkey's leases until %s: its audits failed; check "
                               "/corpus/jobs/%s/miners/%s (model, revision, precision)",
                               time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(until)) if until else "later",
                               job.job_id, hotkey)
                sleep(min(600.0, max(LEASE_WAIT_SECONDS, until - time.time())))
                continue
            elif reason == "exiting":
                # This hotkey left its contract on the job: no new lease here.
                counts["lease_exiting"] += 1
                logger.info("this hotkey is leaving its contract on %s: no new lease", job.job_id)
                bids.withdraw()
                break
            elif (reason == "not_contracted" and leave_uncontracted
                  and _detail_of(answer).get("phase") not in CONTRACT_WINDOW_PHASES):
                # Followed orders: no contract and no window here, so the follower may mine another job.
                counts["left_uncontracted"] += 1
                logger.info("this hotkey holds no contract on %s and no window is open: leaving it", job.job_id)
                break
            elif reason in ("bidding", "not_contracted"):
                # Priced by contract: a window open (bid once, wait for its close), or no contract held here.
                counts[f"lease_{reason}"] += 1
                if not asking and counts[f"lease_{reason}"] == 1:
                    logger.warning("this job is priced by contract: set --ask-alpha-per-mtoken to bid")
                sleep(bids.refusal_wait(reason, _detail_of(answer)) if asking else NOT_CONTRACTED_WAIT_SECONDS)
                continue
            elif reason == CONTRACTED_ELSEWHERE:
                # A base job: a contract needs this coldkey's GPUs. Leases still held go back now (free to drop).
                counts["lease_contracted_elsewhere"] += 1
                release_abandoned_leases(None)
                ready.clear()
                if leave_uncontracted:
                    counts["left_contracted_elsewhere"] += 1
                    logger.info("a contract needs this coldkey's GPUs: leaving the base job %s", job.job_id)
                    break
                sleep(NOT_CONTRACTED_WAIT_SECONDS)
                continue
            elif reason == "no_ask":
                # A job priced by auction: post the ask now, or say how to set one.
                counts["lease_no_ask"] += 1
                if asking:
                    post_ask(force=True)
                else:
                    logger.warning("this job is priced by auction: set --ask-alpha-per-mtoken to get leases")
                    sleep(LEASE_WAIT_SECONDS)
                continue
            else:
                # Every slot leased or awaiting its audit (no_free_slot), or this hotkey's cap: ask again later.
                counts[f"lease_{reason}"] += 1
                sleep(LEASE_WAIT_SECONDS)
                continue
        if choice is None:
            reader = getattr(client, "open_prompts", None)
            open_body = _retry(reader, **retry_kwargs) if reader is not None else None
            choice = pick_draw_slot(job, open_body, taken.view(now=time.monotonic()), closed, rng)
        if choice is None:
            counts["job_complete"] += 1
            break
        prompt_index, slot = choice
        try:
            rendered = render(prompt_index)
            draws = [draw_context(job, prompt_index, slot, c) for c in range(job.sampling.n)]
        except BaseException:       # an interruption too (a follower's SIGINT): the lease goes back
            release_abandoned_leases(lease_id)
            raise
        try:
            generations = generator.generate_drawn(prompt_token_ids(tokenizer, rendered), draws)
        except ValueError as exc:
            logger.warning("dropping a corpus generation step: %s", exc)
            counts["generation_failed"] += 1
            generation_failures += 1
            if generation_failures >= max_consecutive_failures:
                release_abandoned_leases(lease_id)
                raise CorpusMinerHalted(
                    f"{generation_failures} consecutive generation failures: {exc}", counts=counts) from exc
            release_failed_lease(lease_id)
            sleep(_TRANSIENT_BACKOFF_SECONDS[min(generation_failures - 1, len(_TRANSIENT_BACKOFF_SECONDS) - 1)])
            continue
        except BaseException:
            release_abandoned_leases(lease_id)
            raise
        generation_failures = 0
        try:
            body = build_submission(
                job=job, hotkey=hotkey, cursor=slot, prompt_index=prompt_index,
                rendered_prompt=rendered, generations=generations, tokenizer=tokenizer, sign=sign,
            )
        except BaseException:
            release_abandoned_leases(lease_id)
            raise
        answer = _retry(lambda: client.submit(body), **retry_kwargs)
        reason = str(answer.get("reason"))
        counts[reason] += 1
        if leasing:
            ready.extend(lease for lease in _detail_of(answer).get("next_leases") or ()
                         if isinstance(lease, dict) and lease.get("lease_id") is not None)
        if lease_id is not None and not answer.get("accepted") and reason != REASON_DRAW_SLOT_TAKEN:
            # Refused but not taken: the slot is free again for another miner at once.
            _retry(lambda: client.release_lease(release_body(job.job_id, hotkey, lease_id, sign_lease)),
                   **retry_kwargs)
        if reason == "job_complete":
            break
        if reason in _HALT:
            raise CorpusMinerHalted(f"the validator refused this hotkey: {reason}", counts=dict(counts))
        if answer.get("accepted") or reason == REASON_DRAW_SLOT_TAKEN:
            taken.add(prompt_index, slot, now=time.monotonic())
        elif reason == "prompt_full":
            closed.add(prompt_index)
        else:
            logger.warning("corpus submission refused: %s %s", reason, answer.get("detail"))
    return dict(counts)


def _mine_steps(*, job, hotkey, client, generator, tokenizer, render, sign,
                max_steps: int | None, sleep, max_consecutive_failures: int,
                sign_skip, counts: Counter) -> dict[str, int]:
    """Mine up to ``max_steps`` generations.

    With ``sign_skip`` on a ``miner_walk`` job, each step first asks the
    validator where the walk stands and skips full prompts with a signed skip
    rather than generating for them. A validator without those routes, or one
    that cannot verify a skip, is mined exactly as before.
    """
    retry_kwargs = dict(sleep=sleep, counts=counts, max_consecutive_failures=max_consecutive_failures)
    cursor = _retry(lambda: client.cursor(hotkey), **retry_kwargs)
    steps = 0
    consecutive_unreasoned = 0
    skipping = (
        sign_skip is not None
        and getattr(job, "prompt_order", None) == "miner_walk"
        and callable(getattr(client, "next_prompt", None))
        and callable(getattr(client, "skip", None))
    )

    def past_full_prompts(cursor: int) -> int | None:
        """The cursor of the next prompt worth generating for, or None when the
        job is complete. Turns ``skipping`` off for the run on a validator
        that cannot serve it."""
        nonlocal skipping
        stale = 0
        while True:
            position = _retry(lambda: client.next_prompt(hotkey), **retry_kwargs)
            if position is None:
                logger.info("the validator has no next/skip routes: generating for every step")
                skipping = False
                return cursor
            try:
                cursor = int(position["cursor"])
                index = int(position["prompt_index"])
                remaining = int(position["slots_remaining"])
                skip_to = int(position["skip_to"])
                if skip_to <= cursor:
                    raise ValueError(f"skip_to {skip_to} is not past cursor {cursor}")
            except (KeyError, TypeError, ValueError):
                logger.warning("unusable next answer %r: generating for every step", position)
                skipping = False
                return cursor
            if remaining > 0:
                return cursor
            if index != job_walk_index(job, hotkey, cursor):
                # Not our walk: generating lets submit name the disagreement.
                logger.warning("the validator's walk names prompt %d at cursor %d, ours %d",
                               index, cursor, job_walk_index(job, hotkey, cursor))
                return cursor
            # One skip over the whole run of full prompts `next` found.
            body = build_skip(job=job, hotkey=hotkey, cursor=cursor, prompt_index=index,
                              to_cursor=skip_to, sign=sign_skip)
            answer = _retry(lambda: client.skip(body), **retry_kwargs)
            if answer is None:
                logger.info("the validator has no skip route: generating for every step")
                skipping = False
                return cursor
            reason = str(answer.get("reason"))
            if answer.get("skipped"):
                counts["skipped"] += 1
                stale = 0
                continue
            if reason == "job_complete":
                counts["job_complete"] += 1
                return None
            counts[f"skip_{reason}"] += 1
            if reason in _HALT:
                raise CorpusMinerHalted(f"the validator refused this hotkey: {reason}",
                                        counts=dict(counts))
            if reason in _SKIP_REREAD and stale < _MAX_STALE_SKIPS:
                stale += 1
                continue
            if reason not in _SKIP_REREAD:
                logger.warning("corpus skip refused: %s %s; generating for every step",
                               reason, answer.get("detail"))
                skipping = False
            return cursor

    while max_steps is None or steps < max_steps:
        steps += 1
        if skipping:
            cursor = past_full_prompts(cursor)
            if cursor is None:
                break
        # A SOURCE index: the one `render` draws and the route renders again.
        prompt_index = job_walk_index(job, hotkey, cursor)
        rendered = render(prompt_index)
        try:
            generations = generator.generate(prompt_token_ids(tokenizer, rendered), job.sampling.n)
        except ValueError as exc:
            # E.g. a row-count mismatch out of `completion_rows`: vLLM
            # preempted and recomputed a request mid-batch under KV
            # pressure, so this step's activations cannot be trusted. The
            # generator has already dropped its own captured rows for the
            # request ids in this step; there is nothing here to submit, so
            # resync the cursor (this step consumed nothing) and move on.
            logger.warning("dropping a corpus generation step: %s", exc)
            counts["generation_failed"] += 1
            cursor = _retry(lambda: client.cursor(hotkey), **retry_kwargs)
            continue
        body = build_submission(
            job=job, hotkey=hotkey, cursor=cursor, prompt_index=prompt_index,
            rendered_prompt=rendered, generations=generations, tokenizer=tokenizer, sign=sign,
        )
        answer = _retry(lambda: client.submit(body), **retry_kwargs)
        reason = answer.get("reason")
        if reason is None:
            # A response this route never sends without one: count it the
            # same way a permanent HTTP failure is counted, rather than loop
            # forever on an answer nothing here can act on.
            consecutive_unreasoned += 1
            counts["permanent_failure"] += 1
            logger.error("corpus submission answered with no reason: %r", answer)
            if consecutive_unreasoned >= max_consecutive_failures:
                raise CorpusMinerHalted(
                    f"{consecutive_unreasoned} consecutive corpus answers carried no reason",
                    counts=dict(counts),
                )
            cursor = _retry(lambda: client.cursor(hotkey), **retry_kwargs)
            continue
        consecutive_unreasoned = 0
        reason = str(reason)
        counts[reason] += 1
        if reason == "job_complete":
            break
        if reason in _HALT:
            raise CorpusMinerHalted(f"the validator refused this hotkey: {reason}",
                                    counts=dict(counts))
        if answer.get("accepted"):
            cursor += 1
        elif reason in _RESYNC:
            cursor = _retry(lambda: client.cursor(hotkey), **retry_kwargs)
        else:
            logger.warning("corpus submission refused: %s %s", reason, answer.get("detail"))
            cursor = _retry(lambda: client.cursor(hotkey), **retry_kwargs)
    return dict(counts)


# Room for the rendered prompt beside the job's completion budget.
PROMPT_ALLOWANCE_TOKENS = 8192
# A step runs n sequences; vLLM's default 1,024 overruns a hybrid model's Mamba cache.
MAX_NUM_SEQS = 256


def _has_vision_encoder(checkpoint_dir: str) -> bool:
    import json
    from pathlib import Path

    try:
        config = json.loads((Path(checkpoint_dir) / "config.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(config, dict) and "vision_config" in config


def submits_scoped(job) -> bool:
    """Whether a job's submissions go to ``/corpus/jobs/{job_id}/submit``: when
    its manifest says ``submit: "scoped"`` (generation orders) or names an eval
    set (eval orders), both served by the order control, which has no legacy
    path. Read from the job, never from the miner's configuration."""
    from reliquary.corpus.job import SUBMIT_SCOPED
    from reliquary.eval.prompt_source import is_eval_source

    return getattr(job, "submit", None) == SUBMIT_SCOPED or is_eval_source(job.prompt_source)


def sandbox_sessions_prefix(job) -> str:
    """The prefix of a signed-sandbox job's session routes: the job's own path
    when its submissions are scoped (the order control's jobs), else ``/corpus``."""
    from reliquary.protocol.sandbox_session import job_scoped_prefix

    return job_scoped_prefix(job.job_id) if submits_scoped(job) else "/corpus"


class CorpusContractError(RuntimeError):
    """The validator served a contract that does not describe this job."""


def save_served_contract(contract: dict, job, directory) -> "Path":
    """Keep the contract the validator serves, once it is known to describe the
    job's checkpoint and to carry the toploc proof every submission needs."""
    import json
    from pathlib import Path

    if (contract.get("model_id") != job.checkpoint_repo
            or contract.get("model_revision") != job.checkpoint_revision):
        raise CorpusContractError(
            f"the served contract describes {contract.get('model_id')!r}@"
            f"{contract.get('model_revision')!r}, not the job's "
            f"{job.checkpoint_repo!r}@{job.checkpoint_revision!r}"
        )
    if not any(p.get("scheme") == "toploc-v1" for p in contract.get("proofs") or ()):
        raise CorpusContractError("the served contract carries no toploc proof")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{job.job_id}.contract.json"
    path.write_text(json.dumps(contract, sort_keys=True, separators=(",", ":")))
    return path


class VllmGenerator:
    """vLLM in-process on the V1 runner, capturing decode activations for proofs.

    One request per completion (n=1 each), so every captured row set maps to
    exactly one completion; prefix caching is off because cached rows are never
    recomputed and would be missing from the capture.
    """

    def __init__(self, checkpoint_dir: str, sampling, proof, eos_token_id: int,
                 gpu_memory_utilization: float | None = None, max_prompt_tokens: int | None = None,
                 dtype: str = "bfloat16") -> None:
        import os

        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        self._drawn = getattr(sampling, "draw", None) is not None
        if self._drawn:
            # A forced-draw eval job (``corpus.eval_draw``): the installed vLLM picks the processor that one-hots
            # the draw's pick, and the runner it needs, before anything loads.
            from reliquary.miner.vllm_generation import forced_draw_engine

            _, drawn_processor = forced_draw_engine()
        os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
        from vllm import LLM, SamplingParams

        from reliquary.miner.vllm_hidden_capture import capture_hidden_states

        # A forced-draw job's samples carry no proof (the draw is their check): nothing to capture.
        self._capture_cm = None if getattr(sampling, "draw", None) is not None else capture_hidden_states()
        self._capture = None if self._capture_cm is None else self._capture_cm.__enter__()
        # Only passed when set: a miner alone on its card keeps vLLM's own
        # default, one sharing it (e.g. with a validator) asks for less.
        memory = {} if gpu_memory_utilization is None else {"gpu_memory_utilization": gpu_memory_utilization}
        # vLLM seeds every engine with 0: two miners sampling one prompt at the
        # same step would submit identical completions, the second refused
        # hash_duplicate. The audit never depends on the seed.
        seed = secrets.randbelow(2**31 - 1) + 1
        # vLLM otherwise reserves the checkpoint's own maximum length, whose KV
        # cache need not fit the card; the job never asks for more than this.
        # A long-context job declares its longest prompt (``JobSpec.max_prompt_tokens``).
        prompt_tokens = max(PROMPT_ALLOWANCE_TOKENS, int(max_prompt_tokens or 0))
        extra = {"max_model_len": sampling.max_new_tokens + prompt_tokens,
                 "max_num_seqs": MAX_NUM_SEQS}
        if _has_vision_encoder(checkpoint_dir):
            # The job's prompts are text: skip the vision encoder's profiling.
            extra["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        if self._drawn:
            # Over an fp32 LM head, as the validator's check computes it.
            from reliquary.miner.vllm_generation import FP32_HEAD_OVERRIDES

            extra.update(logits_processors=[drawn_processor], hf_overrides=dict(FP32_HEAD_OVERRIDES))
        # The job's compute dtype (``JobSpec.dtype``): its audit scores in the same one.
        self.dtype = dtype
        self._llm = LLM(model=checkpoint_dir, dtype=dtype, enable_prefix_caching=False,
                        seed=seed, **memory, **extra)
        self._params = SamplingParams(
            n=1, temperature=sampling.temperature, top_p=sampling.top_p,
            top_k=sampling.top_k if sampling.top_k > 0 else -1,
            min_tokens=sampling.min_new_tokens, max_tokens=sampling.max_new_tokens,
            # The job's eos is the only terminator `check_text_matches_tokens`
            # judges against; the checkpoint's own generation_config may list
            # others (e.g. both im_end and endoftext), and vLLM stopping on
            # one of those instead would get an honest completion refused
            # bad_termination. `ignore_eos=True` turns off that model-config
            # default so only `stop_token_ids` below can end generation --
            # `min_tokens` above still masks it until the floor is reached.
            # Checked on vLLM 0.30 (H100, 2026-09-24): the stop token is kept
            # at the end of `token_ids`, which `completion_text` relies on.
            stop_token_ids=[eos_token_id], ignore_eos=True,
        )
        self._proof = proof

    def generate_drawn(self, prompt_ids: list[int], draws: list[dict]) -> list[Generation]:
        """One completion per forced-seed context (``eval_draw.draw_context``): the argmax of the one-hot the
        processor leaves, so each is the draw's sample whoever runs it."""
        from vllm.inputs import TokensPrompt

        from reliquary.miner.vllm_generation import forced_seed_extra_args

        if not self._drawn:
            raise ValueError("this generator was built for free sampling")
        params = []
        for draw in draws:
            p = self._params.clone()
            p.temperature, p.top_p, p.top_k = 0.0, 1.0, -1
            p.extra_args = forced_seed_extra_args(**draw)
            params.append(p)
        outputs = self._llm.generate([TokensPrompt(prompt_token_ids=prompt_ids)] * len(draws), params)
        return self._generations(outputs, [len(prompt_ids)] * len(draws))

    def generate(self, prompt_ids: list[int], n: int) -> list[Generation]:
        from vllm.inputs import TokensPrompt

        if self._drawn:
            raise ValueError("a forced-draw job's samples come from generate_drawn")

        outputs = self._llm.generate([TokensPrompt(prompt_token_ids=prompt_ids)] * n, self._params)
        return self._generations(outputs, [len(prompt_ids)] * n)

    def generate_many(self, prompts: list[list[int]], ns: list[int]) -> list[list[Generation]]:
        """Several prompts, ``ns[i]`` completions each, decoded in one batch
        (qualification); grouped back per prompt."""
        from vllm.inputs import TokensPrompt

        flat = [ids for ids, n in zip(prompts, ns) for _ in range(n)]
        outputs = self._llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in flat],
                                     self._params)
        generations = self._generations(outputs, [len(ids) for ids in flat])
        grouped, start = [], 0
        for n in ns:
            grouped.append(generations[start:start + n])
            start += n
        return grouped

    def _generations(self, outputs, prompt_lengths: list[int]) -> list[Generation]:
        import base64

        from reliquary.miner.vllm_hidden_capture import completion_rows
        from reliquary.protocol.toploc_proof import build_chunk_proofs

        generations = []
        if self._capture is None:
            return [Generation(list(output.outputs[0].token_ids), []) for output in outputs]
        for index, (output, prompt_length) in enumerate(zip(outputs, prompt_lengths)):
            tokens = list(output.outputs[0].token_ids)
            # `pop`, not `for_request`: this generator lives for the whole
            # mining run, and a request's rows are never read again after its
            # proof is built, so keeping them would grow CPU memory unbounded.
            try:
                rows = completion_rows(self._capture.pop(output.request_id),
                                       prompt_length, prompt_length + len(tokens))
            except ValueError:
                # A row-count mismatch usually means vLLM preempted and
                # recomputed this request under KV pressure mid-batch: the
                # rest of this batch's captured rows are just as suspect, and
                # every one still in `self._capture` would otherwise sit
                # there forever. Forget them, then let `mine_steps` drop the
                # whole step rather than submit generations no proof can be
                # trusted for.
                for leftover in outputs[index + 1:]:
                    try:
                        self._capture.pop(leftover.request_id)
                    except KeyError:
                        pass
                raise
            proofs = build_chunk_proofs(rows, chunk_tokens=self._proof.chunk_tokens, topk=self._proof.topk)
            generations.append(Generation(tokens, [base64.b64encode(p).decode() for p in proofs]))
        return generations
