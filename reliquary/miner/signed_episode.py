"""The agentic miner's signed-sandbox mode (plan 3). No Docker on the miner: per episode,
ask the validator for a session token (a request signed by the hotkey for this
validator and route), open the episode on the machine the validator named, play it with
the miner's own loop (`harness_episode.HarnessEpisodeRunner`: reliquary-harness's bash
harness spec, the turns verifiers b2e4e81's bash harness sent) against the local generate
endpoint (tokens and proofs come from the engine's session log, as in replay mode), and
return what to submit: the gateway's transcript and the graded state as the final diff.
`harness_env` was the verifiers harness program's environment; no local program runs now,
so it is unused (tools run on the gateway either way).

The miner never submits what it already knows the validator refuses. An episode whose
final is not `graded`, whose run errored (a gateway close raised as `EpisodeClosed`
ends the run with an error), whose state is not UTF-8, or whose transcript
fails the validator's own checks (`transcript_refusal`: `verify_transcript` with every
`Expected` field, record 0's tools and env package, the grading deadline) is reported
at once (`close`), so its reservation and the hotkey's caps are released. The built
trajectory then passes `signed_trajectory_precheck` (spans, size, §5.C, §5.D) before
it is signed; the mining loop reports it when it does not.

Every 429 and 503 is honoured: a throttled open holds this hotkey's next open until its
`Retry-After` has passed; a refusal without one backs off (1 s to 60 s); a throttled or
timed-out close (`close_busy`, a stale directory, `body_timeout`) is resent after it.
A graded transcript the miner intends to submit is first closed `final`: the session
becomes `closed_graded`, which holds its slot and which no drain of its machine can
void, so it stays payable while the submission travels (a failed close changes
nothing; a close answering a state the validator will not pay, such as `voided`, ends
the episode unsubmitted). A graded transcript that is not submitted is closed
`withdraw` (the validator verifies it and frees the slot and the caps); any other final
is closed `final`; a session with no transcript (the run raised, or was cancelled) is
closed `open_failed`. A resent open answered `request_reused` for a session still
`live` (the validator restarted and lost the token) closes that session `open_failed`. Tokens and signed open bodies are bearer secrets: nothing here logs them, and
errors carry exception types and statuses, never a request body.

Live sessions. A validator running the corpus quota names the hotkey's `allowance` (the sessions it may hold at
once: its fair share of the fleet) on every grant and in its quota refusals; the runner then holds up to
`min(max_live, allowance)` sessions at once (at least one), growing and shrinking with it. A validator that names
none keeps the runner at `LEGACY_ALLOWANCE` (its fixed per-job cap).

Declared want. The allowance follows the fleet, so a miner that only ever grows to it never shows the validator how
many sessions its GPU could run. Once the validator says it reads a declaration (`declares_want` on a grant or a
quota refusal), every open carries the runner's `want` (its batch: `max_live` unless told less) in its signed
engagement; the order control sizes the sandbox fleet from it (design 2026-11-13-sandbox-sizing-miner-demand). An
older validator never sees the field (it refuses unknown ones): an open with a want refused `malformed_request`
(the validator rolled back) turns the declaration off and is sent again without it, under a fresh request id."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AsyncExitStack
from typing import Any

from reliquary.miner.agentic_episode import EpisodeResult
from reliquary.miner.corpus_miner import retry_after_seconds
from reliquary.protocol.sandbox_session import (  # noqa: F401  (the deadline constants are re-exported)
    GRADING_GRACE_S, MAX_SESSION_WANT, OPEN_WINDOW_S, SUBMIT_MARGIN_S, WANT_ACCEPTED, SessionRefused,
    sandbox_close_path, sandbox_open_path, signed_episode_deadline,
)
from reliquary.protocol.signatures import build_sandbox_close_binding, build_sandbox_open_binding

logger = logging.getLogger(__name__)

SS58_FORMAT = 42
THROTTLED = frozenset({429, 503})
DEFAULT_RETRY_AFTER_S = 10.0
"""A 429/503 without a usable `Retry-After` (the validator always sends one)."""
OPEN_ATTEMPTS = 3
"""Sends of one signed open after transport errors (idempotent per request id)."""
CLOSE_ATTEMPTS = 6
CLOSE_RETRIED = THROTTLED | {408}
"""Close answers resent: throttles (`close_busy`, a stale directory) and `body_timeout`."""
MAX_CLOSE_WAIT_S = 60.0
CANCELLED_CLOSE_S = 30.0
"""How long a cancelled episode spends reporting its session before it propagates."""
LEGACY_ALLOWANCE = 4
"""Live sessions per job until the validator names an allowance: a validator without the corpus quota caps a
hotkey at its fixed per-job cap (`job_live_cap`, 4 by default)."""
DEFAULT_MAX_LIVE_PER_JOB = 64
"""The miner's own upper bound on its live sessions per job (its batch); the validator's allowance binds below."""
MAX_BACKOFF_S = 60.0
MAX_UNAVAILABLE = 10
"""Consecutive "not serving" open refusals (404, unnamed 5xx, unreachable) before the
hotkey stops."""
VALIDATOR_THROTTLES = frozenset({
    "sandbox_capacity", "directory_unavailable", "store_unavailable", "ledger_unavailable",
    "task_unavailable", "registration_unavailable", "close_busy", "session_claimed",
    "session_busy", "job_not_ready",
})
"""The validator's named 503s: it is serving, only busy; they never stop the hotkey."""
SUBMIT_TRANSIT_S = 60
"""A trajectory is submitted no later than this before the validator's grading deadline."""
PAYABLE_STATES = frozenset({"live", "closed_graded", "submitted"})
"""Session states a submission can still be paid in (the close answer's `state`)."""
MAX_ERROR_CHARS = 300


def ss58_format_42(address: Any) -> str | None:
    """`address` as an ss58 format-42 account address, or None when it does not decode."""
    if not isinstance(address, str) or not address:
        return None
    try:
        from scalecodec.utils.ss58 import ss58_decode, ss58_encode

        public_key = ss58_decode(address)
        if not isinstance(public_key, str) or len(public_key) != 64:
            return None
        return ss58_encode(public_key, SS58_FORMAT)
    except Exception:
        return None


def _compact(body: Mapping[str, Any]) -> bytes:
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class HttpSandboxSessions:
    """The validator's session routes. `validator_hotkey` (ss58) and `prefix` are the
    audience every request is signed for."""

    def __init__(self, http, *, validator_hotkey: str, prefix: str = "/corpus") -> None:
        audience = ss58_format_42(validator_hotkey)
        if audience is None:
            raise ValueError("validator_hotkey must be the validator's ss58 hotkey address")
        self._http, self.prefix, self.validator_hotkey = http, prefix, audience

    def _post(self, path: str, body: dict) -> dict:
        response = self._http.post(path, content=_compact(body),
                                   headers={"Content-Type": "application/json"})
        if response.status_code == 200:
            return response.json()
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        retry = retry_after_seconds(response.headers.get("Retry-After"))
        if retry is None and response.status_code in THROTTLED:
            retry = DEFAULT_RETRY_AFTER_S
        raise SessionRefused(str(payload.get("reason") or f"http_{response.status_code}"),
                             payload.get("detail") if isinstance(payload.get("detail"), dict)
                             else {},
                             retry_after=retry, status=response.status_code)

    def open(self, body: dict) -> dict:
        return self._post(sandbox_open_path(self.prefix), body)

    def close(self, session_id: str, body: dict) -> dict:
        return self._post(sandbox_close_path(self.prefix, session_id), body)


def signed_open_request(*, hotkey: str, job_id: str, prompt_index: int,
                        sign_binding: Callable[[bytes], str], now: float, request_id: str,
                        validator_hotkey: str, path: str, want: int | None = None) -> dict:
    engagement = {"kind": "corpus", "job_id": job_id, "prompt_index": int(prompt_index)}
    if want is not None:                     # only to a validator that reads it (`WANT_ACCEPTED`)
        engagement["want"] = max(1, min(MAX_SESSION_WANT, int(want)))
    body = {"miner_hotkey": hotkey, "request_id": request_id, "at": int(now),
            "engagement": engagement, "signature": ""}
    body["signature"] = sign_binding(build_sandbox_open_binding(
        body, validator_hotkey=validator_hotkey, path=path))
    return body


def signed_close_request(*, hotkey: str, session_id: str, reason: str, transcript: dict | None,
                         sign_binding: Callable[[bytes], str], now: float, request_id: str,
                         validator_hotkey: str, path: str, open_refusal: dict | None = None) -> dict:
    body = {"miner_hotkey": hotkey, "request_id": request_id, "at": int(now),
            "session_id": session_id, "reason": reason, "transcript": transcript, "signature": ""}
    if open_refusal is not None:     # the gateway's signed receipt: the machine's signature covers it
        body["open_refusal"] = dict(open_refusal)
    body["signature"] = sign_binding(build_sandbox_close_binding(
        body, validator_hotkey=validator_hotkey, path=path))
    return body


def open_refusal_of(exc: BaseException | None) -> dict | None:
    """The gateway's signed open refusal carried by ``exc`` or a cause of it (the sandbox client's
    ``EpisodeError.open_refusal``), or None."""
    seen = 0
    while exc is not None and seen < 8:
        receipt = getattr(exc, "open_refusal", None)
        if isinstance(receipt, Mapping) and set(receipt) == {"document", "signature"}:
            return dict(receipt)
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return None


class _NoKeys:
    """The miner holds no machine keys: `verify_transcript` then flags `unknown_key`
    (ignored here) and checks everything else."""

    def public_key(self, machine_id: str, key_id: str, at: int):
        return None


def _claims_of(token: Any):
    """The claims of the token this validator just granted (its signature is the
    validator's to check; the miner has no validator key)."""
    from reliquary_sandbox.attest import RecordError, SessionClaims

    if not isinstance(token, Mapping) or set(token) != {"v", "claims", "key_id", "signature"}:
        raise RecordError("not a session token")
    return SessionClaims.from_dict(token["claims"])


def transcript_refusal(transcript: Any, *, job, hotkey: str, index: int,
                       now: float) -> tuple[str, dict] | None:
    """The signed intake's transcript checks the miner can run (all but the machine
    and validator signatures): `verify_transcript` with every `Expected` field and a
    graded final, the grading deadline, record 0's tools version, tools and env
    package. Returns `(reason, detail)` or None."""
    from reliquary_sandbox.attest import Expected, Reason, verify_transcript
    from reliquary_sandbox.observation import TOOLS_VERSIONS

    from reliquary.corpus.signed_reasons import (
        REASON_SANDBOX_EXPIRED, REASON_SANDBOX_TRANSCRIPT, corpus_engagement,
    )
    from reliquary.eval.rows import job_row_map
    from reliquary.protocol.corpus_submission import MAX_TRANSCRIPT_BYTES

    if not isinstance(transcript, Mapping):
        return "malformed_submission", {"transcript": None}
    size = len(_compact(transcript))
    if size > MAX_TRANSCRIPT_BYTES:
        return "trajectory_too_large", {"transcript_bytes": size}
    spec = job.episode.sandbox
    # The engagement names the row; the session token names the task it runs.
    task = job_row_map(job).ref(int(index))
    from reliquary.corpus.job import model_closed, scores_model_closes

    # A profile's model-budget close is submitted too (a scored 0): its final is not `graded`.
    graded_only = not scores_model_closes(job.episode)
    expected = Expected(hotkey=hotkey, engagement=corpus_engagement(job.job_id, index),
                        env=spec.env, split=task.split, index=task.index,
                        checkpoint=job.checkpoint_sha256, require_graded=graded_only)
    result = verify_transcript(transcript, _NoKeys(), _claims_of, expected)
    reasons = [reason.value for reason in result.reasons if reason is not Reason.UNKNOWN_KEY]
    if reasons:
        return REASON_SANDBOX_TRANSCRIPT, {"reasons": reasons}
    if not graded_only and result.final.status != "graded" and not model_closed(
            job.episode, result.final.status, result.final.reason):
        return REASON_SANDBOX_TRANSCRIPT, {"final": result.final.status, "reason": result.final.reason}
    deadline = result.claims.expires_at + GRADING_GRACE_S
    if now > deadline:
        return REASON_SANDBOX_EXPIRED, {"now": int(now), "deadline": deadline}
    opened = result.open
    if opened.tools_version not in TOOLS_VERSIONS:
        return REASON_SANDBOX_TRANSCRIPT, {"record0": "tools_version", "got": opened.tools_version}
    if tuple(opened.tools) != tuple(spec.tools):
        return REASON_SANDBOX_TRANSCRIPT, {"record0": "tools", "got": list(opened.tools)}
    if opened.env_package != spec.env_package:
        return REASON_SANDBOX_TRANSCRIPT, {"record0": "env_package", "got": opened.env_package}
    return None


def _describe(exc: BaseException) -> str:
    """An error for logs and counts: the type and, bounded, the message; a gateway
    refusal by its status (its detail can carry signed records)."""
    from reliquary_sandbox.episode_client import EpisodeError

    if isinstance(exc, EpisodeError):
        detail = exc.detail if isinstance(exc.detail, str) else ""
        return f"{type(exc).__name__}: {exc.status} {detail[:MAX_ERROR_CHARS]}".rstrip()
    return f"{type(exc).__name__}: {str(exc)[:MAX_ERROR_CHARS]}"


class _LiveLimit:
    """A semaphore whose size moves: at most `limit` holders; a lower limit lets the holders above it finish (no
    new one enters until they are below it), a higher one admits waiters at once."""

    def __init__(self, limit: int) -> None:
        self.limit, self.held = max(1, int(limit)), 0
        self._waiters: list[asyncio.Future] = []

    async def acquire(self) -> None:
        while self.held >= self.limit:
            waiter = asyncio.get_running_loop().create_future()
            self._waiters.append(waiter)
            try:
                await waiter
            except asyncio.CancelledError:
                if waiter.done() and not waiter.cancelled():
                    self._wake()             # the turn it was given passes on
                raise
            finally:
                if waiter in self._waiters:
                    self._waiters.remove(waiter)
        self.held += 1

    def release(self) -> None:
        self.held = max(0, self.held - 1)
        self._wake()

    def set_limit(self, limit: int) -> None:
        self.limit = max(1, int(limit))
        self._wake()

    def _wake(self) -> None:
        free = self.limit - self.held
        for waiter in list(self._waiters):
            if free <= 0:
                break
            if not waiter.done():
                waiter.set_result(None)
                free -= 1


class _Slot:
    """One of the hotkey's live sessions on this job (`max_live`); freed once."""

    def __init__(self, semaphore) -> None:
        self._semaphore, self._held = semaphore, True
        self.keep = False               # handed to an unconfirmed open

    def free(self) -> None:
        if self._held:
            self._held = False
            self._semaphore.release()


class _Unconfirmed:
    """An open whose answer was lost to transport errors: the validator may have
    granted it. Resending the same request id (re-signed, fresh `at`) returns that
    grant, which is then closed; its slot is held until then."""

    def __init__(self, index: int, request_id: str, slot: _Slot, give_up_at: float) -> None:
        self.index, self.request_id, self.slot, self.give_up_at = (
            index, request_id, slot, give_up_at)


class SignedSweEpisodeRunner:
    """`SweEpisodeRunner`'s interface (`run(index, on_session)`, `deadline(index)`, an
    async context) for a signed-sandbox job, for one hotkey. `sessions` is the
    validator's session client (`HttpSandboxSessions`): its `validator_hotkey` and
    `prefix` are the audience every request is signed for.

    Opens are sent one at a time per hotkey, behind a gate: a refusal with
    `Retry-After` holds the next open for that long; one without backs off
    exponentially (1 s to 60 s, reset by a grant). Refusals that say the validator
    is not serving (404, 5xx other than its named throttles, unreachable) count
    consecutively; the tenth stops the hotkey (`validator_unavailable`). At most
    `min(max_live, the validator's allowance)` sessions of this hotkey on this job are live
    at once (`LEGACY_ALLOWANCE` until the validator names one; `follows_allowance`)."""

    forwards_open_refusal = True
    """Whether a failed open's close carries the gateway's signed receipt, so the validator does not charge the
    miner for our failed open. The close request has carried the field since the RL runner first sent it."""
    follows_allowance = True
    """Whether the live sessions follow the validator's announced `allowance` (the corpus quota). The RL runner
    holds its own `max_live` (its group's seeds)."""

    def __init__(self, *, job, hotkey: str, sign_binding: Callable[[bytes], str], sessions,
                 model_name: str, renderer_model_dir: str, generate_url: str, sampling,
                 harness_env: dict | None = None, source=None, runner_factory=None,
                 clock: Callable[[], float] = time.time,
                 new_request_id: Callable[[], str] = lambda: uuid.uuid4().hex,
                 sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
                 monotonic: Callable[[], float] = time.monotonic,
                 max_live: int = DEFAULT_MAX_LIVE_PER_JOB, harness=None, variant: int = 0,
                 want: int | None = None) -> None:
        from reliquary.environment.agentic_swe import job_harness, job_signed_source

        if ss58_format_42(hotkey) != hotkey:
            raise ValueError("a signed-sandbox miner's hotkey must be an ss58 format-42 address "
                             "(the validator compares the token's hotkey to it)")
        validator_hotkey = ss58_format_42(getattr(sessions, "validator_hotkey", None))
        if validator_hotkey is None:
            raise ValueError("the session client names no ss58 validator hotkey")
        if max_live < 1:
            raise ValueError("max_live must be at least 1")
        self._job, self._hotkey, self._sign = job, hotkey, sign_binding
        self._sessions = sessions
        self._validator = validator_hotkey
        self._prefix = getattr(sessions, "prefix", "/corpus")
        self._model_name, self._renderer_dir = model_name, renderer_model_dir
        self._generate_url, self._sampling = generate_url, sampling
        self._harness_env = dict(harness_env or {})
        self._source = source or job_signed_source(job)
        if getattr(getattr(job, "episode", None), "is_bridged", False):
            # A bridged eval env's graded state is the gateway's archive, not a diff:
            # the reward the gateway signs is the whole result, so none is submitted.
            self.requires_text_state = False
        self._runner_factory = runner_factory
        self._clock, self._new_request_id, self._sleep = clock, new_request_id, sleep
        self._monotonic = monotonic
        # The harness spec and surface variant every episode of this runner plays: an RL lease's,
        # else the job's own (`episode.harness_spec`; none: the compatibility harness).
        self._harness = harness if harness is not None else job_harness(job)
        # The pin played (a native harness's names the model family): the job's; an RL runner sets its policy's.
        self._pin = getattr(getattr(job, "episode", None), "harness_spec", None) if harness is None else None
        self._variant = int(variant)
        self._runners: dict[str, object] = {}
        self._runners_lock = asyncio.Lock()
        self._stack = AsyncExitStack()
        self._max_live = int(max_live)
        # The live sessions this hotkey wants on the job (its batch), declared once the validator reads it.
        self.want = max(1, min(self._max_live, MAX_SESSION_WANT, int(want or self._max_live)))
        self.declares_want = False
        self._wants: dict[str, int] = {}       # request id -> the want its engagement declares (resent unchanged)
        self.allowance: int | None = None      # the validator's last announced allowance (None: never named)
        self._live = _LiveLimit(min(self._max_live, LEGACY_ALLOWANCE) if self.follows_allowance
                                else self._max_live)
        self._open_lock = asyncio.Lock()
        self._not_before = 0.0          # monotonic time before which no open is sent
        self._backoff = 0               # refusals without Retry-After since the last grant
        self._unavailable = 0           # consecutive "not serving" refusals
        self._unconfirmed: list[_Unconfirmed] = []

    # A corpus episode submits its graded state as a text diff; an RL episode submits none.
    requires_text_state = True
    # An episode the machine closed on its budget (signed final ``budget_exhausted``, stop ``episode_closed``) is a
    # finished rollout scored 0 for a runner that sets this (an async RL lease); otherwise it is unusable.
    takes_budget_exhausted = False
    # Whether an episode ends at the model's first malformed turn (`format_error`): an async RL lease's only.
    format_stop = False
    # The named 503s that say the validator is serving, only busy (a subclass adds its routes' own).
    validator_throttles = VALIDATOR_THROTTLES

    def _transcript_refusal(self, transcript, index: int, now: float):
        """The validator's transcript checks this miner can run (a subclass binds its own engagement)."""
        return transcript_refusal(transcript, job=self._job, hotkey=self._hotkey, index=index, now=now)

    async def __aenter__(self) -> SignedSweEpisodeRunner:
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    def deadline(self, index: int) -> float:
        """Open, the agent's wall budget, grading inside the verification window, submit."""
        return signed_episode_deadline(self._job.episode.sandbox.budgets.wall_s)

    def _default_runner(self, url: str):
        from reliquary.environment.agentic_swe import episode_tool_parameters
        from reliquary.miner.harness_episode import HarnessEpisodeRunner

        return HarnessEpisodeRunner(gateway_url=url, model=self._model_name,
                                    renderer_dir=self._renderer_dir, generate_url=self._generate_url,
                                    sampling=self._sampling,
                                    max_tokens=self._job.episode.max_tokens_per_turn,
                                    max_turns=self._job.episode.max_turns,
                                    spec=getattr(self, "_harness", None), variant=getattr(self, "_variant", 0),
                                    format_stop=self.format_stop,
                                    tool_parameters=episode_tool_parameters(getattr(self._job, "episode", None)),
                                    pin=getattr(self, "_pin", None))

    async def _runner(self, url: str):
        async with self._runners_lock:
            if url not in self._runners:
                factory = self._runner_factory or self._default_runner
                self._runners[url] = await self._stack.enter_async_context(factory(url))
            return self._runners[url]

    # -- opens ---------------------------------------------------------------------

    def _hold_opens(self, seconds: float) -> None:
        self._not_before = max(self._not_before, self._monotonic() + max(1.0, float(seconds)))

    async def _wait_gate(self) -> None:
        # Re-checked after every sleep: a refusal meanwhile may have moved the gate.
        while (wait := self._not_before - self._monotonic()) > 0:
            await self._sleep(wait)

    def _declared_want(self) -> int | None:
        """What a new open declares: the want, once the validator reads it (a corpus allowance follower only)."""
        return self.want if self.follows_allowance and self.declares_want else None

    def _open_body(self, index: int, request_id: str) -> dict:
        return signed_open_request(hotkey=self._hotkey, job_id=self._job.job_id,
                                   prompt_index=index, sign_binding=self._sign,
                                   now=self._clock(), request_id=request_id,
                                   validator_hotkey=self._validator,
                                   path=sandbox_open_path(self._prefix), want=self._wants.get(request_id))

    def _note_declares(self, answer: Mapping) -> None:
        if answer.get(WANT_ACCEPTED) is True and not getattr(self, "declares_want", False):
            self.declares_want = True
            logger.info("the validator reads %s's declared want on job %s", self._hotkey[:12],
                        getattr(self._job, "job_id", "?"))

    def _note_allowance(self, value: Any) -> None:
        """The validator named the sessions this hotkey may hold at once: the live limit follows it (within
        `max_live`, at least one)."""
        if not self.follows_allowance or isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return
        if value != self.allowance:
            logger.info("the validator allows %s %d live sessions on job %s (this miner: at most %d)",
                        self._hotkey[:12], value, getattr(self._job, "job_id", "?"), self._max_live)
        self.allowance = value
        self._live.set_limit(min(self._max_live, max(1, value)))

    @property
    def live_limit(self) -> int:
        return self._live.limit

    def _note_refusal(self, refused: SessionRefused) -> SessionRefused:
        """Move the gate and the unavailability count; return what to raise."""
        detail = refused.detail if isinstance(refused.detail, Mapping) else {}
        if "allowance" in detail:
            self._note_allowance(detail.get("allowance"))
        SignedSweEpisodeRunner._note_declares(self, detail)
        if refused.retry_after:
            self._hold_opens(refused.retry_after)
        else:
            self._backoff += 1
            self._hold_opens(min(MAX_BACKOFF_S, 2.0 ** (self._backoff - 1)))
        not_serving = (refused.status is None or refused.status == 404
                       or (refused.status >= 500 and refused.reason not in self.validator_throttles))
        if not not_serving:
            self._unavailable = 0
            return refused
        self._unavailable += 1
        if self._unavailable >= MAX_UNAVAILABLE:
            return SessionRefused("validator_unavailable", {
                "consecutive": self._unavailable, "last": refused.reason}, status=refused.status)
        return refused

    def _open_call(self, body: dict) -> Awaitable[dict]:
        """The blocking open, in a worker thread (a subclass may use its own executor)."""
        return asyncio.to_thread(self._sessions.open, body)

    async def _send_open(self, body: dict) -> dict:
        """One open, shielded: a cancellation that arrives while it is in flight still
        learns its grant (bounded), closes it and then propagates."""
        sending = asyncio.ensure_future(self._open_call(body))
        try:
            return await asyncio.shield(sending)
        except asyncio.CancelledError:
            grant = None
            try:
                async with asyncio.timeout(CANCELLED_CLOSE_S):
                    grant = await sending
            except BaseException:
                pass
            if isinstance(grant, Mapping) and "session_id" in grant:
                with contextlib.suppress(BaseException):
                    async with asyncio.timeout(CANCELLED_CLOSE_S):
                        await self._close(str(grant["session_id"]), "open_failed", None)
            raise

    async def _recover(self) -> None:
        """Resend each lost open (same request id): a grant it returns is closed."""
        for lost in list(self._unconfirmed):
            if self._monotonic() > lost.give_up_at:
                self._unconfirmed.remove(lost)
                self._wants.pop(lost.request_id, None)
                lost.slot.free()
                continue
            try:
                grant = await self._send_open(self._open_body(lost.index, lost.request_id))
            except SessionRefused as refused:
                grant = None                 # not live (any more): nothing to close
                await self._close_reused(refused)
            except Exception:
                continue                     # still unreachable: kept
            self._unconfirmed.remove(lost)
            self._wants.pop(lost.request_id, None)
            if isinstance(grant, Mapping) and "session_id" in grant:
                await self._close(str(grant["session_id"]), "open_failed", None)
            lost.slot.free()

    async def _open(self, index: int, slot: _Slot) -> dict:
        async with self._open_lock:
            await self._wait_gate()
            await self._recover()
            return await self._send_attempts(index, slot)

    async def _send_attempts(self, index: int, slot: _Slot) -> dict:
        """One signed open of `index`, resent (same request id) after transport errors; a refusal
        moves the gate (`_note_refusal`) and is raised."""
        request_id = self._new_request_id()
        want = self._declared_want()
        if want is not None:
            self._wants[request_id] = want
        for attempt in range(OPEN_ATTEMPTS):
            try:
                grant = await self._send_open(self._open_body(index, request_id))
            except SessionRefused as refused:
                declared = self._wants.pop(request_id, None)
                if declared is not None and refused.reason == "malformed_request":
                    # The validator no longer reads the field (a rollback): stop declaring, send it again.
                    self.declares_want = False
                    logger.warning("the validator refused %s's declared want on job %s: no longer declaring it",
                                   self._hotkey[:12], getattr(self._job, "job_id", "?"))
                    return await self._send_attempts(index, slot)
                if attempt:
                    await self._close_reused(refused)
                raise self._note_refusal(refused) from None
            except Exception as exc:
                # A lost answer: the same request id returns the same grant.
                logger.warning("sandbox session open for prompt %d failed (%s), attempt %d",
                               index, type(exc).__name__, attempt + 1)
                if attempt + 1 < OPEN_ATTEMPTS:
                    await self._sleep(2.0 ** attempt)
                continue
            self._backoff = self._unavailable = 0
            self._wants.pop(request_id, None)
            if isinstance(grant, Mapping) and "allowance" in grant:
                self._note_allowance(grant.get("allowance"))
            if isinstance(grant, Mapping):
                self._note_declares(grant)
            return grant
        slot.keep = True
        self._unconfirmed.append(_Unconfirmed(
            index, request_id, slot, self._monotonic() + self.deadline(index)))
        raise self._note_refusal(SessionRefused("validator_unreachable"))

    async def _close_reused(self, refused: SessionRefused) -> None:
        """`request_reused` names a session our lost open was granted; if it is still
        live (the validator lost its token in a restart), it holds a slot: close it."""
        detail = refused.detail if isinstance(refused.detail, Mapping) else {}
        session_id = detail.get("session_id")
        if (refused.reason == "request_reused" and detail.get("state") == "live"
                and isinstance(session_id, str) and session_id):
            await self._close(session_id, "open_failed", None)

    # -- closes --------------------------------------------------------------------

    async def _close(self, session_id: str, reason: str, transcript: dict | None, *,
                     open_refusal: dict | None = None) -> dict | None:
        """Report how the session ended; a throttled or timed-out report is resent after
        its `Retry-After` (at most MAX_CLOSE_WAIT_S). Returns the validator's answer
        (the session's state), or None when it was refused or never arrived. Never
        raises an Exception."""
        path = sandbox_close_path(self._prefix, session_id)
        for attempt in range(CLOSE_ATTEMPTS):
            body = signed_close_request(hotkey=self._hotkey, session_id=session_id,
                                        reason=reason, transcript=transcript,
                                        sign_binding=self._sign, now=self._clock(),
                                        request_id=self._new_request_id(),
                                        validator_hotkey=self._validator, path=path,
                                        open_refusal=open_refusal)
            last = attempt + 1 == CLOSE_ATTEMPTS
            try:
                answer = await asyncio.to_thread(self._sessions.close, session_id, body)
            except SessionRefused as refused:
                if refused.status in CLOSE_RETRIED and not last:
                    await self._sleep(min(MAX_CLOSE_WAIT_S,
                                          refused.retry_after or 2.0 ** attempt))
                    continue
                logger.warning("reporting sandbox session %s (%s) refused: %s", session_id,
                               reason, refused.reason)
                return None
            except Exception as exc:
                if not last:
                    await self._sleep(2.0 ** attempt)
                    continue
                logger.warning("reporting sandbox session %s (%s) failed: %s", session_id,
                               reason, type(exc).__name__)
                return None
            logger.info("sandbox session %s reported %s: %s", session_id, reason,
                        answer.get("state") if isinstance(answer, Mapping) else None)
            return dict(answer) if isinstance(answer, Mapping) else None
        return None

    async def _end(self, session_id: str, slot: _Slot, reason: str,
                   transcript: dict | None, *, bounded: bool = False,
                   open_refusal: dict | None = None) -> None:
        """Close the session and free its live slot, whatever happens to the close."""
        try:
            if bounded:
                with contextlib.suppress(Exception):
                    async with asyncio.timeout(CANCELLED_CLOSE_S):
                        await self._close(session_id, reason, transcript, open_refusal=open_refusal)
            else:
                await self._close(session_id, reason, transcript, open_refusal=open_refusal)
        finally:
            slot.free()

    # -- one episode ---------------------------------------------------------------

    async def run(self, index: int, on_session=None) -> EpisodeResult:
        await self._live.acquire()
        slot = _Slot(self._live)
        try:
            grant = await self._open(index, slot)      # raises SessionRefused
        except BaseException:
            if not slot.keep:
                slot.free()
            raise
        session_id = str(grant["session_id"])
        logger.info("sandbox session %s for prompt %d on %s", session_id, index,
                    grant["gateway_url"])
        try:
            runner = await self._runner(grant["gateway_url"])
            on_trace = (lambda trace: on_session(trace.id)) if on_session is not None else None
            result = await runner.run(token=grant["token"], prompt=self._source.prompt(index),
                                      on_trace=on_trace)
        except Exception as exc:  # no episode result, no transcript
            receipt = open_refusal_of(exc) if self.forwards_open_refusal else None
            await self._end(session_id, slot, "open_failed", None, open_refusal=receipt)
            return EpisodeResult(None, "", None, False, None, error=_describe(exc),
                                 final_status="open_refused" if receipt is not None else None)
        except BaseException:
            # Cancelled (the episode's deadline, the miner stopping): report it, briefly.
            await self._end(session_id, slot, "open_failed", None, bounded=True)
            raise
        transcript = getattr(result, "transcript", None)
        final = (getattr(result, "final", None) or {}).get("body") or {}
        graded = final.get("status") == "graded"
        # A graded transcript not submitted is withdrawn (slot and caps freed); any other
        # final is reported as final; without a transcript only `open_failed` is left.
        closing = "open_failed" if transcript is None else "withdraw" if graded else "final"
        try:
            return await self._settle(index, session_id, slot, result, final, closing)
        except Exception as exc:
            await self._end(session_id, slot, closing, transcript)
            return EpisodeResult(getattr(result.trace, "id", None), "", None, False, None,
                                 error=_describe(exc))
        except BaseException:
            await self._end(session_id, slot, closing, transcript, bounded=True)
            raise

    async def _settle(self, index: int, session_id: str, slot: _Slot, result, final: dict,
                      closing: str) -> EpisodeResult:
        trace = result.trace
        trace_id = getattr(trace, "id", None)
        stop = getattr(trace, "stop_condition", None)
        transcript = result.transcript
        status = final.get("status")

        async def unusable(error: str) -> EpisodeResult:
            await self._end(session_id, slot, closing, transcript)
            return EpisodeResult(trace_id, "", stop, False, None, error=error,
                                 final_status=status if status != "graded" else None)

        from reliquary.corpus.job import model_closed

        # An RL lease takes every budget close; an eval profile the model's own (a scored 0).
        exhausted = ((self.takes_budget_exhausted or model_closed(
                         getattr(getattr(self, "_job", None), "episode", None), status, final.get("reason")))
                     and status == "budget_exhausted" and not result.error and stop == "episode_closed")
        if result.error or (status != "graded" and not exhausted):
            # Unpaid: not graded, or the run did not complete (a gateway close raised
            # as EpisodeClosed is a run error).
            return await unusable(result.error or (
                f"the sandbox episode ended {status} ({final.get('reason')})"))
        if self.requires_text_state:
            try:
                final_diff = (result.state or b"").decode("utf-8")
            except UnicodeDecodeError:
                return await unusable("the graded state is not UTF-8: no diff can match it")
        else:
            final_diff = ""
        now = self._clock()
        refusal = await asyncio.to_thread(self._transcript_refusal, transcript, index, now)
        if refusal is not None:
            reason, detail = refusal
            return await unusable(f"the validator would refuse the transcript: {reason} {detail}")
        expires_at = int(transcript["token"]["claims"]["expires_at"])
        # Closed `final` first: `closed_graded` keeps the slot and no drain voids it.
        answer = await self._close(session_id, "final", transcript)
        state = answer.get("state") if answer is not None else None
        # The validator records an exhausted session as ``closed`` (an unpaid final): its slot is already free.
        if exhausted and state == "closed":
            slot.free()
            return EpisodeResult(trace_id, final_diff, stop, True, 0.0, transcript=transcript,
                                 submit_by=float(expires_at + GRADING_GRACE_S - SUBMIT_TRANSIT_S))
        if state is not None and state not in PAYABLE_STATES:
            slot.free()                     # the validator already ended it
            return EpisodeResult(trace_id, "", stop, False, None,
                                 error=f"the validator will not pay this session: {state}")

        async def release() -> None:
            await self._end(session_id, slot, "withdraw", transcript)

        return EpisodeResult(trace_id, final_diff, stop, True, final.get("reward"),
                             transcript=transcript, release=release, submitted=slot.free,
                             submit_by=float(expires_at + GRADING_GRACE_S - SUBMIT_TRANSIT_S))


def signed_trajectory_precheck(renderer, *, max_turns: int, job=None, tokenizer=None,
                               source=None, chunk_tokens: int | None = None,
                               vocab_size: int | None = None, bridged: bool | None = None):
    """The validator's own refusals of a signed trajectory, run before it is signed:
    spans, transcript size, §5.C and §5.D (a bridged env, `bridged` or the job's
    `episode.is_bridged`, submits no state: the gateway signs its archive's hash,
    and only a submitted diff is refused, as the intake does); with `job` (and `chunk_tokens`), the
    intake's turn shape checks; with `tokenizer` and `source` too, its prompt
    fidelity (when called with `prompt_index`). The intake's own functions
    (`EpisodeIntake._prompt_refusal`, `_shape_refusal`). Returns `(reason, detail)`
    or None. (`transcript_refusal` ran on the transcript when the episode ended.)"""
    from types import SimpleNamespace

    from reliquary.corpus.checks import check_turn_spans
    from reliquary.corpus.signed_parse import offered_tools, parse_signed_trajectory, signed_records
    from reliquary.corpus.signed_reasons import (
        REASON_SANDBOX_STATE_MISMATCH, REASON_SANDBOX_TRANSCRIPT, state_matches,
    )
    from reliquary.corpus.trajectory_parse import TrajectoryRefused
    from reliquary.environment.agentic_swe import NativeRenderers, episode_prompt_ids, episode_renderer
    from reliquary.protocol.corpus_submission import MAX_TRANSCRIPT_BYTES

    from reliquary.corpus.eval_draw import has_draw

    drawn = job is not None and has_draw(job)
    if bridged is None:
        bridged = bool(getattr(getattr(job, "episode", None), "is_bridged", False))
    intake = None
    if job is not None:
        from reliquary.protocol.profiles import TOPLOC_DEPLOYED_DEFAULTS
        from reliquary.validator.agentic_intake import EpisodeIntake

        intake = EpisodeIntake(job=job, source=source, renderer=renderer, tokenizer=tokenizer,
                               vocab_size=vocab_size,
                               chunk_tokens=chunk_tokens or TOPLOC_DEPLOYED_DEFAULTS.chunk_tokens)

    def _decode(ids) -> str:
        with intake._tokenizer_lock:      # a HF tokenizer is not thread-safe
            return tokenizer.decode(list(ids), skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)

    def precheck(built, prompt_index: int | None = None):
        spans = [tuple(span) for span in built.spans]
        result = check_turn_spans(spans, len(built.tokens), max_turns)
        if not result.ok:
            return result.reason or "bad_turns", dict(result.detail)
        trajectory = SimpleNamespace(
            tokens=list(built.tokens), final_diff=built.final_diff,
            turns=[SimpleNamespace(proofs=list(proofs)) for proofs in built.proofs])
        prompt_ids = list(built.prompt_ids)
        played, found = renderer, None          # the episode's renderer (a native one: its record 0's)
        if isinstance(renderer, NativeRenderers):
            # A native episode renders its record 0: its prompt is that record's first message, always checked.
            if built.transcript is None:
                return "malformed_submission", {"transcript": None}
            try:
                found = signed_records(built.transcript)
                played = episode_renderer(renderer, found)
            except (KeyError, TypeError, ValueError) as exc:
                return REASON_SANDBOX_TRANSCRIPT, {"why": type(exc).__name__}
            if episode_prompt_ids(played, None) != prompt_ids:
                from reliquary.validator.corpus_text import REASON_PROMPT_MISMATCH

                return REASON_PROMPT_MISMATCH, {"why": "the prompt is not record 0's first message"}
        elif (intake is not None and tokenizer is not None and source is not None
                and prompt_index is not None):
            # The validator parses against its own render of the prompt.
            own, refused = intake._prompt_refusal(SimpleNamespace(
                prompt_index=int(prompt_index), trajectory=trajectory,
                rendered_prompt=_decode(built.prompt_ids)))
            if refused is not None:
                return refused.reason, dict(refused.detail)
            prompt_ids = list(own)
        if built.transcript is None:
            return "malformed_submission", {"transcript": None}
        size = len(_compact(built.transcript))
        if size > MAX_TRANSCRIPT_BYTES:
            return "trajectory_too_large", {"transcript_bytes": size}
        try:
            found = found or signed_records(built.transcript)
        except (KeyError, TypeError, ValueError) as exc:
            return REASON_SANDBOX_TRANSCRIPT, {"why": type(exc).__name__}
        try:
            parse_signed_trajectory(played, prompt_ids=prompt_ids,
                                    tokens=list(built.tokens), spans=spans, stop=built.stop,
                                    max_turns=max_turns, calls=found.calls, offered=offered_tools(found),
                                    final=found.final, canonical=not drawn)
        except TrajectoryRefused as refused:
            return refused.reason, dict(refused.detail)
        if bridged:
            if built.final_diff:
                return REASON_SANDBOX_STATE_MISMATCH, {"final_diff": "submitted"}
        elif not state_matches(found.final.state_sha256, built.final_diff):
            return REASON_SANDBOX_STATE_MISMATCH, {}
        if intake is not None:
            refused = intake._shape_refusal(trajectory, spans, prompt_ids)
            if refused is not None:
                return refused.reason, dict(refused.detail)
        return None

    precheck.takes_prompt_index = True
    return precheck


__all__ = ["DEFAULT_MAX_LIVE_PER_JOB", "HttpSandboxSessions", "LEGACY_ALLOWANCE", "SignedSweEpisodeRunner",
           "open_refusal_of", "signed_close_request", "signed_open_request", "signed_trajectory_precheck",
           "ss58_format_42", "transcript_refusal"]
