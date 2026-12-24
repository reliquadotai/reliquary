"""The sample jobs of a ``tinker:<base>`` task: a Tinker gateway's ``sample`` calls, served by miners.

One job is one ``sample`` call (n sequences of one prompt, one adapter export). The gateway submits it and waits for
its result; a miner leases jobs, generates under the forced draw keyed by the job's nonce, and submits tokens. The
board checks only the shape of a submission: the tokens are verified later, inside the training forward that uses
them (the gateway's sample registry), and the miner is paid from that verdict.

* **Draw:** ``nonce`` (lowercase hex) keys the lease draw of ``protocol.rl_draw``, with ``prompt_idx`` 0,
  checkpoint 0 and the sequence's index as the rollout index. The nonce is the gateway's (it binds the job to a
  secret only the gateway holds), so a re-leased job draws the same tokens: a refused or expired lease costs latency,
  never bias.
* **Leases:** a miner asks for up to ``max_jobs`` and names the adapters it holds: jobs on those come first (no
  download), then the oldest. A lease not submitted within ``lease_s`` plus the job's ``max_tokens`` at
  ``LEASE_TOKENS_PER_S`` (a long generation gets the time to finish) goes back to the queue, and the miner that let
  it expire is not given that job again. A lease holds at most ``LEASE_MAX_SAMPLES`` sequences (one vLLM batch at
  its default ``max_num_seqs``), whatever ``max_jobs`` asks: past it a GPU needs a second pass and misses the lease.
* **Results** wait until the gateway reads them, at most ``result_ttl_s``; it may read one again for ``REREAD_S``
  (its reply can be lost on the way).
* **Routing** (a replay base, ``routing_shape`` set): each sequence carries ``routing_sha256``, the sha256 of its
  canonical routing (``reliquary.moe.routing``); on an ``"upload"`` job also ``routing``, checked against it. The
  commitments stay in the store for ``commitment_ttl_s`` after delivery, and no reveal is requested past it. A plain base ignores both fields.
* **On disk** (``store``, ``store.py``): jobs, leases and unread results outlive a restart. A gap in the market's own
  liveness (``note_alive``, called by its upkeep) longer than ``DOWNTIME_GAP_S`` is ours: every lease it found open is
  extended by it, and if such a lease still expires its miner is not refused that job nor counted an attempt.
* **The gateway's heartbeat** (``note_gateway``: each authenticated gateway call, the pod reads its config every
  minute): ``outage()`` while it is older than ``GATEWAY_QUIET_S`` (a lease ending then is not its miner's fault).
"""
from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from reliquary.moe.routing import RoutingInvalid, RoutingShape, decode_routing, routing_rows, routing_sha256

logger = logging.getLogger(__name__)

_HEX = re.compile(r"^[0-9a-f]{16,128}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
ROUTING_MODES = ("commit", "upload")
LEASE_TOKENS_PER_S = 8.0       # the slowest decode a lease allows for (one sequence of a full batch, with an adapter)
LEASE_MAX_SAMPLES = 256        # sequences in one lease: a miner's batch
PREFILL_FLOOR_TOK_S = 2000.0   # the slowest prompt prefill a lease allows for
MINER_SILENT_S = 60.0          # a heartbeating miner silent this long is down: its leases go back
CLASSES = ("pressed", "elastic", "background")
DOWNTIME_GAP_S = 30.0          # a longer silence of the market's upkeep is our downtime
GATEWAY_QUIET_S = 180.0        # three of the gateway pod's config reads (gateway_pod.KEEPALIVE_S)
# A job's expected output length: this quantile of the lengths delivered for its order, or their mean when it is
# higher, as a fraction of max_tokens, once EXPECTED_MIN_SEEN are known; the last EXPECTED_KEEP are kept.
EXPECTED_QUANTILE, EXPECTED_MIN_SEEN, EXPECTED_KEEP = 0.75, 32, 512


class JobError(ValueError):
    """A request the board refuses (the caller's mistake, never a server fault)."""


@dataclass(frozen=True)
class Adapter:
    """An exported LoRA adapter the miners fetch: content hash and where to get it (a signed URL)."""
    sha256: str
    url: str
    rank: int = 32


REREAD_S = 300.0      # a gateway's lost reply is asked again within its request timeout and its backoff


@dataclass
class SampleJob:
    job_id: str
    prompt_tokens: tuple[int, ...]
    num_samples: int
    max_tokens: int
    temperature: float
    stop: tuple
    adapter: Adapter | None
    nonce: str
    created: float = 0.0
    leased_by: str | None = None
    leased_at: float = 0.0
    lease_expires: float = 0.0
    refused_by: set[str] = field(default_factory=set)
    attempts: int = 0
    free_expiry: bool = False      # its lease lived through our downtime: an expiry is not its miner's
    price: float | None = None     # its lease's price and its holder's offer (pool share per token; pricing.py)
    offer: float | None = None
    routing_mode: str | None = None  # a replay base: "commit" or "upload" (JobBoard.submit sets it)
    order_id: str = ""             # per-base market: the order it serves, its class, its episode turn
    job_class: str = "pressed"
    episode_id: str = ""
    turn: int = 0
    prev_miner: str | None = None
    prev_context_len: int = 0
    units: float = 0.0             # expected work units (worst case), set at submit when the board has factors
    draw: dict | None = None       # the order's draw: {"kind", "t", "top_k", "top_p", "min_p"}; None = Gumbel-max at temperature
    draw_offset: int = 0           # the miner's forced draw starts at this model-token position (base_offset)
    rollout_start: int = 0         # sequence i draws rollout index rollout_start + i (a re-issued order slot)

    def lease_view(self) -> dict:
        """What a miner needs to generate it."""
        view = {
            "job_id": self.job_id,
            "prompt_tokens": list(self.prompt_tokens),
            "num_samples": self.num_samples,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stop": list(self.stop),
            "adapter": None if self.adapter is None else {
                "sha256": self.adapter.sha256, "url": self.adapter.url, "rank": self.adapter.rank},
            "nonce": self.nonce,
            "lease_expires": self.lease_expires,
        }
        if self.routing_mode is not None:
            view["routing"] = self.routing_mode
        if self.draw is not None:
            view["draw"] = dict(self.draw)
        if self.draw_offset:
            view["draw_offset"] = self.draw_offset
        if self.rollout_start:
            view["rollout_start"] = self.rollout_start
        if self.order_id:
            view.update(order_id=self.order_id, job_class=self.job_class, episode_id=self.episode_id, turn=self.turn)
        return view


def reserved_for(job, now: float, silent, affinity_s: float) -> str | None:
    """The miner a later turn still waits for, or None once the wait is over or that miner is silent."""
    m = job.prev_miner
    if m is None or now - job.created >= affinity_s or silent(m):
        return None
    return m


@dataclass
class JobResult:
    job_id: str
    miner: str
    sequences: list[dict]
    finished: float
    price: float | None = None


DRAW_FIELDS = ("kind", "t", "top_k", "top_p", "min_p")


def _checked_draw(draw) -> dict:
    """The order's draw spec, normalised, or a JobError (unknown kind, bad warp, min-p under the inverse CDF)."""
    from reliquary.environment.forced_sampling import check_draw

    if not isinstance(draw, dict) or set(draw) != set(DRAW_FIELDS):
        raise JobError(f"draw: exactly {list(DRAW_FIELDS)}")
    try:
        out = {"kind": str(draw["kind"]), "t": float(draw["t"]), "top_k": int(draw["top_k"]),
               "top_p": float(draw["top_p"]), "min_p": float(draw["min_p"])}
        check_draw(out["kind"], t=out["t"], top_k=out["top_k"], top_p=out["top_p"], min_p=out["min_p"])
    except (TypeError, ValueError) as error:
        raise JobError(f"draw: {error}") from error
    return out


class JobBoard:
    def __init__(self, *, vocab_size: int, lease_s: float = 60.0, result_ttl_s: float = 600.0,
                 max_queued: int = 100_000, max_attempts: int = 5,
                 clock: Callable[[], float] = time.time, store=None,
                 routing_shape: RoutingShape | None = None, commitment_ttl_s: float = 14400.0,
                 factors=None, rank: Callable[..., list] | None = None) -> None:
        self.vocab_size = vocab_size
        self.factors = factors                # models.spec.MarketFactors: expected units per job
        self.rank = rank                      # (free, miner, held adapters, free tokens) -> ordered free jobs
        self._contact: dict[str, float] = {}  # heartbeating miners' last contact
        self.routing_shape = routing_shape
        self.commitment_ttl_s = commitment_ttl_s
        self.lease_s = lease_s
        self.result_ttl_s = result_ttl_s
        self.max_queued = max_queued
        self.max_attempts = max_attempts
        self._clock = clock
        self._jobs: OrderedDict[str, SampleJob] = OrderedDict()   # queued or leased, oldest first
        self._results: dict[str, JobResult] = {}
        self._failed: dict[str, str] = {}
        self._reread: OrderedDict[str, tuple[float, JobResult | str]] = OrderedDict()   # read once, oldest first
        self._waiters: dict[str, asyncio.Event] = {}
        self._new_job = asyncio.Event()
        self._store = store
        self._gateway_seen: float | None = None
        self.pricing = None                   # pricing.TinkerPricing, set by the market (None: no auction)
        self.refusal: str | None = None
        self._lengths: dict[str, deque] = {}                  # order -> delivered length / max_tokens
        self._expected: dict[str, float] = {}
        if store is not None:
            jobs, results, failed = store.load()
            for job in jobs:
                self._jobs[job.job_id] = job
                self._waiters[job.job_id] = asyncio.Event()
            for result in results:
                self._results[result.job_id] = result
            self._failed.update(failed)
            if any(j.leased_by is None for j in self._jobs.values()):
                self._new_job.set()

    def _length_ratio(self, order: str) -> float | None:
        if order not in self._expected:
            seen = self._lengths.get(order)
            if seen is None or len(seen) < EXPECTED_MIN_SEEN:
                return None
            ordered = sorted(seen)
            # Under a quarter of long sequences the quantile is a short length, while they hold most of the tokens.
            self._expected[order] = max(ordered[min(len(ordered) - 1, int(EXPECTED_QUANTILE * len(ordered)))],
                                        sum(ordered) / len(ordered))
        return self._expected[order]

    def expected_tokens(self, job: SampleJob) -> int:
        """Output tokens a sequence of ``job`` is expected to take: ``max_tokens`` until its own order's lengths are
        known (another order's say nothing about it)."""
        ratio = self._length_ratio(job.order_id)
        if ratio is None:
            return job.max_tokens
        return max(1, min(job.max_tokens, math.ceil(ratio * job.max_tokens)))

    def expected_units(self, job: SampleJob) -> float:
        """``job.units`` (worst case) at its expected length."""
        n = self.expected_tokens(job)
        if n >= job.max_tokens or not job.units:
            return job.units
        if self.factors is None:
            return job.units * n / job.max_tokens
        from reliquary.base_market.work import expected_units

        p = len(job.prompt_tokens)
        return expected_units(self.factors, p, n, job.num_samples, p)

    def _note_lengths(self, job: SampleJob, sequences: Sequence[dict]) -> None:
        self._lengths.setdefault(job.order_id, deque(maxlen=EXPECTED_KEEP)).extend(
            len(seq["tokens"]) / job.max_tokens for seq in sequences)
        self._expected.pop(job.order_id, None)

    def _save(self, *jobs: SampleJob) -> None:
        if self._store is not None:
            self._store.save_jobs(jobs)

    def _leave(self, job_id: str, *, result: "JobResult | None" = None, failure: str | None = None,
               commitments: Sequence[tuple] = ()) -> None:
        """``job_id`` leaves the queue with its result or failure (on disk too)."""
        self._jobs.pop(job_id, None)
        if result is not None:
            self._results[job_id] = result
        if failure is not None:
            self._failed[job_id] = failure
        if self._store is not None:
            self._store.finish(job_id, result=result, failure=failure, commitments=commitments)
        self._finish(job_id)

    def _read(self, job_id: str, *, reread: bool = False):
        """``reread``: the reader may ask again for ``REREAD_S``; a result stays on disk until then."""
        if reread and job_id in self._reread:
            return self._reread[job_id][1]
        out = self._results.pop(job_id, None)
        if reread and out is not None:
            self._reread[job_id] = (self._clock(), out)
            return out
        if out is None:
            out = self._failed.pop(job_id, None)
        if out is not None:
            if reread:
                self._reread[job_id] = (self._clock(), out)
            if self._store is not None:
                self._store.drop_result(job_id)
        return out

    def _forget(self, job_id: str) -> None:
        """A result read ``REREAD_S`` ago."""
        self._reread.pop(job_id, None)
        if self._store is not None:
            self._store.drop_result(job_id)

    # ---- our liveness ---------------------------------------------------------------------------------------
    def note_alive(self, now: float | None = None) -> float:
        """The market is up at ``now`` (its upkeep). A silence since the last call longer than ``DOWNTIME_GAP_S``
        (a restart, a stall) is ours: the open leases are extended by it and marked free. Returns the gap taken."""
        now = self._clock() if now is None else now
        last = self._store.last_alive() if self._store is not None else getattr(self, "_alive_at", None)
        gap = 0.0 if last is None else max(0.0, now - last)
        downtime = None
        if gap > DOWNTIME_GAP_S:
            touched = []
            for job in self._jobs.values():
                if job.leased_by is not None:
                    job.lease_expires += gap
                    job.free_expiry = True
                    touched.append(job)
            self._save(*touched)
            downtime = (last, now)
            for miner in self._contact:                 # silence during our downtime is not theirs
                self._contact[miner] = now
            logger.warning("tinker market: down %.0f s; %d leases extended", gap, len(touched))
        else:
            gap = 0.0
        if self._store is not None:
            self._store.mark_alive(now, downtime=downtime)
        self._alive_at = now
        return gap

    # ---- for the auction (pricing.py) --------------------------------------------------------------------------
    def demand(self) -> int:
        """The jobs the gateway wants now: queued plus leased."""
        return len(self._jobs)

    def holdings(self) -> dict[str, int]:
        held: dict[str, int] = {}
        for job in self._jobs.values():
            if job.leased_by is not None:
                held[job.leased_by] = held.get(job.leased_by, 0) + 1
        return held

    def note_gateway(self, now: float | None = None) -> None:
        self._gateway_seen = self._clock() if now is None else now

    def outage(self, now: float | None = None) -> bool:
        """The gateway has not been heard from for ``GATEWAY_QUIET_S`` (never heard: not an outage)."""
        if self._gateway_seen is None:
            return False
        now = self._clock() if now is None else now
        return now - self._gateway_seen > GATEWAY_QUIET_S

    # ---- gateway side ---------------------------------------------------------------------------------------
    def submit(self, job: SampleJob) -> None:
        if job.job_id in self._jobs or job.job_id in self._results or job.job_id in self._reread:
            return                                                   # a retried submit
        if len(self._jobs) >= self.max_queued:
            raise JobError("sample queue full")
        if not _HEX.match(job.nonce):
            raise JobError("nonce: 16-128 lowercase hex digits")
        if not 1 <= job.num_samples <= 128 or job.max_tokens < 1:
            raise JobError("num_samples in [1, 128] and max_tokens >= 1 required")
        if not job.temperature > 0:
            raise JobError("the forced draw needs a positive temperature")
        if job.job_class not in CLASSES:
            raise JobError(f"job class: one of {CLASSES}")
        if job.draw is not None:
            job.draw = _checked_draw(job.draw)
        if job.draw_offset < 0:
            raise JobError("draw_offset: a non-negative integer")
        if job.rollout_start < 0:
            raise JobError("rollout_start: a non-negative integer")
        if self.factors is not None:
            from reliquary.base_market.work import expected_units

            n = len(job.prompt_tokens)
            job.units = expected_units(self.factors, n, job.max_tokens, job.num_samples, n)
        if self.routing_shape is None:
            job.routing_mode = None
        else:
            job.routing_mode = job.routing_mode or "commit"
            if job.routing_mode not in ROUTING_MODES:
                raise JobError(f"routing: one of {ROUTING_MODES}")
        job.created = self._clock()
        self._jobs[job.job_id] = job
        self._save(job)
        self._waiters.setdefault(job.job_id, asyncio.Event())
        self._new_job.set()

    async def result(self, job_id: str, timeout_s: float, *, reread: bool = False) -> JobResult | str | None:
        """The job's result, its failure reason (str), or None if neither came within ``timeout_s``.
        ``reread``: a remote reader, which may ask again (``_read``)."""
        if job_id in self._results or job_id in self._failed or (reread and job_id in self._reread):
            return self._read(job_id, reread=reread)
        event = self._waiters.get(job_id)
        if event is None:
            raise JobError(f"unknown job {job_id}")
        try:
            await asyncio.wait_for(event.wait(), timeout_s)
        except TimeoutError:
            return None
        self._waiters.pop(job_id, None)
        return self._read(job_id, reread=reread)

    def cancel(self, job_id: str) -> None:
        if job_id in self._jobs:
            self._leave(job_id, failure="cancelled")

    # ---- miner side -----------------------------------------------------------------------------------------
    def job(self, job_id: str) -> SampleJob | None:
        return self._jobs.get(job_id)

    def note_contact(self, miner: str, now: float | None = None, *, heartbeat: bool = False) -> None:
        """A signed call from ``miner``. ``heartbeat``: it declared its free space, so it calls even when full
        and the silence rule applies to it."""
        if heartbeat or miner in self._contact:
            self._contact[miner] = self._clock() if now is None else now

    def lease(self, miner: str, *, max_jobs: int, adapters_held: Iterable[str] = (), free_tokens: int | None = None,
              max_context: int | None = None) -> list[dict]:
        now = self._clock()
        self.note_contact(miner, now, heartbeat=free_tokens is not None)
        self.sweep(now)
        held = set(adapters_held)
        free = [j for j in self._jobs.values() if j.leased_by is None and miner not in j.refused_by]
        if max_context is not None:
            free = [j for j in free if len(j.prompt_tokens) + j.max_tokens <= max_context]
        if self.rank is not None:
            free = self.rank(free, miner, held, free_tokens)
        else:
            free.sort(key=lambda j: (j.adapter is not None and j.adapter.sha256 not in held, j.created))
        room = None if free_tokens is None else int(free_tokens)
        idle = room is not None and not any(j.leased_by == miner for j in self._jobs.values())
        out, samples, leased = [], 0, []
        self.refusal = None                       # why the auction gave this call nothing (routes: its answer)
        pricing = self.pricing
        held_now = self.holdings().get(miner, 0) if pricing is not None else 0
        # A pricing with ``admit_job`` decides per job class (the per-base market's background): a refusal skips that
        # class for the rest of the call, not the call.
        per_job = getattr(pricing, "admit_job", None) if pricing is not None else None
        refused: dict[str, str] = {}
        client = False                            # a client job this miner may take: no background job with it
        for job in free:
            if len(out) >= max(0, int(max_jobs)):
                break
            if job.job_class == "background":
                if client:
                    break
            elif not client and job.job_class not in refused:
                why = per_job(miner, job) if per_job is not None else None
                if isinstance(why, str):
                    refused[job.job_class] = why
                    continue
                client = True
            if room is not None:
                # Several sequences count at their expected length: most stop well before max_tokens. One alone counts at
                # max_tokens, so that a long one waits for a card with the space; so does the base task, which leaves
                # space on the card for customers' work.
                longest = job.num_samples == 1 or job.job_class == "background"
                each = job.max_tokens if longest else self.expected_tokens(job)
                need = len(job.prompt_tokens) + each * job.num_samples
                if need > room and not (idle and not out):     # an idle miner takes a job bigger than its space
                    continue
            elif out and samples + job.num_samples > LEASE_MAX_SAMPLES:
                break
            grant = None
            if per_job is not None:
                if job.job_class in refused:
                    continue
                grant = per_job(miner, job)
                if isinstance(grant, str):
                    refused[job.job_class] = grant
                    continue
            elif pricing is not None:
                grant = pricing.admit(miner)
                if isinstance(grant, str):          # the auction gives it nothing more now
                    if not out:
                        self.refusal = grant
                    break
            samples += job.num_samples
            if room is not None:
                room = max(0, room - need)
            # the lease keeps max_tokens: a long sequence still has the time to finish
            default = (self.lease_s + len(job.prompt_tokens) / PREFILL_FLOOR_TOK_S
                       + job.max_tokens / LEASE_TOKENS_PER_S)
            seconds = default if pricing is None else pricing.lease_seconds(miner, default, held_now + len(leased))
            job.leased_by, job.leased_at = miner, now
            job.lease_expires = now + seconds
            job.attempts += 1
            job.free_expiry = False
            job.price, job.offer = (None, None) if grant is None else (grant.price, grant.offer)
            if grant is not None:
                pricing.granted(grant)
            leased.append(job)
            out.append(job.lease_view())
        if refused and not out:
            self.refusal = next(iter(refused.values()))
        self._save(*leased)
        if not any(j.leased_by is None for j in self._jobs.values()):
            self._new_job.clear()
        return out

    async def wait_for_jobs(self, timeout_s: float) -> None:
        """Long poll: returns when a job is queued (or after ``timeout_s``)."""
        with _suppress_timeout():
            await asyncio.wait_for(self._new_job.wait(), timeout_s)

    def submit_result(self, miner: str, job_id: str, sequences: Sequence[dict]) -> JobResult:
        job = self._jobs.get(job_id)
        if job is None or job.leased_by != miner:
            raise JobError("no such lease")
        if self._clock() > job.lease_expires:
            raise JobError("lease expired")
        clean = self._check_sequences(job, sequences)
        now = self._clock()
        self._note_lengths(job, clean)
        result = JobResult(job_id, miner, clean, now, price=job.price)
        commitments = () if self.routing_shape is None else [
            (idx, seq["routing_sha256"], len(job.prompt_tokens), len(seq["tokens"]))
            for idx, seq in enumerate(clean)]
        self._leave(job_id, result=result, commitments=commitments)
        if self.pricing is not None:
            self.pricing.delivered(miner, seconds=now - job.leased_at, offer=job.offer,
                                   tokens=sum(len(seq["tokens"]) for seq in clean))
        return result

    def _check_sequences(self, job: SampleJob, sequences: Sequence[dict]) -> list[dict]:
        if len(sequences) != job.num_samples:
            raise JobError(f"{job.num_samples} sequences expected, got {len(sequences)}")
        clean = []
        for seq in sequences:
            tokens = seq.get("tokens")
            if not isinstance(tokens, list) or not 1 <= len(tokens) <= job.max_tokens:
                raise JobError("each sequence needs 1..max_tokens tokens")
            if any(type(t) is not int or not 0 <= t < self.vocab_size for t in tokens):
                raise JobError("token ids out of the vocabulary")
            logprobs = seq.get("logprobs")
            if not isinstance(logprobs, list) or len(logprobs) != len(tokens):
                raise JobError("one logprob per token")
            stop = seq.get("stop_reason")
            if stop not in ("stop", "length"):
                raise JobError("stop_reason: 'stop' or 'length'")
            row = {"tokens": tokens, "logprobs": [float(x) for x in logprobs], "stop_reason": stop}
            if self.routing_shape is not None:
                row |= self._check_routing(job, seq, len(tokens))
            clean.append(row)
        return clean

    def _check_routing(self, job: SampleJob, seq: dict, completion_len: int) -> dict:
        """A replay base's routing fields of one sequence: its commitment, and on an upload job the routing."""
        digest = seq.get("routing_sha256")
        if not isinstance(digest, str) or not _SHA256.match(digest):
            raise JobError("routing_sha256: 64 lowercase hex digits")
        if job.routing_mode != "upload":
            return {"routing_sha256": digest}
        text = seq.get("routing")
        if not isinstance(text, str):
            raise JobError("routing required on an upload job")
        shape = self.routing_shape
        rows = routing_rows(len(job.prompt_tokens), completion_len)
        try:
            canonical = decode_routing(text, shape, rows, max_bytes=rows * shape.layers * shape.top_k)
        except RoutingInvalid as error:
            raise JobError(f"routing: {error}") from error
        if routing_sha256(canonical) != digest:
            raise JobError("routing does not match its commitment")
        return {"routing_sha256": digest, "routing": text}

    def commitment(self, job_id: str, idx: int):
        """A delivered sequence's routing commitment (``store.Commitment``), or None (also once older than
        ``commitment_ttl_s``: no reveal is asked past it)."""
        found = None if self._store is None else self._store.commitment(job_id, idx)
        if found is None or self._clock() - found.at > self.commitment_ttl_s:
            return None
        return found

    # ---- upkeep ---------------------------------------------------------------------------------------------
    def _lapse(self, job: SampleJob, now: float) -> None:
        """A lease its miner let expire."""
        if self.pricing is not None and not self.outage(now):
            self.pricing.lapsed(job.leased_by, job.price)

    def sweep(self, now: float | None = None) -> None:
        now = self._clock() if now is None else now
        for job in list(self._jobs.values()):
            seen = self._contact.get(job.leased_by) if job.leased_by is not None else None
            down = seen is not None and now - seen > MINER_SILENT_S and now <= job.lease_expires
            if down:
                job.lease_expires = now                 # its miner is down: the lease ends now
            if job.leased_by is not None and (down or now > job.lease_expires):
                if job.free_expiry:                 # lived through our downtime: not the miner's, not an attempt
                    job.attempts = max(0, job.attempts - 1)
                else:
                    job.refused_by.add(job.leased_by)
                    self._lapse(job, now)
                job.leased_by, job.free_expiry = None, False
                if job.attempts >= self.max_attempts:
                    self._leave(job.job_id, failure="no miner completed the job")
                else:
                    self._save(job)
                    self._new_job.set()
        for job_id, res in list(self._results.items()):
            if now - res.finished > self.result_ttl_s:
                self._read(job_id)
                self._waiters.pop(job_id, None)
        while self._reread and now - next(iter(self._reread.values()))[0] > REREAD_S:
            self._forget(next(iter(self._reread)))
        if self._store is not None and self.routing_shape is not None:
            self._store.prune_commitments(now - self.commitment_ttl_s)

    def _finish(self, job_id: str) -> None:
        event = self._waiters.get(job_id)
        if event is not None:
            event.set()

    def stats(self) -> dict:
        leased = sum(1 for j in self._jobs.values() if j.leased_by is not None)
        return {"queued": len(self._jobs) - leased, "leased": leased, "results_waiting": len(self._results)}


class _suppress_timeout:
    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        return kind is not None and issubclass(kind, TimeoutError)
