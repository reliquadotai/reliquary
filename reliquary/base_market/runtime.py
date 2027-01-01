"""One market process per base model: every Tinker order of the base attached from the registry, one board, one
admission, one ledger; each order keeps its own gateway auth, config, checkpoints, stop and settlement.

The RL front strips ``/rl/<task>`` and sends ``x-forwarded-prefix: /rl/<task>``; the app's middleware sets
``CURRENT_ORDER`` from it, and the shared Tinker router's callbacks (auth, config, verdicts, checkpoints) read it.
Gateway paths for an unknown order answer 404; miner paths are the same for every order of the base.

An eval or batch order of the base (``kind`` ``"order"``) has no gateway: its ``source`` (``orders.OrderSource``)
puts its jobs on the board in the upkeep, up to its window, and takes their deliveries and board failures. An agentic
order's source (``episodes.EpisodeSource``) plays episodes instead, each turn a job it awaits (``submit_and_wait``):
those turn jobs are never counted in an order's window nor given to its source.

The base task (``base_task.py``) is such an order with ``background`` set: its jobs are of class ``background``
(the scheduler gives them only the space client jobs leave), it is not committed work (no pace, no quote, no
admission demand), its deliveries are recorded in output tokens at no price (the fixed share pays them from its
archives), and once its source is drained the market calls its ``finish`` (retire) once."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import re
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from itertools import takewhile
from pathlib import Path
from typing import Any

from reliquary.base_market.admission import Admission
from reliquary.base_market.continuations import Continuations
from reliquary.base_market.batch import MARGIN, HoldCap, Lengths, rise
from reliquary.base_market.deadline import Targets
from reliquary.base_market.pay import lease_terms, usd_to_share
from reliquary.base_market.schedule import OrderPace, Scheduler, floors
from reliquary.base_market.share import BASE_WAIT_S, CLIENT_WAIT_S, Other, Share
from reliquary.base_market.trust import LATE_S, LATE_SHARE, PAUSE_S, TrustRamp
from reliquary.base_market.work import effort, input_to_compute, job_units, prompt_share
from reliquary.tinker_market.jobs import MINER_SILENT_S, PREFILL_FLOOR_TOK_S, JobBoard, JobError
from starlette.requests import Request

logger = logging.getLogger(__name__)

CURRENT_ORDER: ContextVar[str | None] = ContextVar("base_market_order", default=None)
BANS_EVERY_S, BANS_TIMEOUT_S = 2.0, 60.0
RATE_WINDOW_S = 300.0      # measured units/s: units verified-delivered over this window
DRAIN_S = 600.0            # queued units are wanted within this
ORDER_QUEUE = 128          # from ``compat_until``: an order's jobs queued, however many are leased (``_refill``)
KEPT_S, KEPT_SHARE = 60.0, 1 / 20      # at any date, this long or this share of its lease for one counted on for it
BACK_SHARE = 1 / 4         # the same for a job that came back: it has waited a lease already
CALLS_S = 20.0             # a miner with room calls at least this often
QUIET_S, QUIET_TIMES, QUIET_JOBS = 60.0, 3.0, 4.0      # a miner is quiet once it has delivered none for this long, this
                           # many times its longest recent wait, and this many leases' time over the jobs it holds
QUIET_HALF_LIFE_S = 600.0  # a wait counts half as much this much later
TRY_S, TRY_MAX_S = 1200.0, 3600.0      # between two jobs tried on a quiet miner, doubled each time
START_LEASE_S = 1200.0     # a new miner's first customers' job has a lease of this at most: it may never deliver it
UPKEEP_EVERY_S, TICK_EVERY_S, SETTLE_EVERY_S, REFRESH_EVERY_S = 10.0, 30.0, 60.0, 60.0
# Liveness beats on its own task: a slow upkeep (awaiting the bucket) is not downtime, a blocked loop is.
ALIVE_EVERY_S = 5.0
AUDIT_EVERY_S = 10.0              # the audit's sweep on its own loop: a slow upkeep (bucket writes) never delays a card's work
REFILL_EVERY_S = 2.0              # an order's board slots refilled on their own loop, not after a whole upkeep pass
LEASE_PACE_STALE_S = 5.0    # a lease ranks orders on remaining units at most this old
SLOW_UPKEEP_STEP_S = 5.0          # an upkeep step this slow is logged with its time
SLOW_SETTLE_S = 60.0              # so is a settle pass
SETTLED_RECHECK_S = 3600.0        # a retired order with nothing left to pay is read again this often, not every pass
# An order source's changes go to its journal as they happen; its full state is written (and the journal emptied)
# at most this often, or once the journal passes JOURNAL_COMPACT_BYTES. Writing it holds the loop: a state slow
# to write is written for at most JOURNAL_COMPACT_SHARE of the time, or once the journal is as big as the state
# (2026-12-29: 1.8 GB of records the bucket had not taken, written whole every minute, made the bucket's calls time
# out, so that the records only grew).
JOURNAL_COMPACT_S, JOURNAL_COMPACT_BYTES = 60.0, 256 << 20
JOURNAL_COMPACT_SHARE = 0.02
# Of the time spent dropping expired routings. Reveals only wait for one drop at a time; a tenth was too little: 15,000
# waited, and the book grew by 23 GB in three hours (2026-12-29).
PRUNE_SHARE = 0.5
USELESS_EVERY_S = 60.0            # the routings of no more use are listed at most this often
REVEAL_KEPT_S = 600.0             # after its reveal, a miner that asks again gets its answer again
STOP_EPISODES_S = 40.0            # a stop waits this long for its episodes to end: the supervisor kills it at 90 s
FLUSHES_AT_ONCE = 2               # orders whose records are written at the same time, beside the upkeep
PAY_FLUSH_DOCS = 2048             # verdict documents of one order written before the next order's turn
PROBATION_VIEW_S = 2.0            # whether new miners are let in, read by every auction view, is at most this old
# The base task's jobs on the board: those leased plus BACKGROUND_QUEUED_PER_MINER queued per live miner (at least
# BACKGROUND_WINDOW_MIN), BACKGROUND_WINDOW_MAX in all. A hotkey's share is bounded by its trust, not a job count.
BACKGROUND_QUEUED_PER_MINER, BACKGROUND_WINDOW_MIN, BACKGROUND_WINDOW_MAX = 16, 64, 8192
_AUTO = object()


# Audit cards kept while the base serves orders, so that none waits for a card to boot.
AUDIT_FLOOR_WITH_ORDERS = 1

class _Journal:
    """One order source's journal file: a line per change, written whole or not at all (a failed write is cut
    back, and raises)."""

    def __init__(self, path: Path, *, truncate: bool, now: float, seq: int) -> None:
        self.handle = open(path, "w" if truncate else "a", buffering=1)  # noqa: SIM115
        self.compacted_at, self.seq = now, seq          # when, and at which change, the state was last written
        self.state_bytes, self.write_s = 0, 0.0         # what that write took

    def due(self, now: float) -> bool:
        """Whether the state is to be written again."""
        if self.size() >= max(JOURNAL_COMPACT_BYTES, self.state_bytes):
            return True
        return now - self.compacted_at >= max(JOURNAL_COMPACT_S, self.write_s / JOURNAL_COMPACT_SHARE)

    def append(self, op: dict) -> None:
        line = json.dumps(op, separators=(",", ":")) + "\n"
        pos = self.handle.tell()
        try:
            self.handle.write(line)
            self.handle.flush()
        except BaseException:
            try:
                self.handle.seek(pos)
                self.handle.truncate(pos)
            except OSError:
                logger.exception("base market: journal %s not cut back after a failed write", self.handle.name)
            raise

    def size(self) -> int:
        return self.handle.tell()

    def close(self) -> None:
        self.handle.close()


@dataclass
class OrderRuntime:
    """One attached order: its task (``tinker_market.task.TinkerTask``), gateway bearer check, and, outside the
    lab, its corpus pay path (``tinker_market.__main__.Pay``) and checkpoints. An eval or batch order (``kind``
    ``"order"``) has a job ``source`` instead of a gateway, built once attached by ``source_factory``."""
    task: Any
    auth: Callable[[str], Awaitable[bool]]
    pay: Any = None
    checkpoints: Any = None
    spend: Any = None
    stopped_at: float | None = None
    stop_reason: str | None = None
    kind: str = "tinker"
    source: Any = None
    source_factory: Callable[[], Awaitable[Any]] | None = None
    background: bool = False                  # the base task: class background, paid by the fixed share
    finish: Callable[[], Awaitable[None]] | None = None    # called once its source is drained (the base task: retire)
    past_stop: Callable[[], Awaitable[float | None]] | None = None   # when a market before this one saw it stop
    finished: bool = False

    def check_stop(self, now: float) -> bool:
        if self.stopped_at is None:
            reason = self.pay.stop_reason(now) if self.pay is not None else (None if self.task.active else "retired")
            if reason is not None:
                self.stopped_at, self.stop_reason = now, reason
                logger.info("base market: order %s stopped (%s)", self.task.task_id, reason)
        return self.stopped_at is not None

    def config(self) -> dict:
        t = self.task
        base = (self.pay.config() if self.pay is not None else
                {"task_id": t.task_id, "model_id": t.model_id, "model_revision": t.model_revision,
                 "max_lora_rank": t.max_lora_rank, "eos_token_id": t.eos_token_id, "api_key_sha256s": []})
        return base | {"stopped": self.stopped_at is not None, "stop_reason": self.stop_reason}


def settler_bound(runtime: OrderRuntime, ceiling_share: float) -> float:
    """The most a unit of the order may pay under pay as bid: the base's ceiling per unit (no lease is taken above
    it). A market order keeps its own ceiling when the base's is lower: the base bound never cuts below what the
    order itself allows. A LoRA order alike: settled at the base's bound, its archives named a price no registry
    ceiling holds, and the payout ledger could not value them."""
    own = runtime.task.max_price if not runtime.background else None
    return max(ceiling_share, float(own)) if own is not None else ceiling_share


def _adapter_sha(job) -> str | None:
    return job.adapter.sha256 if job.adapter is not None else None


def _free_since(job) -> float:
    """When a queued job was last free to lease: queued, or back from its last lease."""
    return job.let_go[-1][2] if job.let_go else job.created


def _lease_passed(job, since: float, until: float) -> float:
    """The share of a leased job's lease that passed between ``since`` and ``until``."""
    return max(0.0, until - max(job.leased_at, since)) / max(1.0, job.lease_expires - job.leased_at)


@dataclass
class InHand:
    """The customers' jobs one miner holds, and those it let go that nobody has delivered yet."""
    units: float = 0.0
    held: float = 0.0         # the units of those it holds
    late: bool = False        # it has, or had, one of them for longer than ``LATE_S`` and ``LATE_SHARE`` of its lease
    jobs: dict[str, list] = field(default_factory=dict)      # those it holds, by order
    leased: list = field(default_factory=list)              # all its jobs, the base task's included


def _uncounted(job, gave: float, credit: float) -> float:
    """How much of a miner's record does not count for ``job``: for one that came back, its ``credit``, and all of it if
    its last delivery (``gave``) is older than the job's first lease."""
    return 0.0 if not job.let_go else credit if gave >= job.let_go[0][1] else math.inf


@dataclass
class Room:
    """What a miner said at its last lease call: the context and the images its engine takes, and the ``jobs`` and the
    ``tokens`` it had room for, less those kept for it since (``idle``, it takes one job of any size); ``most``: the
    most tokens it ever said; ``ends`` and ``soon``: the jobs and the sequences it ends per second; ``record``: what it
    is counted on for, ``credit`` included, and ``spare``: how much of it is left; ``gave``: its last delivery."""
    at: float
    context: float
    images: int
    jobs: int
    tokens: float
    most: float
    idle: bool = False
    ends: float = 0.0
    soon: float = 0.0
    record: float = 0.0
    credit: float = 0.0
    spare: float = 0.0
    gave: float = 0.0
    roomless: bool = False      # a customer's job needs no room (``BaseBoard.roomless``)

    def take(self, job, need: float, within_s: float, than: float) -> bool:
        """Room for ``job``, of ``need`` tokens (``BaseBoard.need``), now or ``within_s``: kept for it, if the miner has
        more to ``spare`` than ``than``."""
        credit = _uncounted(job, self.gave, self.credit)
        if (len(job.prompt_tokens) + job.max_tokens > self.context or len(job.images) > self.images
                or self.record <= credit or self.spare - credit <= than):
            return False
        if self.jobs > 0 and (need <= self.tokens or self.idle or self.roomless and job.job_class != "background"):
            self.jobs, self.tokens, self.idle = self.jobs - 1, self.tokens - need, False
        elif need <= self.most and 1 <= self.ends * within_s and job.num_samples <= self.soon * within_s:
            self.ends, self.soon = self.ends - 1 / within_s, self.soon - job.num_samples / within_s
        else:
            return False
        self.spare -= job.units
        return True


class BaseBoard(JobBoard):
    """The shared board: a gateway's job is stamped with its order (``CURRENT_ORDER``) and class, a source's with
    the order and class it names; a gateway reads or cancels only its own order's jobs; a delivery or a failure is
    handed to the market with its job (a source's result is not kept for a reader). A turn job (``episode_id`` set,
    ``BaseMarket.submit_and_wait``) is its episode's: its result or failure waits for that reader, never the
    source's. A gateway job whose prompt extends a delivered gateway sequence is that sequence's next turn
    (``continuations.py``)."""

    def __init__(self, market: "BaseMarket", **kw) -> None:
        self.market = market
        self._owner: dict[str, str] = {}
        super().__init__(**kw)
        for job in self._jobs.values():
            if job.order_id:
                self._owner[job.job_id] = job.order_id

    def submit(self, job, *, order: str | None = None, job_class: str | None = None) -> None:
        gateway = order is None
        if gateway:
            order, job_class = CURRENT_ORDER.get(), "pressed"     # the gateway's jobs: an RL step waits for them
        runtime = self.market.orders.get(order) if order else None
        if runtime is None or runtime.stopped_at is not None or not runtime.task.open:
            raise JobError("order closed")
        owner = self._owner.get(job.job_id) or self.market.ledger.order_of_job(job.job_id)
        if owner is not None and owner != order:
            raise JobError("job id taken")
        if job.adapter is not None and job.adapter.rank > runtime.task.max_lora_rank:
            raise JobError(f"adapter rank {job.adapter.rank} over the base's {runtime.task.max_lora_rank}")
        job.order_id, job.job_class = order, job_class or "pressed"
        if gateway and not job.episode_id and job.prev_miner is None:
            prev = self.market.continuations.match(order, job.prompt_tokens, adapter=_adapter_sha(job))
            if prev is not None:            # a later turn of a gateway episode: affinity and new-input pay
                job.turn, job.prev_miner, job.prev_context_len = prev.turn + 1, prev.miner, prev.length
        super().submit(job)
        self._owner[job.job_id] = order

    def _mine(self, job_id: str, order: str | None = None) -> None:
        owner = self._owner.get(job_id)
        if owner is not None and owner != (order or CURRENT_ORDER.get()):
            raise JobError(f"unknown job {job_id}")

    async def result(self, job_id: str, timeout_s: float, *, order: str | None = None, reread: bool = False):
        """``order``: the reader's order when it is not the request's (an in-process source)."""
        self._mine(job_id, order)
        out = await super().result(job_id, timeout_s, reread=reread)
        if out is not None and not reread:
            self._owner.pop(job_id, None)
        return out

    def _forget(self, job_id: str) -> None:
        super()._forget(job_id)
        self._owner.pop(job_id, None)

    def cancel(self, job_id: str, *, order: str | None = None) -> None:
        self._mine(job_id, order)
        super().cancel(job_id)

    def _sourced(self, job) -> bool:
        """The order's source takes this job's result or failure (a turn job's goes to its waiter)."""
        return not job.episode_id and self.market.source_of(job) is not None

    def lease(self, miner: str, *, max_jobs: int, free_tokens: int | None = None, max_context: int | None = None,
              max_images: int | None = None, **kw) -> list[dict]:
        given = free_tokens
        if free_tokens is not None and self.market.batches.enforced:
            free_tokens = self._room(miner, free_tokens)
        out = super().lease(miner, max_jobs=max_jobs, free_tokens=free_tokens, max_context=max_context,
                            max_images=max_images, **kw)
        free, before = math.inf if free_tokens is None else free_tokens, self.market.rooms.get(miner)
        self.market.rooms[miner] = Room(
            self._clock(), math.inf if max_context is None else max_context, max_images or 0,
            jobs=max_jobs - len(out), tokens=free - sum(self.need(self._jobs[j["job_id"]]) for j in out),
            most=(given or free) if before is None else max(given or free, before.most),
            roomless=self._roomless())
        return out

    def roomless(self, job) -> bool:
        """A customer's job, while the operators' limit holds (``HoldCap``): that limit, by what each delivers, says how
        many a miner may hold. The room it says is what the base task leaves: its engine puts the base task aside for a
        customer's job, and a sequence of the base task ends every few seconds."""
        return job.job_class != "background" and self._roomless()

    def _roomless(self) -> bool:
        return self.market.batches.enforced and self.market.pricing.applied

    def _room(self, miner: str, free: int) -> int:
        """What ``miner``'s engine has room for: what is free there, less what the jobs it holds will still take
        (``rise``). A job is as far as its miner's speed says since its lease, its prompt in from the start. Free is what
        the miner says, and no more than its space (``Lengths.space``) less what these jobs have written by then: the
        ones that wait in the engine's queue do not show in what it says. A job older than it should last counts no
        more: an engine that lost its jobs, or a second one on the hotkey, waits for them no longer than that; until the
        miner's first delivery, that is their lease."""
        now, speed, needs, held = self._clock(), self.market.lengths.speed(miner), 0, []
        for job in self._jobs.values():
            if job.leased_by == miner:
                need, prompt = self.need(job), len(job.prompt_tokens)
                lasts = prompt / PREFILL_FLOOR_TOK_S + self.writes(job) / speed if speed else self.lease_seconds(job)
                left = lasts - max(0.0, now - job.leased_at)
                needs += need
                if left > 0.0:
                    held.append((need, prompt + (need - prompt) * min(1.0, 1.0 - left / lasts), left))
        space = self.market.lengths.space(miner, free, needs) - sum(written for _, written, _ in held)
        return max(0, int(min(free, space) - rise(held)))

    def need(self, job) -> int:
        """Its prompt and what its sequences should write, by what its order's really do (``Lengths``)."""
        return len(job.prompt_tokens) + math.ceil(self.writes(job) * job.num_samples)

    def writes(self, job) -> float:
        """What one of its sequences should write, the margin included."""
        if not self.market.batches.enforced:
            return job.max_tokens
        return min(job.max_tokens, MARGIN * self.market.lengths.tokens(job))

    def submit_result(self, miner: str, job_id: str, sequences):
        job = self._jobs.get(job_id)
        result = super().submit_result(miner, job_id, sequences)
        if job is not None:
            self.market.on_delivered(job, result)
            if self._sourced(job):
                self._drop(job_id)
        return result

    def _leave(self, job_id: str, *, result=None, failure: str | None = None, commitments=()) -> None:
        job = self._jobs.get(job_id)
        super()._leave(job_id, result=result, failure=failure, commitments=commitments)
        if failure is not None and job is not None and self._sourced(job):
            self.market.on_job_failed(job, failure)
            self._drop(job_id)

    def _drop(self, job_id: str) -> None:
        """A source's result or failure: nobody reads it."""
        self._read(job_id)
        self._waiters.pop(job_id, None)
        self._owner.pop(job_id, None)

    def fail_order(self, order: str) -> int:
        """An order that stopped or left: its queued jobs fail (its leased ones still finish and are paid)."""
        queued = [j.job_id for j in self._jobs.values() if j.order_id == order and j.leased_by is None]
        for job_id in queued:
            self._leave(job_id, failure="order_closed")
        return len(queued)

    def held_by(self, miner: str, *, background: bool = True) -> float:
        """``inflight`` of one miner."""
        return sum((j.units for j in self._jobs.values()
                    if j.leased_by == miner and (background or j.job_class != "background")), 0.0)

    def inflight(self, *, background: bool = True) -> dict[str, float]:
        """Units leased per miner; ``background`` False: client jobs only (what a client allowance bounds)."""
        out: dict[str, float] = {}
        for j in self._jobs.values():
            if j.leased_by is not None and (background or j.job_class != "background"):
                out[j.leased_by] = out.get(j.leased_by, 0.0) + j.units
        return out

    def sequences_held(self, operator: str, *, background: bool = True) -> int:
        """Sequences leased by all the hotkeys of ``operator``; ``background`` False: client jobs only."""
        known: dict[str, bool] = {}
        held = 0
        for j in self._jobs.values():
            hk = j.leased_by
            if hk is None or (not background and j.job_class == "background"):
                continue
            if hk not in known:
                known[hk] = self.market.batches.operator(hk) == operator
            if known[hk]:
                held += j.num_samples
        return held


class BasePricing:
    """The board's pricing hook (``JobBoard.pricing``) backed by ``Admission``. ``shadow``: everyone served at the
    ceiling, nothing refused; ``on``: a hotkey leases while its units in flight are under its allowance, each lease
    at its own offer (a hotkey without one, at the ceiling). Who is served first: ``BaseMarket._shown``."""

    def __init__(self, market: "BaseMarket", mode: str) -> None:
        if mode not in ("shadow", "on"):
            raise ValueError(f"pay mode {mode!r}")
        self.market, self.mode = market, mode

    @property
    def applied(self) -> bool:
        return self.mode == "on"

    def allowed(self, hotkey: str, held: float) -> float:
        """The units of client jobs ``hotkey``, with ``held`` of them leased, may hold now. An offer never holds its
        miner under what one without an offer may take."""
        admission = self.market.admission
        if self.mode == "shadow":
            return math.inf
        return max(admission.allowance(hotkey), admission.trust.allowance(hotkey, held))

    def admit(self, hotkey: str):
        from reliquary.tinker_market.pricing import Grant

        m = self.market
        kw = {"usd_per_alpha": m.usd_per_alpha, "miner_alpha_per_period": m.miner_alpha_per_period}
        if self.mode == "shadow":
            return Grant(usd_to_share(m.admission.ceiling_usd, **kw), m.admission.ceiling_usd)
        held = m.board.held_by(hotkey, background=False)               # the base task never holds back a client job
        if held >= self.allowed(hotkey, held):
            return "not_admitted"
        share, usd = lease_terms(m.admission, hotkey, **kw)
        return Grant(share, usd, compat=m.admission.offer_of(hotkey) is None)

    def admit_job(self, hotkey: str, job):
        """A client job: ``admit``. A background (base task) job, paid by the fixed share and not at an offer: any
        hotkey, with an offer or not, while its units in flight are under its trust allowance (``shadow`` too);
        leased at price 0. Neither once its operator holds what it may (``over_batch``); a client job counts the client
        jobs held only: the base task never holds one back."""
        background = job.job_class == "background"
        if (background or self.mode == "on") and self.over_batch(hotkey, background=background):
            return "over_batch"
        if not background:
            return self.admit(hotkey)
        from reliquary.tinker_market.pricing import Grant

        m = self.market
        held = m.board.held_by(hotkey)
        if held >= m.admission.trust.allowance(hotkey, held):
            return "not_admitted"
        return Grant(0.0, 0.0)

    def over_batch(self, hotkey: str, *, background: bool = False) -> bool:
        """The hotkeys of ``hotkey``'s operator hold ``HoldCap.limit`` together. Under it, any job is taken, whatever
        its size: the answer is one for all the jobs of a class (``JobBoard.lease``)."""
        batches = self.market.batches
        if not batches.on:
            return False
        held, limit = self.market.board.sequences_held(batches.operator(hotkey), background=background), batches.limit(hotkey)
        if held < limit:
            return False
        batches.note_refused(hotkey, held, limit)
        return batches.enforced

    def post_usd(self, hotkey: str, usd_per_munits: float) -> str | None:
        why = self.market.admission.post(hotkey, usd_per_munits)
        if why is None:
            self.market.tick()                 # a new or changed offer counts now, not at the next tick
        return why

    def granted(self, grant) -> None:
        pass

    def lease_seconds(self, hotkey: str, default: float, held: int) -> float:
        return float(default)

    def delivered(self, hotkey: str, **kw) -> None:
        pass

    def lapsed(self, job) -> None:
        self.market.on_lapsed(job)

    def take_debit(self, hotkey: str, value: float) -> float:
        return 0.0

    def view(self, hotkey: str | None = None) -> dict:
        return {"pricing": self.mode} | self.market.admission.view()


class BaseMarket:
    def __init__(self, model_id: str, revision: str, *, state_dir, read_tasks: Callable[[], Awaitable[Mapping]],
                 make_order: Callable[[Any], OrderRuntime], factors, vocab_size: int, ceiling_usd: float,
                 usd_per_alpha: float, miner_alpha_per_period: float, pay_mode: str = "shadow",
                 compat_until: float = math.inf, reliability: Callable[[str], float] = lambda hk: 1.0,
                 trust: TrustRamp | None = None, lease_s: float = 60.0, family: Any = _AUTO,
                 registered: Any = None, coldkey_of: Callable[[str], str | None] | None = None,
                 max_context: int | None = None, batch_limit: str = "enforce",
                 clock: Callable[[], float] = time.time) -> None:
        from reliquary.moe.routing import routing_shape
        from reliquary.tinker_market.ledger import TinkerLedger
        from reliquary.tinker_market.store import JobStore

        self.model_id, self.revision = model_id, revision
        self.state = Path(state_dir)
        self.state.mkdir(parents=True, exist_ok=True)
        self.read_tasks, self.make_order = read_tasks, make_order
        self.factors = factors
        self.usd_per_alpha, self.miner_alpha_per_period = usd_per_alpha, miner_alpha_per_period
        self.compat_until = compat_until
        self.registered = registered
        self.max_context = max_context      # the base's context in tokens (None: not checked here)
        self.clock = clock
        self.orders: dict[str, OrderRuntime] = {}
        self._journals: dict[str, _Journal] = {}            # task -> its open journal
        self._saved_seq: dict[str, int] = {}                # task -> the change its written state holds
        self._final: set[str] = set()                       # base shards settled for good: never attached again
        self._detached_at: dict[str, float] = {}            # when an order left the registry
        self.detached: dict[str, OrderRuntime] = {}        # left the registry: settled on, not routable
        self._closed: set[str] = set()                     # retired client orders whose closing is written
        self._written: dict[str, int] = {}                 # order -> pay documents flushed to its record store
        self._settle_seen: dict[str, int] = {}             # order -> ``_written`` as its last settle pass started
        self._open_seen: dict[str, int] = {}               # the same, for a whole pass that counted its open periods
        self._idle_since: dict[str, float] = {}            # closed orders with nothing left to settle -> last read
        self._settling: str | None = None                  # the order whose pay is being settled now
        if family is _AUTO:
            from reliquary.models.registry import family_for_repo

            family = family_for_repo(model_id)
        self.family = family
        shape = routing_shape(family) if family is not None else None
        from reliquary.moe.routing import reveal_max_rows
        from reliquary.validator.rl_front import MAX_BODY_BYTES

        # The longest sequence whose routing a miner can reveal through the front (None: no reveals here).
        self.reveal_max_rows = None if shape is None else reveal_max_rows(shape, MAX_BODY_BYTES)
        self.admission = Admission(ceiling_usd=ceiling_usd, reliability=reliability, trust=trust or TrustRamp(),
                                   coldkey_of=coldkey_of, clock=clock)
        self.admission.probation_open = self._probation_open
        self.batches = HoldCap(clock=clock, coldkey_of=self.admission.coldkey_of, mode=batch_limit)
        self.lengths = Lengths()
        self.targets = Targets(clock=clock)                 # when each order should be done, the pace it needs
        self._lease_remaining: dict[str, tuple[object, float, float]] = {}     # order -> source, read at, units
        self.scheduler = Scheduler(self._lease_paces, clock=clock, silent=self._miner_silent)
        self.continuations = Continuations(clock=clock)     # the gateway's delivered sequences (prefix continuation)
        self._store = JobStore(self.state / "base-jobs.sqlite3")
        audit = family.moe_audit if family is not None else None
        self.board = BaseBoard(self, vocab_size=vocab_size, lease_s=lease_s, clock=clock, store=self._store,
                               factors=factors, rank=self._shown, routing_shape=shape,
                               **({"commitment_ttl_s": audit.commitment_ttl_s} if audit is not None else {}))
        self.pricing = BasePricing(self, pay_mode)
        self.board.pricing = self.pricing
        self.ledger = TinkerLedger(self.state / "base-market.sqlite3", clock=clock)
        self.rooms: dict[str, Room] = {}                    # each miner's, at its last lease call
        self._started = clock()
        self._rates: dict[str, deque] = {}
        self._waits: dict[str, tuple[float, float]] = {}   # each miner's last delivery, its longest wait for one
        self._ended: dict[str, float] = {}                  # the leases each miner let end since its last delivery
        self._silent: dict[str, tuple[float, int]] = {}     # the quiet miners: a job is tried on them from then, how
                                                            # many were
        self._served: dict[str, deque] = {}
        self._delivered_units: dict[str, float] = {}
        from reliquary.tinker_market.__main__ import routing_books, routing_strike_mode

        self.routing_observe = shape is not None and routing_strike_mode() == "observe"
        self.reveals, self.groups, self.misses, self.on_routing_stats = routing_books(
            family, shape, self.state, clock=clock, stopped_at=self.job_order_stopped_at)
        self.pay_on_from_period: int | None = None
        self._useless: list[int] = []      # the routings of no more use, the oldest last (``_prune_reveals``)
        self._useless_save, self._useless_next = 0, -math.inf
        self.audit = None          # the order audit coordinator (``audit.for_market``)
        self._finish_task: asyncio.Task | None = None   # the audit's verdicts being finished (one at a time)
        self._audit_lock = asyncio.Lock()               # one audit sweep at a time (upkeep and its own loop)
        from reliquary.base_market.audit_pool import AuditPool
        self.audit_pool = AuditPool(clock=clock, default_card_units_s=float(
            os.environ.get("RELIQUARY_AUDIT_CARD_UNITS_S", "40000")))      # the cards the audit wants rented
        self.orchestrator = {"enabled": False, "reason": "not configured"}   # for the signals
        self.sessions = None       # the orchestrator's sandbox sessions (``sessions.OrchestratorSessions``)
        self._load()
        if self.pricing.applied:
            self._pay_on_from_next_period()

    def _pay_on_from_next_period(self) -> None:
        if self.pay_on_from_period is None:
            from reliquary.validator import corpus_periods as cp

            # Only saved: an earlier version put back on this state reads it as the first period the collector pays.
            self.pay_on_from_period = cp.period_of(self.clock(), cp.PERIOD_EPOCH) + 1
            self.save()

    def switch_pay_on(self) -> None:
        """Shadow to ``on`` (a base whose first order brought its pay params); a no-op once on."""
        if self.pricing.applied:
            return
        self.pricing.mode = "on"
        self._pay_on_from_next_period()
        logger.warning("base market %s: pay switched on, customers' work delivered from now on carries its lease's price",
                       self.model_id)

    # ---- state -----------------------------------------------------------------------------------------------
    def _path(self) -> Path:
        return self.state / "base-market.json"

    def _load(self) -> None:
        try:
            d = json.loads(self._path().read_text())
        except (OSError, ValueError):
            self.audit_pool.restore(None)
            return
        self.admission.restore(d.get("admission", {}))
        self.batches.restore(d.get("holds") or {})
        self.lengths.restore(d.get("lengths") or {})
        self.targets.restore(d.get("begun") or {})
        self._delivered_units = {str(k): float(v) for k, v in (d.get("delivered_units") or {}).items()}
        self._stops = d.get("stops") or {}
        self.pay_on_from_period = d.get("pay_on_from_period")
        self._final = set(d.get("final") or ())
        try:
            self.audit_pool.restore(d.get("audit_pool"))
        except (AttributeError, KeyError, TypeError, ValueError):
            logger.exception("base market: audit pool state unreadable; starting from the cards that answer")
            self.audit_pool.restore(None)

    def save(self) -> None:
        stops = {t: [o.stopped_at, o.stop_reason] for t, o in self.orders.items() if o.stopped_at is not None}
        body = json.dumps({"admission": self.admission.snapshot(), "delivered_units": self._delivered_units,
                           "stops": stops, "pay_on_from_period": self.pay_on_from_period,
                           "final": sorted(self._final), "holds": self.batches.snapshot(),
                           "lengths": self.lengths.snapshot(), "begun": self.targets.snapshot(),
                           "audit_pool": self.audit_pool.snapshot()})
        tmp = self._path().with_suffix(".tmp")
        tmp.write_text(body)
        tmp.replace(self._path())

    def close(self) -> None:
        self._close_journals()
        if self.audit is not None:
            self.audit.save()
        self.ledger.close()
        self._store.close()
        for book in (self.reveals, self.groups, self.misses):
            if book is not None:
                book.close()

    # ---- orders ----------------------------------------------------------------------------------------------
    async def refresh(self) -> None:
        tasks = await self.read_tasks()
        if not tasks and self.orders:
            logger.warning("base market: the registry lists none of its %d orders; detaching nothing", len(self.orders))
            return
        stops = getattr(self, "_stops", {})
        ceiling = usd_to_share(self.admission.ceiling_usd, usd_per_alpha=self.usd_per_alpha,
                               miner_alpha_per_period=self.miner_alpha_per_period)
        for task_id, task in tasks.items():
            if task_id in self._final:
                continue                                    # settled for good (``_let_go``)
            runtime = self.orders.get(task_id)
            if runtime is None and task_id in self.detached:     # back in the registry: the same runtime
                runtime = self.orders[task_id] = self.detached.pop(task_id)
            if runtime is None:
                runtime = self.make_order(task)
                if task_id in stops:
                    runtime.stopped_at, runtime.stop_reason = stops[task_id]
                elif not task.active and runtime.past_stop is not None:
                    await self._recall_stop(task_id, runtime)
                self.orders[task_id] = runtime
            else:
                runtime.task = task
                # Terms never change under a settlement in progress: the next refresh brings them.
                if runtime.pay is not None and task_id != self._settling:
                    runtime.pay.update(task)
                    self._bound_price(runtime, ceiling)     # at once: the settle loop runs between two awaits
        for task_id, runtime in list(self.orders.items()):     # awaits inside: snapshot the orders
            if runtime.source is None and runtime.source_factory is not None:
                await self._attach_source(task_id, runtime)
        for task_id in [t for t in self.orders if t not in tasks and t not in self._final]:
            logger.warning("base market: order %s left the registry", task_id)
            self._detached_at.setdefault(task_id, self.clock())
            self.board.fail_order(task_id)
            self._close_journal(task_id)
            self.detached[task_id] = self.orders.pop(task_id)
        now = self.clock()
        for task_id, runtime in self.orders.items():
            if task_id != self._settling:
                self._bound_price(runtime, ceiling)
            if runtime.check_stop(now):
                self.board.fail_order(task_id)

    async def _recall_stop(self, task_id: str, runtime: OrderRuntime) -> None:
        """A retired order this market has no state of keeps the stop it had: stopped now, a bill already final
        would open again for a pay period."""
        try:
            stopped_at = await runtime.past_stop()
        except Exception:  # noqa: BLE001 - it stops now, as an order nobody saw stop
            logger.exception("base market: order %s: its past stop is unreadable; stopped now", task_id)
            return
        if stopped_at is not None:
            runtime.stopped_at, runtime.stop_reason = float(stopped_at), "retired"

    def _bound_price(self, runtime: OrderRuntime, ceiling: float) -> None:
        if self.pricing.applied and runtime.pay is not None and not runtime.background:
            runtime.pay.settler.set_max_price(settler_bound(runtime, ceiling))

    def current(self) -> OrderRuntime | None:
        """The request's order: attached, or detached (its results and verdicts still served, no new jobs)."""
        order = CURRENT_ORDER.get()
        return (self.orders.get(order) or self.detached.get(order)) if order else None

    def known(self, order: str | None) -> bool:
        return bool(order) and (order in self.orders or order in self.detached)

    def _miner_silent(self, miner: str) -> bool:
        seen = self.board._contact.get(miner)           # phase 1 liveness book
        return seen is not None and self.clock() - seen > MINER_SILENT_S

    def _offers_first(self, now: float) -> bool:
        """Whether some miners are served first (``Admission.first``): from ``compat_until``, while there are any."""
        return self._priced(now) and self.admission.first_to is not None

    def _priced(self, now: float) -> bool:
        return self.pricing.applied and now >= self.compat_until

    def _firsts(self, now: float) -> frozenset[str]:
        """The miners in contact served first now (``Admission.first``), but for one whose operator holds more than it
        delivers in the time a job should take: its price is no use to a job that waits."""
        if not self._offers_first(now):
            return frozenset()
        hoards = self._hoards()
        return frozenset(hk for hk, room in self.rooms.items() if now - room.at <= MINER_SILENT_S
                         and hk not in self._silent and self.admission.first(hk)
                         and self.batches.operator(hk) not in hoards)

    def _hoards(self) -> set[str]:
        """The operators that hold as much of customers' jobs as they deliver in the time a job should take
        (``HoldCap.size``), or more. The base task fills the room nothing else takes: no hoard."""
        held = defaultdict(int)
        for j in self.board._jobs.values() if self.batches.enforced else ():
            if j.leased_by is not None and j.job_class != "background":
                held[self.batches.operator(j.leased_by)] += j.num_samples
        return {operator for operator, n in held.items() if n >= self.batches.size(operator)}

    def _kept(self, job, now: float, firsts: frozenset[str]) -> bool:
        """A queued question of an evaluation or a batch that only the miners served first may take: the cheapest
        that are enough to do the orders in time (``_first_pace``). Not once its order is late, nor when none of them
        can take it. A training step's sampling and an agent's turns are open to all: the run and the sandbox wait."""
        return (job.leased_by is None and job.job_class == "elastic" and not job.episode_id
                and self._offers_first(now) and not self.targets.late(job.order_id)
                and any(hk not in job.refused_by and len(job.prompt_tokens) + job.max_tokens <= room.context
                        and len(job.images) <= room.images for hk in firsts if (room := self.rooms.get(hk))))

    def _rank(self, free: list, miner: str, held_adapters: set[str], free_tokens: float | None,
              firsts: frozenset[str]) -> list:
        """The scheduler's order, less the jobs kept for the miners served first. Left out without a word: a miner told
        why it gets nothing stays away for a while, and the job would wait for it."""
        if firsts and miner not in firsts:
            now, kept = self.clock(), {}

            def reserved(j) -> bool:                  # asked once for the jobs alike
                like = (j.order_id, len(j.prompt_tokens), len(j.images), frozenset(j.refused_by))
                if like not in kept:
                    kept[like] = self._kept(j, now, firsts)
                return kept[like]

            free = [j for j in free if j.job_class != "elastic" or j.episode_id or not reserved(j)]
        return self.scheduler(free, miner, held_adapters, free_tokens)

    def _shown(self, free: list, miner: str, held_adapters: set[str], free_tokens: float | None) -> Iterable:
        """What the board may lease ``miner``, in this order: ``_rank``, less the client jobs left for others
        (``_awaits``). Beyond what it can be counted on for, they are left for a while; in a pause, all of those that
        the others should have room for within ``PAUSE_S``. So is a training run's job when the miner is quiet: the run
        waits for each of them, and one that came back has waited enough. An episode gives up on a turn that waits too
        long: one is left no longer in a pause, and one that came back not at all. One job is left for nobody when the
        miner has no other way to show that its engine works (``_starts``, ``_tries``). Last, a job just queued goes
        first to the miners that hold less than this one (``share.py``), a conversation's next turn excepted. The board
        leases a job, or does not, before it asks for the next."""
        now, in_hand, rooms, too_big, trust = self.clock(), self._in_hand(), None, math.inf, self.admission.trust
        held, record = in_hand[miner].held, self._record(miner, in_hand)
        spare, tries = record - in_hand[miner].units, self._tries(miner, in_hand[miner].leased, free)
        starts = self._starts(miner, in_hand[miner], record, free)
        batches, share = self.batches, None
        dearest = self._offers_first(now) and self.admission.dearest(miner)
        firsts = self._firsts(now)
        for j in self._rank(free, miner, held_adapters, free_tokens, firsts):
            background = j.job_class == "background"
            short = dearest and j.job_class == "elastic" and not j.episode_id and not self.targets.late(j.order_id)
            if short and self.admission.short_left() <= 0:
                continue                              # the cheaper miners deliver the rest in time
            if (not background and j.prev_miner != miner and self.board.need(j) < too_big
                    and not (j.episode_id and j.let_go)):
                paused, credit = trust.paused(miner, now, held), _uncounted(j, trust.gave(miner), trust.credit(miner))
                first = tries or (starts and self.board.lease_seconds(j) <= START_LEASE_S)
                one_more = not j.let_go and ((first and not (j.episode_id or j.turn))
                                             or (record > -math.inf and trust.makes_up(miner, held)))
                if paused or (j.units > spare - credit and not one_more):
                    rooms = self._rooms(in_hand) if rooms is None else rooms
                    longer = paused or (miner in self._silent and j.job_class == "pressed" and not j.let_go)
                    waited_s = -PAUSE_S if longer and not j.episode_id else now - _free_since(j)
                    awaited = self._awaits(j, rooms, waited_s=waited_s, miner=miner,
                                           than=-math.inf if paused or record <= credit else spare - credit,
                                           firsts=firsts)
                    if awaited is not None:
                        if batches.on:                # its room is taken once
                            share = share or self._share(miner, in_hand, firsts)
                            share.kept_for(awaited, j, self.board.need(j))
                        continue
            another = False
            wait_s = BASE_WAIT_S if background else max(KEPT_S, KEPT_SHARE * self.board.lease_seconds(j))
            if (now - j.created < wait_s and j.prev_miner != miner
                    and batches.on and (background or self.pricing.applied)):
                share, first_only = share or self._share(miner, in_hand, firsts), self._kept(j, now, firsts)
                another = ((background or now - j.created < CLIENT_WAIT_S)
                           and share.for_another(j, self.board.need(j), first_only=first_only)
                           or not background and share.behind_too_much(j, first_only=first_only))
                if another and batches.enforced:
                    batches.note_left(miner)
                    continue
            yield j
            if j.leased_by == miner:
                if short:
                    self.admission.short_taken(self._effort(j))
                if another:                           # observed only
                    batches.note_left(miner)
                elif share is not None:
                    share.took(j)
                if background:
                    continue
                if tries:
                    _, times = self._silent[miner]
                    self._silent[miner] = j.lease_expires + min(TRY_S * 2.0 ** min(times, 10), TRY_MAX_S), times + 1
                held, spare, tries, starts = held + j.units, spare - j.units, False, False
            elif not background:
                too_big = min(too_big, self.board.need(j))

    def _share(self, miner: str, in_hand: Mapping[str, InHand], firsts: frozenset[str] = frozenset()) -> Share:
        """What every operator holds and may hold, and the other miners in contact."""
        now, trust, batches, others = self.clock(), self.admission.trust, self.batches, []
        operators = {hk: batches.operator(hk) for hk in {miner, *in_hand, *self.rooms}}
        held, clients = defaultdict(int), defaultdict(int)
        for hk, hand in list(in_hand.items()):
            held[operators[hk]] += sum(j.num_samples for j in hand.leased)
            clients[operators[hk]] += sum(j.num_samples for j in hand.leased if j.job_class != "background")
        for hk, room in self.rooms.items():
            if hk == miner or now - room.at > CALLS_S or hk in self._silent:
                continue
            hand = in_hand[hk]
            units = sum((j.units for j in hand.leased), 0.0)      # ``held_by``, without a pass over the whole board
            paused = trust.paused(hk, now, hand.held)
            others.append(Other(
                hk, operators[hk], room.jobs, room.tokens, room.context, room.images,
                client_units=-math.inf if paused else min(self.pricing.allowed(hk, hand.held) - hand.held,
                                                          self._record(hk, in_hand) - hand.units),
                units=trust.allowance(hk, units) - units, first=hk in firsts, idle=not hand.leased,
                roomless=room.roomless))
        known = set(operators.values())
        priced = self._offers_first(now)
        if priced:
            for other in others:
                other.step = self.admission.step_of(other.hotkey)
                other.soon = CLIENT_WAIT_S * self._rate(self._rates, other.hotkey, now, of=3)
        return Share(operators[miner], others, held, {operator: batches.may_hold(operator) for operator in known},
                     {operator: batches.size(operator) for operator in known},
                     step=self.admission.step_of(miner) if priced else 0, clients=clients)

    def _in_hand(self) -> dict[str, InHand]:
        """Each miner's ``InHand``. After a restart of the market every job gets its time again."""
        now, out = self.clock(), defaultdict(InHand)
        for j in self.board._jobs.values():
            if j.leased_by is not None:
                out[j.leased_by].leased.append(j)
                if j.job_class == "background":
                    continue
            elif j.job_class == "background" or not j.let_go:
                continue
            leases = list(j.let_go)
            if j.leased_by is not None:
                leases.append((j.leased_by, j.leased_at, now))
                out[j.leased_by].held += j.units
                out[j.leased_by].jobs.setdefault(j.order_id, []).append(j)
            for miner, leased_at, ended_at in leases:
                out[miner].units += j.units
                out[miner].late |= (ended_at - max(leased_at, self._started)
                                    >= max(LATE_S, LATE_SHARE * self.board.lease_seconds(j)))
        return out

    def _record(self, miner: str, in_hand: Mapping[str, InHand]) -> float:
        """The units of customers' jobs ``miner`` can be counted on for: none while it is quiet. With more in its hands,
        it is in doubt."""
        if self._quiet(miner, in_hand[miner].leased):
            return -math.inf
        return self.admission.trust.counted_on(miner, self.clock(), in_hand[miner].late)

    def _quiet(self, miner: str, leased: list) -> bool:
        """It holds jobs (``leased``) and delivers none, of any class, for much longer than it lately took between two,
        and than its leases leave it: its engine may have lost them. The leases that ended meanwhile count too
        (``on_lapsed``). The next one it delivers ends that, not the end of its leases. A long wait counts as its pace
        once it delivers again: an engine that stops twice has longer the second time."""
        if miner in self._silent:
            return True
        now, (last, longest) = self.clock(), self._waits.get(miner, (self._started, 0.0))
        after = max(QUIET_S, QUIET_TIMES * longest)
        if now - last > after and len(leased) > QUIET_JOBS:
            leases = self._ended.get(miner, 0.0)
            for j in leased:                                # one that it has only just got says nothing yet
                if now - j.leased_at > min(after, LATE_SHARE * (j.lease_expires - j.leased_at)):
                    leases += _lease_passed(j, last, now)
            if leases > QUIET_JOBS:
                self._silent[miner] = now, 0
        return miner in self._silent

    def on_lapsed(self, job) -> None:
        """A lease ran to its end. It says nothing of the engine of a miner that had stopped calling: the board knows
        that only of those that send their free tokens."""
        room = self.rooms.get(job.leased_by)
        if room is None or self.clock() - room.at > MINER_SILENT_S:
            return
        last, _ = self._waits.get(job.leased_by, (self._started, 0.0))
        self._ended[job.leased_by] = self._ended.get(job.leased_by, 0.0) + _lease_passed(job, last, job.lease_expires)

    def _tries(self, miner: str, leased: list, free: list) -> bool:
        """A quiet miner with no job left, and none of the base task it may take, gets one customers' job all the same:
        it could not deliver again. The next one waits longer each time. Not for one that has no verified work and
        delivered no more than it let go. Any other miner shows with the base task that its engine works."""
        now, trust = self.clock(), self.admission.trust
        return (miner in self._silent and not leased and now >= self._silent[miner][0]
                and (trust.proven(miner) or trust.counted_on(miner, now) > 0)
                and not any(j.job_class == "background" for j in free))

    def _starts(self, miner: str, hand: InHand, record: float, free: list) -> bool:
        """A new miner that may take none of the base task gets one customers' job at a time, with a lease of
        ``START_LEASE_S`` at most, until its first verified work: while the others have room, it could not start. Not
        once it has let one go, nor while it is quiet."""
        return (hand.units == 0 and record > -math.inf and self.admission.trust.new(miner)
                and not any(j.job_class == "background" for j in free))

    def _rooms(self, in_hand: Mapping[str, InHand]) -> deque[tuple[str, Room]]:
        """The room of each miner in contact that may hold more."""
        now, out = self.clock(), deque()
        for hk, seen in self.board._contact.items():
            hand, room = in_hand[hk], self.rooms.get(hk)
            if (room is not None and now - seen <= MINER_SILENT_S
                    and hand.held < self.pricing.allowed(hk, hand.held)
                    and not (self.pricing.applied and self.batches.full(hk, in_hand))
                    and not self.admission.trust.paused(hk, now, hand.held)):
                record = self._record(hk, in_hand)
                out.append((hk, replace(room, jobs=room.jobs if now - room.at <= CALLS_S else 0, idle=not hand.leased,
                                        ends=self._rate(self._rates, hk, now, of=3),
                                        soon=self._rate(self._rates, hk, now, of=2), record=record,
                                        credit=self.admission.trust.credit(hk), spare=record - hand.units,
                                        gave=self.admission.trust.gave(hk))))
        return out

    def _awaits(self, job, rooms: deque[tuple[str, Room]], *, waited_s: float = 0.0, miner: str | None = None,
                than: float = 0.0, firsts: frozenset[str] = frozenset()) -> str | None:
        """A client job queued for ``waited_s`` waits for one of ``rooms`` that should have room for it in time (the
        hotkey): until
        ``KEPT_S``, or ``KEPT_SHARE`` of its lease if that is longer (``BACK_SHARE`` for a job that came back). Not for
        the ``miner`` that asks, nor for one with no more to spare ``than`` it."""
        share = BACK_SHARE if job.let_go else KEPT_SHARE
        left, need = max(KEPT_S, share * self.board.lease_seconds(job)) - waited_s, self.board.need(job)
        kept = left > 0 and self._kept(job, self.clock(), firsts)      # then not for one that may not take it
        for _ in range(len(rooms) if left > 0 else 0):
            hk, room = rooms[0]
            if (hk != miner and (not kept or hk in firsts) and hk not in job.refused_by
                    and room.take(job, need, left, than)):
                return hk                   # it stays the first: it may well take the next one too
            rooms.rotate(-1)
        return None

    def _in_doubt(self) -> tuple[dict[str, tuple[int, Any]], deque[tuple[str, Room]]]:
        """The places that miners in doubt leave in each order's window, one for each of its jobs in their hands, and
        one of these jobs. And the room of the miners that delivered more than they let go, at half their pace: they do
        find the time for the jobs queued in it. None from the offers' date: what is leased takes no place then."""
        in_hand, doubt = self._in_hand(), {}
        for hk, hand in [] if self._offers_first(self.clock()) else list(in_hand.items()):
            record = self._record(hk, in_hand)
            for order, jobs in hand.jobs.items():
                if hand.units > record:
                    places, _ = doubt.get(order, (0, None))
                    doubt[order] = places + len(jobs), jobs[0]
        rooms = self._rooms(in_hand) if doubt else ()
        return doubt, deque((hk, replace(room, ends=room.ends / 2, soon=room.soon / 2))
                            for hk, room in rooms if room.record > room.credit)

    def _lease_paces(self) -> dict[str, OrderPace]:
        """``paces`` for ranking a lease: counting an order's slots on every lease call held the event loop, so its
        remaining units are up to ``LEASE_PACE_STALE_S`` old."""
        self._lease_remaining = {k: v for k, v in self._lease_remaining.items() if k in self.orders}
        return self.paces(remaining_of=self._recent_remaining)

    def _recent_remaining(self, task_id: str, source) -> float:
        now, kept = time.monotonic(), self._lease_remaining.get(task_id)
        if kept is None or kept[0] is not source or now - kept[1] > LEASE_PACE_STALE_S:
            kept = self._lease_remaining[task_id] = (source, now, source.progress()["remaining_units"])
        return kept[2]

    def paces(self, remaining_of: Callable[[str, object], float] | None = None) -> dict[str, OrderPace]:
        now = self.clock()
        queued: dict[str, float] = {}
        if any(o.kind != "order" and o.task.max_tokens is None for o in self.orders.values()):
            for j in self.board._jobs.values():
                queued[j.order_id] = queued.get(j.order_id, 0.0) + j.units
        out = {}
        for task_id, o in self.orders.items():
            t = o.task
            if o.kind == "order":
                if o.source is None or o.background:      # the base task: no floor, no deadline
                    continue
                remaining = (o.source.progress()["remaining_units"] if remaining_of is None
                             else remaining_of(task_id, o.source))
                deadline = float(o.source.deadline_at)
                out[task_id] = OrderPace(task_id, remaining, deadline, self._rate(self._served, task_id, now))
                continue
            remaining = (max(0.0, float(t.max_tokens) - self._delivered_units.get(task_id, 0.0))
                         if t.max_tokens is not None else queued.get(task_id, 0.0))
            deadline = float(t.deadline_at) if t.deadline_at is not None else now + 1e9
            out[task_id] = OrderPace(task_id, remaining, deadline, self._rate(self._served, task_id, now))
        return out

    def _rate(self, book: dict[str, deque], key: str, now: float, *, of: int = 1) -> float:
        """Units per second over the last ``RATE_WINDOW_S`` (``of``, in ``_rates``: 2 sequences, 3 jobs, 4 work;
        in ``_served``: 2 work)."""
        q = book.get(key)
        if not q:
            return 0.0
        while q and now - q[0][0] > RATE_WINDOW_S:
            q.popleft()
        return sum(entry[of] for entry in q) / RATE_WINDOW_S

    def tick(self) -> None:
        now = self.clock()
        paces = self.paces()
        queued = sum(j.units for j in self.board._jobs.values()
                     if j.leased_by is None and j.job_class != "background")      # background asks for no miner
        demand = sum(floors(paces, now).values()) + queued / DRAIN_S
        measured = {hk: r for hk in list(self._rates) if (r := self._rate(self._rates, hk, now)) > 0}
        self.admission.tick(demand, measured, self.board.inflight(), silent=self._miner_silent,
                            first=self._first_pace(now) if self._priced(now) else None)
        self.save()

    def _first_pace(self, now: float) -> tuple[float, dict[str, float]]:
        """The work (``work.effort``) per second that customers need: what the evaluations and the batches need to be
        done in time, and what the training runs and the agents take now. And what each miner delivers, but for those
        whose jobs would wait (``_hoards``)."""
        orders, others = {}, 0.0
        audit_s = self.audit.verdict_s() if hasattr(self.audit, "verdict_s") else 0.0
        speeds = sorted(v for hk in self.rooms if (v := self.lengths.speed(hk)))
        for task_id, o in self.orders.items():
            if o.background or o.stopped_at is not None or not o.task.open:
                continue
            if o.kind == "order" and o.source is not None and not getattr(o.source, "episodic", False):
                mean = self.lengths.mean(task_id)
                left, whole = o.source.work(mean, prompt_share(self.factors))
                job_s = min(mean, o.source.job.max_new_tokens) / speeds[len(speeds) // 2] if speeds else 0.0
                orders[task_id] = left, whole, float(o.source.deadline_at), job_s + audit_s, math.isfinite(mean)
            else:
                others += self._rate(self._served, task_id, now, of=2)
        paces, hoards = self._paces_now(now), self._hoards()
        needed = others + self.targets.update(orders, fleet_pace=sum(paces.values()))
        return needed, {hk: pace for hk, pace in paces.items() if self.batches.operator(hk) not in hoards}

    def _paces_now(self, now: float) -> dict[str, float]:
        """The work (``work.effort``) that each miner delivers per second."""
        return {hk: pace for hk in list(self._rates) if (pace := self._rate(self._rates, hk, now, of=4)) > 0}

    def _effort(self, job) -> float:
        """What ``job`` should cost an engine, with the real length of its order's answers."""
        tokens = min(float(job.max_tokens), self.lengths.mean(job.order_id))
        return effort(self.factors, len(job.prompt_tokens), job.num_samples * tokens)

    # ---- published signals and the intake quote --------------------------------------------------------------
    _RANK = {"pressed": 0, "elastic": 1, "background": 2}

    def _fleet(self) -> float:
        now = self.clock()
        return sum(self._rate(self._rates, hk, now) for hk in list(self._rates))

    def _queued_by_class(self) -> dict[str, float]:
        out = {c: 0.0 for c in self._RANK}
        for j in self.board._jobs.values():
            if j.leased_by is None:
                out[j.job_class] = out.get(j.job_class, 0.0) + j.units
        return out

    def quote(self, units: float, job_class: str) -> float:
        """Seconds until ``units`` more of ``job_class`` would be done: the committed work of the same or a higher
        class ahead of it, over the fleet's measured rate (no growth counted)."""
        rank = self._RANK.get(job_class, 1)
        committed = sum(p.remaining_units for p in self.paces().values())      # the orders' jobs: pressed
        queued = self._queued_by_class()
        committed += sum(v for c, v in queued.items() if 0 < self._RANK[c] <= rank)
        return (committed + float(units)) / max(self._fleet(), 1.0)

    def _audit_demand(self) -> dict:
        """The audit pool's load and the cards it wants rented (``audit_pool``: floor ``AUDIT_FLOOR_WITH_ORDERS`` while the base serves an
        eval, batch or agentic order); new miners are let in only while the audit
        keeps up."""
        from reliquary.base_market.audit import HOLD_S

        # A stopped order stays in ``orders``, and the base task never ends: what they leave to audit asks for cards,
        # they do not.
        running = any(o.kind == "order" and not o.background and o.stopped_at is None for o in self.orders.values())
        floor = AUDIT_FLOOR_WITH_ORDERS if running else 0
        backlog = getattr(self.audit, "backlog", None)
        b = backlog() if backlog is not None else {"units": 0.0, "oldest_s": 0.0}
        leased = self.audit.leased_by() if hasattr(self.audit, "leased_by") else ()
        # The cards follow what they can take: a reveal still due from a miner waits for that miner, not a card.
        pool = self.audit_pool.update(floor=floor, backlog_units=b.get("card_units", b["units"]),
                                      oldest_s=b.get("card_oldest_s", b["oldest_s"]), leased_by=leased)
        return {"audit_backlog_units": b["units"], "audit_oldest_s": b["oldest_s"],
                "audit_cards_wanted": pool["audit_cards_target"], **pool,
                "probation_open": not b["oldest_s"] > HOLD_S / 2}

    def _probation_open(self) -> bool:
        """``_audit_demand``'s, at most ``PROBATION_VIEW_S`` old: it goes through every item the audit holds."""
        now, seen = self.clock(), getattr(self, "_probation_seen", None)
        if seen is None or not 0 <= now - seen[0] < PROBATION_VIEW_S:
            seen = self._probation_seen = (now, self._audit_demand()["probation_open"])
        return seen[1]

    def signals(self) -> dict:
        now = self.clock()
        cached = getattr(self, "_signals", None)
        if cached is not None and now - cached[0] < 60.0:
            return cached[1]
        view = self.admission.view()
        audit = self._audit_demand()
        episodic = [o.source for o in self.orders.values() if getattr(o.source, "episodic", False)]
        out = {"base": f"{self.model_id}@{self.revision}", "queued_units": self._queued_by_class(),
               "committed": {t: {"remaining_units": p.remaining_units, "deadline_at": p.deadline_at}
                             for t, p in self.paces().items()},
               "fleet_units_s": self._fleet(), "cutoff_usd_per_munits": view["cutoff_usd_per_munits"],
               "ceiling_usd_per_munits": view["ceiling_usd_per_munits"], **audit,
               # Of the live ones, those not open yet (no turn to mine); when one last opened (None: none since
               # this process started), and the last that did not: its reason and when.
               "episodes_live": sum(s.live() for s in episodic),
               "episodes_opening": sum(s.unopened() for s in episodic),
               "episodes_opened_at": max((s.opened_at() for s in episodic), default=0.0) or None,
               "episodes_refused": max((r for s in episodic if (r := s.last_refusal())), key=lambda r: r["at"],
                                       default=None),
               "episodes_cap": int(self.sessions.max_live) if self.sessions is not None else 0,
               "orchestrator": dict(self.orchestrator), "targets": self.targets.view(),
               "routing_strikes_observed": sum(b.observed() for b in (self.groups, self.misses) if b is not None),
               "at": now}
        self._signals = (now, out)
        return out

    # ---- callbacks of the shared router ----------------------------------------------------------------------
    async def gateway_auth(self, token: str) -> bool:
        order = self.current()
        return order is not None and bool(await order.auth(token))

    def config(self) -> dict:
        order = self.current()
        return {} if order is None else order.config()

    def view(self) -> dict:
        open_ = any(o.task.open and o.stopped_at is None for o in self.orders.values())
        ranks = [o.task.max_lora_rank for o in self.orders.values()] or [32]
        cur = self.orders.get(CURRENT_ORDER.get() or "")
        order_open = cur is not None and cur.task.open and cur.stopped_at is None
        return {"kind": "tinker", "task_id": CURRENT_ORDER.get() or "", "base": f"{self.model_id}@{self.revision}",
                "order_open": order_open,
                "model": {"id": self.model_id, "revision": self.revision}, "open": open_,
                "max_lora_rank": max(ranks), "price_alpha_per_mtoken": None, "environments": {},
                "auction": self.pricing.view()}

    async def admit(self, hotkey: str):
        pays = [o.pay for o in self.orders.values() if o.pay is not None]
        known = [pay.banned_now(hotkey) for pay in pays]
        if any(known) or any(await asyncio.gather(*(pay.is_banned(hotkey) for pay, banned in zip(pays, known)
                                                    if banned is None))):
            return "banned"
        if self.registered is None:
            return True
        why = await self.registered.reason(hotkey)
        return True if why is None else why

    def on_delivered(self, job, result) -> None:
        now = self.clock()
        counts = [len(seq["tokens"]) for seq in result.sequences]
        self.batches.delivered(result.miner, job.leased_at, counts)
        self.lengths.delivered(job, counts, result.miner, now - job.leased_at)
        units = None
        if self.factors is not None:
            n = len(job.prompt_tokens)
            units = job_units(self.factors, n, counts,
                              input_to_compute(n, turn=job.turn, prev_miner=job.prev_miner, miner=result.miner,
                                               prev_context_len=job.prev_context_len))
        # A background (base task) sequence is paid by the fixed share on its output tokens: no price, no units.
        on = self.pricing.applied and job.job_class != "background"
        self.ledger.deliver(job.job_id, result.miner, counts, price=job.price if on else None,
                            units=units if on else None, order_id=job.order_id)
        total = float(sum(units)) if units is not None else float(sum(counts))
        if job.job_class != "background":
            trust = self.admission.trust
            trust.delivered(result.miner, job.units, now)
            for miner, leased_at, ended_at in job.let_go:
                trust.let_go(miner, job.units, leased_at, ended_at, now)
        self._silent.pop(result.miner, None)
        self._ended.pop(result.miner, None)
        last, longest = self._waits.get(result.miner, (self._started, 0.0))
        self._waits[result.miner] = now, max(now - max(last, job.leased_at or 0.0),
                                             longest * 0.5 ** ((now - last) / QUIET_HALF_LIFE_S))
        took = effort(self.factors, input_to_compute(len(job.prompt_tokens), turn=job.turn, prev_miner=job.prev_miner,
                                                     miner=result.miner, prev_context_len=job.prev_context_len),
                      sum(counts))
        self._rates.setdefault(result.miner, deque()).append((now, total, len(counts), 1, took))
        self._served.setdefault(job.order_id, deque()).append((now, total, took))
        self._delivered_units[job.order_id] = self._delivered_units.get(job.order_id, 0.0) + total
        runtime = self.orders.get(job.order_id) or self.detached.get(job.order_id)
        if runtime is not None and runtime.kind != "order" and not job.episode_id:   # a gateway job
            self.continuations.record(job.order_id, job.prompt_tokens, [seq["tokens"] for seq in result.sequences],
                                      miner=result.miner, adapter=_adapter_sha(job), turn=job.turn)
        if runtime is not None and runtime.kind == "order" and runtime.source is not None and not job.episode_id:
            self._to_source(runtime, job, result)

    def _to_source(self, runtime: OrderRuntime, job, result) -> None:
        sids = runtime.source.on_delivered(job, result)
        if self.audit is not None:          # before the source's save: a replay of the result is deduplicated
            self.audit.on_delivered(runtime, job, result, sids)
        self.save_source(job.order_id)

    async def submit_and_wait(self, order_id: str, job, timeout_s: float):
        """Queue a turn job (``episode_id`` set) for ``order_id`` under its own class and await it: the board's
        ``JobResult``, or why it failed (a refused submit, the board's failure, or a timeout, which cancels it).
        ``timeout_s`` bounds the wait while the job is queued: a job leased when it runs out is awaited to the end
        of its lease (a miner generating it is not cut off unpaid). A cancelled wait withdraws a queued job and
        leaves a leased one to its episode (``turn_outcome``). Its delivery is priced and recorded like any other
        (``on_delivered``); the order's source never takes it."""
        if not job.episode_id:
            raise ValueError("an awaited job names its episode")
        try:
            self.board.submit(job, order=order_id, job_class=job.job_class)
        except JobError as exc:
            return f"not queued: {exc}"
        wait = float(timeout_s)
        try:
            while True:
                out = await self.board.result(job.job_id, wait, order=order_id)
                if out is not None:
                    return out
                held = self.board.job(job.job_id)
                if held is None or held.leased_by is None:
                    break
                wait = max(1.0, held.lease_expires - self.clock() + 1.0)
        except BaseException:
            held = self.board.job(job.job_id)
            if held is None or held.leased_by is None:
                self._withdraw(order_id, job.job_id)    # queued: nobody generates it
            raise                                       # leased: its episode settles it (``turn_outcome``)
        self._withdraw(order_id, job.job_id)
        return "timeout"

    def turn_outcome(self, order_id: str, job_id: str):
        """A turn job its episode no longer awaits: its ``JobResult`` (taken off the board), ``"leased"`` while a
        miner holds it, else None (failed, gone, or queued: withdrawn)."""
        result = self.board._results.get(job_id)
        if result is not None:
            self.board._drop(job_id)
            return result
        held = self.board.job(job_id)
        if held is not None and held.leased_by is not None:
            return "leased"
        self._withdraw(order_id, job_id)
        return None

    def _withdraw(self, order_id: str, job_id: str) -> None:
        with contextlib.suppress(JobError):
            self.board.cancel(job_id, order=order_id)
        self.board._drop(job_id)

    # ---- order sources ---------------------------------------------------------------------------------------
    def source_of(self, job):
        runtime = self.orders.get(job.order_id) or self.detached.get(job.order_id)
        return runtime.source if runtime is not None and runtime.kind == "order" else None

    def _source_path(self, task_id: str) -> Path:
        return self.state / "orders" / (re.sub(r"[^A-Za-z0-9_.-]", "_", task_id) + ".json")

    def episode_dir(self, task_id: str) -> Path:
        """Where an episodic order's running and unsettled episodes are kept (``EpisodeSource``)."""
        return self._source_path(task_id).with_suffix(".episodes")

    def _journal_path(self, task_id: str) -> Path:
        return self._source_path(task_id).with_suffix(".journal")

    def save_source(self, task_id: str, *, force: bool = False) -> None:
        """The source's full state. A journaled source (an eval, batch or base task order: its every change is
        already in its journal) is compacted only when its journal is ``due``, or when ``force``d: its snapshot
        written, then its journal emptied (the snapshot's ``journal_seq`` makes a journal left by a crash in between
        harmless)."""
        runtime = self.orders.get(task_id) or self.detached.get(task_id)
        if runtime is None or runtime.source is None:
            return
        source = runtime.source
        seq = getattr(source, "_seq", None)
        if seq is not None and not force and self._saved_seq.get(task_id) == seq:
            return                                          # nothing changed since its state was written
        journal = self._journals.get(task_id)
        if journal is not None and not force and not journal.due(self.clock()):
            return
        path = self._source_path(task_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        began = time.monotonic()
        size = tmp.write_text(json.dumps(source.snapshot()))
        tmp.replace(path)
        if seq is not None:
            self._saved_seq[task_id] = seq
        if journal is not None:
            journal.close()
            self._open_journal(task_id, source, truncate=True)
            journal = self._journals[task_id]
            journal.state_bytes, journal.write_s = size, time.monotonic() - began

    def _open_journal(self, task_id: str, source, *, truncate: bool) -> None:
        journal = _Journal(self._journal_path(task_id), truncate=truncate, now=self.clock(), seq=source._seq)
        source.journal = journal.append
        self._journals[task_id] = journal

    def _close_journal(self, task_id: str) -> None:
        """The order's state written in full, its journal closed: from now on each change is saved whole (an
        order drained, finished or detached changes rarely, if ever)."""
        journal = self._journals.get(task_id)
        if journal is None:
            return
        self.save_source(task_id, force=True)
        self._journals.pop(task_id).close()
        runtime = self.orders.get(task_id) or self.detached.get(task_id)
        if runtime is not None and runtime.source is not None:
            runtime.source.journal = None

    def _close_journals(self) -> None:
        for task_id in list(self._journals):
            self._close_journal(task_id)

    async def _attach_source(self, task_id: str, runtime: OrderRuntime) -> None:
        """The order's source, its saved state restored: a result the board kept for one of its jobs is delivered
        to it; a job the board no longer holds comes back to it as failed, uncounted."""
        try:
            source = await runtime.source_factory()
        except Exception:  # noqa: BLE001 - retried at the next refresh
            logger.exception("base market: order %s source not loaded; retried", task_id)
            return
        path = self._source_path(task_id)
        try:
            text = path.read_text()
        except FileNotFoundError:
            text = None
        if text is not None:
            try:
                source.restore(json.loads(text))
            except Exception:  # noqa: BLE001 - only this order waits; retried at the next refresh
                logger.exception("base market: order %s state %s unreadable; left unattached, not restarted from "
                                 "zero", task_id, path)
                return
        journaled = hasattr(source, "replay")
        if journaled:
            from reliquary.base_market.orders import replay_journal

            try:
                with open(self._journal_path(task_id)) as lines:
                    applied = replay_journal(source, lines)
            except FileNotFoundError:
                applied = 0
            except Exception:  # noqa: BLE001 - only this order waits; retried at the next refresh
                logger.exception("base market: order %s journal unreadable; left unattached", task_id)
                return
            if applied:
                logger.info("base market: order %s: %d journaled changes replayed", task_id, applied)
        holds, load = getattr(self.audit, "holds", None), getattr(source, "load_written", None)
        if holds is not None and load is not None:
            # Delivered after the audit's last save, its record flushed before we stopped: only the store has it.
            try:
                found = await load(holds)
            except Exception:  # noqa: BLE001 - only this order waits; retried at the next refresh
                logger.exception("base market: order %s records not read back; retried", task_id)
                return
            if found:
                logger.info("base market: order %s: %d submissions handed to the audit again", task_id, found)
        runtime.source = source
        if journaled:
            self.save_source(task_id, force=True)      # snapshot plus journal folded; the journal starts over
            if task_id not in self._journals:
                self._open_journal(task_id, source, truncate=True)
        if getattr(source, "episodic", False):
            self._drop_orphan_turns(task_id, keep=source.running())
            if self.audit is not None:
                source.reconcile_audit(self.audit)
            self.save_source(task_id)
            return
        self._reconcile_outstanding(task_id, runtime, ledger=True)
        if self.audit is not None:
            self.audit.reconcile(task_id, runtime.task.job_id, source)
        self.save_source(task_id)

    def _reconcile_outstanding(self, task_id: str, runtime: OrderRuntime, *, ledger: bool) -> int:
        """The source's issued jobs the board no longer queues: a result it kept is delivered to the source (also to
        the ledger when ``ledger``: at attach, before the source's state held it); any other comes back failed,
        uncounted. At attach, and at each upkeep (a delivery or failure the source refused, e.g. its journal write
        failed, is taken again)."""
        from reliquary.tinker_market.jobs import SampleJob

        source, done = runtime.source, 0
        for job_id in source.outstanding():
            if job_id in self.board._jobs:
                continue
            result = self.board._results.get(job_id)
            if result is not None:
                job = source.job_of(job_id)
                job.price = result.price
                if ledger:
                    self.on_delivered(job, result)
                else:
                    self._to_source(runtime, job, result)
                self.board._drop(job_id)
            else:
                source.on_job_failed(SampleJob(job_id, (), 1, 1, 1.0, (), None, "", order_id=task_id),
                                     "order_closed")
            done += 1
        return done

    def _drop_orphan_turns(self, task_id: str, keep: set[str]) -> int:
        """Turn jobs of ``task_id`` whose episode the source does not know (``keep``: its running and unsettled
        episodes, which settle their own): queued ones leave the board, and kept results or failures are dropped.
        A leased one finishes (its delivery is recorded). Returns the jobs and results dropped."""
        board = self.board
        dropped = 0
        for job in [j for j in board._jobs.values() if j.order_id == task_id and j.episode_id
                    and j.episode_id not in keep and j.leased_by is None]:
            board._leave(job.job_id, failure="cancelled")
            board._drop(job.job_id)
            dropped += 1
        prefix = f"{task_id}:ep:"                 # a turn job's id: <order>:ep:<episode>:<turn>
        for job_id in [k for k in (*board._results, *board._failed) if k.startswith(prefix)
                       and k[len(prefix):].split(":", 1)[0] not in keep]:
            board._drop(job_id)
            dropped += 1
        if dropped:
            logger.info("base market: order %s: %d orphan turn jobs dropped", task_id, dropped)
        return dropped

    def on_job_failed(self, job, reason: str) -> None:
        source = self.source_of(job)
        if source is not None:
            source.on_job_failed(job, reason)
            self.save_source(job.order_id)

    def on_order_verdict(self, task_id: str, sid: str, passed: bool, charged: bool = True,
                         refuse: Iterable[str] = ()) -> None:
        """A verdict on an order's submission (the audit): progress, and a failed slot re-queued (its miner refused
        only when ``charged``; an episode's: the ``refuse`` miners, its failing turns')."""
        runtime = self.orders.get(task_id) or self.detached.get(task_id)
        if runtime is not None and runtime.source is not None:
            refuse = tuple(refuse)
            if refuse:
                runtime.source.on_verdict(sid, passed, charged=charged, refuse=refuse)
            else:
                runtime.source.on_verdict(sid, passed, charged=charged)
            self.save_source(task_id)

    def _live_miners(self, now: float) -> set[str]:
        """Miners around now: heartbeating ones not silent, and those that delivered in the last few minutes."""
        from reliquary.base_market.orders import UNSERVED_SPEND_S

        live = {m for m, seen in self.board._contact.items() if now - seen <= MINER_SILENT_S}
        live |= {m for m, q in self._rates.items() if q and now - q[-1][0] <= UNSERVED_SPEND_S}
        return live

    def _spend_unserved(self, task_id: str) -> None:
        """An order's queued redo jobs no eligible miner can take past ``UNSERVED_SPEND_S`` (every miner heard from in
        that time refused): failed, their slots spent, so the order can turn final. None is given up before the market
        has been up that long, as it has not heard from all its miners yet, nor while it hears from nobody."""
        from reliquary.base_market.orders import UNSERVED, UNSERVED_SPEND_S

        now = self.clock()
        if now - self._started < UNSERVED_SPEND_S:
            return
        stale = [j for j in self.board._jobs.values() if j.order_id == task_id and j.leased_by is None
                 and not j.episode_id and j.refused_by and now - j.created >= UNSERVED_SPEND_S]
        if not stale:
            return
        heard = {m for m, seen in self.board._contact.items() if now - seen <= UNSERVED_SPEND_S}
        heard |= self._live_miners(now)
        for job in stale:
            if heard and not heard - set(job.refused_by):
                logger.warning("base market: order %s job %s: no eligible miner for %.0f s; its slots spent",
                               task_id, job.job_id, now - job.created)
                self.board._leave(job.job_id, failure=UNSERVED)

    def _spend_tail(self, task_id: str, runtime: OrderRuntime) -> None:
        """The base task's last jobs, once its shard has nothing left to issue: one a miner already let go, or one
        queued for ``UNSERVED_SPEND_S`` that no miner took (too long for every engine), is given up, its slots spent.
        Its shard then ends as any, its verdicts and records taken, and the plan's next one starts: the miners' engines
        never wait empty for a straggler. A job given up while leased is lost to its miner: one sequence of the base
        task."""
        from reliquary.base_market.orders import UNSERVED, UNSERVED_SPEND_S

        if runtime.source.to_issue():
            return
        now = self.clock()
        for job in [j for j in self.board._jobs.values() if j.order_id == task_id and not j.episode_id]:
            if job.let_go or (job.leased_by is None and now - _free_since(job) >= UNSERVED_SPEND_S):
                logger.warning("base market: base task %s: its last job %s given up (let go %d times); its slots spent",
                               task_id, job.job_id, len(job.let_go))
                self.board._leave(job.job_id, failure=UNSERVED)

    def _refill(self, task_id: str, runtime: OrderRuntime, doubt: tuple[int, Any] | None = None,
                rooms: deque = deque()) -> int:
        """Up to the order's window of jobs on the board: the jobs queued. Leased ones are counted, until the offers'
        date: from then on ``ORDER_QUEUE`` are queued at any time, for the cheapest miners to fill up with. Miners in
        ``doubt`` (``_in_doubt``) leave places too, up to a window of them, as long as the others have room (``rooms``)
        for the jobs queued."""
        source = runtime.source
        mine = [j for j in self.board._jobs.values() if j.order_id == task_id and not j.episode_id]
        if runtime.background or not self._offers_first(self.clock()):
            window = self._background_window() if runtime.background else source.window_jobs
            places = window - len(mine)
        else:
            window = ORDER_QUEUE
            places = window - sum(1 for j in mine if j.leased_by is None)
        jobs = source.pending_jobs(max(0, places))
        if doubt is not None:
            for j in sorted((j for j in mine if j.leased_by is None), key=self.board.need):     # they take their room first
                if not self._awaits(j, rooms) and not j.refused_by:
                    break                             # no room for the next ones either, as big or bigger
            more, like = doubt
            like, free = replace(like, refused_by=set(), let_go=[], units=0.0), deque((h, replace(r)) for h, r in rooms)
            room = sum(1 for _ in takewhile(bool, (self._awaits(like, free) for _ in range(places + min(window, more)))))
            jobs += source.pending_jobs(max(0, room - len(jobs)))
            for _ in jobs:
                self._awaits(like, rooms)
        for i, job in enumerate(jobs):
            try:
                self.board.submit(job, order=task_id, job_class=job.job_class)
            except JobError as exc:
                logger.warning("base market: order %s: %d jobs not queued (%s)", task_id, len(jobs) - i, exc)
                for left in jobs[i:]:                 # back to the source, uncounted
                    source.on_job_failed(left, "order_closed")
                return i
        return len(jobs)

    def refill_once(self) -> int:
        """Every open order's board slots refilled (``_refill``), apart from the upkeep pass: a delivered job's slot
        waits ``REFILL_EVERY_S``, not the audit sweep and record flushes. Episode orders start their episodes in
        the upkeep. The jobs queued."""
        queued, (doubt, rooms) = 0, self._in_doubt()
        for task_id, runtime in list(self.orders.items()):
            source = runtime.source
            if (source is None or getattr(source, "episodic", False) or runtime.stopped_at is not None
                    or not runtime.task.open or (runtime.finish is not None and (runtime.finished or source.drained()))):
                continue
            n = self._refill(task_id, runtime, doubt.get(task_id), rooms)
            if n:
                self.save_source(task_id)
                queued += n
        return queued

    async def _flush_records(self, task_id: str, source) -> None:
        try:
            await source.flush()
        except Exception:  # noqa: BLE001 - retried next pass, the records stay queued
            logger.exception("base market: order %s records not written; retried", task_id)

    def _flush_beside(self, task_id: str, source) -> None:
        """The order's records written on a task of their own, one at a time an order. In the upkeep, a burst's
        records held every other order for 7 minutes, the start of its episodes included (2026-12-29)."""
        self._flushes = {k: t for k, t in getattr(self, "_flushes", {}).items() if not t.done()}
        if task_id in self._flushes:
            return
        if getattr(self, "_flush_gate", None) is None:
            self._flush_gate = asyncio.Semaphore(FLUSHES_AT_ONCE)

        async def run() -> None:
            async with self._flush_gate:
                await self._flush_records(task_id, source)

        self._flushes[task_id] = asyncio.create_task(run())

    async def _source_upkeep(self, *, alone: bool = True) -> None:
        for task_id, runtime in [*self.orders.items(), *self.detached.items()]:
            source = runtime.source
            if source is None:
                continue
            if alone:
                await self._flush_records(task_id, source)
            else:
                self._flush_beside(task_id, source)
            if getattr(source, "episodic", False) and not (
                    task_id in self.orders and runtime.stopped_at is None and runtime.task.open):
                source.settle()                     # a closed order's unsettled episodes still settle
            if task_id in self.orders and runtime.stopped_at is None and runtime.task.open:
                if getattr(source, "episodic", False):
                    await source.upkeep()
                    self._drop_orphan_turns(task_id, keep=source.running())
                    self.save_source(task_id)
                    continue
                try:
                    self._reconcile_outstanding(task_id, runtime, ledger=False)
                except Exception:  # noqa: BLE001 - retried next pass
                    logger.exception("base market: order %s: kept results not taken; retried", task_id)
                if runtime.finish is not None and not runtime.finished and source.drained():
                    await self._finish(task_id, runtime)
                    continue
                self._spend_unserved(task_id)
                if runtime.background:
                    self._spend_tail(task_id, runtime)
                self._refill(task_id, runtime)
            if task_id in self._journals and not getattr(source, "episodic", False) and source.drained():
                self._close_journal(task_id)
            self.save_source(task_id)

    def _background_window(self) -> int:
        """The base task's jobs on the board: those leased, plus a queue every live miner can draw from."""
        live = len(self._live_miners(self.clock()))
        leased = sum(1 for j in self.board._jobs.values() if j.job_class == "background" and j.leased_by is not None)
        return min(BACKGROUND_WINDOW_MAX, leased + max(BACKGROUND_WINDOW_MIN, live * BACKGROUND_QUEUED_PER_MINER))

    async def _finish(self, task_id: str, runtime: OrderRuntime) -> None:
        """A drained order's ``finish`` (the base task: retired, so the plan's next shard starts), once; a failure
        is retried at the next pass."""
        try:
            await runtime.finish()
        except Exception:  # noqa: BLE001 - retried next pass
            logger.exception("base market: order %s drained, its finish failed; retried", task_id)
            return
        runtime.finished = True
        logger.info("base market: order %s drained and finished", task_id)
        self.save_source(task_id)

    async def on_verdicts(self, rows: list[dict]) -> dict:
        order = self.current()
        banned: set[str] = set()
        if order is not None and order.pay is not None:
            for miner in self.ledger.miners_of(rows):
                if await order.pay.is_banned(miner):
                    banned.add(miner)
        on = self.pricing.applied
        counts, struck = self.ledger.intake(rows, forfeited=banned.__contains__,
                                            debit=(lambda hk, value: 0.0) if on else None, pay_admitted=on,
                                            order_id=CURRENT_ORDER.get() or "")
        for miner in self.ledger.miners_of([r for r in rows if isinstance(r, dict) and r.get("admitted")]):
            self.admission.trust.verified(miner)
        for hotkey in struck:
            self.admission.trust.failed(hotkey)
            if order is not None and order.pay is not None:
                await order.pay.strike(hotkey)
        return counts

    # ---- loops -----------------------------------------------------------------------------------------------
    def job_order_stopped_at(self, job_id: str) -> float | None:
        """When the job's order stopped or left the registry, None while it runs or when unknown: a reveal asked
        after that and closing missed is not the miner's fault (``routing_books``)."""
        owner = self.board._owner.get(job_id) or self.ledger.order_of_job(job_id)
        if owner is None:
            return None
        runtime = self.orders.get(owner) or self.detached.get(owner)
        if runtime is None:
            return None
        if runtime.stopped_at is not None:
            return float(runtime.stopped_at)
        return self._detached_at.get(owner)

    async def strike_pending(self) -> None:
        """The routing windows' queued strikes (persisted with a stable failure id): each is a strike in every
        attached order with a pay path (the miners documents are per order's job), then dropped; one that fails
        stays queued for the next pass (the id keeps a retry from striking twice). Observe mode only logs and
        counts them."""
        if self.routing_observe:
            from reliquary.tinker_market.__main__ import observe_strikes

            observe_strikes((self.groups, self.misses))
            return
        for book in (self.groups, self.misses):
            if book is None:
                continue
            for hotkey, _base, failure in book.strikes():
                self.admission.trust.failed(hotkey)
                try:
                    for order in list(self.orders.values()):
                        if order.pay is not None:
                            await order.pay.strike(hotkey, failure_id=failure)
                except Exception:  # noqa: BLE001 - retried next pass
                    logger.exception("base market: strike on %s failed; retried", hotkey)
                    continue
                book.struck(failure)

    async def _finish_verdicts(self) -> None:
        """The audit's decided verdicts, off the upkeep: R2 writes a verdict, so a batch takes its time while leases,
        records and liveness keep their pace."""
        try:
            await self.audit.finish_pending()
        except Exception:  # noqa: BLE001 - the verdicts stay decided, finished at the next turn
            logger.exception("base market: audit verdicts not finished; retried")
        finally:
            await self.audit.save_beside()

    def note_alive(self) -> float:
        """Our liveness; a downtime gap also moves the pending reveal deadlines."""
        gap = self.board.note_alive()
        if self.reveals is not None:
            self.reveals.extend(gap)
        return gap

    async def _flush_pay(self) -> int:
        """Every order's verdict documents written, ``PAY_FLUSH_DOCS`` an order, the shortest queues first; how many.
        A sequence's waits for its record: a reader of the bucket never finds the verdict alone."""
        written = 0
        orders = [(t, o) for t, o in [*self.orders.items(), *self.detached.items()] if o.pay is not None]
        for task_id, order in sorted(orders, key=lambda pair: self.ledger.unwritten(pair[0])):
            queued = getattr(order.source, "_outbox", None) or {}
            try:
                written += await self.ledger.flush(order.pay.records, order.pay.job_id,
                                                   self._observer(task_id, order), only_order=task_id,
                                                   held=queued.__contains__, limit=PAY_FLUSH_DOCS)
            except Exception:  # noqa: BLE001 - retried next pass, the documents stay queued
                logger.exception("base market: order %s verdicts not written; retried", task_id)
        return written

    async def pay_forever(self) -> None:
        """On its own loop: behind a burst's records, in the upkeep, 100,000 verdicts waited for hours
        (2026-12-29)."""
        while True:
            written = 0
            try:
                written = await self._flush_pay()
            except Exception:  # noqa: BLE001 - the next pass retries
                logger.exception("base market verdict flush failed")
            await asyncio.sleep(1.0 if written >= PAY_FLUSH_DOCS else UPKEEP_EVERY_S)

    async def _prune_reveals(self) -> int:
        """A routing no longer of use dropped, off the loop: with an audit, once no item of it may read it and that
        is saved, else once expired. Kept four hours whatever their audit, they filled the disk: 146 GB of 171 were of
        no more use (2026-12-30)."""
        needed_by = getattr(self.audit, "needed_routings", None)
        if self.reveals is None:
            return 0
        if needed_by is None:
            return await asyncio.to_thread(self.reveals.prune)
        if not self._useless:
            now = time.monotonic()
            if now < self._useless_next:
                return 0
            self._useless_next = now + USELESS_EVERY_S
            closed = await asyncio.to_thread(self.reveals.closed_before, self.clock() - REVEAL_KEPT_S)
            needed, self._useless_save = needed_by()             # after the list: its rows' items exist already
            self._useless = [row for row, job_id, idx in closed if (job_id, idx) not in needed][::-1]
        if not self._useless or self.audit.saved < self._useless_save:
            return 0
        dropped = await asyncio.to_thread(self.reveals.drop, self._useless[-1:])
        self._useless.pop()
        return max(1, dropped)

    async def prune_forever(self) -> None:
        while True:
            dropped, began = 0, time.monotonic()
            try:
                dropped = await self._prune_reveals()
            except Exception:  # noqa: BLE001 - the next pass retries
                logger.exception("base market: expired routings not dropped; retried")
            took = time.monotonic() - began
            await asyncio.sleep(took * (1 / PRUNE_SHARE - 1) if dropped else UPKEEP_EVERY_S)

    async def upkeep_once(self, *, alone: bool = True) -> None:
        """``alone``: no ``pay_forever`` nor ``prune_forever`` runs beside it, so it does their work as well, and
        waits for the records' writes."""
        steps: dict[str, float] = {}
        mark = time.monotonic()

        def lap(name: str) -> None:
            nonlocal mark
            now_ = time.monotonic()
            steps[name] = now_ - mark
            mark = now_

        for order in list(self.orders.values()):
            if order.checkpoints is not None and order.stopped_at is not None and not getattr(order, "_stop_sent", False):
                await asyncio.to_thread(order.checkpoints.stop, order.stopped_at)
                order._stop_sent = True
        await self.strike_pending()
        self.note_alive()
        self.board.sweep()
        lap("strikes")
        await self.audit_once()                     # saved before the sources flush their records
        lap("audit")
        await self._source_upkeep(alone=alone)
        lap("sources")
        self._audit_demand()                        # the audit pool's windows run on every upkeep
        if self.reveals is not None:
            self.reveals.sweep()
        self.ledger.prune()
        lap("reveals")
        if alone:
            await self._prune_reveals()
            await self._flush_pay()
            lap("ledger")
        if sum(steps.values()) > SLOW_UPKEEP_STEP_S:
            logger.warning("base market: slow upkeep %.1fs (%s)", sum(steps.values()),
                           ", ".join(f"{k} {v:.1f}s" for k, v in steps.items()))

    def _observer(self, task_id: str, order: OrderRuntime) -> Callable[[str, dict], None]:
        def observe(sid: str, doc: dict) -> None:        # before the document leaves the outbox
            self._written[task_id] = self._written.get(task_id, 0) + 1
            order.pay.settler.observe(sid, doc)
        return observe

    def _all_seen(self, task_id: str) -> bool:
        """The last settle pass read every pay document of the order: none waits in the outbox, none was flushed since
        that pass started (settling runs beside the flushes)."""
        return (self.ledger.oldest_unwritten(order_id=task_id) is None
                and self._written.get(task_id, 0) == self._settle_seen.get(task_id, 0))

    async def settle_once(self) -> None:
        """Each order's closed periods settled. A pass reads the order's settlement and lists its verdicts, so a closed
        order with nothing left is read again every ``SETTLED_RECHECK_S`` only: the passes of 2026-12-24 took 5 min,
        nearly all on orders finished for days. One order that fails is retried next pass, the others still settle."""
        for task_id, order in [*self.orders.items(), *self.detached.items()]:
            if self._idle(task_id, order):
                continue
            try:
                self._settling = task_id
                await self._settle_order(task_id, order)
            except Exception:  # noqa: BLE001 - retried next pass
                logger.exception("base market: order %s not settled; retried", task_id)
            finally:
                self._settling = None

    def _idle(self, task_id: str, order: OrderRuntime) -> bool:
        since = self._idle_since.get(task_id)
        if since is None:
            return False
        if ((order.task.active and task_id not in self.detached) or not self._all_seen(task_id)
                or not 0 <= self.clock() - since < SETTLED_RECHECK_S):
            del self._idle_since[task_id]
            return False
        return True

    async def _settle_order(self, task_id: str, order: OrderRuntime) -> None:
        window, seen = None, self._written.get(task_id, 0)
        if order.pay is not None:
            settler = order.pay.settler
            self._open_seen.pop(task_id, None)
            counted_at = getattr(settler, "open_periods_at", None)
            window = await settler.settle_once()
            self._settle_seen[task_id] = seen
            if getattr(settler, "open_periods_at", None) != counted_at:
                self._open_seen[task_id] = seen
            if window is not None:
                logger.info("base market: order %s settled period %d", task_id, window)
            if order.spend is not None:
                await order.spend.write(settled=window is not None)
        if self._settled_for_good(task_id, order, window):
            self._let_go(task_id)
        elif window is None and (task_id in self.detached or not order.task.active):   # retired, or left the registry
            if task_id not in self._closed:
                await self._close(task_id, order)
            if (task_id in self._closed and order.spend is None and self._all_seen(task_id)
                    and order.pay.settler.open_periods == {} and (order.source is None or order.source.quiet())):
                self._idle_since[task_id] = self.clock()

    async def _close(self, task_id: str, order: OrderRuntime) -> None:
        """A retired client order with nothing left to settle writes its closing (``settler.write_closing``): the
        payer holds a retired contract order's pay until it is there. A market order pays as bid, with no contract
        debts, so its residual is a measured zero. Retried next pass while it fails."""
        if order.background or order.pay is None or not self._all_seen(task_id):
            return
        settler = order.pay.settler
        write = getattr(settler, "write_closing", None)
        if write is None or getattr(settler, "open_periods", {}) != {}:
            return
        try:
            if await write():
                self._closed.add(task_id)
                logger.info("base market: order %s closed (closing written)", task_id)
        except Exception:  # noqa: BLE001 - retried next pass
            logger.exception("base market: order %s closing not written; retried", task_id)

    def job_status(self, job_id: str) -> dict | None:
        """A client order's job status in the order control's form (``corpus_job_status.job_status``), which the
        platform polls at ``/corpus/jobs/<job>/status``; None for a job this market does not serve. Verdict counts
        are the source's while the order runs, the settler's settled totals once it is retired with nothing in
        flight and everything settled, complete or not (what the admin's final counts read)."""
        for task_id, order in [*self.orders.items(), *self.detached.items()]:
            if order.background or order.kind != "order" or order.source is None or order.task.job_id != job_id:
                continue
            source, settler = order.source, (order.pay.settler if order.pay is not None else None)
            counts = source.status_counts()
            totals = settler.totals if settler is not None else None
            retired = task_id in self.detached or not order.task.active
            settled = (retired and source.quiet() and settler is not None and settler.open_periods == {}
                       and self._all_seen(task_id))
            final = settled and totals is not None and bool(totals.get("complete", True))
            unpaid = None if settled or not retired else self._unpaid_counts(task_id, source, settler, counts)
            if final and not getattr(source, "episodic", False):
                # An episode order's settled totals also count each turn's pay; its verdicts are per episode
                # (the source's), as the admin counts them.
                counts |= {"audited": int(totals.get("verdicts", 0)), "passed": int(totals.get("passed", 0))}
            state = ("drained" if retired and final else "retired" if retired
                     else "full" if counts["complete"] else "open")
            return {"job_id": job_id, "state": state, "prompts_total": len(source.job.prompts), **counts,
                    "verified_tokens": (unpaid if unpaid is not None
                                        else int((totals or {}).get("verified_tokens", 0))),
                    "settled": int(settler.settled_count or 0) if settler is not None else 0,
                    "accepted_last_hour": self.ledger.delivered_since(task_id, self.clock() - 3600.0),
                    "counts_complete": final or unpaid is not None}
        return None

    def _unpaid_counts(self, task_id: str, source, settler, counts: Mapping) -> int | None:
        """A retired order's final verified tokens before its last periods are paid (delivery does not wait for pay;
        ``drained`` still does), or None. Final only when the settled totals plus the open periods hold exactly the
        source's verdicts: a stale settler pass, or one between a payment and its open period's removal, does not.
        An episode order's settler also counts turn pay, so the verdicts cannot be compared: its counts are read
        between two settle passes, the last one whole and after every document, with nothing left in the audit."""
        totals = settler.totals if settler is not None else None
        if (totals is None or not totals.get("complete", True) or not settler.open_periods
                or not source.quiet() or not self._all_seen(task_id)):
            return None
        rows = [totals, *settler.open_periods.values()]
        if getattr(source, "episodic", False):
            holds = getattr(self.audit, "holds_order", None)
            if (self._open_seen.get(task_id) != self._written.get(task_id, 0)
                    or (holds is not None and holds(task_id))):
                return None
            return sum(int(r.get("verified_tokens", 0)) for r in rows)
        if any(sum(int(r.get(k, 0)) for r in rows) != int(counts[of])
               for k, of in (("verdicts", "audited"), ("passed", "passed"))):
            return None
        return sum(int(r.get("verified_tokens", 0)) for r in rows)

    def _settled_for_good(self, task_id: str, order: OrderRuntime, window) -> bool:
        """A stopped base shard with nothing left: drained, its pay documents written, its settler holding no
        unsettled verdict."""
        if not order.background or order.stopped_at is None or order.source is None or not order.source.drained():
            return False
        if not self._all_seen(task_id):
            return False
        return order.pay is None or (window is None and order.pay.settler.open_periods == {})

    def _let_go(self, task_id: str) -> None:
        """A base shard settled for good: its state written, then never attached again (here or after a restart);
        its registry entry stays retired."""
        self._close_journal(task_id)
        self.save_source(task_id, force=True)
        self.orders.pop(task_id, None)
        self.detached.pop(task_id, None)
        self._final.add(task_id)
        self.save()
        logger.info("base market: base shard %s settled for good; let go", task_id)

    async def audit_once(self) -> None:
        """One audit sweep (decisions, reveals in, held items due), saved; its verdicts finished on their own task."""
        if self.audit is None:
            return
        async with self._audit_lock:
            try:
                await self.audit.sweep(finish=False)
            except Exception:  # noqa: BLE001 - the next pass retries
                logger.exception("base market: audit sweep failed")
            finally:
                await self.audit.save_beside()
        if self._finish_task is None or self._finish_task.done():
            self._finish_task = asyncio.create_task(self._finish_verdicts())

    async def audit_forever(self) -> None:
        """2026-12-23: upkeeps of 100 s (records and ledger flushes) held every item several passes before a card
        could take it, with cards idle. The sweep runs every AUDIT_EVERY_S as well."""
        while True:
            await asyncio.sleep(AUDIT_EVERY_S)
            try:
                await self.audit_once()
            except Exception:  # noqa: BLE001 - the next beat retries
                logger.exception("base market audit loop failed")

    async def alive_forever(self) -> None:
        while True:
            try:
                self.note_alive()
            except Exception:  # noqa: BLE001 - the next beat retries
                logger.exception("base market liveness failed")
            await asyncio.sleep(ALIVE_EVERY_S)

    async def bans_forever(self) -> None:
        """``admit`` answers from what this read."""
        async def read(order) -> None:
            try:
                await asyncio.wait_for(order.pay.read_bans(), BANS_TIMEOUT_S)
            except Exception as error:  # noqa: BLE001 - the next pass retries
                logger.warning("base market: bans of %s unread: %r", order.task.task_id, error)

        while True:
            await asyncio.gather(*(read(o) for o in list(self.orders.values()) if o.pay is not None))
            await asyncio.sleep(BANS_EVERY_S)

    async def refill_forever(self) -> None:
        while True:
            try:
                self.refill_once()
            except Exception:  # noqa: BLE001 - the next beat retries
                logger.exception("base market refill failed")
            await asyncio.sleep(REFILL_EVERY_S)

    async def settle_forever(self) -> None:
        """On its own loop: a pass reads the bucket for every order, and the upkeep behind it (record and pay flushes,
        episode starts) waited for it."""
        while True:
            started = time.monotonic()
            try:
                await self.settle_once()
            except Exception:  # noqa: BLE001 - the next pass retries
                logger.exception("base market settle failed")
            took = time.monotonic() - started
            if took > SLOW_SETTLE_S:
                logger.warning("base market: slow settle %.0fs (%d orders, %d idle)", took,
                               len(self.orders) + len(self.detached), len(self._idle_since))
            await asyncio.sleep(max(UPKEEP_EVERY_S, SETTLE_EVERY_S - took))

    async def run_forever(self) -> None:
        alive = asyncio.create_task(self.alive_forever())
        refill = asyncio.create_task(self.refill_forever())
        audit = asyncio.create_task(self.audit_forever())
        settle = asyncio.create_task(self.settle_forever())
        bans = asyncio.create_task(self.bans_forever())
        pay = asyncio.create_task(self.pay_forever())
        prune = asyncio.create_task(self.prune_forever())
        try:
            await self._run_loops()
        finally:
            alive.cancel()
            refill.cancel()
            audit.cancel()
            settle.cancel()
            bans.cancel()
            pay.cancel()
            prune.cancel()
            for flush in getattr(self, "_flushes", {}).values():
                flush.cancel()

    async def _run_loops(self) -> None:
        last = {"refresh": 0.0, "tick": 0.0}
        while True:
            now = time.monotonic()
            for name, every, step in (("refresh", REFRESH_EVERY_S, self.refresh), ("tick", TICK_EVERY_S, None)):
                if now - last[name] < every:
                    continue
                last[name] = now
                try:
                    if step is None:
                        self.tick()
                    else:
                        await step()
                except Exception:  # noqa: BLE001 - the next pass retries
                    logger.exception("base market %s failed", name)
            try:
                await self.upkeep_once(alone=False)
            except Exception:  # noqa: BLE001
                logger.exception("base market upkeep failed")
            await asyncio.sleep(UPKEEP_EVERY_S)


class _CurrentCheckpoints:
    """The current order's checkpoints, for the shared router."""

    def __init__(self, market: BaseMarket) -> None:
        self._market = market

    def __getattr__(self, name: str):
        order = self._market.current()
        if order is None or order.checkpoints is None:
            raise JobError("no checkpoints for this order")
        return getattr(order.checkpoints, name)


AUDIT_PREFIX = "/rl/internal/audit"


def _audit_routes(app, market: BaseMarket) -> None:
    """The base's audit executors (``audit.AuditCoordinator``), behind the bearer in
    ``RELIQUARY_AUDIT_EXECUTOR_TOKEN`` (unset: every call refused)."""
    import hmac
    import os

    from fastapi.responses import JSONResponse, Response

    from reliquary.base_market.audit import LeaseRefused
    from reliquary.validator.corpus_audit_protocol import AuditResult, ClaimRequest, HeartbeatRequest

    def refused(request: Request) -> JSONResponse | None:
        if market.audit is None:
            return JSONResponse({"error": "no audit on this base"}, status_code=404)
        token = os.environ.get("RELIQUARY_AUDIT_EXECUTOR_TOKEN", "").strip()
        header = request.headers.get("authorization", "")
        given = header[len("Bearer "):].strip() if header.startswith("Bearer ") else ""
        if not token or not hmac.compare_digest(given.encode(), token.encode()):
            return JSONResponse({"error": "executor token required"}, status_code=401)
        return None

    @app.post(f"{AUDIT_PREFIX}/claim")
    async def audit_claim(request: Request):
        if (why := refused(request)) is not None:
            return why
        try:
            body = ClaimRequest.model_validate(await request.json())
        except ValueError as exc:
            return JSONResponse({"error": str(exc)[:500]}, status_code=422)
        try:
            lease = await market.audit.claim_json(body)
        except LeaseRefused as exc:
            return JSONResponse({"error": exc.detail}, status_code=exc.status)
        return Response(status_code=204) if lease is None else Response(lease, media_type="application/json")

    @app.post(f"{AUDIT_PREFIX}/heartbeat")
    async def audit_heartbeat(request: Request):
        if (why := refused(request)) is not None:
            return why
        try:
            body = HeartbeatRequest.model_validate(await request.json())
        except ValueError as exc:
            return JSONResponse({"error": str(exc)[:500]}, status_code=422)
        market.audit.heartbeat(body.executor_id, body.held_leases)
        return {"executor_id": body.executor_id, "model_id": market.model_id, "model_revision": market.revision}

    @app.post(f"{AUDIT_PREFIX}/{{lease_id}}/result")
    async def audit_result(lease_id: str, request: Request):
        if (why := refused(request)) is not None:
            return why
        try:
            body = AuditResult.model_validate(await request.json())
        except ValueError as exc:
            return JSONResponse({"error": str(exc)[:500]}, status_code=422)
        try:
            outcome = await market.audit.result(lease_id, body)
        except LeaseRefused as exc:
            return JSONResponse({"error": exc.detail}, status_code=exc.status)
        return {"lease_id": lease_id, "outcome": outcome}


CHECKED: ContextVar[bool] = ContextVar("base_market_checked", default=False)


def build_base_app(market: BaseMarket, *, validator_hotkey: str, verify: bool = True, fronts=None):
    """``fronts``: the processes that hold the public port before this one (``front.FrontPool``), or None."""
    import hmac

    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    from reliquary.base_market.front import ADMIT_PATH, CHECKED_HEADER
    from reliquary.tinker_market.routes import GATEWAY_PREFIX, build_router

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        market.note_alive()
        tasks = []
        if market.sessions is not None:
            tasks.extend(await market.sessions.start())          # before the first episode opens a session
        tasks.append(asyncio.create_task(market.run_forever()))
        if market.registered is not None:
            await market.registered.refresh()
            tasks.append(asyncio.create_task(market.registered.refresh_forever()))
        try:
            if fronts is not None:
                fronts.start()
            yield
        finally:
            if fronts is not None:
                await fronts.stop()
            for task in tasks:
                task.cancel()
            if market._finish_task is not None:
                market._finish_task.cancel()
            # Together: each running episode is ended on its gateway, which frees its place there.
            stops = [asyncio.create_task(order.source.stop()) for order in
                     [*market.orders.values(), *market.detached.values()] if getattr(order.source, "episodic", False)]
            if stops:
                done, late = await asyncio.wait(stops, timeout=STOP_EPISODES_S)
                for stop in done:
                    if stop.exception() is not None:
                        logger.error("base market: an order's episodes not stopped", exc_info=stop.exception())
                if late:                              # told to end; the restart releases their slots
                    logger.warning("base market: %d orders' episodes still ending; not waited for", len(late))
                for stop in late:
                    stop.cancel()
            market.save()
            market.close()

    app = FastAPI(lifespan=lifespan)

    class OrderOfRequest:
        """Plain ASGI: ``app.middleware`` runs each request in a task group of its own, a cost every miner's call
        paid."""

        def __init__(self, app) -> None:
            self.app = app

        async def __call__(self, scope, receive, send) -> None:
            if scope["type"] != "http":
                await self.app(scope, receive, send)
                return
            headers = {k: v for k, v in scope["headers"] if k in (b"x-forwarded-prefix", CHECKED_HEADER.encode())}
            prefix = headers.get(b"x-forwarded-prefix", b"").decode("latin-1")
            order = prefix[len("/rl/"):] if prefix.startswith("/rl/") else None
            if scope["path"].startswith(GATEWAY_PREFIX) and not market.known(order):
                await JSONResponse({"error": "unknown order"}, status_code=404)(scope, receive, send)
                return
            front = fronts is not None and hmac.compare_digest(headers.get(CHECKED_HEADER.encode(), b""),
                                                               fronts.secret.encode())
            token, seen = CURRENT_ORDER.set(order), CHECKED.set(front)
            try:
                await self.app(scope, receive, send)
            finally:
                CURRENT_ORDER.reset(token)
                CHECKED.reset(seen)

    app.add_middleware(OrderOfRequest)

    app.include_router(build_router(market.board, gateway_auth=market.gateway_auth, validator_hotkey=validator_hotkey,
                                    admit=market.admit, on_verdicts=market.on_verdicts,
                                    on_delivery=lambda *a, **k: None, config=market.config, view=market.view,
                                    verify=verify, checkpoints=_CurrentCheckpoints(market), reveals=market.reveals,
                                    routing_stats=market.on_routing_stats, checked=CHECKED.get))

    @app.post(ADMIT_PATH)
    async def front_admit(request: Request):
        """A front asks whether a miner is admitted, for the calls it answers itself: they count as its calls."""
        if not CHECKED.get():
            return JSONResponse({"error": "not found"}, status_code=404)
        hotkey = str((await request.json())["hotkey"])
        verdict = await market.admit(hotkey)
        if verdict is True:
            market.board.note_contact(hotkey)
        return {"admitted": verdict}

    @app.get("/rl/market")
    async def signals():
        return market.signals()

    @app.get("/corpus/jobs/{job_id}/status")
    async def job_status(job_id: str):
        doc = market.job_status(job_id)
        if doc is None:
            return JSONResponse({"detail": "corpus_job_not_served"}, status_code=404)
        return JSONResponse(doc, headers={"Cache-Control": "no-store"})

    _audit_routes(app, market)

    @app.get(f"{GATEWAY_PREFIX}/quote")
    async def quote(request: Request, units: float, job_class: str = "elastic"):
        token = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not await market.gateway_auth(token):
            return JSONResponse({"error": "gateway token required"}, status_code=401)
        return {"eta_s": market.quote(units, job_class)}

    app.state.market = market
    return app
