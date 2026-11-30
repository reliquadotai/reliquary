"""Settle a period-settled corpus task (``settlement: period-ema-v1``).

Pays each closed period of work its own cap, or less under a price ceiling
(min(cap, price x its verified tokens), the rest burns), split by the verified
tokens of submissions received in it, in one archive per period that enters the weights
the first period after it is written with room for it (``cp.entry_for``). No RL
window is read: the clock is drand time. With an input price too, a period pays
min(cap, its value), split by value: output tokens x price + prompt tokens x
input price.

Settlement stays two-phase (the pending archive is recorded in the settlement
state before it is written), so a crash can delay a payment, never repeat it.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from reliquary.corpus.miner_standing import operator_id
from reliquary.shared.async_tasks import gather_owned

from reliquary.validator import corpus_periods as cp
from reliquary.validator.corpus_settlement import (
    VERDICT_READ_CONCURRENCY,
    _union,
    period_price,
    rewards_for,
)

logger = logging.getLogger(__name__)

PERIOD_SETTLEMENT_SCHEMA = "reliquary/corpus-period-settlement/v1"
PERIOD_ARCHIVE_SCHEMA = "reliquary/corpus-period/v1"
# A submission received at a period's very end reaches the store within the
# auditor's accept slack (corpus_auditor: 420 s).
ADMISSION_SLACK_SECONDS = 420.0
# Periods an undecided submission may hold the close before it is reported.
STUCK_PERIODS = 6
# The settled periods whose pay `recent_paid` keeps, newest last (``admin.cap_sizing`` reads them).
RECENT_PAID_PERIODS = 3


def _drand_genesis() -> float:
    return cp.PERIOD_EPOCH


def oldest_of(*sources: Callable[[], float | None]) -> Callable[[], float | None]:
    """One ``oldest_pending`` from several: the earliest instant any of them
    holds, None when none holds anything. A ``LookupError`` from any of them
    (it cannot tell yet) propagates, so the period waits."""

    def oldest() -> float | None:
        held = [at for at in (source() for source in sources) if at is not None]
        return min(held) if held else None

    return oldest


# Reads of the token weight table before a period's archive is frozen as unreadable (counts nothing).
WEIGHT_READ_ATTEMPTS = 3
WEIGHT_RETRY_SECONDS = 2.0
# An unweighed checkpoint is logged at most this often per job.
UNWEIGHED_LOG_SECONDS = 3600.0


def frozen_weight_args(job) -> dict:
    """The settler's ``checkpoint`` and ``token_weights`` for ``job``: its pinned checkpoint, weighed in the
    published token weight table at each settlement. A job without a pinned checkpoint: none (tokens only)."""
    from reliquary.shared.token_weights import checkpoint_key

    repo, revision = getattr(job, "checkpoint_repo", None), getattr(job, "checkpoint_revision", None)
    if not repo or not revision:
        return {}
    return {"checkpoint": checkpoint_key(repo, revision), "token_weights": _read_token_weights}


async def _read_token_weights():
    from reliquary.infrastructure.task_registry_store import read_token_weights

    return await read_token_weights()


class CorpusPeriodSettler:
    """The corpus settler (observe, settle_once, set_cap, settled_count,
    totals, on_settled, on_window), on the period clock.

    ``oldest_pending`` is the auditor's ``oldest_pending_received_at``: it
    returns when the oldest undecided submission was received (None if none) and
    raises ``LookupError`` while it cannot know. An episode job composes it with
    its grader's ``oldest_unready_received_at`` (``oldest_of``), so a period
    closes only once everything received in it is graded (ruling P21).

    ``ready(ids)``: which of ``ids`` may be paid now
    (an episode job's grader answers the graded ones); the others are left
    for a later call, never paid ungraded. None pays every verdict.

    ``hold({id: (hotkey, work period, received_at)}, period_of)``: verdicts of
    closed periods to leave unsettled for now (an order's parked record past its
    give-up holds its operator's verdicts it could forfeit: ``EvalAuditor.settle_hold``);
    a later call settles them, as any late verdict.

    ``capped({id: verdict}, period_of)``: which verdicts are paid within what is
    left of their period's cap, never past it, when that period was settled
    before without them (an order's parked records decided after they left the
    close, and the verdicts their stake hold kept back: ``EvalAuditor.settle_capped``).
    Any other late verdict is paid against its period's whole count, as before; a
    verdict of a period settled for the first time is paid with its period."""

    def __init__(self, *, task_id, job_id, cap, records, archives,
                 oldest_pending: Callable[[], float | None],
                 genesis: Callable[[], float] = _drand_genesis, clock=time.time,
                 slack_seconds: float = ADMISSION_SLACK_SECONDS, on_settled=None,
                 full_list_every_seconds: float | None = None, executor=None,
                 ready: Callable[[list[str]], Awaitable[set[str]]] | None = None,
                 max_price: float | None = None, max_input_price: float | None = None,
                 collector_from: int | None = None,
                 hold: Callable[[dict, Callable[[float], int]], set[str]] | None = None,
                 capped: Callable[[dict, Callable[[float], int]], set[str]] | None = None,
                 operator_of: Callable[[str], str | None] | None = None,
                 emission: float | None = None,
                 outstanding: Callable[[], tuple[Mapping[str, dict], float] | None] | None = None,
                 base: bool = False, checkpoint: str | None = None,
                 token_weights: Callable[[], Awaitable[Any]] | None = None) -> None:
        # The fixed share's inputs, frozen in each archive: ``checkpoint`` (the job's repo@sha) weighed in the table
        # ``token_weights()`` returns at settlement. Without them the archive carries tokens only.
        self._checkpoint = checkpoint
        self._token_weights = token_weights
        self.weight_retry_seconds = WEIGHT_RETRY_SECONDS
        self._unweighed_logged_at: float | None = None
        # A job priced by contract (``outstanding`` given: its contracts' debts not taken yet, per operator) lists
        # in its archives the debts taken from pay per operator (its coldkey) and that balance; ``emission`` (the
        # miners' alpha per period) converts a pool share to alpha, and without it the share keeps its own unit.
        self._outstanding = outstanding
        # A base job (cap 0, no price) pays nothing but still archives its per-hotkey tokens.
        self._base = bool(base)
        self._operator_of = operator_of
        self._emission = None if emission is None else float(emission)
        self._ready = ready
        self._hold = hold
        self._capped = capped
        # Verdicts `hold` kept back once: released late, they are expected, and logged as such.
        self._held_once: set[str] = set()
        # Pool share one verified token may pay at most; None: the cap alone.
        self._max_price = None if max_price is None else float(max_price)
        # Pool share one prompt token may pay, beside it; None: prompts unpaid.
        self._max_input_price = None if max_input_price is None else float(max_input_price)
        self._collector_from = collector_from
        self._task_id = task_id
        self._job_id = job_id
        self._cap = float(cap)
        self._records = records
        self._archives = archives
        self._oldest_pending = oldest_pending
        self._genesis = genesis
        self._clock = clock
        self._slack = float(slack_seconds)
        self._executor = executor
        self._full_list_every = full_list_every_seconds
        self._listed_at: float | None = None
        self._unsettled: set[str] = set()
        self._fed: dict[str, Mapping] = {}
        self.settled_count: int | None = None
        self._totals: dict | None = None
        # Verdicts unsettled at boot are read once by the first full list and
        # reported to ``on_read`` (the job's status), which counts them from then on.
        self.on_read: Callable[[str, Mapping], None] | None = None
        self._seeded = False
        # The last period paid: work_period, verified_tokens, paid (pool share).
        self.last_period: dict | None = None
        # What the last RECENT_PAID_PERIODS settled periods paid (pool share), oldest first.
        self.recent_paid: list[float] = []
        # Unsettled verdicts by the period they were received in (str key):
        # verdicts, passed, verified_tokens; None before a pass has read them.
        # What the public pay estimate projects the current period from.
        self.open_periods: dict[str, dict] | None = None
        # The passed prompt tokens of those periods (str key), apart: `open_periods` is a public view.
        self.open_prompt_tokens: dict[str, int] = {}
        self.open_periods_at: float | None = None
        self.on_settled = on_settled
        self.on_window = None

    @property
    def totals(self) -> dict | None:
        """Settled totals; marked incomplete until the unsettled verdicts found at boot were read."""
        if self._totals is None or self._seeded:
            return self._totals
        return {**self._totals, "complete": False}

    @totals.setter
    def totals(self, value: dict | None) -> None:
        self._totals = value

    # -- the feed ---------------------------------------------------------------

    def observe(self, submission_id: str, verdict=None) -> None:
        self._unsettled.add(submission_id)
        if isinstance(verdict, Mapping):
            self._fed[submission_id] = verdict

    def open_value(self) -> float | None:
        """The most one unsettled period has accrued so far, in pool share at the price ceiling (prompt
        tokens at the input price, when there is one); None for a job without a ceiling."""
        if self._max_price is None:
            return None
        prompts = self.open_prompt_tokens
        return max((row["verified_tokens"] * self._max_price
                    + prompts.get(period, 0) * (self._max_input_price or 0.0)
                    for period, row in (self.open_periods or {}).items()), default=0.0)

    def set_cap(self, cap: float) -> None:
        self._cap = float(cap)

    def set_max_price(self, price: float | None) -> None:
        self._max_price = None if price is None else float(price)

    def set_max_input_price(self, price: float | None) -> None:
        self._max_input_price = None if price is None else float(price)

    def undecided_since(self) -> dict:
        """When the oldest submission still undecided was received: what holds
        the close of every period from its own. ``known`` is False while the
        auditor (or grader) cannot tell, or holds an arrival it cannot read."""
        try:
            at = self._oldest_pending()
        except LookupError:
            return {"known": False, "at": None}
        if at is None:
            return {"known": True, "at": None}
        if not math.isfinite(float(at)):
            return {"known": False, "at": None}
        return {"known": True, "at": float(at)}

    def _count_open(self, ids, verdicts, voided, genesis: float) -> None:
        counts: dict[str, dict] = {}
        prompts: dict[str, int] = {}
        for sid in ids:
            verdict = verdicts.get(sid)
            if verdict is None:
                continue
            period = str(self._work_period(verdict, genesis))
            row = counts.setdefault(period, {"verdicts": 0, "passed": 0, "verified_tokens": 0})
            row["verdicts"] += 1
            if verdict.get("passed") and sid not in voided:
                row["passed"] += 1
                row["verified_tokens"] += int(verdict.get("token_count") or 0)
                prompts[period] = prompts.get(period, 0) + int(verdict.get("prompt_token_count") or 0)
        self.open_periods, self.open_periods_at = counts, self._clock()
        self.open_prompt_tokens = prompts

    async def _off(self, func, *args):
        from reliquary.validator.corpus_judge_threads import run_in

        return await run_in(self._executor, func, *args)

    async def _verdict_ids(self, settled: set) -> list[str]:
        now = self._clock()
        due = (self._full_list_every is None or self._listed_at is None
               or not 0 <= now - self._listed_at < self._full_list_every)
        if due:
            self._unsettled.update(await self._records.list_verdict_ids(self._job_id))
            self._listed_at = now
        self._unsettled -= settled
        if self._fed:
            self._fed = {sid: v for sid, v in self._fed.items() if sid not in settled}
        if due and not self._seeded:
            await self._seed(sorted(self._unsettled))
        return sorted(self._unsettled)

    async def _seed(self, ids: list[str]) -> None:
        """Read the unsettled verdicts no feed reported (written before this process
        started) and report them to ``on_read``; kept as fed, so never read again."""
        read = await self._verdicts([sid for sid in ids if sid not in self._fed])
        for sid, verdict in read.items():
            if verdict is None:
                return  # listed before it was readable: the next full list seeds
            self._fed[sid] = verdict
            if self.on_read is not None:
                self.on_read(sid, verdict)
        self._seeded = True

    async def _verdicts(self, ids: list[str]) -> dict[str, Mapping | None]:
        gate = asyncio.Semaphore(VERDICT_READ_CONCURRENCY)

        async def one(sid):
            async with gate:
                return sid, await self._records.read_verdict(self._job_id, sid)

        pairs = await gather_owned((one(sid) for sid in ids if sid not in self._fed),
                                     return_exceptions=True)
        for pair in pairs:
            if isinstance(pair, BaseException):
                raise pair
        read = dict(pairs)
        return {sid: self._fed[sid] if sid in self._fed else read[sid] for sid in ids}

    # -- settlement -----------------------------------------------------------

    def _work_period(self, verdict: Mapping, genesis: float) -> int:
        at = verdict.get("received_at")
        if at is None:
            # A verdict written before arrivals were recorded: its audit time.
            at = verdict.get("audited_at")
        return cp.period_of(float(at), genesis)

    def _report(self, state: dict, ids) -> None:
        self.settled_count = len(state["settled"] or ())
        self.totals = state.get("totals")
        paid = state.get("period_paid") or {}
        self.recent_paid = [float(paid[k]) for k in sorted(paid, key=int)[-RECENT_PAID_PERIODS:]]
        if paid:
            last = max(paid, key=int)
            self.last_period = {
                "work_period": int(last), "paid": float(paid[last]),
                "verified_tokens": int((state.get("period_tokens") or {}).get(last, 0))}
        if self.on_settled is not None and ids:
            self.on_settled(list(ids))

    @staticmethod
    def _add(totals: dict, verdicts) -> dict:
        # A contract order's tail twins are paid (period_tokens) but never part of the job's public counts.
        verdicts = [v for v in verdicts if not (v and v.get("tail_twin"))]
        passed = [v for v in verdicts if v and v.get("passed")]
        return {**totals, "verdicts": totals["verdicts"] + len(verdicts),
                "passed": totals["passed"] + len(passed),
                "verified_tokens": totals["verified_tokens"]
                + sum(int(v["token_count"]) for v in passed)}

    @staticmethod
    def _tokens_by_hotkey(verdicts) -> dict[str, int]:
        # Passed output tokens per hotkey; tail twins are excluded, as in `_add`.
        tokens: dict[str, int] = {}
        for v in verdicts:
            if v and v.get("passed") and not v.get("tail_twin"):
                tokens[v["hotkey"]] = tokens.get(v["hotkey"], 0) + int(v["token_count"])
        return tokens

    async def _frozen_weight(self) -> dict | None:
        """``{"checkpoint", "weight", "table_version"}``: the job's token weight in the published table now (weight
        None when the table has no entry for it). A table still unreadable after ``WEIGHT_READ_ATTEMPTS`` reads
        gives ``{"checkpoint", "weight": None, "unreadable": True}``: the archive counts nothing in the fixed share,
        never re-weighed later (R24). None only without a table or checkpoint (tokens only)."""
        if self._token_weights is None or self._checkpoint is None:
            return None
        table = None
        for attempt in range(1, WEIGHT_READ_ATTEMPTS + 1):
            try:
                table = await self._token_weights()
                break
            except Exception as exc:  # noqa: BLE001 -- pay is settled without it
                logger.warning("corpus task %s: token weight table unreadable (attempt %d/%d): %r",
                               self._task_id, attempt, WEIGHT_READ_ATTEMPTS, exc)
                if attempt < WEIGHT_READ_ATTEMPTS:
                    await asyncio.sleep(self.weight_retry_seconds * attempt)
        if table is None:
            logger.error("corpus task %s: token weight table unreadable; this period's tokens are left out of the "
                         "fixed share", self._task_id)
            return {"checkpoint": self._checkpoint, "weight": None, "unreadable": True}
        weight = table.weights.get(self._checkpoint)
        if weight is None:
            now = self._clock()
            if self._unweighed_logged_at is None or now - self._unweighed_logged_at >= UNWEIGHED_LOG_SECONDS:
                self._unweighed_logged_at = now
                logger.warning("corpus task %s: checkpoint %s has no token weight in table v%d; its tokens are left "
                               "out of the fixed share", self._task_id, self._checkpoint, table.version)
        return {"checkpoint": self._checkpoint, "weight": None if weight is None else float(weight),
                "table_version": int(table.version)}

    def _archive(self, pending: dict) -> dict:
        document = {"schema": PERIOD_ARCHIVE_SCHEMA, "task_id": self._task_id,
                    "job_id": self._job_id, "mechanism": "corpus-generation",
                    "work_period": pending["work_period"],
                    "entry_period": pending["entry_period"],
                    "rewards_by_hotkey": dict(pending["rewards"]),
                    "tokens": pending["tokens"], "verdicts": len(pending["ids"])}
        if "tokens_by_hotkey" in pending:
            # A pending recorded by an older binary has none: its archive omits the key.
            document["tokens_by_hotkey"] = dict(pending["tokens_by_hotkey"])
        if "token_weight" in pending:
            # The fixed share splits from these, never from a later table.
            document["token_weight"] = dict(pending["token_weight"])
            if "weighted_tokens_by_hotkey" in pending:
                document["weighted_tokens_by_hotkey"] = dict(pending["weighted_tokens_by_hotkey"])
        if "payout_rail" in pending:
            document["payout_rail"] = pending["payout_rail"]
        if "cap" in pending:
            # The cap this period was paid under: the weight setter pays the
            # archive up to it whatever the registry's cap is by then, so
            # lowering the cap never cuts pay already earned. A pending
            # archive recorded by an older binary has none, and is written
            # exactly as it would have been.
            document["cap"] = pending["cap"]
        if pending.get("max_price") is not None:
            # Audit only: the weight setter pays the rewards as written.
            document["max_price_per_token"] = pending["max_price"]
            document["budget"] = pending["budget"]
        if pending.get("input_price") is not None:
            document["max_price_input_per_token"] = pending["input_price"]
            document["input_tokens"] = pending["input_tokens"]
        if "pricing" in pending:
            document["pricing"] = pending["pricing"]
        if pending.get("debts"):
            document["debts_by_coldkey"] = self._debts_by_coldkey(pending["debts"])
        if "outstanding_debts" in pending:
            document["outstanding_debts_by_coldkey"] = pending["outstanding_debts"]
            if "outstanding_debts_observed_at" in pending:
                document["outstanding_debts_observed_at"] = pending["outstanding_debts_observed_at"]
        return document

    def _debts_by_coldkey(self, debts: Mapping[str, float]) -> dict:
        """``{operator: {alpha | share, task_id, hotkeys}}`` from ``{hotkey: pool share}``."""
        shares: dict[str, float] = {}
        hotkeys: dict[str, list[str]] = {}
        for hotkey, share in debts.items():
            operator = operator_id(hotkey, self._operator_of)
            shares[operator] = shares.get(operator, 0.0) + float(share)
            hotkeys.setdefault(operator, []).append(hotkey)
        out = {}
        for operator in sorted(shares):
            amount = ({"alpha": shares[operator] * self._emission} if self._emission is not None
                      else {"share": shares[operator], "unit": "pool_share"})
            out[operator] = {**amount, "task_id": self._task_id, "hotkeys": sorted(hotkeys[operator])}
        return out

    def outstanding_debts(self) -> dict | None:
        """A job priced by contract: its debts not taken yet, per operator ({} with none); None for any other."""
        snapshot = self._outstanding_now() if self._outstanding is not None else None
        return None if snapshot is None else snapshot[0]

    def _outstanding_now(self) -> tuple[dict, float] | None:
        try:
            assert self._outstanding is not None
            snapshot = self._outstanding()
            if snapshot is None:
                return None
            debts, observed_at = snapshot
            return dict(debts), observed_at
        except Exception:
            logger.exception("corpus task %s: outstanding debts unreadable; left out of this archive", self._task_id)
            return None

    @staticmethod
    def _debts(batch) -> dict[str, float]:
        """Pool share taken from each hotkey's pay by its passed verdicts' leases (twins count as any other)."""
        debts: dict[str, float] = {}
        for v in batch:
            debit = float(v.get("lease_debit") or 0.0) if v and v.get("passed") else 0.0
            if debit > 0:
                debts[v["hotkey"]] = debts.get(v["hotkey"], 0.0) + debit
        return debts

    async def _entry(self, work: int, due: int) -> int:
        """Where a new archive of ``work`` enters: from ``due`` on, beside at
        most ``CATCHUP_ENTRIES - 1`` others. Read from the archives themselves,
        so a backlog queued by an older binary, or moved since, is counted as
        it stands."""
        listed = await self._archives.list(self._task_id)
        return cp.entry_for(due, (entry for _, entry in listed),
                            used=(entry for w, entry in listed if w == work))

    async def _finish(self, state: dict, etag) -> int:
        pending = state["pending"]
        written = await self._archives.read(self._task_id, pending["work_period"],
                                            pending["entry_period"])
        if written is None:
            # Not written yet. An entry period already under way, or past, would
            # be missed by the weight-sets that ran before the archive lands:
            # entered again, after them, so no share of it is ever skipped.
            due = cp.period_of(self._clock(), self._genesis()) + 1
            if pending["entry_period"] < due:
                entry = await self._entry(pending["work_period"], due)
                pending = {**pending, "entry_period": entry}
                state = {**state, "pending": pending, "last_entry": entry}
                etag = await self._records.write_settlement(self._job_id, state, etag)
            await self._archives.write(self._task_id, pending["work_period"],
                                       pending["entry_period"], self._archive(pending))
        period_tokens = {**(state.get("period_tokens") or {}),
                         str(pending["work_period"]): pending["period_tokens"]}
        final = {**state, "settled": await self._off(_union, state.get("settled"), pending["ids"]),
                 "pending": None, "totals": pending["totals"], "period_tokens": period_tokens}
        if "period_value" in pending:
            # Input-priced: the period's budget is on its value, not its tokens.
            final["period_value"] = {**(state.get("period_value") or {}),
                                     str(pending["work_period"]): pending["period_value"]}
        if pending.get("period_price") is not None:
            final["period_price"] = {**(state.get("period_price") or {}),
                                     str(pending["work_period"]): pending["period_price"]}
        if "period_paid" in pending:
            # A pending recorded by an older binary has none: left unknown.
            final["period_paid"] = {**(state.get("period_paid") or {}),
                                    str(pending["work_period"]): pending["period_paid"]}
        await self._records.write_settlement(self._job_id, final, etag)
        self._report(final, pending["ids"])
        if self.on_window is not None:
            try:
                self.on_window(pending["work_period"], pending["rewards"])
            except Exception:
                logger.exception("corpus period report for %s failed", self._task_id)
        return pending["work_period"]

    async def settle_once(self) -> int | None:
        """Settle every closed period with unsettled verdicts, oldest first; the
        last work period archived, or None."""
        state, etag = await self._records.read_settlement(self._job_id)
        if state and (state.get("last_window") is not None
                      or "window" in (state.get("pending") or {})):
            # Settled by RL window until now (declared before this binary, or its
            # settlement changed): moving it to periods mid-job is not exact.
            logger.error("corpus task %s: job %s has a window settlement state; it is "
                         "not settled by period", self._task_id, self._job_id)
            return None
        state = {"schema": PERIOD_SETTLEMENT_SCHEMA, "settled": [], "pending": None,
                 "period_tokens": {}, "last_entry": None, **(state or {})}
        if state.get("totals") is None:
            state["totals"] = {"verdicts": 0, "passed": 0, "verified_tokens": 0}
        self._report(state, ())
        if state["pending"]:
            return await self._finish(state, etag)

        settled = await self._off(set, state["settled"])
        new_ids = await self._verdict_ids(settled)
        if not new_ids:
            self.open_periods, self.open_periods_at = {}, self._clock()
            return None
        try:
            oldest = self._oldest_pending()
        except LookupError:
            return None  # the auditor cannot tell yet what is still undecided
        if self._ready is not None:
            # Read after the close bound: a grade landing in between only
            # makes a submission payable that its period already waited for.
            payable = await self._ready(new_ids)
            new_ids = [sid for sid in new_ids if sid in payable]
            if not new_ids:
                self.open_periods, self.open_periods_at = {}, self._clock()
                return None
        genesis = self._genesis()
        now = self._clock()
        closed = cp.closed_through(now=now, oldest_pending=oldest, genesis=genesis,
                                   slack=self._slack)
        if oldest is not None and cp.period_of(now, genesis) - cp.period_of(
                max(oldest, now - 10**9), genesis) > STUCK_PERIODS:
            logger.warning("corpus task %s: an undecided submission from %.1f h ago holds every "
                           "later period's pay", self._task_id, (now - oldest) / 3600)
        verdicts = await self._verdicts(new_ids)
        lister = getattr(self._records, "list_voided_ids", None)
        voided = set(await lister(self._job_id)) if lister is not None else set()
        self._count_open(new_ids, verdicts, voided, genesis)
        held: set[str] = set()
        if self._hold is not None:
            # After the close bound and the reads, as `ready`: a hold lifted meanwhile only pays later.
            held = self._hold({sid: (verdict.get("hotkey"), self._work_period(verdict, genesis),
                                     verdict.get("received_at"))
                               for sid, verdict in verdicts.items() if verdict is not None},
                              lambda at: cp.period_of(float(at), genesis))
            self._held_once |= held
        by_period: dict[int, list[str]] = defaultdict(list)
        for sid in new_ids:
            verdict = verdicts.get(sid)
            if verdict is None:
                continue  # listed before it was readable: next call
            period = self._work_period(verdict, genesis)
            if period <= closed and sid not in held:
                by_period[period].append(sid)
        # Capped only in a period settled before this call (without them); in a period settled for the first time they
        # are paid with it.
        paid_before = {int(period) for period, tokens in (state.get("period_tokens") or {}).items() if tokens}
        capped = (self._capped({sid: verdicts[sid] for period, ids in by_period.items() if period in paid_before
                                for sid in ids}, lambda at: cp.period_of(float(at), genesis))
                  if self._capped is not None and paid_before & set(by_period) else set())
        # A period's capped verdicts are settled apart, after its others: the cap they are paid within counts them.
        batches = sorted({(period, sid in capped) for period, ids in by_period.items() for sid in ids})
        last = None
        for period, within_cap in batches:
            ids = [sid for sid in by_period[period] if (sid in capped) == within_cap]
            batch = [verdicts[sid] if sid not in voided else {**verdicts[sid], "passed": False}
                     for sid in ids]
            new_tokens = sum(int(v["token_count"]) for v in batch if v.get("passed"))
            earlier = int((state.get("period_tokens") or {}).get(str(period), 0))
            totals = self._add(state["totals"], batch)
            if new_tokens <= 0 or (self._cap <= 0 and not self._base):
                # Nothing payable (spec: that period's cap burns), or a cap of 0:
                # the task is closed to new pay. Never reconsidered.
                state = {**state, "settled": await self._off(_union, state["settled"], ids),
                         "totals": totals}
                etag = await self._records.write_settlement(self._job_id, state, etag)
                self._report(state, ids)
                self.open_periods.pop(str(period), None)
                continue
            if earlier and (within_cap or all(sid in self._held_once for sid in ids)):
                # An order's parked records decided after their period closed without them, and the verdicts their
                # stake guarantee held back: expected.
                logger.warning("corpus task %s: %d late verdict(s) for settled period %d (parked or held back)",
                               self._task_id, len(ids), period)
            elif earlier:
                # A verdict for a period already paid: its close missed it (it
                # should not). Paid against the period's whole token count, so the
                # period pays slightly over its cap; loud, never silent.
                logger.error("corpus task %s: %d late verdict(s) for settled period %d",
                             self._task_id, len(ids), period)
            paid_before = (state.get("period_paid") or {}).get(str(period))
            # Unknown earlier pay (an older binary's) is taken as the full cap
            # it paid then.
            already = float(paid_before) if paid_before is not None else (
                self._cap if earlier else 0.0)
            # Prompt tokens are priced only beside an output price, never on an auction job.
            input_price = (None if self._max_price is None or any(
                v.get("lease_price") is not None for v in batch if v.get("passed"))
                else self._max_input_price)
            if self._max_price is None:
                pool = self._cap * new_tokens / (earlier + new_tokens)
                if within_cap:
                    # A parked record decided late (owner, 2026-11-26): within what is left of the cap.
                    pool = min(pool, max(0.0, self._cap - already))
            elif input_price is None:
                # The whole period never pays past min(cap, price x its tokens),
                # whatever was paid for it earlier.
                budget = cp.period_budget(self._cap, self._max_price, earlier + new_tokens)
                pool = max(0.0, budget - already)
            else:
                # The same, on the period's value: output tokens x price + prompt
                # tokens x input price. An earlier pass that kept no value is
                # taken at its output tokens alone.
                passed = [v for v in batch if v.get("passed")]
                new_value = sum(cp.work_value(v, self._max_price, input_price) for v in passed)
                input_tokens = sum(int(v.get("prompt_token_count") or 0) for v in passed)
                earlier_value = (state.get("period_value") or {}).get(str(period))
                earlier_value = (float(earlier_value) if earlier_value is not None
                                 else self._max_price * earlier)
                budget = min(self._cap, earlier_value + new_value)
                pool = max(0.0, budget - already)
            if pool <= 0 and not self._base:
                logger.log(logging.WARNING if within_cap else logging.ERROR,
                           "corpus task %s: period %d already paid its budget; %d late verdict(s) paid nothing",
                           self._task_id, period, len(ids))
                state = {**state, "settled": await self._off(_union, state["settled"], ids),
                         "totals": totals}
                etag = await self._records.write_settlement(self._job_id, state, etag)
                self._report(state, ids)
                self.open_periods.pop(str(period), None)
                continue
            # A job priced by auction pays every token of the period at one price: the highest lease delivered in it.
            uniform = period_price(batch, (state.get("period_price") or {}).get(str(period)))
            share = rewards_for(batch, pool, price=self._max_price, input_price=input_price, uniform_price=uniform)
            # A job priced by auction pays what its leases' prices add up to, under the pool; the rest burns.
            paid = (sum(share.values()) if any(v.get("lease_price") is not None for v in batch if v.get("passed"))
                    else pool)
            # At most CATCHUP_ENTRIES archives per entry period: a backlog settled
            # at once is paid back over a few periods, in full (the weight setter
            # bounds a task at that many caps), instead of queueing one per period
            # ahead of every later period's pay.
            entry = await self._entry(period, cp.period_of(now, genesis) + 1)
            state = {**state, "last_entry": entry, "pending": {
                "work_period": period, "entry_period": entry, "cap": self._cap,
                "ids": ids, "rewards": share, "tokens": new_tokens, "totals": totals,
                "tokens_by_hotkey": self._tokens_by_hotkey(batch),
                "period_tokens": earlier + new_tokens,
                "period_paid": already + paid, "period_price": uniform}}
            frozen = await self._frozen_weight()
            if frozen is not None:
                state["pending"]["token_weight"] = frozen
                if frozen["weight"] is not None:
                    tokens = state["pending"]["tokens_by_hotkey"]
                    state["pending"]["weighted_tokens_by_hotkey"] = {
                        hk: count * frozen["weight"] for hk, count in sorted(tokens.items())}
            if self._outstanding is not None:
                state["pending"]["pricing"] = "contract"
                debts = self._debts(batch)
                if debts:
                    state["pending"]["debts"] = debts
                snapshot = self._outstanding_now()
                if snapshot is not None:
                    debt_balance, observed_at = snapshot
                    state["pending"]["outstanding_debts"] = debt_balance
                    state["pending"]["outstanding_debts_observed_at"] = observed_at
            if self._collector_from is not None:
                state["pending"]["payout_rail"] = "collector" if period >= self._collector_from else "native"
            if self._max_price is not None:
                state["pending"].update(max_price=self._max_price, budget=budget)
            if input_price is not None:
                state["pending"].update(input_price=input_price, input_tokens=input_tokens,
                                        period_value=earlier_value + new_value)
            etag = await self._records.write_settlement(self._job_id, state, etag)
            last = await self._finish(state, etag)
            self.open_periods.pop(str(period), None)
            state, etag = await self._records.read_settlement(self._job_id)
        return last


def apply_max_price(wiring, entry) -> None:
    """The registry's price ceiling of ``entry``, applied to its wiring's
    settler when it changed (``wiring.price`` keeps it for the status)."""
    view = cp.price_view(entry.params)
    if not hasattr(wiring, "price"):
        # Wired with the entry it was read from: its settler holds that price.
        wiring.price = cp.price_view(getattr(getattr(wiring, "entry", None), "params", None))
    if view == wiring.price:
        return
    logger.info("corpus task %s max price %s -> %s alpha per million tokens", entry.task_id,
                (wiring.price or {}).get("max_price_alpha_per_mtoken"),
                (view or {}).get("max_price_alpha_per_mtoken"))
    wiring.price = view
    setter = getattr(wiring.settler, "set_max_price", None)
    if setter is not None:
        setter(cp.max_price(entry.params))
    input_setter = getattr(wiring.settler, "set_max_input_price", None)
    if input_setter is not None:
        input_setter(cp.max_input_price(entry.params))


__all__ = [
    "ADMISSION_SLACK_SECONDS",
    "apply_max_price",
    "CorpusPeriodSettler",
    "PERIOD_ARCHIVE_SCHEMA",
    "PERIOD_SETTLEMENT_SCHEMA",
    "oldest_of",
]
