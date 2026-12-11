"""Burning the collector's surplus: ``burn_alpha`` of what it holds beyond what it owes and keeps.

The collector receives the share of the miners' emission the weights do not
pay. While every order is on the native rail it owes nothing by transfer, and
what it holds beyond its operating reserve is surplus. Once orders are on the
collector rail, what it may still owe them comes first:

    kept    = for each collector-rail task, what it is owed in detail
              + what its work awaiting audit may owe + its periods to come
    surplus = stake at the finalized head - kept - in flight - reserve      (never below 0)
    burned  = min(surplus, cap - already burned that UTC day)

- ``owed``: every obligation of a collector-rail task, from the rail's first
  work period on (its archives read over the task's whole history), earned
  and not yet paid or in flight, at the larger of its ledger amount and the
  amount first reserved; and every obligation the journal holds as due whose
  archive the ledger no longer lists. A receipt splits it at the audit window
  (the last ``unsettled_days``): what the periods before it are owed, and
  what the window's are.
- ``unsettled``: what collector-rail work still awaiting its audit may owe.
  For each work period of the window with no archive yet, the most the
  period may ever pay: the task's period ceiling at its frozen rate (the
  settler pays a period at the cap the task holds when it settles, which a
  sized cap may raise up to the cap its order asked for). The collector
  receives that work's share every tempo, long before it settles; burning it
  would leave the obligations unfunded when they come.
- the periods to come (``rail_bounds``): each period after the clock's, up
  to the one ``ahead_days`` past it, at the most one of the task's periods
  of the window owed in its archives, paid or not (``recent_most``), never
  past its period ceiling; at that ceiling while none of its periods of the
  window has an archive. The tasks keep working while a burn is computed,
  moved and included.
- an ended order (``closed_rails``: the registry retired its task or set its
  cap to 0, or a closing document was written for it) works no more periods:
  it keeps no period to come. A closing or a corroborated corpus drain
  releases the audit reserve while its exact obligations stay owed.
  Otherwise the reserve keeps the audit window. A retired corpus order can
  still settle at its former cap, so the fallback also requires readable
  evidence that it drained.
- what is not kept: a late part of a period that has an archive already,
  and work awaiting audit for longer than ``unsettled_days``. A late part
  comes from an order's record no executor could audit: its period settles
  without it two periods after its receipt, and its verdict, whenever it
  comes, is paid in a later part, within what is left of the period's cap
  (no delay bounds it). Work awaiting audit past the window is escalated to
  a person by the pass. Either is paid from what the collector holds when
  it comes, and may wait a pass.
- ``in flight``: transfers and burns sent whose fate is not known.
- ``cap``: the most burned per UTC day, an owner setting, needed to execute.
  The day is the clock's when the burn is reserved, never a day given: a
  second run on the same day burns only what the cap has left.

``burn_alpha`` burns only the signer's own stake: the alpha miners received
on the collector's hotkey (their own positions) is never burned.

Nothing is burned when what is owed cannot be known: the registry could not
be read, a collector-rail archive could not be valued, a task the journal
paid is no longer on the rail, a collector-rail task has no cap or no frozen
rate (nothing bounds it), or the rails changed in the registry while the
balance was read.

The ceilings are what the registry declares when the burn is computed, and
no registry write raises a period's ceiling on the collector rail afterwards
(``task_registry.require_rail_ceiling_not_raised``): work awaiting audit, paid
at the cap the task holds when it settles, is never paid more than a burn kept
for it. An order declared afterwards is a new commitment: its periods are
funded by what the collector receives from then on, not by what was burned.

Who signs: the collector's coldkey, and no other key. ``burn_alpha`` burns the
signer's own stake, and a payer's ``Transfer`` proxy does not allow it
(runtime spec 497: only ``NonTransfer``, ``NonCritical`` and ``Any`` do). So a
burn is executed here only from a journal the collector's coldkey signs
itself. With a payer (``PayoutConfig.payer``), this module still computes the
surplus against the payer's journal, as a dry run; the burn of that amount is
then signed with the collector's coldkey, outside it.

The burn is one batch of the payer's journal (``payout.KIND_BURN``), with
the same care as a payout: the journal must be initialised and match the
collector's nonce on chain; every batch or burn of unknown fate is settled
first, and one still in its window holds every new send; the nonce, mortal
era and extrinsic hash are written before it is sent; the collector must
not be the subnet owner's; a dry run by default, and executing needs
``confirm_rao`` equal to the amount the dry run printed. A burn whose
``AlphaBurned`` event is missing or does not match is counted as burning
nothing and stops every send until a person settles it.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from reliquary.ledger.obligations import DUE, RAO_PER_ALPHA, ArchiveRef, Obligation, amount_rao, archive_parts, utc_day
from reliquary.ledger.payout import (
    BATCH_FINALIZED,
    KIND_BURN,
    MODE_DRY_RUN,
    MODE_EXECUTE,
    NEEDS_PERSON,
    Journal,
    PayoutChain,
    PayoutConfig,
    PayoutError,
    RailsChanged,
    Signer,
    _row_receipt,
    check_collector,
    check_journal,
    close_receipt,
    collector_rails,
    journal_mismatch,
    reconcile_burn,
    recover,
    send_batch,
    stake_after,
)
from reliquary.validator import corpus_periods as cp

logger = logging.getLogger(__name__)

SURPLUS_RECEIPT_SCHEMA = "reliquary/surplus-burn-receipt/v1"
# The audit window: how far back work awaiting its audit is held back from the burn (the pass escalates older
# work to a person), and the periods a task's recent pay is read from.
DEFAULT_UNSETTLED_DAYS = 7
# How far past the clock a collector-rail task's work periods to come are kept. A burn is computed, moved and
# included some time after the balance is read (a payer's proxy delays its transfer), and the tasks keep working
# meanwhile. An owner setting.
DEFAULT_AHEAD_DAYS = 2.0
# What a task's periods to come are each kept at: the most one of its periods of the audit window owed, or its
# period ceiling while none of them has an archive.
BASIS_RECENT = "recent"
BASIS_CEILING = "ceiling"
# Why nothing is burned on the word of a caller that read no registry (``run_burn``'s default).
REGISTRY_NOT_READ = "the registry was not read: the collector rails, their ceilings and their rates are not known"
# An execution burns as of the clock: an instant further from it is refused.
CLOCK_SLACK_SECONDS = 300.0


def owed_by_period(obligations: Iterable[Obligation], journal: Journal,
                   collector_tasks: Mapping[str, int] | Sequence[str], now: float) -> dict[tuple[str, int], int]:
    """What the collector still owes each (task, work period) of collector-rail work
    (in-flight transfers count apart, in ``in_flight_rao``)."""
    rails = collector_rails(collector_tasks)
    obligations = list(obligations)
    mine = [o for o in obligations if o.task_id in rails and o.work_period >= rails[o.task_id]
            and o.earned_at <= now]
    rows = journal.rows(o.obligation_id for o in mine)
    owed: dict[tuple[str, int], int] = defaultdict(int)
    for obligation in mine:
        row = rows.get(obligation.obligation_id)
        at = (str(obligation.task_id), int(obligation.work_period))
        if row is None:
            owed[at] += obligation.amount_rao
        elif row["state"] == DUE:
            owed[at] += max(obligation.amount_rao, int(row["amount_rao"]))
    listed = {o.obligation_id for o in obligations}
    for oid, row in journal.due_rows().items():
        if oid not in listed:
            owed[(str(row["task_id"]), int(row["work_period"]))] += int(row["amount_rao"])
    return dict(owed)


def owed_by_task(obligations: Iterable[Obligation], journal: Journal,
                 collector_tasks: Mapping[str, int] | Sequence[str], now: float) -> dict[str, int]:
    """``owed_by_period``, by task."""
    owed: dict[str, int] = defaultdict(int)
    for (task, _), rao in owed_by_period(obligations, journal, collector_tasks, now).items():
        owed[task] += rao
    return dict(owed)


def owed_rao(obligations: Iterable[Obligation], journal: Journal, collector_tasks: Mapping[str, int] | Sequence[str],
             now: float) -> int:
    """``owed_by_task``, over every task."""
    return sum(owed_by_task(obligations, journal, collector_tasks, now).values())


def window_from(now: float, days: float = DEFAULT_UNSETTLED_DAYS) -> int:
    """The first work period of the audit window: the one ``days`` before ``now``."""
    return cp.period_of(float(now) - float(days) * 86_400)


def unsettled_by_task(collector_tasks: Mapping[str, int], settled: Iterable[tuple[str, int]], *,
                      period_ceilings: Mapping[str, float], rates: Mapping[str, float], now: float,
                      days: float = DEFAULT_UNSETTLED_DAYS,
                      closed: Mapping[str, Closed] | None = None) -> tuple[dict[str, int], list[str]]:
    """(What each task's collector-rail work awaiting its audit may still owe,
    the tasks it cannot be bounded for): for each task, each work period from
    the rail's first, over the last ``days`` up to the current one, with no
    settled archive, at the most the period may ever pay (the task's period
    ceiling, ``sources.RegistryView``) at its frozen rate. An ended order
    whose last audited period is older than ``days`` (``closed``) has nothing
    awaiting audit."""
    have = {(str(task), int(work)) for task, work in settled}
    current = cp.period_of(now)
    first = window_from(now, days)
    held: dict[str, int] = {}
    unbounded = []
    for task, start in sorted(collector_tasks.items()):
        if (closed or {}).get(task) is not None and closed[task].released:
            continue
        ceiling, rate = period_ceilings.get(task), rates.get(task)
        open_periods = [w for w in range(max(int(start), first), current + 1) if (task, w) not in have]
        if not open_periods:
            continue
        if ceiling is None or rate is None:
            unbounded.append(task)
            continue
        held[task] = len(open_periods) * amount_rao(ceiling, rate)
    return held, unbounded


def unsettled_rao(collector_tasks: Mapping[str, int], settled: Iterable[tuple[str, int]], *,
                  period_ceilings: Mapping[str, float], rates: Mapping[str, float], now: float,
                  days: float = DEFAULT_UNSETTLED_DAYS, closed: Mapping[str, Closed] | None = None
                  ) -> tuple[int, list[str]]:
    """``unsettled_by_task``, over every task."""
    held, unbounded = unsettled_by_task(collector_tasks, settled, period_ceilings=period_ceilings, rates=rates,
                                        now=now, days=days, closed=closed)
    return sum(held.values()), unbounded


def recent_most(obligations: Iterable[Obligation], collector_tasks: Mapping[str, int] | Sequence[str], *,
                now: float, days: float = DEFAULT_UNSETTLED_DAYS) -> dict[str, int]:
    """Each collector-rail task -> the most one of its work periods of the audit window (the last ``days``, from
    the rail's first, up to the current one) owes in the archives settled by ``now``, every part and hotkey
    together, paid or not. A task none of whose periods of the window has an archive is left out."""
    rails = collector_rails(collector_tasks)
    first, current = window_from(now, days), cp.period_of(now)
    totals: dict[tuple[str, int], int] = defaultdict(int)
    for obligation in obligations:
        task, work = str(obligation.task_id), int(obligation.work_period)
        if task in rails and max(rails[task], first) <= work <= current and obligation.earned_at <= now:
            totals[(task, work)] += int(obligation.amount_rao)
    most: dict[str, int] = {}
    for (task, _), rao in totals.items():
        most[task] = max(most.get(task, 0), rao)
    return most


@dataclass(frozen=True, slots=True)
class RailBound:
    """What a collector-rail task keeps for its work periods to come: ``first``
    to ``last`` (``last`` below ``first``: none), ``per_period_rao`` each,
    read from ``basis`` (``BASIS_RECENT``: the most one of its periods of the
    audit window owed; ``BASIS_CEILING``: its period ceiling). ``window_from``:
    the audit window's first period, where its owed detail is split (None: not
    split). ``ended``: the task's order ended (``closed_rails``): no period to
    come."""

    first: int
    last: int
    per_period_rao: int
    ended: bool = False
    window_from: int | None = None
    basis: str = BASIS_CEILING


@dataclass(frozen=True, slots=True)
class Closed:
    """An ended collector-rail order (``closed_rails``): ``last``, its last
    audited work period (the period before its rail's first when no archive
    was settled); ``released``, whether it keeps only the obligations in detail."""

    last: int
    released: bool


def closed_rails(collector_tasks: Mapping[str, int] | Sequence[str], *, ended: Iterable[str],
                 settled: Iterable[tuple[str, int]], now: float, days: float = DEFAULT_UNSETTLED_DAYS,
                 undrained: Iterable[str] = (), drained: Iterable[str] = ()) -> dict[str, Closed]:
    """Each collector-rail task of ``ended`` (its order ended: retired or its cap set to 0 in the registry, or a
    closing document written for it) -> its ``Closed``. ``settled``: the (task, work period) of every archive
    settled by ``now``. ``undrained``: tasks whose order was retired and whose job's public status does not
    read drained (``sources.job_drained``): the validator still drains the job at the cap it held when it was
    retired, so it is never released, however long ago its last audited period. A task not on the rail is left
    out, and so is every other task: an order that is still open keeps its periods to come."""
    if isinstance(days, bool) or not math.isfinite(days) or days < 0:
        raise PayoutError(f"the days an ended order is kept are a number >= 0, got {days!r}")
    rails = collector_rails(collector_tasks)
    audited: dict[str, int] = {}
    for task, work in settled:
        task = str(task)
        if task in rails and int(work) >= rails[task]:
            audited[task] = max(audited.get(task, int(work)), int(work))
    draining = {str(task) for task in undrained}
    proven = set(drained)
    out = {}
    for task in sorted({str(task) for task in ended} & set(rails)):
        last = audited.get(task, rails[task] - 1)
        released = task in proven or (task not in draining
                                      and now >= cp.period_end(last) + float(days) * 86_400)
        out[task] = Closed(last=last, released=released)
    return out


async def drain_evidence(archives, view, rails: Mapping[str, int], *, now: float, api: str | None = None):
    """Read completion evidence before listing the archives that it certifies."""
    from reliquary.ledger import sources

    closings = await archives.closings(rails, as_of=now)
    retired = {} if view is None else view.retired_jobs
    limit = asyncio.Semaphore(8)

    async def read(task, job):
        async with limit:
            return task, await asyncio.to_thread(sources.job_drain, api or sources.DEFAULT_API, job)

    jobs = dict(await asyncio.gather(*(read(task, job) for task, job in retired.items()
                                       if task in rails and task not in closings.found)))
    return closings, jobs


def proven_drains(refs: Iterable[ArchiveRef], closings: Mapping, jobs: Mapping, *, now: float) -> set[str]:
    """A closing follows archive publication in both settlers. The corpus status also gives the number
    of verdicts marked settled, which the archive's verdict counts must account for."""
    late: set[str] = set()
    verdicts: dict[str, int] = defaultdict(int)
    refs = list(refs)
    for ref in refs:
        task = ref.task_id
        closing = closings.get(task)
        cutoff = now if closing is None else closing.closed_at
        if ref.settled_at is not None and ref.settled_at > cutoff:
            late.add(task)
    for ref, _ in archive_parts(refs):
        count = ref.document.get("verdicts")
        if type(count) is int and count >= 0:
            verdicts[ref.task_id] += count
    counted = {task for task, (drained, _, count) in jobs.items()
               if drained and count is not None and verdicts[task] >= count}
    return (set(closings) | counted) - late


def reserve_terms(rails: Mapping[str, int], view, obligations: Iterable[Obligation], *,
                  settled: Iterable[tuple[str, int]], closings: Iterable[str], jobs: Mapping, drained: Iterable[str],
                  now: float, unsettled_days: float = DEFAULT_UNSETTLED_DAYS,
                  ahead_days: float = DEFAULT_AHEAD_DAYS) -> tuple[dict, dict, list[str], dict]:
    """Work awaiting audit and periods to come, by collector-rail task."""
    ended = set(closings) | set(() if view is None else view.ended_tasks)
    closed = closed_rails(rails, ended=ended, settled=settled, now=now, days=unsettled_days, drained=drained,
                          undrained=[task for task, (done, _, _) in jobs.items() if not done])
    rates = {} if view is None else {task: max(c.miner_alpha_per_period for c in found)
                                    for task, found in view.ceilings.items() if found}
    ceilings = {} if view is None else view.period_ceilings
    unsettled, unbounded = unsettled_by_task(rails, settled, period_ceilings=ceilings, rates=rates,
                                             now=now, days=unsettled_days, closed=closed)
    bounds, boundless = rail_bounds(rails, period_ceilings=ceilings, rates=rates, now=now, ahead_days=ahead_days,
                                   days=unsettled_days, recent=recent_most(obligations, rails, now=now,
                                                                          days=unsettled_days), closed=closed)
    return unsettled, bounds, sorted(set(unbounded) | set(boundless)), closed


def reserve_again(rails: Mapping[str, int], before, after, obligations: Iterable[Obligation],
                  unsettled: Mapping[str, int], bounds: Mapping[str, RailBound], *,
                  settled: Iterable[tuple[str, int]], closings: Iterable[str], jobs: Mapping, drained: Iterable[str],
                  now: float, unsettled_days: float = DEFAULT_UNSETTLED_DAYS,
                  ahead_days: float = DEFAULT_AHEAD_DAYS) -> tuple[dict, dict]:
    """``unsettled`` and ``bounds`` (``reserve_terms`` with ``before``, the registry as first read) once the registry
    is read again, after the balance (``after``). Task by task, the terms of the read that keeps more: an order
    whose cap was sized again, or that ended in between, keeps the larger of its two reserves, and one declared in
    between enters with its own. Raises ``RailsChanged`` for one that cannot be bounded. What the work already
    archived is owed is not looked at here (``sources.terms_changed``)."""
    declared = collector_rails(after.collector_from)
    # The archives of a task declared since were not listed: every period of it is kept at its ceiling, over the
    # audit window alone.
    early = sorted(task for task in set(declared) - set(rails) if declared[task] < window_from(now, unsettled_days))
    if early:
        raise RailsChanged(f"task {early[0]} was declared with work periods before the audit window")
    # No status was read for a job retired since: it is not known to have drained.
    unread = set(after.retired_jobs) - set(before.retired_jobs) - set(closings)
    latest, latest_bounds, unbounded, _ = reserve_terms(
        {**rails, **declared}, after, obligations, settled=settled, closings=closings,
        jobs={**jobs, **{task: (False, "retired since the registry was first read", None) for task in unread}},
        drained=drained, now=now, unsettled_days=unsettled_days, ahead_days=ahead_days)
    if unbounded:
        raise RailsChanged(f"nothing bounds what task {unbounded[0]} may still be owed")
    was, then = _reserved(unsettled, bounds), _reserved(latest, latest_bounds)
    more = {task for task, rao in then.items() if task not in was or rao > was[task]}
    return ({**{task: rao for task, rao in unsettled.items() if task not in more},
             **{task: rao for task, rao in latest.items() if task in more}},
            {**bounds, **{task: latest_bounds[task] for task in more}})


def _reserved(unsettled: Mapping[str, int], bounds: Mapping[str, RailBound]) -> dict[str, int]:
    """What each task keeps for work no archive shows: its periods awaiting audit, and those to come."""
    return {task: int(unsettled.get(task, 0)) + left["ahead_rao"] for task, left in bound_left(bounds).items()}


def rail_bounds(collector_tasks: Mapping[str, int] | Sequence[str], *, period_ceilings: Mapping[str, float],
                rates: Mapping[str, float], now: float, ahead_days: float = DEFAULT_AHEAD_DAYS,
                days: float = DEFAULT_UNSETTLED_DAYS, recent: Mapping[str, int] | None = None,
                closed: Mapping[str, Closed] | None = None) -> tuple[dict[str, RailBound], list[str]]:
    """(Each collector-rail task's ``RailBound``, the tasks nothing bounds):
    its work periods to come, from the one after ``now``'s (or the rail's
    first, if later) to the one ``ahead_days`` past ``now``, each at
    ``recent[task]`` (``recent_most``: the most one of its periods of the
    audit window owed), never past its period ceiling
    (``sources.RegistryView``) at its frozen rate; at that ceiling for a task
    ``recent`` leaves out. A task with no cap or no frozen rate has no bound.
    An ended order (``closed``) has no period to come.

    The ledger holds the shares of a period's archives to the pay ceiling
    exactly, and an obligation is its share at the rate, rounded down: a
    period never owes past the ceiling at the rate. One rao a period is kept
    above it all the same, so that the ceiling never rests on a rounding."""
    for name, value in (("the days kept ahead", ahead_days), ("the days of the audit window", days)):
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise PayoutError(f"{name} are a number >= 0, got {value!r}")
    after, window = cp.period_of(now) + 1, window_from(now, days)
    last = cp.period_of(float(now) + float(ahead_days) * 86_400)
    bounds: dict[str, RailBound] = {}
    unbounded = []
    for task, start in sorted(collector_rails(collector_tasks).items()):
        ceiling, rate = period_ceilings.get(task), rates.get(task)
        if ceiling is None or rate is None:
            unbounded.append(task)
            continue
        most = amount_rao(ceiling, rate) + 1
        seen = (recent or {}).get(task)
        per, basis = (most, BASIS_CEILING) if seen is None else (min(int(seen), most), BASIS_RECENT)
        first = max(after, int(start))
        ended = task in (closed or {})
        bounds[task] = RailBound(first=first, last=first - 1 if ended else last, per_period_rao=per, ended=ended,
                                 window_from=max(window, int(start)), basis=basis)
    return bounds, unbounded


def bound_left(bounds: Mapping[str, RailBound]) -> dict[str, dict]:
    """What each task keeps for its periods to come: each of them at ``per_period_rao``."""
    left: dict[str, dict] = {}
    for task, bound in sorted(bounds.items()):
        periods = max(0, bound.last - bound.first + 1)
        left[task] = {"window_from_period": bound.window_from, "ahead_first_period": bound.first,
                      "ahead_last_period": bound.last, "ahead_periods": periods,
                      "ahead_per_period_rao": bound.per_period_rao, "ahead_basis": bound.basis,
                      "ahead_rao": periods * bound.per_period_rao, "ended": bound.ended}
    return left


def kept(obligations: Iterable[Obligation], journal: Journal, collector_tasks: Mapping[str, int] | Sequence[str],
         now: float, *, unsettled: int | Mapping[str, int] = 0,
         bounds: Mapping[str, RailBound] | None = None) -> dict:
    """What the collector keeps for its collector-rail tasks, read from the journal as it stands:
    ``{"kept_rao", "kept_by_task", "owed_rao", "unsettled_rao", "ahead_rao"}``. Task by task, three terms
    added: what it is owed in detail for the periods before its audit window (``RailBound.window_from``),
    what its window keeps (owed in detail + what its work awaiting audit may owe), and its periods to come
    (``bound_left``). ``unsettled``: by task (``unsettled_by_task``), or one amount no task is named for,
    kept on top of every task. What is in flight counts apart (``Journal.in_flight_rao``)."""
    rails = collector_rails(collector_tasks)
    owed = owed_by_period(list(obligations), journal, rails, now)
    awaiting = {str(task): int(rao) for task, rao in unsettled.items()} if isinstance(unsettled, Mapping) else {}
    apart = 0 if isinstance(unsettled, Mapping) else int(unsettled)
    bounds = dict(bounds or {})
    ahead = bound_left(bounds)
    by_task = {}
    for task in sorted({task for task, _ in owed} | set(awaiting) | set(ahead)):
        start = bounds[task].window_from if task in bounds else None
        mine = [(work, rao) for (owed_task, work), rao in owed.items() if owed_task == task]
        before = sum(rao for work, rao in mine if start is not None and work < start)
        entry = dict(ahead.get(task) or {"window_from_period": None, "ahead_rao": 0})
        entry.update({"owed_rao": sum(rao for _, rao in mine), "owed_before_window_rao": before,
                      "unsettled_rao": awaiting.get(task, 0)})
        entry["window_owed_rao"] = entry["owed_rao"] - before
        entry["window_rao"] = entry["window_owed_rao"] + entry["unsettled_rao"]
        entry["kept_rao"] = before + entry["window_rao"] + entry["ahead_rao"]
        by_task[task] = entry
    return {"kept_rao": apart + sum(entry["kept_rao"] for entry in by_task.values()), "kept_by_task": by_task,
            "owed_rao": sum(entry["owed_rao"] for entry in by_task.values()),
            "unsettled_rao": apart + sum(awaiting.values()),
            "ahead_rao": sum(entry["ahead_rao"] for entry in by_task.values())}


async def run_burn(obligations: Iterable[Obligation], *, journal: Journal, chain: PayoutChain, config: PayoutConfig,
                   collector_tasks: Mapping[str, int] | Sequence[str], now: float, cap_rao: int,
                   unsettled: int | Mapping[str, int] = 0, bounds: Mapping[str, RailBound] | None = None,
                   cannot_know: Sequence[str] = (REGISTRY_NOT_READ,), execute: bool = False,
                   reread: Callable[[], Awaitable[tuple[Mapping, Mapping]]] | None = None,
                   signer: Signer | None = None, confirm_rao: int | None = None, wait_seconds: float = 600.0,
                   poll_seconds: float = 12.0, clock=time.time, sleep=asyncio.sleep) -> dict:
    """One surplus burn: settle what is unknown, check the journal and the
    collector, compute the surplus, and (``execute``, with ``confirm_rao``
    naming the amount) burn up to what ``cap_rao`` has left of the clock's UTC
    day. ``unsettled``: what work awaiting its audit may owe, by task
    (``unsettled_by_task``); an amount no task is named for is kept on top
    of every task. ``bounds``: each collector-rail task's ``RailBound``
    (``rail_bounds``); a task on the rail without one stops the burn.
    ``cannot_know``: why what is owed is not known (each stops the burn).
    ``reread``: asked once the finalized balance is read: ``unsettled`` and
    ``bounds`` as the registry then reads (``reserve_again``); it raises
    ``RailsChanged`` when they cannot be given. A dry run asks it too: with a
    payer, the amount it prints is the one the collector's coldkey signs.
    Returns the receipt. A dry run works on a snapshot of the journal: the
    file is never written and nothing is signed."""
    if isinstance(cap_rao, bool) or not isinstance(cap_rao, int) or cap_rao < 0:
        raise PayoutError(f"the cap must be a whole number of rao >= 0, got {cap_rao!r}")
    if execute:
        if config.payer is not None or journal.payer() is not None:
            raise PayoutError("a burn is signed by the collector's coldkey: a payer's Transfer proxy cannot burn. "
                              "With a payer, run a dry run for the amount, and sign burn_alpha of it with the "
                              "collector's coldkey")
        if not cannot_know and (signer is None or signer.coldkey != config.collector_coldkey
                                or getattr(signer, "account", signer.coldkey) != config.collector_coldkey):
            raise PayoutError("burning needs the collector's signer")
        if journal.read_only:
            raise PayoutError("burning needs the journal open for writing")
        if abs(float(now) - clock()) > CLOCK_SLACK_SECONDS:
            raise PayoutError("an execution burns as of the clock's time, not another")
        return await _burn(obligations, journal=journal, chain=chain, config=config, collector_tasks=collector_tasks,
                           now=now, cap_rao=cap_rao, unsettled=unsettled, bounds=bounds, cannot_know=cannot_know,
                           execute=True, reread=reread, signer=signer, confirm_rao=confirm_rao,
                           wait_seconds=wait_seconds, poll_seconds=poll_seconds, clock=clock, sleep=sleep)
    snapshot = journal if journal.read_only else journal.snapshot()
    try:
        return await _burn(obligations, journal=snapshot, chain=chain, config=config, collector_tasks=collector_tasks,
                           now=now, cap_rao=cap_rao, unsettled=unsettled, bounds=bounds, cannot_know=cannot_know,
                           execute=False, reread=reread, signer=None, confirm_rao=confirm_rao,
                           wait_seconds=wait_seconds, poll_seconds=poll_seconds, clock=clock, sleep=sleep)
    finally:
        if snapshot is not journal:
            snapshot.close()


async def _burn(obligations, *, journal: Journal, chain: PayoutChain, config: PayoutConfig, collector_tasks, now: float,
                cap_rao: int, unsettled, bounds, cannot_know: Sequence[str], reread, execute: bool,
                signer: Signer | None, confirm_rao: int | None, wait_seconds: float, poll_seconds: float, clock,
                sleep) -> dict:
    rails = collector_rails(collector_tasks)
    # An execution's day is the clock's (``run_burn`` holds ``now`` to it); a dry run may preview another.
    day: date = utc_day(clock()) if execute else utc_day(now)
    receipt: dict = {"schema": SURPLUS_RECEIPT_SCHEMA, "mode": MODE_EXECUTE if execute else MODE_DRY_RUN,
                     "pass_day": day.isoformat(), "as_of": float(now), **config.to_dict(), "cap_rao": cap_rao,
                     "confirmed_rao": confirm_rao, "collector_rails": rails,
                     "unreported": [_row_receipt(b) for b in journal.unreported()], "recovered": [], "batches": [],
                     "stopped": None}
    pending, unreadable = await recover(journal, chain, config, receipt, execute=execute)
    head, expected = await check_journal(journal, chain, config, receipt, pending=pending, unreadable=unreadable)
    await check_collector(chain, config, receipt, head)
    stake = await chain.collector_stake_rao(head)
    # The registry is read again after the finalized balance being considered: an order declared between the
    # two reads is kept for, as the others are.
    if reread is not None and not cannot_know:
        try:
            unsettled, bounds = await reread()
        except RailsChanged as exc:
            cannot_know = (str(exc),)
    bounds = dict(bounds or {})
    cannot_know = [*cannot_know, *(f"nothing bounds what collector-rail task {task} may still be owed"
                                   for task in sorted(set(rails) - set(bounds)))]
    for why in cannot_know:
        if receipt["stopped"] is None:
            receipt["stopped"] = f"what the collector owes cannot be known: {why}. Nothing is burned"
    in_flight = journal.in_flight_rao()
    # Read after the recovery above: a batch it has just settled counts as paid.
    held = kept(obligations, journal, rails, now, unsettled=unsettled, bounds=bounds)
    # Without a liability bound the entire balance must be retained.
    surplus = 0 if cannot_know else max(0, stake - held["kept_rao"] - in_flight - config.reserve_rao)
    today = journal.burned_on(day)
    amount = min(surplus, max(0, cap_rao - today))
    receipt.update({"finalized_block": head, "collector_stake_rao": stake, **held, "in_flight_rao": in_flight,
                    "surplus_rao": surplus, "burned_today_rao": today, "planned_rao": amount,
                    "planned_alpha": amount / RAO_PER_ALPHA})
    if receipt["stopped"] is not None or not execute or amount <= 0:
        return close_receipt(receipt)
    if confirm_rao != amount:
        receipt["stopped"] = (f"this burn would destroy {amount} rao ({amount / RAO_PER_ALPHA:.9f} alpha): confirm "
                              f"that exact amount with --confirm-rao {amount}")
        return close_receipt(receipt)
    tip = await chain.finalized_block()
    nonce = await chain.payer_nonce(tip)
    if nonce != expected:
        receipt["stopped"] = (f"the collector's nonce is {nonce} at block {tip}; this journal expects {expected}: "
                              "another extrinsic was signed with the collector's key. Nothing is burned")
        return close_receipt(receipt)
    batch_id = f"burn-{day.isoformat()}-{uuid.uuid4().hex[:12]}"
    journal.reserve_burn(batch_id, day, amount)
    signed = await signer.sign_burn(amount, nonce=nonce, era_block=config.birth_block(tip),
                                    era_period=config.era_period)
    entry, known = await send_batch(journal, chain, config, batch_id, signed, wait_seconds=wait_seconds,
                                    poll_seconds=poll_seconds, clock=clock, sleep=sleep)
    receipt["batches"].append(entry)
    if not known:
        receipt["stopped"] = f"burn {batch_id} {entry['detail']}"
    elif entry["state"] in NEEDS_PERSON:
        receipt["stopped"] = entry["detail"]
    elif entry.get("refused_by_pool"):
        receipt["stopped"] = f"burn {batch_id} was {entry['detail']}: nothing was burned"
    return close_receipt(receipt, await stake_after(chain))


async def record_burn(*, journal: Journal, chain: PayoutChain, config: PayoutConfig, extrinsic_hash: str, block: int,
                      now: float, execute: bool = False) -> dict:
    """Enter in the journal a burn the collector's coldkey signed outside it,
    so that it has a receipt and counts against its day's cap: the case of a
    payer, whose journal cannot burn.

    The burn is read on the chain, never taken on a word: the extrinsic of
    this hash in finalized block ``block`` must have succeeded with exactly
    one ``AlphaBurned`` of the collector's coldkey, on its hotkey and subnet,
    and no other event of the subnet pallet: an extrinsic that burned and
    also moved stake is not a burn alone, and is refused. What is recorded
    is the amount that event shows, under the UTC day of the block, with who
    signed the extrinsic and the call it carried (a delegate of the coldkey
    may have: the receipt says so). Nothing is signed. A dry run by default:
    it reads and writes nothing. Returns the receipt."""
    receipt: dict = {"schema": SURPLUS_RECEIPT_SCHEMA, "mode": MODE_EXECUTE if execute else MODE_DRY_RUN,
                     "as_of": float(now), **config.to_dict(), "recorded_extrinsic": str(extrinsic_hash).lower(),
                     "recorded_block": int(block), "unreported": [_row_receipt(b) for b in journal.unreported()],
                     "recovered": [], "batches": [], "stopped": None, "pass_day": utc_day(now).isoformat()}

    def stop(why: str) -> dict:
        receipt["stopped"] = f"{why}. Nothing is recorded"
        return close_receipt(receipt)

    if execute and journal.read_only:
        raise PayoutError("recording a burn needs the journal open for writing")
    if not journal.meta():
        return stop("the journal is not initialised")
    mismatch = journal_mismatch(journal, config)
    if mismatch is not None:
        return stop(mismatch)
    if str(extrinsic_hash).lower() in journal.known_hashes():
        return stop(f"extrinsic {extrinsic_hash} is in the journal already")
    head = await chain.finalized_block()
    receipt["finalized_block"] = head
    if int(block) > head:
        return stop(f"block {block} is not final yet (finalized block {head})")
    found = await chain.find_extrinsic(str(extrinsic_hash), int(block), int(block))
    if found is None:
        return stop(f"block {block} does not hold extrinsic {extrinsic_hash}")
    if found.success is not True:
        return stop(f"the extrinsic did not succeed in block {block}: {found.error or 'its outcome is unreadable'}")
    others = sorted({f"{e.get('module')}.{e.get('event')}" for e in found.events
                     if e.get("module") == "SubtensorModule" and e.get("event") != "AlphaBurned"})
    if others:
        return stop(f"the extrinsic did more than burn: it also shows {', '.join(others)}. A burn is recorded only "
                    "when it is the one thing its extrinsic did on the subnet")
    origin = await chain.extrinsic_origin(str(extrinsic_hash), int(block))
    if origin is None or not origin.get("signer") or not origin.get("call"):
        return stop(f"the signer and the call of extrinsic {extrinsic_hash} could not be read in block {block}")
    burned = [e for e in found.events if e.get("module") == "SubtensorModule" and e.get("event") == "AlphaBurned"]
    amounts = []
    for event in burned:
        attributes = event.get("attributes")
        fields = ([attributes.get(n) for n in ("coldkey", "hotkey", "amount", "netuid")]
                  if isinstance(attributes, Mapping) else list(attributes or [])[:4])
        try:
            amounts.append(int(fields[2]))
        except (IndexError, TypeError, ValueError):
            return stop(f"an AlphaBurned event could not be read: {attributes!r}")
    if len(amounts) != 1 or amounts[0] <= 0:
        return stop(f"the extrinsic shows {len(amounts)} AlphaBurned event(s) of a positive amount, one expected")
    ok, why = reconcile_burn({"burn_rao": amounts[0]}, found, collector_coldkey=config.collector_coldkey,
                             collector_hotkey=config.collector_hotkey, netuid=config.netuid)
    if not ok:
        return stop(why)
    day = utc_day(await chain.block_time(int(block)))
    batch_id = f"burn-{day.isoformat()}-recorded-{str(extrinsic_hash).lower()[2:14]}"
    whose = ("the collector's coldkey" if origin["signer"] == config.collector_coldkey
             else "not the collector's coldkey: a delegate of it")
    detail = (f"recorded from block {found.block_number}: {origin['call']} signed by {origin['signer']} ({whose}), "
              f"outside this journal; {why}")
    entry = {"batch_id": batch_id, "kind": KIND_BURN, "burn_rao": amounts[0], "state": BATCH_FINALIZED, "nonce": None,
             "payer": None, "stage": None, "extrinsic_hash": str(extrinsic_hash).lower(), "era_block": None,
             "era_period": None, "block_number": found.block_number, "block_hash": found.block_hash,
             "fee_tao_rao": found.fee_rao, "events": list(found.events), "announcement": None, "transfers": [],
             "signed_by": origin["signer"], "call": origin["call"],
             "detail": detail if execute else f"(would record) {detail}"}
    receipt.update({"pass_day": day.isoformat(), "burned_today_rao": journal.burned_on(day) + amounts[0]})
    if execute:
        journal.record_burn(batch_id, day, found, extrinsic_hash=str(extrinsic_hash), burned_rao=amounts[0],
                            detail=detail)
    receipt["batches"].append(entry)
    return close_receipt(receipt)


__all__ = ["DEFAULT_AHEAD_DAYS", "DEFAULT_UNSETTLED_DAYS", "REGISTRY_NOT_READ",
           "SURPLUS_RECEIPT_SCHEMA", "BASIS_CEILING", "BASIS_RECENT", "Closed", "RailBound", "bound_left",
           "closed_rails", "kept", "owed_by_period", "owed_by_task", "owed_rao", "rail_bounds", "recent_most",
           "record_burn", "reserve_again", "run_burn", "unsettled_by_task", "unsettled_rao", "window_from"]
