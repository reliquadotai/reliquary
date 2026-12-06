"""Burning the collector's surplus: ``burn_alpha`` of what it holds beyond what it owes and keeps.

The collector receives the share of the miners' emission the weights do not
pay. While every order is on the native rail it owes nothing by transfer, and
what it holds beyond its operating reserve is surplus. Once orders are on the
collector rail, what it may still owe them comes first:

    kept    = for each collector-rail task, the larger of what it is owed in
              detail (owed + unsettled) and the bound of its work periods
    surplus = stake at the finalized head - kept - in flight - reserve      (never below 0)
    burned  = min(surplus, cap - already burned that UTC day)

- ``owed``: every obligation of a collector-rail task, from the rail's first
  work period on (its archives read over the task's whole history), earned
  and not yet paid or in flight, at the larger of its ledger amount and the
  amount first reserved; and every obligation the journal holds as due whose
  archive the ledger no longer lists.
- ``unsettled``: what collector-rail work still awaiting its audit may owe.
  For each work period of the last ``unsettled_days`` with no archive yet,
  the most the period may pay: the task's pay ceiling at its frozen rate.
  The collector receives that work's share every tempo, long before it
  settles; burning it would leave the obligations unfunded when they come.
- the bound of a task's work periods (``rail_bounds``): every period from
  the rail's first to the one ``ahead_days`` past the clock, at the most a
  period may ever pay (the task's period ceiling at its frozen rate: the
  ledger holds every part of a period's archives to it), less what the
  journal shows paid and reconciled for that period. No archive enters it,
  so it holds what the detail cannot see: a late part of a period that has
  an archive already, and a period whose audit is older than
  ``unsettled_days``. It goes down only when a payment is reconciled on the
  chain, period by period: a period paid past its ceiling gives no credit to
  another, and a task's bound gives none to another task.
- an ended order (``closed_rails``: the registry retired its task or set its
  cap to 0, or a closing document was written for it) works no more periods:
  its bound stops at its last audited work period, the latest an archive was
  settled for, and its work awaiting audit is counted up to the clock as
  before. Once ``unsettled_days`` have passed since the end of that period
  with no later archive, its bound is released and nothing of it awaits
  audit: it keeps what it is owed in detail, nothing more. An archive that
  comes later moves its last period, and the bound with it.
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

The bound is what the registry declares when the burn is computed, and no
registry write raises a period's ceiling on the collector rail afterwards
(``task_registry.require_rail_ceiling_not_raised``): a late part of a period,
paid at the cap the task holds when it settles, is never paid more than a burn
kept for it. An order declared afterwards is a new commitment: its periods are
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

from reliquary.ledger.obligations import DUE, RAO_PER_ALPHA, RECONCILED, Obligation, amount_rao, utc_day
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
# How far back work awaiting its audit is held back from the burn (the ledger escalates older work to a person).
DEFAULT_UNSETTLED_DAYS = 7
# How far past the clock a collector-rail task's work periods are kept. A burn is computed, confirmed and
# included some time after the balance is read (with a payer, a person signs it with the collector's
# coldkey), and the tasks keep working meanwhile. An owner setting.
DEFAULT_AHEAD_DAYS = 2.0
# Why nothing is burned on the word of a caller that read no registry (``run_burn``'s default).
REGISTRY_NOT_READ = "the registry was not read: the collector rails, their ceilings and their rates are not known"
RAILS_CHANGED = ("the collector rails, their first periods, their ceilings or their rates changed in the "
                 "registry while the balance was read")
# An execution burns as of the clock: an instant further from it is refused.
CLOCK_SLACK_SECONDS = 300.0


def owed_by_task(obligations: Iterable[Obligation], journal: Journal,
                 collector_tasks: Mapping[str, int] | Sequence[str], now: float) -> dict[str, int]:
    """What the collector still owes each task's collector-rail work
    (in-flight transfers count apart, in ``in_flight_rao``)."""
    rails = collector_rails(collector_tasks)
    obligations = list(obligations)
    mine = [o for o in obligations if o.task_id in rails and o.work_period >= rails[o.task_id]
            and o.earned_at <= now]
    rows = journal.rows(o.obligation_id for o in mine)
    owed: dict[str, int] = defaultdict(int)
    for obligation in mine:
        row = rows.get(obligation.obligation_id)
        if row is None:
            owed[str(obligation.task_id)] += obligation.amount_rao
        elif row["state"] == DUE:
            owed[str(obligation.task_id)] += max(obligation.amount_rao, int(row["amount_rao"]))
    listed = {o.obligation_id for o in obligations}
    for oid, row in journal.due_rows().items():
        if oid not in listed:
            owed[str(row["task_id"])] += int(row["amount_rao"])
    return dict(owed)


def owed_rao(obligations: Iterable[Obligation], journal: Journal, collector_tasks: Mapping[str, int] | Sequence[str],
             now: float) -> int:
    """``owed_by_task``, over every task."""
    return sum(owed_by_task(obligations, journal, collector_tasks, now).values())


def unsettled_by_task(collector_tasks: Mapping[str, int], settled: Iterable[tuple[str, int]], *,
                      pay_ceilings: Mapping[str, float], rates: Mapping[str, float], now: float,
                      days: float = DEFAULT_UNSETTLED_DAYS,
                      closed: Mapping[str, Closed] | None = None) -> tuple[dict[str, int], list[str]]:
    """(What each task's collector-rail work awaiting its audit may still owe,
    the tasks it cannot be bounded for): for each task, each work period from
    the rail's first, over the last ``days`` up to the current one, with no
    settled archive, at the task's pay ceiling and frozen rate. An ended order
    whose bound is released (``closed``) has nothing awaiting audit."""
    have = {(str(task), int(work)) for task, work in settled}
    current = cp.period_of(now)
    first = cp.period_of(now - days * 86_400)
    held: dict[str, int] = {}
    unbounded = []
    for task, start in sorted(collector_tasks.items()):
        if (closed or {}).get(task) is not None and closed[task].released:
            continue
        ceiling, rate = pay_ceilings.get(task), rates.get(task)
        open_periods = [w for w in range(max(int(start), first), current + 1) if (task, w) not in have]
        if not open_periods:
            continue
        if ceiling is None or rate is None:
            unbounded.append(task)
            continue
        held[task] = len(open_periods) * amount_rao(ceiling, rate)
    return held, unbounded


def unsettled_rao(collector_tasks: Mapping[str, int], settled: Iterable[tuple[str, int]], *,
                  pay_ceilings: Mapping[str, float], rates: Mapping[str, float], now: float,
                  days: float = DEFAULT_UNSETTLED_DAYS, closed: Mapping[str, Closed] | None = None
                  ) -> tuple[int, list[str]]:
    """``unsettled_by_task``, over every task."""
    held, unbounded = unsettled_by_task(collector_tasks, settled, pay_ceilings=pay_ceilings, rates=rates, now=now,
                                        days=days, closed=closed)
    return sum(held.values()), unbounded


@dataclass(frozen=True, slots=True)
class RailBound:
    """The most a collector-rail task's work periods ``first`` to ``last``
    may ever pay: ``per_period_rao`` each (``last`` below ``first``: no
    period). ``ended``: the task's order ended (``closed_rails``): ``last`` is
    its last audited period, or below ``first`` once its bound is released."""

    first: int
    last: int
    per_period_rao: int
    ended: bool = False


@dataclass(frozen=True, slots=True)
class Closed:
    """An ended collector-rail order (``closed_rails``): ``last``, its last
    audited work period (the period before its rail's first when no archive
    was settled); ``released``, whether ``unsettled_days`` have passed since
    that period ended, so that nothing but its detail is kept for it."""

    last: int
    released: bool


def closed_rails(collector_tasks: Mapping[str, int] | Sequence[str], *, ended: Iterable[str],
                 settled: Iterable[tuple[str, int]], now: float,
                 days: float = DEFAULT_UNSETTLED_DAYS) -> dict[str, Closed]:
    """Each collector-rail task of ``ended`` (its order ended: retired or its cap set to 0 in the registry, or a
    closing document written for it) -> its ``Closed``. ``settled``: the (task, work period) of every archive
    settled by ``now``. A task not on the rail is left out, and so is every other task: an order that is still
    open keeps its bound up to the clock."""
    if isinstance(days, bool) or not math.isfinite(days) or days < 0:
        raise PayoutError(f"the days an ended order is kept are a number >= 0, got {days!r}")
    rails = collector_rails(collector_tasks)
    audited: dict[str, int] = {}
    for task, work in settled:
        task = str(task)
        if task in rails and int(work) >= rails[task]:
            audited[task] = max(audited.get(task, int(work)), int(work))
    out = {}
    for task in sorted({str(task) for task in ended} & set(rails)):
        last = audited.get(task, rails[task] - 1)
        out[task] = Closed(last=last, released=float(now) >= cp.period_end(last) + float(days) * 86_400)
    return out


def rail_bounds(collector_tasks: Mapping[str, int] | Sequence[str], *, period_ceilings: Mapping[str, float],
                rates: Mapping[str, float], now: float, ahead_days: float = DEFAULT_AHEAD_DAYS,
                closed: Mapping[str, Closed] | None = None) -> tuple[dict[str, RailBound], list[str]]:
    """(Each collector-rail task's ``RailBound``, the tasks nothing bounds):
    every work period from the rail's first to the one ``ahead_days`` past
    ``now``, at the task's period ceiling (``sources.RegistryView``) and
    frozen rate. A task with no cap or no frozen rate has no bound. An ended
    order (``closed``) stops at its last audited period, and holds no period
    once it is released.

    The ledger holds the shares of a period's archives to the pay ceiling
    exactly, and an obligation is its share at the rate, rounded down: a
    period never owes past the ceiling at the rate. One rao a period is kept
    above it all the same, so that the bound never rests on a rounding."""
    if isinstance(ahead_days, bool) or not math.isfinite(ahead_days) or ahead_days < 0:
        raise PayoutError(f"the days kept ahead are a number >= 0, got {ahead_days!r}")
    last = cp.period_of(float(now) + float(ahead_days) * 86_400)
    bounds: dict[str, RailBound] = {}
    unbounded = []
    for task, start in sorted(collector_rails(collector_tasks).items()):
        ceiling, rate = period_ceilings.get(task), rates.get(task)
        if ceiling is None or rate is None:
            unbounded.append(task)
            continue
        per = amount_rao(ceiling, rate) + 1
        ended = (closed or {}).get(task)
        if ended is None:
            bounds[task] = RailBound(first=int(start), last=last, per_period_rao=per)
        else:
            stop = int(start) - 1 if ended.released else min(int(ended.last), last)
            bounds[task] = RailBound(first=int(start), last=stop, per_period_rao=per, ended=True)
    return bounds, unbounded


def reconciled_rao(journal: Journal) -> dict[tuple[str, int], int]:
    """What the journal shows paid for each (task, work period), by transfers
    whose events matched their plan. A payment that is final and does not
    match (``finalized``) waits for a person, and counts for nothing here."""
    return {(str(task), int(work)): int(total) for task, work, total in journal.db.execute(
        "SELECT task_id, work_period, SUM(amount_rao) FROM payout_obligations WHERE state=? "
        "GROUP BY task_id, work_period", (RECONCILED,))}


def bound_left(bounds: Mapping[str, RailBound], paid: Mapping[tuple[str, int], int]) -> dict[str, dict]:
    """What each task's bound still holds: each of its periods at
    ``per_period_rao``, less what was paid for that period and never below
    nothing. A period paid past its ceiling gives no credit to another, and
    a payment for a period outside the bound gives none at all."""
    left: dict[str, dict] = {}
    for task, bound in sorted(bounds.items()):
        periods = max(0, bound.last - bound.first + 1)
        credited = sum(min(max(0, int(amount)), bound.per_period_rao) for (paid_task, work), amount in paid.items()
                       if paid_task == task and bound.first <= work <= bound.last)
        left[task] = {"first_period": bound.first, "last_period": bound.last, "periods": periods,
                      "per_period_rao": bound.per_period_rao, "paid_rao": credited,
                      "bound_rao": periods * bound.per_period_rao - credited, "ended": bound.ended}
    return left


def kept(obligations: Iterable[Obligation], journal: Journal, collector_tasks: Mapping[str, int] | Sequence[str],
         now: float, *, unsettled: int | Mapping[str, int] = 0,
         bounds: Mapping[str, RailBound] | None = None) -> dict:
    """What the collector keeps for its collector-rail tasks, read from the journal as it stands:
    ``{"kept_rao", "kept_by_task", "owed_rao", "unsettled_rao", "rail_bound_rao"}``. Task by task, the
    larger of what the task is owed in detail (owed + unsettled) and what its bound still holds: neither
    covers for the other across tasks. ``unsettled``: by task (``unsettled_by_task``), or one amount no
    task is named for, kept on top of every bound. What is in flight counts apart
    (``Journal.in_flight_rao``)."""
    rails = collector_rails(collector_tasks)
    obligations = list(obligations)
    owed = owed_by_task(obligations, journal, rails, now)
    awaiting = {str(task): int(rao) for task, rao in unsettled.items()} if isinstance(unsettled, Mapping) else {}
    apart = 0 if isinstance(unsettled, Mapping) else int(unsettled)
    held = bound_left(dict(bounds or {}), reconciled_rao(journal))
    by_task = {}
    for task in sorted(set(owed) | set(awaiting) | set(held)):
        entry = dict(held.get(task) or {"bound_rao": 0})
        entry.update({"owed_rao": owed.get(task, 0), "unsettled_rao": awaiting.get(task, 0)})
        entry["kept_rao"] = max(entry["owed_rao"] + entry["unsettled_rao"], entry["bound_rao"])
        by_task[task] = entry
    return {"kept_rao": apart + sum(entry["kept_rao"] for entry in by_task.values()), "kept_by_task": by_task,
            "owed_rao": sum(owed.values()), "unsettled_rao": apart + sum(awaiting.values()),
            "rail_bound_rao": sum(entry["bound_rao"] for entry in by_task.values())}


async def run_burn(obligations: Iterable[Obligation], *, journal: Journal, chain: PayoutChain, config: PayoutConfig,
                   collector_tasks: Mapping[str, int] | Sequence[str], now: float, cap_rao: int,
                   unsettled: int | Mapping[str, int] = 0, bounds: Mapping[str, RailBound] | None = None,
                   cannot_know: Sequence[str] = (REGISTRY_NOT_READ,), execute: bool = False,
                   verify_rails: Callable[[], Awaitable[bool]] | None = None,
                   signer: Signer | None = None, confirm_rao: int | None = None, wait_seconds: float = 600.0,
                   poll_seconds: float = 12.0, clock=time.time, sleep=asyncio.sleep) -> dict:
    """One surplus burn: settle what is unknown, check the journal and the
    collector, compute the surplus, and (``execute``, with ``confirm_rao``
    naming the amount) burn up to what ``cap_rao`` has left of the clock's UTC
    day. ``unsettled``: what work awaiting its audit may owe, by task
    (``unsettled_by_task``); an amount no task is named for is kept on top
    of every bound. ``bounds``: each collector-rail task's ``RailBound``
    (``rail_bounds``); a task on the rail without one stops the burn.
    ``cannot_know``: why what is owed is not known (each stops the burn).
    ``verify_rails``: asked once the finalized balance is read: whether the
    registry still declares what the bounds were computed from. A dry run
    asks it too: with a payer, the amount it prints is the one the
    collector's coldkey signs. Returns the receipt. A dry run works on a
    snapshot of the journal: the file is never written and nothing is signed."""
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
                           execute=True, verify_rails=verify_rails, signer=signer, confirm_rao=confirm_rao,
                           wait_seconds=wait_seconds, poll_seconds=poll_seconds, clock=clock, sleep=sleep)
    snapshot = journal if journal.read_only else journal.snapshot()
    try:
        return await _burn(obligations, journal=snapshot, chain=chain, config=config, collector_tasks=collector_tasks,
                           now=now, cap_rao=cap_rao, unsettled=unsettled, bounds=bounds, cannot_know=cannot_know,
                           execute=False, verify_rails=verify_rails, signer=None, confirm_rao=confirm_rao,
                           wait_seconds=wait_seconds, poll_seconds=poll_seconds, clock=clock, sleep=sleep)
    finally:
        if snapshot is not journal:
            snapshot.close()


async def _burn(obligations, *, journal: Journal, chain: PayoutChain, config: PayoutConfig, collector_tasks, now: float,
                cap_rao: int, unsettled, bounds, cannot_know: Sequence[str], verify_rails, execute: bool,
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
    # The registry is read again after the finalized balance being considered: a rail declared, or a
    # ceiling or a rate changed, between the two reads is not in the bounds computed from the first.
    if verify_rails is not None and not cannot_know and not await verify_rails():
        cannot_know = (RAILS_CHANGED,)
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
    signed = await signer.sign_burn(amount, nonce=nonce, era_block=tip, era_period=config.era_period)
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


__all__ = ["DEFAULT_AHEAD_DAYS", "DEFAULT_UNSETTLED_DAYS", "RAILS_CHANGED", "REGISTRY_NOT_READ",
           "SURPLUS_RECEIPT_SCHEMA", "Closed", "RailBound", "bound_left", "closed_rails", "kept", "owed_by_task",
           "owed_rao", "rail_bounds",
           "reconciled_rao", "record_burn", "run_burn", "unsettled_by_task", "unsettled_rao"]
