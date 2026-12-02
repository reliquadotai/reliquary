"""Burning the collector's surplus: ``burn_alpha`` of what it holds beyond what it owes and keeps.

The collector receives the share of the miners' emission the weights do not
pay. While every order is on the native rail it owes nothing by transfer, and
what it holds beyond its operating reserve is surplus. Once orders are on the
collector rail, what it owes them comes first:

    surplus = stake at the finalized head - owed - unsettled - in flight - reserve  (never below 0)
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
- ``in flight``: transfers and burns sent whose fate is not known.
- ``cap``: the most burned per UTC day, an owner setting, needed to execute.
  The day is the clock's when the burn is reserved, never a day given: a
  second run on the same day burns only what the cap has left.

``burn_alpha`` burns only the signer's own stake: the alpha miners received
on the collector's hotkey (their own positions) is never burned.

Nothing is burned when what is owed cannot be known: the registry could not
be read, a collector-rail archive could not be valued, a task the journal
paid is no longer on the rail, or a collector-rail task has no frozen rate.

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
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from datetime import date

from reliquary.ledger.obligations import DUE, RAO_PER_ALPHA, Obligation, amount_rao, utc_day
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
LIABILITY_HISTORY_UNVERIFIED = (
    "historical rail coverage and settlement finality for late archive parts have not been established"
)
# An execution burns as of the clock: an instant further from it is refused.
CLOCK_SLACK_SECONDS = 300.0


def owed_rao(obligations: Iterable[Obligation], journal: Journal, collector_tasks: Mapping[str, int] | Sequence[str],
             now: float) -> int:
    """What the collector still owes collector-rail work (in-flight transfers
    count apart, in ``in_flight_rao``)."""
    rails = collector_rails(collector_tasks)
    obligations = list(obligations)
    mine = [o for o in obligations if o.task_id in rails and o.work_period >= rails[o.task_id]
            and o.earned_at <= now]
    rows = journal.rows(o.obligation_id for o in mine)
    owed = 0
    for obligation in mine:
        row = rows.get(obligation.obligation_id)
        if row is None:
            owed += obligation.amount_rao
        elif row["state"] == DUE:
            owed += max(obligation.amount_rao, int(row["amount_rao"]))
    listed = {o.obligation_id for o in obligations}
    owed += sum(int(row["amount_rao"]) for oid, row in journal.due_rows().items() if oid not in listed)
    return owed


def unsettled_rao(collector_tasks: Mapping[str, int], settled: Iterable[tuple[str, int]], *,
                  pay_ceilings: Mapping[str, float], rates: Mapping[str, float], now: float,
                  days: float = DEFAULT_UNSETTLED_DAYS) -> tuple[int, list[str]]:
    """(What collector-rail work awaiting its audit may still owe, the tasks it
    cannot be bounded for): for each task, each work period from the rail's
    first, over the last ``days`` up to the current one, with no settled
    archive, at the task's pay ceiling and frozen rate."""
    have = {(str(task), int(work)) for task, work in settled}
    current = cp.period_of(now)
    first = cp.period_of(now - days * 86_400)
    total, unbounded = 0, []
    for task, start in sorted(collector_tasks.items()):
        ceiling, rate = pay_ceilings.get(task), rates.get(task)
        open_periods = [w for w in range(max(int(start), first), current + 1) if (task, w) not in have]
        if not open_periods:
            continue
        if ceiling is None or rate is None:
            unbounded.append(task)
            continue
        total += len(open_periods) * amount_rao(ceiling, rate)
    return total, unbounded


async def run_burn(obligations: Iterable[Obligation], *, journal: Journal, chain: PayoutChain, config: PayoutConfig,
                   collector_tasks: Mapping[str, int] | Sequence[str], now: float, cap_rao: int,
                   unsettled: int = 0, cannot_know: Sequence[str] = (LIABILITY_HISTORY_UNVERIFIED,), execute: bool = False,
                   verify_native_rails: Callable[[], Awaitable[bool]] | None = None,
                   signer: Signer | None = None, confirm_rao: int | None = None, wait_seconds: float = 600.0,
                   poll_seconds: float = 12.0, clock=time.time, sleep=asyncio.sleep) -> dict:
    """One surplus burn: settle what is unknown, check the journal and the
    collector, compute the surplus, and (``execute``, with ``confirm_rao``
    naming the amount) burn up to what ``cap_rao`` has left of the clock's UTC
    day. ``unsettled``: what work awaiting its audit may owe (``unsettled_rao``);
    ``cannot_know``: why what is owed is not known (each stops the burn).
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
                           now=now, cap_rao=cap_rao, unsettled=unsettled, cannot_know=cannot_know, execute=True,
                           verify_native_rails=verify_native_rails, signer=signer, confirm_rao=confirm_rao, wait_seconds=wait_seconds,
                           poll_seconds=poll_seconds, clock=clock, sleep=sleep)
    snapshot = journal if journal.read_only else journal.snapshot()
    try:
        return await _burn(obligations, journal=snapshot, chain=chain, config=config, collector_tasks=collector_tasks,
                           now=now, cap_rao=cap_rao, unsettled=unsettled, cannot_know=cannot_know, execute=False,
                           verify_native_rails=None, signer=None, confirm_rao=confirm_rao, wait_seconds=wait_seconds,
                           poll_seconds=poll_seconds, clock=clock, sleep=sleep)
    finally:
        if snapshot is not journal:
            snapshot.close()


async def _burn(obligations, *, journal: Journal, chain: PayoutChain, config: PayoutConfig, collector_tasks, now: float,
                cap_rao: int, unsettled: int, cannot_know: Sequence[str], verify_native_rails, execute: bool, signer: Signer | None,
                confirm_rao: int | None, wait_seconds: float, poll_seconds: float, clock, sleep) -> dict:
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
    # Certify the native-only registry after the finalized balance being considered.
    # A newly declared rail after that read cannot have earned any of that snapshot.
    if verify_native_rails is not None and not cannot_know and not await verify_native_rails():
        cannot_know = (LIABILITY_HISTORY_UNVERIFIED,)
    for why in cannot_know:
        if receipt["stopped"] is None:
            receipt["stopped"] = f"what the collector owes cannot be known: {why}. Nothing is burned"
    in_flight = journal.in_flight_rao()
    owed = owed_rao(obligations, journal, rails, now)
    # Without a liability bound the entire balance must be retained.
    surplus = 0 if cannot_know else max(0, stake - owed - int(unsettled) - in_flight - config.reserve_rao)
    today = journal.burned_on(day)
    amount = min(surplus, max(0, cap_rao - today))
    receipt.update({"finalized_block": head, "collector_stake_rao": stake, "owed_rao": owed,
                    "unsettled_rao": int(unsettled), "in_flight_rao": in_flight, "surplus_rao": surplus,
                    "burned_today_rao": today, "planned_rao": amount, "planned_alpha": amount / RAO_PER_ALPHA})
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


__all__ = ["DEFAULT_UNSETTLED_DAYS", "SURPLUS_RECEIPT_SCHEMA", "owed_rao", "record_burn", "run_burn",
           "unsettled_rao"]
