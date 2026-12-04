"""The watch's own plan: what each announced batch must pay, recomputed from the archives, compared at the rao.

The payer publishes, for each batch it announces, its transfers: a destination coldkey, an amount in alpha rao,
and the obligations it pays (``reliquary.ledger.receipts``). The announcement watch (``reliquary.ledger.watch``)
checks that they compose to the announced call. This module checks that they are what the J+2 rules owe, from what
the watch reads itself, never from what the payer wrote of its plan (``planned_transfers``, ``plan_digest``, its
counts):

- the period archives and the task registry, read-only from the bucket (``reliquary.ledger.sources``), turned into
  obligations by the ledger's own code (``build_ledger``), at the frozen rate only, as the pass values them;
- the chain, at an archive node: each obligation's hotkey's owner at the end of its work period (the payer's rule
  for a destination), the subnet owner's coldkey, the finalized head's time, each standing announcement's block
  time, the subnet's alpha price;
- the published receipts, for the transfers of each batch; and which obligations a batch already paid, counted only
  once the chain bears it out (``paid_on_chain``): its extrinsic in the finalized block the receipt names,
  successful, with one ``StakeTransferred`` from the collector per transfer. A receipt that says paid is the
  payer's word.

A transfer is what the rules owe when each of its obligations is (``check_batch``):

1. known: listed by the recomputed ledger;
2. on the collector rail: its task on the collector rail in the registry, from the rail's first period on, its
   archive marked no other rail, its order not under contract;
3. valued at its frozen rate;
4. due when the batch was announced: at the time of its announcement's block, read on the chain (the approved
   terms announce nothing ahead of its due time, ``announce_lead_hours`` 0);
5. owed to the transfer's coldkey: its hotkey's owner at the end of its work period;

and the transfer itself:

6. pays the sum of its obligations' amounts, to the rao;
7. goes neither to the subnet owner's coldkey nor to the collector's;
8. pays each obligation once: in no other transfer of the batch, no other standing batch, no batch the chain shows
   paid;
9. names at least one obligation, and a positive amount.

Any difference is an alert: the collector's coldkey rejects the announcement before it can be executed.

Owed and not paid (``late``): an obligation due for ``late_seconds`` that no batch paid or announces is an alert
of its own, never a reason to reject anything. One the pass holds for a person (its hotkey had no owner, the
subnet owner's coldkey) or that waits under the floor is a note.

A plan that leaves a collector-rail debt unknown is not given (``recompute`` raises, the watch cannot read): an
archive of a collector-rail task, from its first period on and not under contract, that is invalid or that no
ceiling values.

What this does not see: an error in the ledger's own code (``obligations``), which the pass and this check share;
and archives that do not say what the work was, which is the settler's and the audits' to answer.
"""

from __future__ import annotations

import asyncio
import os
import re
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from reliquary.ledger.obligations import DUE, RATE_FROZEN, Obligation, PayTerms, day_start, state_at
from reliquary.ledger.payout import BATCH_MISMATCH, DEFAULT_PRICE_MARGIN, PAID, reconcile_events, transfer_floor
from reliquary.ledger.receipts import receipt_batches

# How long a due obligation may stay in no batch before it is late: the day's two passes (12:10 and 14:10 UTC) and
# room after them.
LATE_SECONDS = 6 * 3600
# Days of other tasks' work read back, as the pass reads them; collector-rail tasks are read whole.
HISTORY_DAYS = 16
COLLECTOR_RAIL = "collector"
# What the ledger could not value, on a collector-rail task, leaves what the collector owes unknown.
UNKNOWN_DEBT = ("invalid_archive", "unvalued")
# What an error from the bucket can carry that is not published: its endpoint names the storage account.
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>]+")
_ENDPOINT = re.compile(r"[A-Za-z0-9.-]*\.r2\.cloudflarestorage\.com(?::\d+)?", re.IGNORECASE)


def redact(text: str) -> str:
    """An error's text as the watch may publish it: without the storage account (``R2_ACCOUNT_ID``), any URL or the
    bucket's endpoint. The watch's report is a public issue, and its run's log is public."""
    text = _ENDPOINT.sub("<endpoint>", _URL.sub("<url>", text))
    account = os.environ.get("R2_ACCOUNT_ID") or ""
    return text.replace(account, "<account>") if len(account) >= 6 else text
# Obligation ids named in one alert or note, the rest counted.
NAMED = 5


@dataclass
class Plan:
    """What the watch recomputed at one finalized head."""

    # Every obligation the ledger lists, by id, whatever its state.
    obligations: dict[str, Obligation]
    # Each collector-rail task's first work period on the rail.
    rails: dict[str, int]
    contract_tasks: frozenset[str]
    # Obligation id -> its hotkey's owner at the end of its work period (None: no owner then). Read for the
    # obligations a batch names and for those due and in no batch.
    owners: dict[str, str | None]
    subnet_owner: str | None
    head: int
    head_time: float
    # The pass's floor per destination at the head's price (None: the price could not be read).
    floor_rao: int | None = None
    # Obligation id -> the extrinsic that paid it, as the chain bears it out (``paid_on_chain``).
    paid: dict[str, str] = field(default_factory=dict)
    # A standing announcement's block -> its time, read on the chain.
    announced_at: dict[int, float] = field(default_factory=dict)
    # Receipts that say paid what the chain does not bear out.
    alerts: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _utc(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _alpha(rao: int) -> str:
    return f"{rao / 10**9:.9f}".rstrip("0").rstrip(".") + " alpha"


def _ids(ids: Iterable[str]) -> str:
    ids = sorted(ids)
    shown = ", ".join(ids[:NAMED])
    return shown + (f" and {len(ids) - NAMED} more" if len(ids) > NAMED else "")


def paid_obligations(receipts: Mapping[str, Mapping]) -> dict[str, str]:
    """Obligation id -> the extrinsic (or batch) that paid it, from every batch a receipt shows paid: what the payer
    says, which ``paid_on_chain`` checks."""
    paid: dict[str, str] = {}
    for key, receipt in receipts.items():
        for batch in receipt_batches(receipt):
            if batch.get("state") not in PAID:
                continue
            by = str(batch.get("extrinsic_hash") or f"batch {batch.get('batch_id')} of {key}")
            for transfer in batch.get("transfers") or []:
                for obligation_id in transfer.get("obligation_ids") or []:
                    paid.setdefault(str(obligation_id), by)
    return paid


def named_obligations(batch: Mapping) -> set[str]:
    """Every obligation a published batch's transfers name."""
    return {str(oid) for t in batch.get("transfers") or [] for oid in t.get("obligation_ids") or []}


def _int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


async def paid_on_chain(receipts: Mapping[str, Mapping], *, head: int, chain, collector_coldkey: str,
                        collector_hotkey: str, netuid: int,
                        concurrency: int = 8) -> tuple[dict[str, str], list[str], list[str]]:
    """(paid, alerts, notes): obligation id -> the extrinsic that paid it, for each batch a receipt shows paid whose
    execution the chain bears out: its extrinsic in the block the receipt names, at or before the finalized
    ``head``, successful, with one ``StakeTransferred`` from the collector, on its hotkey and subnet, to each of its
    transfers' coldkeys (``payout.reconcile_events``). A batch shown paid that the chain does not bear out pays
    nothing here: an alert, or a note when the receipt itself says its events did not match (``mismatch``). A block
    that cannot be read raises."""
    gate = asyncio.Semaphore(concurrency)

    async def borne_out(batch: Mapping) -> str | None:
        """Why the chain does not bear this paid batch out; None: it does."""
        extrinsic, block = batch.get("extrinsic_hash"), batch.get("block_number")
        transfers = batch.get("transfers") or []
        if not isinstance(extrinsic, str) or not extrinsic or not _int(block):
            return "it names no extrinsic and block"
        if block > head:
            return f"its block {block} is past the finalized head {head}"
        if not transfers or not all(isinstance(t, Mapping) and isinstance(t.get("coldkey"), str) for t in transfers):
            return "its transfers are not readable"
        async with gate:
            inclusion = await chain.find_extrinsic(extrinsic, block, block)
        if inclusion is None:
            return f"extrinsic {extrinsic} is not in block {block}"
        if inclusion.success is not True:
            return f"extrinsic {extrinsic} in block {block} did not succeed"
        matched, said = reconcile_events(transfers, inclusion, collector_coldkey=collector_coldkey,
                                         collector_hotkey=collector_hotkey, netuid=netuid)
        return None if matched else f"extrinsic {extrinsic} in block {block}: {said}"

    shown = [(key, batch) for key, receipt in receipts.items() for batch in receipt_batches(receipt)
             if batch.get("state") in PAID]
    verdicts = await asyncio.gather(*(borne_out(batch) for _, batch in shown))
    paid: dict[str, str] = {}
    alerts: list[str] = []
    notes: list[str] = []
    for (key, batch), why in zip(shown, verdicts):
        if why is None:
            for oid in sorted(named_obligations(batch)):
                paid.setdefault(oid, str(batch["extrinsic_hash"]))
            continue
        said = (f"{key}, batch {batch.get('batch_id')}, shown {batch.get('state')}: the chain does not bear it out "
                f"({why}). Its obligations are not counted paid")
        (notes if batch.get("state") == BATCH_MISMATCH else alerts).append(said)
    return paid, alerts, notes


def _payable_reason(o: Obligation, plan: Plan) -> str | None:
    """Why the rules never let the collector pay this obligation, or None (rules 2 and 3)."""
    first = plan.rails.get(o.task_id)
    if first is None:
        return f"its task {o.task_id} is not on the collector rail: the weights pay it"
    if o.work_period < first:
        return (f"its work period {o.work_period} is before {o.task_id}'s first on the collector rail ({first}): "
                "the weights paid it")
    if o.archived_rail not in (None, COLLECTOR_RAIL):
        return f"its archive is marked for the {o.archived_rail!r} rail"
    if o.task_id in plan.contract_tasks:
        return f"{o.task_id} is an order under contract, whose debts are reconciled by a person"
    if o.rate_source != RATE_FROZEN:
        return f"it is valued at {o.rate_source!r}, not at its order's frozen rate"
    return None


def check_batch(transfers: Sequence[Mapping], *, plan: Plan, announced_block: int, collector_coldkey: str,
                paid: Mapping[str, str], elsewhere: Mapping[str, str]) -> list[str]:
    """Alerts on a batch's published transfers against the recomputed plan (rules 1 to 9); none: it pays what the
    rules owe. ``announced_block``: the block its announcement stands in on the chain; ``paid``: obligation id ->
    the extrinsic the chain shows paid it; ``elsewhere``: obligation id -> the other standing batch that names
    it."""
    alerts: list[str] = []
    announced_at = plan.announced_at.get(int(announced_block))
    if announced_at is None:
        alerts.append(f"the time of its announcement's block {announced_block} was not read: when its obligations "
                      "were due is not checked")
    seen: dict[str, int] = {}
    for n, transfer in enumerate(transfers, 1):
        coldkey, amount = transfer.get("coldkey"), transfer.get("amount_rao")
        ids = [str(oid) for oid in transfer.get("obligation_ids") or []]
        name = f"transfer {n} ({coldkey}, {amount} rao)"
        if not ids or isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
            alerts.append(f"{name} names no obligation or no positive amount: nothing the rules owe")
            continue
        if coldkey == collector_coldkey:
            alerts.append(f"{name} goes to the collector's own coldkey")
        elif plan.subnet_owner and coldkey == plan.subnet_owner:
            alerts.append(f"{name} goes to the subnet owner's coldkey, which the pass holds for a person")
        owed = 0
        for oid in ids:
            if oid in seen:
                alerts.append(f"{name} pays obligation {oid}, which transfer {seen[oid]} of the same batch pays too")
                continue
            seen[oid] = n
            if oid in paid:
                alerts.append(f"{name} pays obligation {oid} again: {paid[oid]} paid it")
            if oid in elsewhere:
                alerts.append(f"{name} pays obligation {oid}, which {elsewhere[oid]} names too")
            o = plan.obligations.get(oid)
            if o is None:
                alerts.append(f"{name} pays obligation {oid}, which the archives do not give: unknown to the "
                              "recomputed ledger")
                continue
            owed += o.amount_rao
            why = _payable_reason(o, plan)
            if why:
                alerts.append(f"{name} pays obligation {oid}, which the collector never pays: {why}")
            if announced_at is not None and o.due_at > announced_at:
                alerts.append(f"{name} pays obligation {oid} before it is due: due {_utc(o.due_at)}, announced in "
                              f"block {announced_block} at {_utc(announced_at)}. The terms announce nothing ahead "
                              "of its due time, and its dispute window would be cut short")
            if oid not in plan.owners:
                alerts.append(f"{name} pays obligation {oid}, whose hotkey's owner was not read")
            elif plan.owners[oid] is None:
                alerts.append(f"{name} pays obligation {oid}, whose hotkey {o.hotkey} had no owner at the end of "
                              "its work period: the pass holds it")
            elif plan.owners[oid] != coldkey:
                alerts.append(f"{name} pays obligation {oid} to {coldkey}, but its hotkey {o.hotkey} was owned by "
                              f"{plan.owners[oid]} at the end of its work period: the destination the rules name")
        if owed and owed != amount:
            alerts.append(f"{name} pays {amount} rao for obligations the archives value at {owed} rao "
                          f"({'+' if amount > owed else ''}{amount - owed} rao): {_ids(ids)}")
    return alerts


def due_unpaid(plan: Plan, *, covered: Iterable[str]) -> list[Obligation]:
    """Obligations due at the head's time, payable by the rules, that no paid or standing batch names."""
    covered = set(covered)
    return [o for oid, o in plan.obligations.items()
            if oid not in covered and state_at(o, plan.head_time) == DUE and _payable_reason(o, plan) is None]


def late(plan: Plan, *, covered: Iterable[str], late_seconds: float = LATE_SECONDS) -> tuple[list[str], list[str]]:
    """(alerts, notes) on what is owed and in no batch, ``late_seconds`` after it was due."""
    by_reason: dict[str, list[Obligation]] = defaultdict(list)
    overdue = [o for o in due_unpaid(plan, covered=covered) if plan.head_time - o.due_at >= late_seconds]
    by_destination: dict[str, list[Obligation]] = defaultdict(list)
    for o in overdue:
        owner = plan.owners.get(o.obligation_id, "unread")
        if owner == "unread":
            by_reason["its hotkey's owner was not read"].append(o)
        elif owner is None:
            by_reason["held: its hotkey had no owner at the end of its work period"].append(o)
        elif plan.subnet_owner and owner == plan.subnet_owner:
            by_reason["held for a person: the subnet owner's coldkey"].append(o)
        else:
            by_destination[owner].append(o)
    alerts: list[str] = []
    for owner, group in sorted(by_destination.items()):
        total = sum(o.amount_rao for o in group)
        if plan.floor_rao is not None and total < plan.floor_rao:
            by_reason[f"waits under the floor ({_alpha(plan.floor_rao)} a destination)"].extend(group)
            continue
        since = min(o.due_at for o in group)
        alerts.append(f"owed and in no batch: {_alpha(total)} to {owner}, due since {_utc(since)}, "
                      f"{len(group)} obligation(s) ({_ids(o.obligation_id for o in group)}). The passes have not paid "
                      "it: check that they run and that the collector holds the alpha")
    notes = [f"{len(group)} due obligation(s), {_alpha(sum(o.amount_rao for o in group))}, not paid: {reason} "
             f"({_ids(o.obligation_id for o in group)})" for reason, group in sorted(by_reason.items())]
    return alerts, notes


async def recompute(*, head: int, wanted: Iterable[str], covered: Iterable[str], archives,
                    registry: Callable[[], Awaitable], chain, collector_coldkey: str, collector_hotkey: str,
                    netuid: int, receipts: Mapping[str, Mapping] | None = None, heights: Iterable[int] = (),
                    terms: PayTerms | None = None, history_days: int = HISTORY_DAYS, concurrency: int = 8) -> Plan:
    """The plan at ``head``, as the pass computes it, from the watch's own reads.

    ``archives``: the period archives (``refs``); ``registry``: the task registry's view
    (``sources.read_registry_ceilings``); ``chain``: an archive node's reads (``block_time``, ``block_at``,
    ``hotkey_owner``, ``subnet_owner``, ``alpha_price_rao``, ``find_extrinsic``). ``receipts``: the batches they
    show paid are checked on the chain (``paid_on_chain``); ``heights``: the standing announcements' blocks, whose
    times are read. Owners are read for the obligations in ``wanted`` (those the standing batches name) and for those
    due and in no ``covered`` batch nor paid on the chain. Whatever cannot be read raises, and so does a collector-
    rail debt the ledger cannot value: the plan is whole or not given."""
    from reliquary.ledger.obligations import RatePolicy, build_ledger
    from reliquary.ledger.report import OUTSTANDING_DEBTS, SETTLEMENT_DEBTS
    from reliquary.validator import corpus_periods as cp

    terms = terms or PayTerms()
    head_time = float(await chain.block_time(head))
    view = await registry()
    if not view.present:
        raise LookupError("the task registry is not in the bucket: which tasks the collector pays is not known")
    rails = {str(task): int(first) for task, first in dict(view.collector_from).items()}
    contract = set(view.contract_tasks)
    first_work = cp.period_of(day_start(datetime.fromtimestamp(head_time, tz=timezone.utc).date()
                                        - timedelta(days=history_days)))
    refs = [ref for ref in await archives.refs(work_from=first_work, full_tasks=rails)
            if ref.settled_at is None or ref.settled_at <= head_time]
    contract.update(ref.task_id for ref in refs if ref.document.get("pricing") == "contract"
                    or SETTLEMENT_DEBTS in ref.document or OUTSTANDING_DEBTS in ref.document)
    ledger = build_ledger(refs, ceilings=view.ceilings, rates=RatePolicy(mode=RATE_FROZEN), terms=terms,
                          pay_ceilings=view.pay_ceilings)
    # An archive of the collector's that cannot be turned into obligations hides what it owes: from the late check
    # too, which only sees obligations.
    unknown = sorted({(str(a.get("task_id")), a.get("work_period"), str(a.get("kind"))) for a in ledger.anomalies
                      if a.get("kind") in UNKNOWN_DEBT and str(a.get("task_id")) in rails
                      and str(a.get("task_id")) not in contract
                      and isinstance(a.get("work_period"), int) and a["work_period"] >= rails[str(a["task_id"])]})
    if unknown:
        said = ", ".join(f"{task} period {period} ({kind})" for task, period, kind in unknown[:NAMED])
        more = f" and {len(unknown) - NAMED} more" if len(unknown) > NAMED else ""
        raise LookupError(f"{len(unknown)} collector-rail archive(s) cannot be valued: {said}{more}. What the "
                          "collector owes is not known")
    plan = Plan(obligations={o.obligation_id: o for o in ledger.obligations}, rails=rails,
                contract_tasks=frozenset(contract), owners={}, subnet_owner=None, head=head, head_time=head_time)
    plan.subnet_owner = (await chain.subnet_owner(head))[0]
    plan.announced_at = {height: float(await chain.block_time(height)) for height in sorted({int(h) for h in heights})}
    plan.paid, plan.alerts, paid_notes = await paid_on_chain(
        receipts or {}, head=head, chain=chain, collector_coldkey=collector_coldkey,
        collector_hotkey=collector_hotkey, netuid=netuid, concurrency=concurrency)
    plan.notes += paid_notes
    covered = set(covered) | set(plan.paid)
    try:
        price = int(await chain.alpha_price_rao(head))
        plan.floor_rao = transfer_floor(None, price, DEFAULT_PRICE_MARGIN)["alpha_rao"] if price > 0 else None
    except Exception as exc:  # noqa: BLE001 - only what waits under the floor is told apart without it
        plan.notes.append(f"the subnet's alpha price could not be read ({type(exc).__name__}: {redact(str(exc))}): "
                          "what waits under the floor is counted late")
    # The owners the checks need, each (hotkey, block) read once.
    need = {oid for oid in wanted if oid in plan.obligations}
    need |= {o.obligation_id for o in due_unpaid(plan, covered=covered)}
    blocks: dict[float, int] = {}
    owners: dict[tuple[str, int], str | None] = {}
    gate = asyncio.Semaphore(concurrency)

    async def owner_of(o: Obligation) -> tuple[str, str | None]:
        async with gate:
            if o.earn_at not in blocks:
                blocks[o.earn_at] = int(await chain.block_at(o.earn_at))
            key = (o.hotkey, blocks[o.earn_at])
            if key not in owners:
                found = await chain.hotkey_owner(*key)
                owners[key] = str(found) if found else None
            return o.obligation_id, owners[key]

    plan.owners = dict(await asyncio.gather(*(owner_of(plan.obligations[oid]) for oid in sorted(need))))
    return plan


__all__ = ["Plan", "check_batch", "due_unpaid", "late", "named_obligations", "paid_obligations", "paid_on_chain",
           "recompute"]
