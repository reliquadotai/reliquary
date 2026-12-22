"""The watch's own plan: each announced batch's transfers against what the archives owe, at the rao, and what is owed
in no batch. The plan is recomputed from the archives, the registry and the chain, never from what the payer wrote."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import hashlib
import inspect
import json
import math

from datetime import datetime, timezone
from fractions import Fraction
from types import SimpleNamespace

import pytest

from reliquary.ledger import obligations as ob
from reliquary.ledger import payout as po
from reliquary.ledger import plan_check as pc
from reliquary.ledger import sources
from reliquary.ledger import watch as w
from reliquary.ledger.receipts import (
    INDEX_SCHEMA, PUBLIC_PREFIX, announcements_problem, index_entry, listed_in_time, merge_index)
from reliquary.ledger.sources import RegistryView
from reliquary.validator import corpus_periods as cp
from tests.unit.test_ledger_payout import (
    COLLECTOR,
    COLLECTOR_HOT,
    NATIVE,
    NOW,
    OWNERS,
    PAID,
    PAYER,
    T0,
    TERMS,
    WORK,
    _SUCCESS,
    DelayChain,
    _ceilings,
    _delay_pass,
    _executed,
)
from tests.unit.test_ledger_payout import payer_journal  # noqa: F401  (fixture)
from tests.unit.test_ledger_payout import _named_accounts  # noqa: F401  (autouse fixture: named accounts)
from tests.unit.test_ledger_watch import BASE, compose, _fetch

DAY = w.PAYER_DELAY_BLOCKS
OTHER = "order-gen-collector-2"
# Whose execution the plan checks on the chain.
KEYS = {"payer": PAYER, "collector_coldkey": COLLECTOR, "collector_hotkey": COLLECTOR_HOT, "netuid": 81}
OTHER_ACCOUNT = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"


def _decoded(module, function, **args):
    """A call as a node decodes a block's extrinsic: its arguments a list of ``{"name", "type", "value"}``, the calls
    among them decoded alike (read on the archive node, block 9,650,360)."""
    return {"call_index": "0x0000", "call_function": function, "call_module": module,
            "call_args": [{"name": name, "type": "", "value": value} for name, value in args.items()],
            "call_hash": "0x" + "00" * 32}


def _execution(transfers, *, delegate=PAYER, real=COLLECTOR, hotkey=COLLECTOR_HOT, netuid=81, outer=None,
               inner="batch_all", renamed=None):
    """``Proxy.proxy_announced`` of a batch of ``(coldkey, alpha rao)``, as the node decodes it. ``renamed``: the
    transfer (from 1) made by another call with the same arguments, and that call's (module, function)."""
    names = {n: ("SubtensorModule", "transfer_stake") for n in range(1, len(transfers) + 1)}
    if renamed:
        names[renamed[0]] = renamed[1]
    calls = [_decoded(*names[n], destination_coldkey=coldkey, hotkey=hotkey, origin_netuid=netuid,
                      destination_netuid=netuid, alpha_amount=amount)
             for n, (coldkey, amount) in enumerate(transfers, 1)]
    batch = _decoded("Utility", inner, calls=calls)
    if outer == "batch":
        return batch
    if outer == "proxy":
        return _decoded("Proxy", "proxy", real=real, force_proxy_type="Transfer", call=batch)
    return _decoded("Proxy", "proxy_announced", delegate=delegate, real=real, force_proxy_type="Transfer", call=batch)


def _refs(rewards_by_task, *, works=(WORK,), settled_after=600.0):
    """Period archives as the bucket holds them: one per (task, work period)."""
    refs = []
    for work in works:
        for i, (task, rewards) in enumerate(sorted(rewards_by_task.items())):
            doc = {"task_id": task, "job_id": task, "work_period": work, "rewards_by_hotkey": rewards, "cap": 0.5,
                   "budget": 0.5, "max_price_per_token": 1e-8, "tokens": 10**6}
            refs.append(ob.ArchiveRef(task_id=task, work_period=work, entry_period=work + 1, document=doc,
                                      settled_at=cp.period_end(work) + settled_after + i))
    return refs


class Archives:
    """The bucket's archives, read-only, as ``sources.BucketArchives`` gives them; or failing."""

    def __init__(self, refs, *, fail=None, closings=None):
        self.refs_, self.fail, self.closings_ = refs, fail, dict(closings or {})

    async def refs(self, *, work_from, full_tasks=(), **_):
        if self.fail:
            raise self.fail
        return [copy.deepcopy(r) for r in self.refs_]

    async def closings(self, tasks, *, as_of=None):
        self.closings_read = as_of
        return sources.ClosingsRead({task: self.closings_[task] for task in tasks if task in self.closings_
                                     and (as_of is None or self.closings_[task].closed_at <= as_of)},
                                    tuple(sorted(set(tasks) & set(getattr(self, "unreadable_", ())))))


def _registry(*, collector=(PAID,), first=0, rate=None, price=1e-8, present=True, contract=(), retired=()):
    ceilings = {task: [ob.Ceiling(miner_alpha_per_period=rate or 147.60082398718242,
                                  max_price_pool_share_per_token=price)] for task in (PAID, OTHER, NATIVE)}

    async def read():
        return RegistryView(ceilings=ceilings, pay_ceilings={}, floored=[], collector_tasks=list(collector),
                            collector_from={task: first for task in collector}, present=present,
                            contract_tasks=tuple(contract), retired_tasks=tuple(retired))
    return read


class Case:
    """A pass that announced one batch from archives, its chain set to the pass's time, and the published
    receipt."""

    def __init__(self, journal, rewards=None, *, works=(WORK,), owners=None, collector=(PAID,), closings=None):
        self.refs = _refs(rewards or {PAID: {"5A": 0.01, "5B": 0.02}}, works=works)
        self.obligations = ob.build_ledger(self.refs, ceilings=_ceilings(PAID, OTHER, NATIVE), closings=closings,
                                           rails={task: 0 for task in collector}, terms=TERMS).obligations
        self.chain = DelayChain(stake_rao=10**12, owners={**OWNERS, **(owners or {})})
        self.collector = collector
        # The payer's announcements as they stood at the end of each block, and the runtime from a block on: what
        # an archive node reads at a past block.
        self.history, self.runtimes = {}, {}
        submit = self.chain.submit

        async def recorded(signed):
            try:
                await submit(signed)
            finally:
                self.history[self.chain.head] = [dict(a) for a in self.chain.announcements]

        async def payer_announcements(block):
            if block >= self.chain.head:
                return [dict(a) for a in self.chain.announcements]
            past = [b for b in self.history if b <= block]
            return [dict(a) for a in self.history[max(past)]] if past else []

        async def batch_hash_at(pairs, block):
            # The fake runtime's composition (``FakeDelaySigner.inner_call``), as the runtime of ``block``'s parent.
            since = [first for first in self.runtimes if first <= block - 1]
            runtime = self.runtimes[max(since)] if since else 0
            body = json.dumps([runtime] + [[coldkey, amount] for coldkey, amount in pairs]).encode()
            return "0x" + hashlib.blake2b(body, digest_size=32).hexdigest()
        self.chain.submit = recorded
        self.chain.payer_announcements = payer_announcements
        self.chain.batch_hash_at = batch_hash_at
        self.announced = _delay_pass([o for o in self.obligations if o.task_id in collector], journal, self.chain,
                                     collector=collector)
        (self.standing,) = self.chain.announcements
        self.head = self.chain.head
        head = self.head

        async def block_time(block):
            return NOW + 12 * (block - head)
        self.chain.block_time = block_time
        # What each extrinsic carries, as the node decodes it: what the payer signed, unless a test says otherwise.
        self.calls = {}

        async def extrinsic_call(extrinsic, block):
            if (extrinsic, block) in self.calls:
                return pc.decoded_call(self.calls[(extrinsic, block)])
            if extrinsic not in {digest for digest, _ in self.chain.blocks.get(block, [])}:
                return None
            step = next(s.payload for s in self.chain.submitted if s.extrinsic_hash == extrinsic)
            if step.kind == "execute":
                return pc.decoded_call(_execution([(t.coldkey, t.amount_rao) for t in step.transfers]))
            function = "announce" if step.kind == "announce" else "remove_announcement"
            return pc.decoded_call(_decoded("Proxy", function, real=COLLECTOR, call_hash=step.call_hash))
        self.chain.extrinsic_call = extrinsic_call
        key = f"{PUBLIC_PREFIX}transfers/{self.announced['pass_day']}/announce.json"
        self.receipts = {key: json.loads(json.dumps(self.announced))}
        (self.batch,) = self.announced["batches"]
        self.transfers = copy.deepcopy(self.batch["transfers"])
        self.ids = sorted(pc.named_obligations(self.batch))

    def plan(self, *, archives=None, registry=None, covered=None, wanted=None, receipts=None):
        return asyncio.run(pc.recompute(
            head=self.chain.head, wanted=self.ids if wanted is None else wanted,
            covered=self.ids if covered is None else covered, archives=archives or Archives(self.refs),
            registry=registry or _registry(), chain=self.chain, receipts=receipts,
            heights=[self.standing["height"]], terms=TERMS, **KEYS))

    def check(self, transfers=None, *, plan=None, paid=None, elsewhere=None):
        return pc.check_batch(self.transfers if transfers is None else transfers, plan=plan or self.plan(),
                              announced_block=self.standing["height"], collector_coldkey=COLLECTOR,
                              paid=paid or {}, elsewhere=elsewhere or {})

    def execute(self, journal):
        """The delay passed, the next pass executes the batch; its receipt, published, says it paid."""
        self.chain.head += DAY
        executed = _delay_pass([o for o in self.obligations if o.task_id in self.collector], journal, self.chain,
                               collector=self.collector)
        (done,) = executed["batches"]
        assert done["state"] == po.BATCH_FINALIZED and done["extrinsic_hash"] and done["block_number"]
        key = f"{PUBLIC_PREFIX}transfers/{executed['pass_day']}/execute.json"
        return {**self.receipts, key: json.loads(json.dumps(executed))}, done

    def watch(self, receipts=None, *, listed=None, lines=None, **kwargs):
        """``listed``: the receipts the index lines are made from, when one served is not what was indexed;
        ``lines``: what changes the index as it is served."""
        receipts = self.receipts if receipts is None else receipts
        index = merge_index(None, [index_entry(r, k) for k, r in (listed or receipts).items()])
        if lines is not None:
            index = lines(copy.deepcopy(index))

        archives, registry = kwargs.pop("archives", Archives(self.refs)), kwargs.pop("registry", _registry())

        async def plan(**reads):
            return await pc.recompute(archives=archives, registry=registry, chain=self.chain, terms=TERMS, **KEYS,
                                      **reads)
        return asyncio.run(w.watch(base_url=BASE, chain=self.chain, compose=compose, payer=PAYER,
                                   collector_coldkey=COLLECTOR, fetch=_fetch(index, receipts), max_open_rao=10**15,
                                   plan=plan, **kwargs))


def _one(alerts, said):
    found = [a for a in alerts if said in a]
    assert found, (said, alerts)
    return found[0]


# --- what must stay clear -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("rewards", [{"5A": 0.01, "5B": 0.02}, {"5A": 0.0123456789, "5B": 0.0000271828}])
def test_the_recomputed_ledger_is_the_pass_s_and_its_batch_checks_out(payer_journal, rewards):
    # T1 and M5: the same archives give the same obligations, rounded down the same way, field by field.
    case = Case(payer_journal, {PAID: rewards})
    plan = case.plan()
    # The whole ledger, not only what the batch names (a share under the floor waits for a later pass).
    assert plan.obligations == {o.obligation_id: o for o in case.obligations}
    assert all(isinstance(o.amount_rao, int) for o in plan.obligations.values())
    assert case.check() == []
    result = case.watch()
    assert result.code == w.EXIT_OK and result.alerts == [] and result.unread == [], result


def test_one_destination_paid_for_several_orders_and_periods_in_one_transfer_checks_out(payer_journal):
    # T2 and T3: obligations of two orders and two work periods, one owner: one transfer, their sum.
    case = Case(payer_journal, {PAID: {"5A": 0.01}, OTHER: {"5A": 0.03}}, works=(WORK - 1, WORK),
                collector=(PAID, OTHER))
    (transfer,) = case.transfers
    assert len(transfer["obligation_ids"]) == 4
    assert case.check(plan=case.plan(registry=_registry(collector=(PAID, OTHER)))) == []


def test_a_hotkey_sold_after_its_work_is_paid_to_its_owner_at_the_end_of_the_period(payer_journal):
    # T4 against D2: the rules pay the owner at the end of the work period, not the owner now.
    end = None

    def owner(block):
        return "5ColdA" if end is None or block <= end else "5NewOwner"
    case = Case(payer_journal, {PAID: {"5A": 0.01}}, owners={"5A": owner})
    end = asyncio.run(case.chain.block_at(case.obligations[0].earn_at))
    assert case.check() == []
    sold = copy.deepcopy(case.transfers)
    sold[0]["coldkey"] = "5NewOwner"
    _one(case.check(sold), "was owned by 5ColdA at the end of its work period")


def test_a_batch_announced_before_its_obligations_are_due_is_an_alert_even_if_executable_after(payer_journal):
    # T5: the approved terms announce nothing ahead of its due time (announce_lead_hours 0). Judged at the time of the
    # announcement's block, read on the chain; not at a time projected from the head at 12 s a block.
    case = Case(payer_journal)
    plan = case.plan()
    height = case.standing["height"]
    due = max(o.due_at for o in case.obligations)
    assert plan.announced_at[height] >= due and case.check(plan=plan) == []
    plan.announced_at[height] = due - 3600
    alert = _one(case.check(plan=plan), "before it is due")
    assert f"announced in block {height}" in alert
    # Its block's time not read: said, never assumed.
    plan.announced_at = {}
    _one(case.check(plan=plan), f"the time of its announcement's block {height} was not read")


# --- amounts ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("delta", [1, -1])
def test_an_amount_off_by_one_rao_is_an_alert(payer_journal, delta):
    # M1 and M2: more or less than the archives owe, both.
    case = Case(payer_journal)
    off = copy.deepcopy(case.transfers)
    off[0]["amount_rao"] += delta
    alert = _one(case.check(off), "for obligations the archives value at")
    assert f"({'+' if delta > 0 else ''}{delta} rao)" in alert


def test_an_archive_settled_again_after_the_announcement_is_an_alert_with_both_amounts(payer_journal):
    # M3: the archive the pass read is not the one there now.
    case = Case(payer_journal, {PAID: {"5A": 0.01}})
    changed = copy.deepcopy(case.refs)
    changed[0].document["rewards_by_hotkey"]["5A"] = 0.02
    (transfer,) = case.transfers
    (now_owed,) = ob.build_ledger(changed, ceilings=_ceilings(PAID)).obligations
    alert = _one(case.check(plan=case.plan(archives=Archives(changed))), "for obligations the archives value at")
    assert f"pays {transfer['amount_rao']} rao" in alert and f"value at {now_owed.amount_rao} rao" in alert


def test_a_ceiling_changed_after_the_announcement_is_an_alert(payer_journal):
    # M4: a new rate at the same price values the archive anew; a new price leaves it unvalued (no obligation).
    case = Case(payer_journal, {PAID: {"5A": 0.01}})
    _one(case.check(plan=case.plan(registry=_registry(rate=200.0))), "for obligations the archives value at")
    with pytest.raises(LookupError, match="collector-rail archive"):
        case.plan(registry=_registry(price=2e-8))


@pytest.mark.parametrize("scenario, verdict", [
    # Late alone: the pass's own receipt, its batch no longer standing and never executed. The pass may announce what
    # settles it.
    ("late alone", "allowed"),
    # A paid batch the plan does not bear out blocks them, late debts or not. (The test's synthetic receipt is not a
    # whole receipt: the receipts' own check says so too.)
    ("paid, not borne out", "blocked (receipts, reconciliation)"),
    # So does a standing batch the archives no longer value as it was announced.
    ("standing, valued anew", "blocked (reconciliation)"),
])
def test_a_debt_late_alone_leaves_new_announcements_allowed_and_a_reconciliation_blocks_them(payer_journal, scenario,
                                                                                            verdict):
    if scenario == "late alone":
        case = Case(payer_journal)
        case.chain.announcements, case.chain.head = [], case.chain.head + w.GRACE_BLOCKS
        result = case.watch(late_seconds=0)
        assert len(result.alerts) == 2 and all(a.startswith("owed and in no batch") for a in result.alerts)
    elif scenario == "paid, not borne out":
        case = Case(payer_journal)
        mine, other = case.transfers
        receipts = _synthetic(case, [{**mine, "obligation_ids": mine["obligation_ids"] + other["obligation_ids"]}])
        case.chain.announcements, case.chain.head = [], case.chain.head + w.GRACE_BLOCKS
        result = case.watch(receipts=receipts, late_seconds=0)
        assert any("does not bear out what it says it paid" in a for a in result.alerts)
    else:
        case = Case(payer_journal, {PAID: {"5A": 0.01}})
        changed = copy.deepcopy(case.refs)
        changed[0].document["rewards_by_hotkey"]["5A"] = 0.02
        result = case.watch(archives=Archives(changed))
        assert any("for obligations the archives value at" in a for a in result.alerts)
    assert result.verdict() == verdict, result.alerts

# --- destinations -------------------------------------------------------------------------------------------------

def test_a_transfer_to_another_coldkey_is_an_alert(payer_journal):
    # D1.
    case = Case(payer_journal)
    moved = copy.deepcopy(case.transfers)
    moved[0]["coldkey"] = "5Elsewhere"
    _one(case.check(moved), "to 5Elsewhere, but its hotkey")


@pytest.mark.parametrize("whose, said", [("subnet", "the subnet owner's coldkey"),
                                         ("collector", "the collector's own coldkey")])
def test_a_transfer_to_the_subnet_owner_or_the_collector_is_an_alert(payer_journal, whose, said):
    # D3 and D4.
    case = Case(payer_journal)
    moved = copy.deepcopy(case.transfers)
    moved[0]["coldkey"] = case.chain.subnet[0] if whose == "subnet" else COLLECTOR
    _one(case.check(moved), said)


def test_a_hotkey_with_no_owner_at_the_end_of_its_period_paid_anyway_is_an_alert(payer_journal):
    # D5: the pass holds it; a batch paying it is not the pass's.
    case = Case(payer_journal, {PAID: {"5A": 0.01}})
    plan = case.plan()
    plan.owners = {oid: None for oid in plan.owners}
    _one(case.check(plan=plan), "had no owner at the end of its work period")


# --- what the plan does not contain -------------------------------------------------------------------------------

def test_an_obligation_the_archives_do_not_give_is_an_alert(payer_journal):
    # A1.
    case = Case(payer_journal)
    invented = copy.deepcopy(case.transfers)
    invented[0]["obligation_ids"] = ["0x" + "ab" * 32]
    _one(case.check(invented), "unknown to the recomputed ledger")


def test_an_obligation_of_a_task_off_the_collector_rail_is_an_alert(payer_journal):
    # A2: the weights pay it; paying it here too pays it twice.
    case = Case(payer_journal, {PAID: {"5A": 0.01}, NATIVE: {"5A": 0.01}})
    native = next(o for o in case.obligations if o.task_id == NATIVE)
    plan = case.plan()
    plan.owners[native.obligation_id] = "5ColdA"
    both = copy.deepcopy(case.transfers)
    both[0]["obligation_ids"].append(native.obligation_id)
    both[0]["amount_rao"] += native.amount_rao
    _one(case.check(both, plan=plan), f"its task {NATIVE} is not on the collector rail")


def test_an_obligation_from_before_the_rail_s_first_period_is_an_alert(payer_journal):
    # A3.
    case = Case(payer_journal)
    _one(case.check(plan=case.plan(registry=_registry(first=WORK + 1))), "before")


def test_an_obligation_not_due_when_announced_is_an_alert_whatever_the_head_s_time(payer_journal):
    # A4: anyone may execute once the delay has passed; the dispute window would be cut short. The block's own time
    # decides: the head's time, or a projection from it, does not.
    case = Case(payer_journal)
    plan = case.plan()
    plan.head_time = max(o.due_at for o in case.obligations) + 30 * 86400
    plan.announced_at[case.standing["height"]] = min(o.due_at for o in case.obligations) - 1
    _one(case.check(plan=plan), "before it is due")


def test_the_executable_block_is_the_chain_s_proxy_delay_not_the_receipt_s(payer_journal):
    # A receipt that publishes a longer delay would give the collector's coldkey less time than it says.
    case = Case(payer_journal)
    height = case.standing["height"]
    case.receipts = copy.deepcopy(case.receipts)
    (receipt,) = case.receipts.values()
    receipt["batches"][0]["announcement"].update({"delay": DAY * 3, "executable_from_block": height + DAY * 3})
    assert case.watch().alerts == []
    lying = copy.deepcopy(case.receipts)
    next(iter(lying.values()))["batches"][0]["transfers"][0]["amount_rao"] += 1
    alert = _one(case.watch(receipts=lying).alerts, "for obligations the archives value at")
    assert alert.endswith(f"before block {height + DAY}")
    # And its standing past the chain's delay, not the receipt's, is what makes it late.
    case.chain.head = height + DAY + w.LATE_BLOCKS
    _one(case.watch().alerts, f"executable since block {height + DAY} and still not executed")


def test_an_obligation_the_chain_shows_paid_is_an_alert(payer_journal):
    # A5: paid by an earlier batch, its execution finalized with one StakeTransferred per transfer, named again.
    case = Case(payer_journal)
    receipts, done = case.execute(payer_journal)
    plan = case.plan(receipts=receipts)
    assert set(plan.paid) == set(case.ids) and plan.alerts == []
    _one(case.check(plan=plan, paid=plan.paid), f"again: {done['extrinsic_hash']}")


def _receipt_of(day="2026-11-28", **sections):
    """A published receipt of its own listing ``sections`` (``batches=[...]``, ``recovered=[...]``): an execution's,
    its totals those of the transfers it shows paid, as a pass closes one."""
    shown = {str(b["batch_id"]): b for name in ("unreported", "recovered", "batches") for b in sections.get(name, [])}
    paid = [b for b in shown.values()
            if b.get("state") in po.PAID and b.get("kind", po.KIND_TRANSFERS) == po.KIND_TRANSFERS]
    return {"schema": po.PAYOUT_RECEIPT_SCHEMA, "mode": po.MODE_EXECUTE, "pass_day": day,
            "paid": {"rao": sum(t["amount_rao"] for b in paid for t in b["transfers"]),
                     "transfers": sum(len(b["transfers"]) for b in paid)},
            "burned": {"rao": 0}, **sections}


def _forged(case, batch, **change):
    """The published receipts plus one that shows ``batch`` paid, changed by ``change``."""
    paid = {**copy.deepcopy(batch), "state": po.BATCH_FINALIZED, "batch_id": "forged", **change}
    return {**case.receipts,
            f"{PUBLIC_PREFIX}transfers/2026-11-27/paid.json": _receipt_of("2026-11-27", batches=[paid])}


@pytest.mark.parametrize("change, said", [
    ({"extrinsic_hash": "0x" + "cd" * 32, "block_number": 5}, "is not in block 5"),
    ({"extrinsic_hash": None}, "names no extrinsic and block"),
    ("later", "past the finalized head"),
    ("failed", "did not succeed"),
    ("other destination", "runs a call 1 that is not the batch's: destination_coldkey"),
])
def test_a_receipt_that_says_paid_pays_nothing_until_the_chain_bears_it_out(payer_journal, change, said):
    # The rule: an obligation counts paid only on a finalized execution whose transfer events match.
    case = Case(payer_journal)
    receipts, done = case.execute(payer_journal)
    (executed,) = [inclusion for digest, inclusion in case.chain.blocks[done["block_number"]]
                   if digest == done["extrinsic_hash"]]
    if change == "later":
        change = {"block_number": case.chain.head + 1}
    elif change == "failed":
        case.chain.blocks[done["block_number"]] = [(done["extrinsic_hash"],
                                                    dataclasses.replace(executed, success=False))]
        change = {}
    elif change == "other destination":
        change = {"transfers": [{**t, "coldkey": "5Elsewhere"} for t in done["transfers"]]}
    forged = _forged(case, done, **change)
    forged.pop(next(k for k in receipts if k.endswith("execute.json")), None)
    plan = case.plan(receipts=forged)
    assert plan.paid == {}
    _one(plan.alerts, said)
    _one(plan.alerts, "the chain does not bear it out")
    # The batch it names stands: not paid again. Its obligations, once late, are owed.
    assert case.check(plan=plan, paid=plan.paid) == []
    case.chain.announcements = []
    case.chain.head += w.GRACE_BLOCKS
    result = case.watch(receipts=forged, late_seconds=0)
    _one(result.alerts, "the chain does not bear it out")
    _one(result.alerts, "owed and in no batch")


def test_a_batch_the_receipt_itself_says_mismatched_is_an_alert_and_pays_nothing(payer_journal):
    # The rule: a reconciliation that fails is an alert, whatever the payer said of it.
    case = Case(payer_journal)
    _, done = case.execute(payer_journal)
    plan = case.plan(receipts=_forged(case, done, state=po.BATCH_MISMATCH, transfers=[
        {**t, "coldkey": "5Elsewhere"} for t in done["transfers"]]))
    assert plan.paid == {}
    _one(plan.alerts, "shown mismatch: the chain does not bear it out")
    assert not [n for n in plan.notes if "does not bear it out" in n]


# --- the execution is its batch's announcement, executed ----------------------------------------------------------

def _owed_at_the_watch(case, receipts, said):
    """The batch's obligations, its execution not borne out, are owed once late; the watch says why."""
    case.chain.head += w.GRACE_BLOCKS
    result = case.watch(receipts=receipts, late_seconds=0)
    _one(result.alerts, said)
    _one(result.alerts, "owed and in no batch")


def _pairs(transfers):
    return [(t["coldkey"], t["amount_rao"]) for t in transfers]


@pytest.mark.parametrize("change, said", [
    ("delegate", f"executes an announcement of {OTHER_ACCOUNT}, not of the payer {PAYER}"),
    ("real", f"runs its call as {OTHER_ACCOUNT}, not as the collector's coldkey"),
    ("recipient", f"runs a call 1 that is not the batch's: destination_coldkey {OTHER_ACCOUNT}"),
    ("amount", "runs a call 1 that is not the batch's: alpha_amount"),
    ("order", "runs a call 1 that is not the batch's: destination_coldkey"),
    ("fewer", "runs 1 call(s) for the batch's 2 transfer(s)"),
    ("hotkey", f"hotkey {OTHER_ACCOUNT} where the batch's transfer 1 has {COLLECTOR_HOT}"),
    ("subnet", "origin_netuid 82 where the batch's transfer 1 has 81"),
    ("proxy", "is Proxy.proxy, not Proxy.proxy_announced"),
    ("batch", "is Utility.batch_all, not Proxy.proxy_announced"),
    ("not atomic", "runs Utility.batch, not the batch's Utility.batch_all"),
    ("move_stake", "runs SubtensorModule.move_stake as its call 2, not SubtensorModule.transfer_stake"),
    ("balances", "runs Balances.transfer_keep_alive as its call 1, not SubtensorModule.transfer_stake"),
])
def test_an_execution_that_is_not_its_batch_s_announcement_pays_nothing(payer_journal, change, said):
    # The rule: the delegate, the real account and the inner call recomposed from the batch's transfers, compared
    # to the rao. The events are the batch's own each time: only the call differs.
    case = Case(payer_journal)
    receipts, done = case.execute(payer_journal)
    pairs = _pairs(done["transfers"])
    assert len(pairs) == 2
    call = {
        "delegate": lambda: _execution(pairs, delegate=OTHER_ACCOUNT),
        "real": lambda: _execution(pairs, real=OTHER_ACCOUNT),
        "recipient": lambda: _execution([(OTHER_ACCOUNT, pairs[0][1])] + pairs[1:]),
        "amount": lambda: _execution([(pairs[0][0], pairs[0][1] + 1)] + pairs[1:]),
        "order": lambda: _execution(pairs[::-1]),
        "fewer": lambda: _execution(pairs[:1]),
        "hotkey": lambda: _execution(pairs, hotkey=OTHER_ACCOUNT),
        "subnet": lambda: _execution(pairs, netuid=82),
        "proxy": lambda: _execution(pairs, outer="proxy"),
        "batch": lambda: _execution(pairs, outer="batch"),
        "not atomic": lambda: _execution(pairs, inner="batch"),
        # The five arguments the batch's transfer has, under another call's name.
        "move_stake": lambda: _execution(pairs, renamed=(2, ("SubtensorModule", "move_stake"))),
        "balances": lambda: _execution(pairs, renamed=(1, ("Balances", "transfer_keep_alive"))),
    }[change]()
    case.calls[(done["extrinsic_hash"], done["block_number"])] = call
    plan = case.plan(receipts=receipts)
    assert plan.paid == {}
    alert = _one(plan.alerts, said)
    assert "the chain does not bear it out" in alert and "Its obligations are not counted paid" in alert
    _owed_at_the_watch(case, receipts, said)


def test_the_call_the_node_decodes_and_the_call_the_ledger_composes_read_alike():
    # The node decodes arguments as a list of {name, value}; a composed call holds them by name, its inner calls
    # as objects, an account possibly as a MultiAddress.
    pairs = [("5ColdA", 7), ("5ColdB", 9)]
    node = pc.decoded_call(_execution(pairs))
    inner = [SimpleNamespace(value={"call_module": "SubtensorModule", "call_function": "transfer_stake",
                                    "call_args": {"destination_coldkey": coldkey, "hotkey": COLLECTOR_HOT,
                                                  "origin_netuid": 81, "destination_netuid": 81,
                                                  "alpha_amount": amount}}) for coldkey, amount in pairs]
    composed = pc.decoded_call(SimpleNamespace(value={
        "call_module": "Proxy", "call_function": "proxy_announced",
        "call_args": {"delegate": {"Id": PAYER}, "real": COLLECTOR, "force_proxy_type": "Transfer",
                      "call": SimpleNamespace(value={"call_module": "Utility", "call_function": "batch_all",
                                                     "call_args": {"calls": inner}})}}))
    transfers = [{"coldkey": coldkey, "amount_rao": amount} for coldkey, amount in pairs]
    for call in (node, composed):
        assert pc.execution_differs(call, transfers, **KEYS) is None
    assert pc.decoded_call({"call_module": "Proxy"}) is None and pc.decoded_call("0x00") is None
    assert "carries no call" in pc.execution_differs(None, transfers, **KEYS)


class _Blocks:
    """An archive node's blocks, as ``chain.read_block`` gives them, each one's number standing for its hash."""

    def __init__(self, blocks):
        self.substrate = self
        self.blocks = blocks

    async def get_block_hash(self, number):
        return number

    async def read(self, block_hash):
        return self.blocks.get(int(block_hash))


def test_the_archive_chain_reads_the_call_an_extrinsic_carries(monkeypatch):
    monkeypatch.setattr("reliquary.infrastructure.chain.read_block", _Blocks.read)
    mine, other = "0x" + "ab" * 32, "0x" + "cd" * 32
    extrinsic = SimpleNamespace(extrinsic_hash=bytes.fromhex("ab" * 32),
                                value={"address": PAYER, "call": _execution([("5ColdA", 7)])})
    block = {"header": {"hash": "0x" + "01" * 32},
             "extrinsics": [SimpleNamespace(extrinsic_hash=other, value={"call": _decoded("Timestamp", "set")}),
                            extrinsic]}
    garbled = {"header": {"hash": "0x" + "02" * 32},
               "extrinsics": [SimpleNamespace(extrinsic_hash=mine, value={"call": "0x0102"})]}
    chain = pc.ArchiveChain(_Blocks({5: block, 6: garbled}), netuid=81, collector_coldkey=COLLECTOR,
                            collector_hotkey=COLLECTOR_HOT, payer=PAYER)
    call = asyncio.run(chain.extrinsic_call(mine.upper().replace("0X", "0x"), 5))
    assert pc.execution_differs(call, [{"coldkey": "5ColdA", "amount_rao": 7}], **KEYS) is None
    assert asyncio.run(chain.extrinsic_call("0x" + "ee" * 32, 5)) is None
    with pytest.raises(po.ChainReadError, match="carries a call that cannot be read"):
        asyncio.run(chain.extrinsic_call(mine, 6))
    with pytest.raises(po.ChainReadError, match="could not be fetched"):
        asyncio.run(chain.extrinsic_call(mine, 7))
    with pytest.raises(ValueError, match="not an extrinsic's hash"):
        asyncio.run(chain.extrinsic_call(None, 5))


class _Composer:
    """An archive node read through the pinned SDK (async-substrate-interface 2.2.1): ``compose_call`` given a
    block's hash encodes with the runtime of that block's parent (``init_runtime`` reads the version and the metadata
    there), given none with the head's. ``upgrades`` maps a block to the runtime its state holds from its end on."""

    def __init__(self, upgrades, *, head=110, encodes=True):
        self.substrate = self
        self.upgrades, self.head, self.encodes = upgrades, head, encodes
        self.numbers = {"0x%064x" % n: n for n in range(1, head + 1)}
        self.composed, self.made = [], []

    def runtime_after(self, number):
        return self.upgrades[max(b for b in self.upgrades if b <= number)]

    async def get_block_hash(self, block_id):
        return "0x%064x" % block_id if 1 <= block_id <= self.head else None

    async def compose_call(self, call_module, call_function, call_params=None, block_hash=None):
        runtime = self.runtime_after((self.head if block_hash is None else self.numbers[block_hash]) - 1)
        self.composed.append((call_module, call_function, block_hash, runtime))
        made = SimpleNamespace(params=call_params, data=SimpleNamespace(data=json.dumps(
            [runtime, call_module, call_function, repr(call_params)]).encode() if self.encodes else None))
        self.made.append(made)
        return made


def test_the_archive_chain_hashes_an_executed_batch_with_the_runtime_that_executed_its_block():
    # The runtime changes between N-2 and N-1: block 99 enacts 301, block 100 enacts 302. Block 100 was executed by
    # 301, the runtime in block 99's state. The SDK takes a hash's parent, so the reader gives it block 100's own
    # hash: block 99's would compose with 300 (N-2), block 101's or the head's with 302.
    node = _Composer({0: 300, 99: 301, 100: 302})
    chain = pc.ArchiveChain(node, netuid=81, collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT,
                            payer=PAYER)
    pairs = [("5ColdA", 7), ("5ColdB", 9)]
    got = asyncio.run(chain.batch_hash_at(pairs, 100))
    at_100 = "0x%064x" % 100
    assert node.composed == [("SubtensorModule", "transfer_stake", at_100, 301)] * 2 + [
        ("Utility", "batch_all", at_100, 301)]
    assert [made.params for made in node.made[:2]] == [
        {"destination_coldkey": coldkey, "hotkey": COLLECTOR_HOT, "origin_netuid": 81, "destination_netuid": 81,
         "alpha_amount": amount} for coldkey, amount in pairs]
    assert node.made[2].params == {"calls": node.made[:2]}
    assert got == "0x" + hashlib.blake2b(node.made[2].data.data, digest_size=32).hexdigest()

    def encoded_with(runtime):
        calls = [SimpleNamespace(params=made.params, data=SimpleNamespace(data=json.dumps(
            [runtime, "SubtensorModule", "transfer_stake", repr(made.params)]).encode())) for made in node.made[:2]]
        batch = json.dumps([runtime, "Utility", "batch_all", repr({"calls": calls})]).encode()
        return "0x" + hashlib.blake2b(batch, digest_size=32).hexdigest()

    assert got == encoded_with(301) and got not in (encoded_with(300), encoded_with(302))
    # Block 99 was executed by 300, the runtime in block 98's state.
    assert asyncio.run(chain.batch_hash_at(pairs, 99)) == encoded_with(300)
    with pytest.raises(po.ChainReadError, match="no hash for block 111"):
        asyncio.run(chain.batch_hash_at(pairs, 111))
    with pytest.raises(po.ChainReadError, match="could not be encoded"):
        asyncio.run(pc.ArchiveChain(_Composer({0: 300}, encodes=False), netuid=81, collector_coldkey=COLLECTOR,
                                    collector_hotkey=COLLECTOR_HOT, payer=PAYER).batch_hash_at(pairs, 100))


class _Node:
    """An archive node's blocks, their times and the hotkeys' owners: one storage request answers for several
    (``state_queryStorageAt``). ``times``: each block's time, from block 1 on; ``spoil`` changes an answer before it
    is given. What was asked is kept."""

    def __init__(self, *, times=(), owners=None, spoil=None):
        self.substrate, self.times, self.owners, self.spoil = self, list(times), owners or {}, spoil
        self.asked, self.timed = [], []

    async def get_block_hash(self, number):
        return "0x%064x" % number

    async def get_chain_finalised_head(self):
        return "0x%064x" % len(self.times)

    async def get_block_number(self, block_hash):
        return int(block_hash, 16)

    async def get_timestamp(self, block_hash=None):
        self.timed.append(int(block_hash, 16))
        return datetime.fromtimestamp(self.times[int(block_hash, 16) - 1], tz=timezone.utc)

    async def create_storage_key(self, module, function, params, block_hash=None):
        assert (module, function) == ("SubtensorModule", "Owner")
        return SimpleNamespace(to_hex=lambda: "0x" + params[0].encode().hex().upper())

    async def rpc_request(self, method, params):
        keys, block_hash = params
        hotkeys = [bytes.fromhex(key[2:]).decode() for key in keys]
        self.asked.append((method, hotkeys, block_hash))
        answer = {"jsonrpc": "2.0", "result": [{"block": block_hash, "changes": [
            [key, self.owners.get(hotkey)] for key, hotkey in zip(keys, hotkeys)]}]}
        return answer if self.spoil is None else self.spoil(answer)

    def chain(self):
        return pc.ArchiveChain(self, netuid=81, collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT,
                               payer=PAYER)


ALICE, ALICE_KEY = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY", (
    "0xd43593c715fdd31c61141abd04a99fd6822c8558854ccde39a5684e7a56da27d")


def test_the_owners_of_many_hotkeys_are_one_request_at_the_block_s_hash(monkeypatch):
    node = _Node(owners={"5A": ALICE_KEY, "5B": "0x" + ALICE_KEY[2:].upper(), "5Zero": "0x" + "00" * 32})
    read = node.chain().hotkey_owners
    # A hotkey the chain holds no owner for, and one it gives the zero account, had none.
    assert asyncio.run(read(["5B", "5A", "5Zero", "5None", "5A"], 42)) == {
        "5A": ALICE, "5B": ALICE, "5None": None, "5Zero": None}
    assert node.asked == [("state_queryStorageAt", ["5A", "5B", "5None", "5Zero"], "0x%064x" % 42)]
    # None asked for: the node is not.
    assert asyncio.run(read([], 42)) == {} and len(node.asked) == 1
    # Past OWNERS_ASKED of them, as many requests as it takes.
    monkeypatch.setattr(pc, "OWNERS_ASKED", 2)
    assert asyncio.run(read(["5A", "5B", "5C", "5D", "5E"], 43)) == {
        "5A": ALICE, "5B": ALICE, "5C": None, "5D": None, "5E": None}
    assert [hotkeys for _, hotkeys, _ in node.asked[1:]] == [["5A", "5B"], ["5C", "5D"], ["5E"]]


def _changes(change):
    def spoil(answer):
        change(answer["result"][0]["changes"])
        return answer
    return spoil


@pytest.mark.parametrize("spoil", [
    _changes(lambda changes: changes.pop()),
    _changes(lambda changes: changes.append(["0x" + b"5C".hex(), ALICE_KEY])),
    _changes(lambda changes: changes.__setitem__(1, ["0x" + b"5C".hex(), ALICE_KEY])),
    _changes(lambda changes: changes.__setitem__(1, changes[0])),
    _changes(lambda changes: changes.append(changes[0])),
    _changes(lambda changes: changes.__setitem__(1, [changes[1][0]])),
    _changes(lambda changes: changes.__setitem__(1, None)),
    _changes(lambda changes: changes[1].__setitem__(1, "0x")),
    _changes(lambda changes: changes[1].__setitem__(1, ALICE_KEY[:-2])),
    _changes(lambda changes: changes[1].__setitem__(1, ALICE_KEY[2:])),
    _changes(lambda changes: changes[1].__setitem__(1, 0)),
    _changes(lambda changes: changes[1].__setitem__(1, [ALICE_KEY])),
    lambda answer: {"result": [{**answer["result"][0], "block": "0x%064x" % 41}]},
    lambda answer: {"result": [{"changes": answer["result"][0]["changes"]}]},
    lambda answer: {"result": [{**answer["result"][0], "changes": None}]},
    lambda answer: {"result": answer["result"] * 2},
    lambda answer: {"result": []},
    lambda answer: {"result": None},
    lambda answer: {"jsonrpc": "2.0"},
    lambda answer: None,
])
def test_an_answer_that_is_not_one_owner_for_each_hotkey_at_the_block_cannot_be_read(spoil):
    # Never read as a hotkey that had no owner: its work would be held for a person, and its batch rejected.
    node = _Node(owners={"5A": ALICE_KEY, "5B": ALICE_KEY}, spoil=spoil)
    with pytest.raises(po.ChainReadError, match="could not be read at block 42"):
        asyncio.run(node.chain().hotkey_owners(["5A", "5B"], 42))


def test_an_error_the_node_answers_for_the_owners_is_raised():
    from async_substrate_interface.errors import SubstrateRequestException

    def refused(answer):
        raise SubstrateRequestException("Too Many Requests, apply for a higher rate limit")
    with pytest.raises(po.ChainRateLimited):
        asyncio.run(_Node(spoil=refused).chain().hotkey_owners(["5A"], 42))


@pytest.mark.parametrize("skipped, gap, most", [(0.0, 0, 3), (0.02, 0, 6), (0.0, 3_600, 15), (0.2, 3_600, 18)])
def test_the_block_at_a_time_is_found_in_few_reads(skipped, gap, most):
    import bisect
    import random

    # Blocks 12 s apart, a few a little early or late, some skipped, and none for a while after the 3,000th.
    draw, times, moment = random.Random(81), [], float(T0)
    for number in range(6_000):
        moment += 12.0 * (1 + (draw.random() < skipped) * draw.randint(1, 5)) + gap * (number == 3_000)
        times.append(moment + draw.choice((0.0, 0.0, 0.0, 0.4, -0.3)))
    ends = [times[0] + 4_320 * n for n in range(1, int((times[-1] - times[0]) // 4_320))]
    node = _Node(times=times)
    chain, reads = node.chain(), []
    for at in [*ends, times[2_999], times[2_999] + 1, times[3_000] - 0.5, times[3_000], times[-2], times[-1] - 0.1]:
        before = len(node.timed)
        assert asyncio.run(chain.block_at(at)) == bisect.bisect_right(times, at)
        reads.append(len(node.timed) - before)
    # Each block's time is read once: the next search starts from those read.
    assert len(node.timed) == len(set(node.timed)) and max(reads) <= most, reads
    # At the head's time or past it, the head.
    for at in (times[-1], times[-1] + 60):
        assert asyncio.run(node.chain().block_at(at)) == len(times)


def _replace_events(case, done, events):
    block = case.chain.blocks[done["block_number"]]
    case.chain.blocks[done["block_number"]] = [
        (digest, dataclasses.replace(inclusion, events=tuple(events(inclusion.events))))
        if digest == done["extrinsic_hash"] else (digest, inclusion) for digest, inclusion in block]


@pytest.mark.parametrize("events, said", [
    (lambda got: [e for e in got if e.get("event") != "ProxyExecuted"], "did not run the batch"),
    (lambda got: [_executed({"Err": {"Module": {"index": 7, "error": "0x09000000"}}}) if e.get("event") ==
                  "ProxyExecuted" else e for e in got], "did not run the batch"),
    (lambda got: list(got) + [_executed({"Ok": ()})], "did not run the batch"),
    (lambda got: [e for e in got if e.get("event") != "StakeTransferred"]
     + [next(e for e in got if e.get("event") == "StakeTransferred")], "StakeTransferred destinations"),
])
def test_an_execution_whose_proxied_call_did_not_run_or_whose_transfers_differ_pays_nothing(payer_journal, events,
                                                                                              said):
    # Its call is the batch's; what it did is not.
    case = Case(payer_journal)
    receipts, done = case.execute(payer_journal)
    _replace_events(case, done, events)
    plan = case.plan(receipts=receipts)
    assert plan.paid == {}
    _one(plan.alerts, said)
    _owed_at_the_watch(case, receipts, said)


@pytest.mark.parametrize("change", [{"batch_id": "another"}, "other obligations"])
def test_two_batches_that_claim_one_execution_are_alerts_and_pay_nothing(payer_journal, change):
    # One inclusion settles one batch: another batch, or the same batch saying it paid other obligations, claiming
    # the same extrinsic leaves all of them unsettled.
    case = Case(payer_journal)
    receipts, done = case.execute(payer_journal)
    if change == "other obligations":
        change = {"batch_id": done["batch_id"], "transfers": [
            {**t, "obligation_ids": other["obligation_ids"]} for t, other in zip(done["transfers"],
                                                                                done["transfers"][::-1])]}
        assert change["transfers"] != done["transfers"]
    claim = _receipt_of("2026-11-27", batches=[{**done, **change}])
    claimed = {**receipts, f"{PUBLIC_PREFIX}transfers/2026-11-27/claim.json": claim}
    plan = case.plan(receipts=claimed)
    assert plan.paid == {}
    alert = _one(plan.alerts, f"2 different batches claim extrinsic {done['extrinsic_hash']} in block "
                              f"{done['block_number']}")
    assert "None of their obligations is counted paid" in alert
    _owed_at_the_watch(case, claimed, "different batches claim extrinsic")


def test_the_same_batch_published_again_is_counted_once_and_is_no_alert(payer_journal):
    case = Case(payer_journal)
    receipts, done = case.execute(payer_journal)
    again = copy.deepcopy(done)
    again["extrinsic_hash"] = again["extrinsic_hash"].upper().replace("0X", "0x")
    republished = {**receipts,
                   f"{PUBLIC_PREFIX}transfers/2026-11-27/again.json": _receipt_of("2026-11-27", recovered=[again]),
                   f"{PUBLIC_PREFIX}transfers/2026-11-28/again.json": _receipt_of(batches=[copy.deepcopy(done)])}
    plan = case.plan(receipts=republished)
    assert set(plan.paid) == set(case.ids) and plan.alerts == []
    assert set(plan.paid.values()) == {done["extrinsic_hash"]}


def test_an_obligation_two_executions_paid_is_an_alert(payer_journal):
    # Both executions are borne out: the obligations were paid twice.
    case = Case(payer_journal)
    receipts, done = case.execute(payer_journal)
    second, block = "0x" + "bb" * 32, case.chain.head
    (inclusion,) = [i for d, i in case.chain.blocks[done["block_number"]] if d == done["extrinsic_hash"]]
    case.chain.blocks.setdefault(block, []).append((second, dataclasses.replace(inclusion, block_number=block)))
    case.calls[(second, block)] = _execution(_pairs(done["transfers"]))
    twice = {**receipts, f"{PUBLIC_PREFIX}transfers/2026-11-28/twice.json": _receipt_of(batches=[
        {**done, "batch_id": "twice", "extrinsic_hash": second, "block_number": block}])}
    plan = case.plan(receipts=twice)
    assert set(plan.paid) == set(case.ids)
    for oid in case.ids:
        _one(plan.alerts, f"obligation {oid} is paid by 2 executions the chain bears out")


# --- what an execution says it paid, against the plan ------------------------------------------------------------

def _synthetic(case, transfers, *, announced="executed", on_chain="consumed", early=False, batch_id="synthetic",
               consumed=None):
    """A batch the payer announced in block B and executed a day later in block N, shown paid by a receipt of its
    own. Its execution on the chain is the real one of its transfers (the call recomposed from them, one
    StakeTransferred each, its proxied call run), whatever obligations they name. ``announced``: the hash its
    receipt names ("executed": the executed call's, None: no announcement); ``on_chain``: the announcement the
    chain shows standing at the end of block N - 1 ("older copy": one of the same call 50 blocks before B, which
    the execution consumed instead of B's; "two copies": that one and B's, both consumed); ``early``: B is block
    5, long before anything was due; ``consumed``: the blocks of the announcements its receipt says the execution
    consumed (``consumed_blocks``), when it names them."""
    pairs = _pairs(transfers)
    announced_in = 5 if early else case.chain.head
    block = announced_in + DAY
    case.chain.head = max(case.chain.head, block + 1)
    extrinsic = "0x" + hashlib.blake2b(f"{batch_id}/{block}".encode(), digest_size=32).hexdigest()
    executed = asyncio.run(case.chain.batch_hash_at(pairs, block))
    moved = [{"module": "SubtensorModule", "event": "StakeTransferred",
              "attributes": [COLLECTOR, coldkey, COLLECTOR_HOT, 81, 81, amount]} for coldkey, amount in pairs]
    case.chain.blocks.setdefault(block, []).append((extrinsic, po.Inclusion(
        block_number=block, block_hash=f"0x{block:064x}", success=True,
        events=tuple(moved + [_executed({"Ok": ()}), _SUCCESS]), fee_rao=125_000, error=None)))
    case.calls[(extrinsic, block)] = _execution(pairs)
    standing = {"real": COLLECTOR, "call_hash": executed, "height": announced_in}
    named = announced_in
    before, after = {
        "consumed": ([standing], []),
        "other hash": ([{**standing, "call_hash": "0x" + "66" * 32}], []),
        "other account": ([{**standing, "real": OTHER_ACCOUNT}], []),
        "too recent": ([{**standing, "height": block - DAY + 1}], []),
        "elsewhere": ([{**standing, "height": announced_in - 1}], []),
        "still standing": ([standing], [standing]),
        "older copy": ([{**standing, "height": announced_in - 50}], []),
        "two copies": ([{**standing, "height": announced_in - 50}, standing], []),
    }[on_chain]
    if on_chain == "too recent":
        named = block - DAY + 1
    case.history[block - 1], case.history[block] = before, after
    batch = {"batch_id": batch_id, "kind": po.KIND_TRANSFERS, "state": po.BATCH_FINALIZED, "extrinsic_hash": extrinsic,
             "block_number": block, "transfers": copy.deepcopy(transfers)}
    if announced is not None:
        batch["announcement"] = {"call_hash": executed if announced == "executed" else announced,
                                 "announced_block": named}
        if consumed is not None:
            batch["announcement"]["consumed_blocks"] = [b if isinstance(b, (bool, str)) or b is None else
                                                        announced_in + b for b in consumed] \
                if isinstance(consumed, list) else consumed
    return {**case.receipts, f"{PUBLIC_PREFIX}transfers/2026-11-28/{batch_id}.json": _receipt_of(batches=[batch])}


def _late_at_the_watch(case, receipts, said=None):
    """No batch stands any more: what the receipts say was paid, and is not settled, is owed once late."""
    case.chain.announcements = []
    case.chain.head += w.GRACE_BLOCKS
    result = case.watch(receipts=receipts, late_seconds=0)
    if said:
        _one(result.alerts, said)
    return [a for a in result.alerts if a.startswith("owed and in no batch")]


def test_an_execution_that_pays_what_its_receipt_says_settles_it(payer_journal):
    # The control: the same execution as below, naming only its own obligation, settles it, and only it.
    case = Case(payer_journal)
    mine, other = case.transfers
    receipts = _synthetic(case, [mine])
    plan = case.plan(receipts=receipts)
    assert plan.alerts == [] and set(plan.paid) == set(mine["obligation_ids"])
    # Its obligations' owners are read for it, though no standing batch names them.
    assert set(case.plan(receipts=receipts, wanted=[], covered=[]).paid) == set(mine["obligation_ids"])
    late = _late_at_the_watch(case, receipts)
    assert len(late) == 1 and other["coldkey"] in late[0] and mine["coldkey"] not in late[0]


def test_a_valid_transfer_that_names_another_s_obligation_settles_nothing_and_the_other_stays_owed(payer_journal):
    # The review's case: a real transfer to a real miner, whose receipt also names another miner's obligation. It
    # used to settle both, and the other's late alert disappeared.
    case = Case(payer_journal)
    mine, other = case.transfers
    receipts = _synthetic(case, [{**mine, "obligation_ids": mine["obligation_ids"] + other["obligation_ids"]}])
    plan = case.plan(receipts=receipts)
    assert plan.paid == {}
    alert = _one(plan.alerts, "the plan does not bear out what it says it paid")
    assert f"pays {mine['amount_rao']} rao for obligations the archives value at " \
           f"{mine['amount_rao'] + other['amount_rao']} rao" in alert
    assert f"pays obligation {other['obligation_ids'][0]} to {mine['coldkey']}, but its hotkey" in alert
    assert "Its obligations are not counted paid" in alert
    late = _late_at_the_watch(case, receipts, "the plan does not bear out what it says it paid")
    assert any(other["coldkey"] in a for a in late) and any(mine["coldkey"] in a for a in late)


@pytest.mark.parametrize("change, said", [
    ("unknown", "which the archives do not give: unknown to the recomputed ledger"),
    ("other rail", "which the collector never pays: its task order-gen-collector-2 is not on the collector rail"),
    ("not the owner", "but its hotkey 5A was owned by 5ColdA at the end of its work period"),
    ("one rao more", "(+1 rao)"),
    ("one rao less", "(-1 rao)"),
    ("before due", "before it is due"),
])
def test_an_execution_whose_receipt_says_it_paid_what_the_plan_does_not_owe_settles_nothing(payer_journal, change,
                                                                                            said):
    case = Case(payer_journal, {PAID: {"5A": 0.01, "5B": 0.02}, OTHER: {"5A": 0.01}})
    mine = next(t for t in case.transfers if t["coldkey"] == "5ColdA")
    owed = case.plan().obligations
    early = False
    if change == "unknown":
        transfers = [{**mine, "obligation_ids": ["0x" + "ab" * 32]}]
    elif change == "other rail":
        (o,) = [o for o in owed.values() if o.task_id == OTHER]
        transfers = [{"coldkey": "5ColdA", "amount_rao": o.amount_rao, "obligation_ids": [o.obligation_id]}]
    elif change == "not the owner":
        transfers = [{**mine, "coldkey": "5ColdB"}]
    elif change in ("one rao more", "one rao less"):
        transfers = [{**mine, "amount_rao": mine["amount_rao"] + (1 if change == "one rao more" else -1)}]
    else:
        transfers, early = [mine], True
    receipts = _synthetic(case, transfers, early=early)
    plan = case.plan(receipts=receipts)
    assert plan.paid == {}
    alert = _one(plan.alerts, "the plan does not bear out what it says it paid")
    assert said in alert, alert
    if change == "before due":
        assert "announced in block 5 at" in alert
    assert _late_at_the_watch(case, receipts, "the plan does not bear out what it says it paid")


@pytest.mark.parametrize("announced, said", [
    (None, "its receipt names no announcement"),
    ("0x" + "77" * 32, "not the one its receipt says the batch announced"),
])
def test_an_execution_that_is_not_the_announcement_its_receipt_names_settles_nothing(payer_journal, announced, said):
    # Tied to the batch's announcement: the hash composed from its transfers is the one its receipt announced. A batch
    # paid at once, with no announcement, is out of this watch's reach: never counted paid.
    case = Case(payer_journal)
    mine, _ = case.transfers
    receipts = _synthetic(case, [mine], announced=announced)
    plan = case.plan(receipts=receipts)
    assert plan.paid == {}
    alert = _one(plan.alerts, said)
    assert "the chain does not bear it out" in alert
    assert _late_at_the_watch(case, receipts, said)


@pytest.mark.parametrize("on_chain, said", [
    ("other hash", "no announcement of its call"),
    ("other account", "no announcement of its call"),
    ("too recent", "stood for the proxy's delay of 7200 blocks"),
    ("elsewhere", "its receipt says the batch was announced in block"),
    ("still standing", "this execution did not consume it"),
    ("no proxy", "the payer held no proxy of the collector's coldkey"),
])
def test_an_execution_whose_consumed_announcement_the_chain_does_not_show_settles_nothing(payer_journal, on_chain,
                                                                                          said):
    # The announcement an execution consumed, found on the chain: the payer's, of the collector's coldkey and of the
    # executed call's hash, standing for the proxy's delay at the end of the block before, gone at the end of its
    # own, in the block its receipt names. Another hash or account in that block, one too recent for the delay, one
    # in another block, one still standing after, or no proxy of the payer's type: none consumed.
    case = Case(payer_journal)
    mine, _ = case.transfers
    receipts = _synthetic(case, [mine], on_chain="consumed" if on_chain == "no proxy" else on_chain)
    if on_chain == "no proxy":
        case.chain.proxies = [{"delegate": PAYER, "proxy_type": "Staking", "delay": 0}]
    plan = case.plan(receipts=receipts)
    assert plan.paid == {}
    alert = _one(plan.alerts, said)
    assert "the chain does not bear it out" in alert
    if on_chain in ("other hash", "other account"):
        assert "(announced in: none)" in alert
    if on_chain == "too recent":
        assert "(announced in: block " in alert


@pytest.mark.parametrize("on_chain, consumed, said", [
    # Settled on an execution of an older copy, read on the chain: the receipt keeps the journal's own block and names
    # apart the one the execution consumed (offsets from the journal's block).
    ("older copy", [-50], None),
    ("two copies", [-50, 0], None),
    ("two copies", [0, -50], None),
    # The current reading for a receipt that names no consumed block: the journal's own block must be among them.
    ("older copy", None, "its receipt says the batch was announced in block <B>, the announcement it consumed stood "
                         "from block <B-50>"),
    ("two copies", None, None),
    # Named, they must be exactly those the chain shows consumed.
    ("older copy", [0], "its receipt says its execution consumed the announcement(s) of block(s) <B>, the chain shows "
                        "it consumed those of block(s) <B-50>"),
    ("older copy", [-50, 0], "its receipt says its execution consumed the announcement(s) of block(s) <B-50>, <B>, "
                             "the chain shows it consumed those of block(s) <B-50>"),
    ("two copies", [-50], "its receipt says its execution consumed the announcement(s) of block(s) <B-50>, the chain "
                          "shows it consumed those of block(s) <B-50>, <B>"),
    ("consumed", [-50], "its receipt says its execution consumed the announcement(s) of block(s) <B-50>, the chain "
                        "shows it consumed those of block(s) <B>"),
    # And read as blocks.
    ("older copy", [], "its receipt names the announcements its execution consumed as [], not one block or more"),
    ("older copy", "<B-50>", "names the announcements its execution consumed as '<B-50>', not one block or more"),
    ("older copy", [True], "names the announcements its execution consumed as [True], not one block or more"),
    ("older copy", [None], "names the announcements its execution consumed as [None], not one block or more"),
])
def test_an_execution_is_attached_to_the_announcements_its_receipt_says_it_consumed(payer_journal, on_chain, consumed,
                                                                                   said):
    case = Case(payer_journal)
    mine, _ = case.transfers
    b = case.chain.head
    if consumed == "<B-50>":
        consumed = str(b - 50)
    receipts = _synthetic(case, [mine], on_chain=on_chain, consumed=consumed)
    # The older copy is read as made when the journal's was, once its obligations were due: what is judged here is
    # which announcement the execution consumed (when it was due is the test below).
    clock = case.chain.block_time

    async def block_time(block):
        return await clock(b if block == b - 50 else block)
    case.chain.block_time = block_time
    plan = case.plan(receipts=receipts)
    if said is None:
        assert plan.alerts == [] and set(plan.paid) == set(mine["obligation_ids"]), plan.alerts
        return
    said = said.replace("<B-50>", str(b - 50)).replace("<B>", str(b))
    assert plan.paid == {}
    assert "the chain does not bear it out" in _one(plan.alerts, said)


def test_an_execution_of_an_older_copy_is_judged_due_at_the_oldest_announcement_it_consumed(payer_journal):
    # Two copies consumed by one execution: when its obligations were due is judged at the older one's block, read on
    # the chain, whatever block the receipt gives the journal's own.
    case = Case(payer_journal)
    mine, _ = case.transfers
    b = case.chain.head
    receipts = _synthetic(case, [mine], on_chain="two copies", consumed=[-50, 0])
    due = max(o.due_at for o in case.obligations if o.obligation_id in mine["obligation_ids"])
    clock = case.chain.block_time

    async def block_time(block):
        return due - 3600 if block == b - 50 else await clock(block)
    case.chain.block_time = block_time
    plan = case.plan(receipts=receipts)
    assert plan.paid == {}
    alert = _one(plan.alerts, "the plan does not bear out what it says it paid")
    assert "before it is due" in alert and f"announced in block {b - 50} at" in alert


@pytest.mark.parametrize("proxies, on_chain, said", [
    # The control: another delegate's proxy, listed first, does not stop the payer's own from settling.
    ([{"delegate": OTHER_ACCOUNT, "proxy_type": "Transfer", "delay": 0},
      {"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY}], "consumed", None),
    # Another delegate's proxy with no delay, listed first: the delay read is the payer's own, 7200 blocks, and an
    # announcement younger than that was not consumed.
    ([{"delegate": OTHER_ACCOUNT, "proxy_type": "Transfer", "delay": 0},
      {"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY}], "too recent",
     "stood for the proxy's delay of 7200 blocks"),
    # Only another delegate holds a proxy of the collector's coldkey: the payer held none.
    ([{"delegate": OTHER_ACCOUNT, "proxy_type": "Transfer", "delay": 0}], "too recent",
     "the payer held no proxy of the collector's coldkey"),
])
def test_only_the_payers_own_proxy_gives_the_delay_an_execution_is_judged_by(payer_journal, proxies, on_chain,
                                                                              said):
    case = Case(payer_journal)
    mine, _ = case.transfers
    receipts = _synthetic(case, [mine], on_chain=on_chain)
    case.chain.proxies = proxies
    plan = case.plan(receipts=receipts)
    if said is None:
        assert plan.alerts == [] and set(plan.paid) == set(mine["obligation_ids"])
        return
    assert plan.paid == {}
    assert "the chain does not bear it out" in _one(plan.alerts, said)


def test_a_premature_announcement_executed_once_due_stays_an_alert_after_its_payment(payer_journal):
    # The review's first regression: announced before its obligations were due, executed after. Judged at the block
    # of the announcement the execution consumed, read on the chain: the alert does not go away with the payment.
    case = Case(payer_journal)
    height = case.standing["height"]
    due = max(o.due_at for o in case.obligations)
    receipts, done = case.execute(payer_journal)
    assert done["announcement"]["announced_block"] == height
    clock = case.chain.block_time

    async def block_time(block):
        return due - 3600 if block == height else await clock(block)
    case.chain.block_time = block_time
    for _ in range(2):
        plan = case.plan(receipts=receipts)
        assert plan.paid == {}
        alert = _one(plan.alerts, "the plan does not bear out what it says it paid")
        assert "before it is due" in alert and f"announced in block {height} at" in alert
        case.chain.head += 300
    assert _late_at_the_watch(case, receipts, f"announcement of block {height}")


def test_a_valid_historical_payment_stays_settled_after_the_runtime_changes_its_encoding(payer_journal):
    # The review's second regression: the executed call is hashed as the runtime that executed its block encoded it,
    # not as the runtime that runs now.
    case = Case(payer_journal)
    receipts, done = case.execute(payer_journal)
    pairs = _pairs(done["transfers"])
    case.runtimes[case.chain.head + 1] = 1
    case.chain.head += 10
    assert asyncio.run(case.chain.batch_hash_at(pairs, case.chain.head)) != done["announcement"]["call_hash"]
    plan = case.plan(receipts=receipts)
    assert plan.alerts == [] and set(plan.paid) == set(case.ids)


def test_a_burn_shown_paid_pays_no_obligation_and_is_not_read(payer_journal):
    case = Case(payer_journal)
    burned = {**case.receipts, f"{PUBLIC_PREFIX}burns/2026-11-28/burn.json": _receipt_of(batches=[
        {"batch_id": "burn", "kind": po.KIND_BURN, "burn_rao": 10, "state": po.BATCH_FINALIZED,
         "extrinsic_hash": "0x" + "aa" * 32, "block_number": 5, "transfers": []}])}
    plan = case.plan(receipts=burned)
    assert plan.paid == {} and plan.alerts == []


def test_a_standing_announcement_shown_paid_is_reconciled_as_standing(payer_journal):
    # Its receipt says paid, the announcement stands: an execution would have removed it. Checked like the others.
    case = Case(payer_journal)
    case.receipts = copy.deepcopy(case.receipts)
    (receipt,) = case.receipts.values()
    batch = receipt["batches"][0]
    batch.update({"state": po.BATCH_FINALIZED, "extrinsic_hash": "0x" + "ef" * 32, "block_number": case.chain.head})
    # The call's hash is unchanged (it holds coldkeys and amounts); what it says it pays is not the ledger's.
    batch["transfers"][0]["obligation_ids"] = ["0x" + "ab" * 32]
    result = case.watch()
    _one(result.notes, "shown paid, and its announcement still stands: reconciled as standing")
    _one(result.alerts, "unknown to the recomputed ledger")
    _one(result.alerts, "the chain does not bear it out")


def test_an_obligation_named_twice_is_an_alert(payer_journal):
    # A6: in two transfers of the batch, or in another standing batch.
    case = Case(payer_journal)
    twice = copy.deepcopy(case.transfers)
    twice.append(copy.deepcopy(twice[0]))
    _one(case.check(twice), "which transfer 1 of the same batch pays too")
    _one(case.check(elsewhere={case.ids[0]: "the batch announced as 0xee"}), "which the batch announced as 0xee")


def test_two_standing_batches_that_name_one_obligation_are_both_alerts(payer_journal):
    # A6 at the watch: a second batch, announced and published, that pays one of the first batch's obligations again.
    case = Case(payer_journal)
    first = case.transfers[0]
    call = asyncio.run(compose([(first["coldkey"], first["amount_rao"])]))
    second = {**copy.deepcopy(case.batch), "batch_id": "again", "transfers": [copy.deepcopy(first)]}
    second["announcement"] = {**second["announcement"], "call_hash": call}
    (receipt,) = case.receipts.values()
    receipt["batches"].append(second)
    case.chain.announcements.append({**case.standing, "call_hash": call})
    result = case.watch()
    assert result.code == w.EXIT_ALERT
    oid = first["obligation_ids"][0]
    on_first = _one(result.alerts, f"pays obligation {oid}, which the batch announced as {call} names too")
    assert on_first.startswith(f"announcement {case.standing['call_hash']}")
    on_second = _one(result.alerts, f"which the batch announced as {case.standing['call_hash']} names too")
    assert on_second.startswith(f"announcement {call}") and oid in on_second
    # Each says the block before which to reject it.
    assert "Reject it from the collector's coldkey before block" in on_first and "before block" in on_second


def test_a_rate_not_frozen_is_an_alert(payer_journal):
    # A7: the pass holds it for a person.
    case = Case(payer_journal, {PAID: {"5A": 0.01}})
    plan = case.plan()
    plan.obligations = {oid: dataclasses.replace(o, rate_source=ob.RATE_FROZEN_LATEST)
                        for oid, o in plan.obligations.items()}
    _one(case.check(plan=plan), "not at its order's frozen rate")


def _leaver_closing(debt=0.004, closed_at=None):
    # Closed an hour after its work period ended, once its archive was written.
    closed = cp.period_end(WORK) + 3_600 if closed_at is None else closed_at
    return {PAID: ob.Closing(task_id=PAID, closed_at=closed, residual={"5A": debt})}


@pytest.mark.parametrize("why", ["running", "retired", "unreadable", "closed after the head"])
def test_a_batch_that_pays_a_contract_order_with_no_valid_closing_is_an_alert(payer_journal, why):
    # The pass holds all of a contract order's pay until a valid closing is read: the watch holds it by the same
    # rule (``obligations.contract_holds``), whatever its due time.
    case = Case(payer_journal, {PAID: {"5A": 0.01}})
    registry = _registry(contract=(PAID,), retired=() if why == "running" else (PAID,))
    archives = Archives(case.refs)
    if why == "unreadable":
        archives.unreadable_ = (PAID,)
    if why == "closed after the head":
        archives = Archives(case.refs, closings=_leaver_closing(closed_at=9e12))
    plan = case.plan(archives=archives, registry=registry)
    assert archives.closings_read == plan.head_time
    said = "whose closing cannot be parsed" if why == "unreadable" else "with no closing read yet"
    _one(case.check(plan=plan), f"{PAID} is an order under contract {said}: the pass holds all its pay")
    assert plan.contract_holds == {PAID: ob.CLOSING_UNREADABLE if why == "unreadable" else ob.CLOSING_MISSING}


def test_a_held_contract_order_is_never_late(payer_journal):
    case = Case(payer_journal, {PAID: {"5A": 0.01}})
    case.chain.announcements = []
    registry = _registry(contract=(PAID,), retired=(PAID,))
    held = case.watch(receipts={}, registry=registry, late_seconds=0)
    assert held.code == w.EXIT_OK and held.alerts == [], held
    # The same debt of an order with no contract is late.
    assert case.watch(receipts={}, registry=_registry(), late_seconds=0).alerts != []


def test_watch_accepts_a_transfer_of_offset_obligations(payer_journal):
    closings = _leaver_closing()
    case = Case(payer_journal, closings=closings)
    offset = [o for o in case.obligations if o.offset_rao]
    assert [o.hotkey for o in offset] == ["5A"] and offset[0].amount_rao == offset[0].gross_rao - offset[0].offset_rao
    registry = _registry(contract=(PAID,), retired=(PAID,))
    plan = case.plan(archives=Archives(case.refs, closings=closings), registry=registry)
    assert case.check(plan=plan) == []
    result = case.watch(archives=Archives(case.refs, closings=closings), registry=registry)
    assert result.code == w.EXIT_OK and result.alerts == [], result
    # A watch that read no closing owes the gross: the payer's net is not what it recomputes.
    assert case.check(plan=case.plan(registry=_registry(contract=(PAID,)))) != []


def test_unvaluable_contract_archive_is_cannot_read(payer_journal):
    case = Case(payer_journal)
    case.chain.announcements = []
    result = case.watch(receipts={}, registry=_registry(price=2e-8, contract=(PAID,)), late_seconds=0)
    assert result.code == w.EXIT_UNREAD and result.alerts == []
    said = _one(result.unread, "collector-rail archive(s) cannot be valued")
    assert f"{PAID} period {WORK}" in said


# --- a closing against the debt balance its order's archives observed ---------------------------------------------

RATE = 147.60082398718242                       # ``_registry``'s rate: the archives' ceiling values them at it
CLOSED = cp.period_end(WORK) + 3_600            # an hour after the work period, once its archive was written
OPERATORS = {"5A": "5Cold-A", "5B": "5Cold-B", "5C": "5Cold-B"}


def _owed(debt, *, unit="alpha"):
    """``outstanding_debts_by_coldkey`` as the order control writes it (``order_contracts.outstanding_debts``) for
    ``debt``, by hotkey in pool share: each hotkey under its coldkey, in alpha at ``RATE``, or in pool share."""
    from reliquary.corpus.order_contracts import outstanding_debts

    contracts = [{"hotkey": h, "operator": OPERATORS[h], "contract_id": f"contract-{h}"} for h in sorted(debt)]
    rows = outstanding_debts({"debt": dict(debt), "contracts": contracts}, job_id=PAID, emission=RATE)
    if unit == "pool_share":
        rows = {op: {**{k: v for k, v in row.items() if k != "alpha"}, "unit": "pool_share",
                     "share": sum(debt[h] for h in row["hotkeys"])} for op, row in rows.items()}
    return rows


def _rao(row):
    """What a balance's row owes, in rao, read as the watch reads it."""
    return math.floor(Fraction(row["alpha"]) * 10**9) if "alpha" in row else ob.amount_rao(row["share"], RATE)


def _observing(refs, balance, *, at=None, work=WORK):
    """``refs`` with the order's archive of ``work`` recording ``balance``, observed a minute before it was written
    (or at ``at``)."""
    out = []
    for ref in refs:
        if ref.task_id == PAID and ref.work_period == work:
            seen = ref.settled_at - 60 if at is None else at
            ref = dataclasses.replace(ref, document={**ref.document, "outstanding_debts_by_coldkey": balance,
                                                     "outstanding_debts_observed_at": seen})
        out.append(ref)
    return out


def _cross(refs, residual, *, closed_at=CLOSED, rails=(PAID,), rate=RATE, price=1e-8):
    closings = {PAID: ob.Closing(task_id=PAID, closed_at=closed_at, residual=residual)}
    ceilings = {PAID: [ob.Ceiling(miner_alpha_per_period=rate, max_price_pool_share_per_token=price)]}
    return pc.closing_crosscheck(refs, closings, ceilings=ceilings, rails=rails)


@pytest.mark.parametrize("unit", ["alpha", "pool_share"])
@pytest.mark.parametrize("debt", [{"5A": 0.004}, {"5A": 0.0123456789, "5B": 0.0000271828, "5C": 0.003}])
def test_a_closing_that_takes_what_its_order_observed_owed_says_nothing(debt, unit):
    refs = _observing(_refs({PAID: {"5A": 0.01, "5B": 0.02}}), _owed(debt, unit=unit))
    assert _cross(refs, debt) == ([], [])
    # A hotkey the closing names with no debt is no hotkey it takes from.
    assert _cross(refs, {**debt, "5Z": 0.0}) == ([], [])


@pytest.mark.parametrize("unit", ["alpha", "pool_share"])
def test_a_closing_that_takes_less_than_a_coldkey_owed_is_an_alert(unit):
    # 5B and 5C are one coldkey's: the balance is by coldkey, the closing by hotkey.
    balance = _owed({"5A": 0.004, "5B": 0.002, "5C": 0.001}, unit=unit)
    refs = _observing(_refs({PAID: {"5A": 0.01, "5B": 0.02}}), balance)
    alerts, notes = _cross(refs, {"5A": 0.004, "5B": 0.002})
    (said,) = alerts
    assert notes == []
    owed, taken = _rao(balance["5Cold-B"]), ob.amount_rao(0.002, RATE)
    # A difference to check, not a debt that cannot have shrunk: a submission accepted after the observation takes
    # from it.
    assert said == (f"contract order {PAID}: its closing ({pc._utc(CLOSED)}) takes {pc._alpha(taken)} from coldkey "
                    f"5Cold-B's hotkeys (5B, 5C), {pc._alpha(owed - taken)} less than the {pc._alpha(owed)} the "
                    f"order's archives last observed it owed ({pc._utc(refs[0].settled_at - 60)}). A difference to "
                    "check: a submission accepted after that observation takes from the debt. Check what was taken "
                    "from this coldkey's debt since then before the pass pays this order")
    assert "shrink" not in said
    # A coldkey whose hotkeys the closing does not name at all: it takes nothing from what it owed.
    (said,) = _cross(refs, {"5A": 0.004})[0]
    assert "takes 0 alpha from coldkey 5Cold-B's hotkeys (5B, 5C)" in said


def test_a_closing_that_takes_more_or_names_a_hotkey_no_coldkey_owed_is_a_note():
    # The order's end resolves its open exit claims, and a lapsed lease adds its penalty: a debt can grow.
    balance = _owed({"5A": 0.004})
    refs = _observing(_refs({PAID: {"5A": 0.01, "5B": 0.02}}), balance)
    alerts, (said,) = _cross(refs, {"5A": 0.005})
    assert alerts == []
    grew = ob.amount_rao(0.005, RATE) - _rao(balance["5Cold-A"])
    taken = pc._alpha(ob.amount_rao(0.005, RATE))
    assert f"takes {taken} from coldkey 5Cold-A's hotkeys, {pc._alpha(grew)} more" in said
    assert "The pass takes at most 50% of what each hotkey earned on the order" in said
    alerts, (said,) = _cross(refs, {"5A": 0.004, "5B": 0.001})
    assert alerts == []
    assert said.startswith(f"contract order {PAID}: its closing ({pc._utc(CLOSED)}) takes "
                           f"{pc._alpha(ob.amount_rao(0.001, RATE))} from hotkey(s) 5B, which no coldkey owed")
    # An empty balance is a measured zero: every hotkey the closing names is one no coldkey owed.
    alerts, (said,) = _cross(_observing(_refs({PAID: {"5A": 0.01}}), {}), {"5A": 0.004})
    assert alerts == [] and "from hotkey(s) 5A, which no coldkey owed" in said


@pytest.mark.parametrize("extra, past", [(0, False), (3, False), (4, True)])
def test_a_rao_of_slack_for_the_balance_and_for_each_hotkey(extra, past):
    # Two hotkeys under one coldkey: the balance and each hotkey's residual are figures rounded down, three rao.
    debt = {"5B": 0.002, "5C": 0.001}
    taken = ob.amount_rao(Fraction(0.002) + Fraction(0.001), RATE)

    def owing(rao):
        row = {"alpha": (rao + 0.5) / 10**9, "job_id": PAID, "hotkeys": ["5B", "5C"]}
        assert _rao(row) == rao
        return _observing(_refs({PAID: {"5B": 0.02}}), {"5Cold-B": row})
    alerts, notes = _cross(owing(taken + extra), debt)
    assert (len(alerts) == 1) is past and notes == []
    # The same slack the other way: a closing that takes more is a note only past it.
    alerts, notes = _cross(owing(taken - extra), debt)
    assert alerts == [] and (len(notes) == 1) is past


def test_the_balance_read_is_the_latest_observed_by_the_closing_time():
    two = _refs({PAID: {"5A": 0.01}}, works=(WORK, WORK + 1))
    first, second = (r.settled_at for r in two)
    # The later archive observed the debt taken; the earlier one, owed more, is not read.
    refs = _observing(_observing(two, _owed({"5A": 0.009})), _owed({"5A": 0.004}), work=WORK + 1)
    assert _cross(refs, {"5A": 0.004}, closed_at=second + 60) == ([], [])
    # Written after the closing, the later archive is not read: the earlier balance is, and the closing takes less.
    (said,) = _cross(refs, {"5A": 0.004}, closed_at=second - 1)[0]
    assert f"last observed it owed ({pc._utc(first - 60)})" in said
    # Observed later but written earlier than another, an archive's balance is still the latest.
    refs = _observing(_observing(two, _owed({"5A": 0.004}), at=second), _owed({"5A": 0.009}), work=WORK + 1,
                      at=first)
    assert _cross(refs, {"5A": 0.004}, closed_at=second + 60) == ([], [])
    # An archive with no time is taken as written by then, as the ledger takes its debts.
    refs = [dataclasses.replace(r, settled_at=None) for r in _observing(two, _owed({"5A": 0.009}), at=5.0,
                                                                         work=WORK + 1)]
    assert len(_cross(refs, {"5A": 0.004}, closed_at=10.0)[0]) == 1


def test_the_balance_read_is_the_closed_order_s_own():
    # Two contract orders on the rail: the other order's archive observed a later balance, and a different one.
    refs = _refs({PAID: {"5A": 0.01}, OTHER: {"5A": 0.01}})
    other = next(r for r in refs if r.task_id == OTHER)
    refs = _observing([r for r in refs if r is not other] + [dataclasses.replace(other, document={
        **other.document, "outstanding_debts_by_coldkey": _owed({"5A": 0.009}),
        "outstanding_debts_observed_at": other.settled_at - 30})], _owed({"5A": 0.004}))
    paid = next(r for r in refs if r.task_id == PAID)
    assert paid.document["outstanding_debts_observed_at"] < other.settled_at - 30 <= CLOSED
    assert _cross(refs, {"5A": 0.004}, rails=(PAID, OTHER)) == ([], [])


def test_an_observation_later_than_the_closing_is_not_read_even_when_its_archive_has_no_time():
    two = [dataclasses.replace(r, settled_at=None) for r in _refs({PAID: {"5A": 0.01}}, works=(WORK, WORK + 1))]
    # Before the closing: what the closing takes. After it, in an archive with no time: more, which is not read.
    refs = _observing(_observing(two, _owed({"5A": 0.004}), at=CLOSED - 60), _owed({"5A": 0.009}), work=WORK + 1,
                      at=CLOSED + 60)
    assert _cross(refs, {"5A": 0.004}) == ([], [])
    # Observed at the closing's very time: read.
    refs = _observing(two, _owed({"5A": 0.009}), at=CLOSED)
    assert len(_cross(refs, {"5A": 0.004})[0]) == 1
    # Alone after the closing: nothing to read against, a note.
    refs = _observing(two, _owed({"5A": 0.009}), at=CLOSED + 60)
    alerts, (said,) = _cross(refs, {"5A": 0.004})
    assert alerts == [] and "is not cross-checked: none of the order's archives written by then observed" in said


@pytest.mark.parametrize("seen", [math.inf, -math.inf, math.nan, -1.0, 2.6e11, 1e300, "2026-11-26", True],
                         ids=["inf", "-inf", "nan", "negative", "past year 9999", "huge", "text", "a boolean"])
def test_an_observation_time_that_is_not_a_time_leaves_the_closing_not_cross_checked(seen):
    # Beside a balance read and in agreement with the closing: the archive whose time is not one could be the latest.
    two = _refs({PAID: {"5A": 0.01}}, works=(WORK, WORK + 1))
    refs = _observing(_observing(two, _owed({"5A": 0.004})), _owed({"5A": 0.009}), work=WORK + 1, at=seen)
    alerts, (said,) = _cross(refs, {"5A": 0.004}, closed_at=two[1].settled_at + 60)
    assert alerts == []
    assert said == (f"contract order {PAID}: its closing ({pc._utc(two[1].settled_at + 60)}) is not cross-checked: "
                    "an archive of the order written by then gives its debt balance an observation time that is not "
                    f"a time ({pc._shown(seen)})")


@pytest.mark.parametrize("closed_at", [math.inf, 1e300, -1.0])
def test_a_closing_time_that_is_not_a_time_leaves_it_not_cross_checked(closed_at):
    refs = _observing(_refs({PAID: {"5A": 0.01}}), _owed({"5A": 0.009}))
    assert _cross(refs, {"5A": 0.004}, closed_at=closed_at) == (
        [], [f"contract order {PAID}: its closing is not cross-checked: its time ({closed_at!r}) is not a time"])


@pytest.mark.parametrize("balance, residual", [
    ({"5Cold-A": {"alpha": 1e300, "hotkeys": ["5A"]}}, {"5A": 0.004}),
    ({"5Cold-A": {"alpha": 2e10, "hotkeys": ["5A"]}}, {"5A": 0.004}),
    ({"5Cold-A": {"share": 1e308, "unit": "pool_share", "hotkeys": ["5A"]}}, {"5A": 0.004}),
    ({"5Cold-A": {"share": 1.3e8, "unit": "pool_share", "hotkeys": ["5A"]}}, {"5A": 0.004}),
    (None, {"5A": 1e308}),
    (None, {"5A": 1.3e8}),
    (None, {"5A": math.inf}),
    (None, {"5A": -0.004}),
], ids=["alpha huge", "alpha past a u64 of rao", "share huge", "share past a u64 of rao", "residual huge",
        "residual past a u64 of rao", "residual inf", "residual negative"])
def test_an_amount_that_is_not_one_leaves_the_closing_not_cross_checked(balance, residual):
    refs = _observing(_refs({PAID: {"5A": 0.01}}), _owed({"5A": 0.004}) if balance is None else balance)
    alerts, (said,) = _cross(refs, residual)
    assert alerts == []
    assert said.startswith(f"contract order {PAID}: its closing ({pc._utc(CLOSED)}) is not cross-checked")
    assert ("a residual debt in it is not an amount" if balance is None
            else "it cannot be read, or an amount in it is not one") in said


def test_a_balance_or_a_residual_up_to_a_u64_of_rao_is_read():
    # 18 alpha short of the bound in the balance, a residual just under it: both read, the closing takes less.
    under = (pc.MAX_RAO - 18 * 10**9) / 10**9
    refs = _observing(_refs({PAID: {"5A": 0.01}}), {"5Cold-A": {"alpha": under, "hotkeys": ["5A"]}})
    (said,) = _cross(refs, {"5A": 0.004})[0]
    assert "less than the" in said
    residual = float(Fraction(pc.MAX_RAO - 10**9, 10**9) / Fraction(RATE))
    assert ob.amount_rao(residual, RATE) <= pc.MAX_RAO
    alerts, (said,) = _cross(_observing(_refs({PAID: {"5A": 0.01}}), _owed({"5A": 0.004})), {"5A": residual})
    assert alerts == [] and "more than the" in said


def test_the_bounds_are_a_utc_date_s_and_a_chain_balance_s():
    # The last instant a UTC date can show, and a u64 of rao: the chain keeps every balance in one.
    assert pc.LATEST_TIME == datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp()
    assert pc.MAX_RAO == 2**64 - 1
    # A closing and an observation at that last instant are times, and read.
    refs = _observing([dataclasses.replace(r, settled_at=None) for r in _refs({PAID: {"5A": 0.01}})],
                      _owed({"5A": 0.009}), at=pc.LATEST_TIME)
    (said,) = _cross(refs, {"5A": 0.004}, closed_at=pc.LATEST_TIME)[0]
    assert f"({pc._utc(pc.LATEST_TIME)})" in said and "less than the" in said


BIG = 10**400                                   # an int past the float range: made a float, it raises OverflowError


@pytest.mark.parametrize("value", [BIG, -1], ids=["past the float range", "negative"])
@pytest.mark.parametrize("change", ["observation time", "closing time", "balance in alpha", "balance in pool share",
                                    "residual"])
def test_an_integer_that_is_not_a_figure_leaves_the_closing_not_cross_checked(change, value):
    # Compared as an int, never made a float: past the float range, or below 0, it is a note of the check's own.
    why = {"observation time": "is not cross-checked: an archive of the order written by then gives its debt balance "
                               f"an observation time that is not a time ({pc._shown(value)})",
           "closing time": f"its closing is not cross-checked: its time ({pc._shown(value)}) is not a time",
           "residual": "is not cross-checked: a residual debt in it is not an amount",
           }.get(change, "is not cross-checked against the debt balance observed at")
    balance = {"balance in alpha": {"5Cold-A": {"alpha": value, "hotkeys": ["5A"]}},
               "balance in pool share": {"5Cold-A": {"share": value, "unit": "pool_share", "hotkeys": ["5A"]}},
               }.get(change, _owed({"5A": 0.004}))
    refs = _observing(_refs({PAID: {"5A": 0.01}}), balance, at=value if change == "observation time" else None)
    alerts, (said,) = _cross(refs, {"5A": value if change == "residual" else 0.004},
                             closed_at=value if change == "closing time" else CLOSED)
    assert alerts == [] and why in said, said
    if change.startswith("balance"):
        assert said.endswith("it cannot be read, or an amount in it is not one")
    assert "cannot be read (" not in said       # the check's own note, not the guard's


def test_an_integer_in_range_is_read_as_it_is():
    # An observation time, a balance and a residual given as ints are figures: only past the bounds is one not.
    refs = _observing(_refs({PAID: {"5A": 0.01}}), {"5Cold-A": {"alpha": 1, "hotkeys": ["5A"]}}, at=int(CLOSED) - 60)
    (said,) = _cross(refs, {"5A": 0})[0]
    assert "takes 0 alpha from coldkey 5Cold-A's hotkeys (5A), 1 alpha less than the 1 alpha" in said
    refs = _observing(_refs({PAID: {"5A": 0.01}}), {"5Cold-A": {"share": 1, "unit": "pool_share", "hotkeys": ["5A"]}},
                      at=int(CLOSED) - 60)
    assert _cross(refs, {"5A": 1}) == ([], [])
    assert len(_cross(refs, {"5A": 0})[0]) == 1


@pytest.mark.parametrize("field", ["max_price_per_token", "max_price_input_per_token"])
def test_an_archive_price_that_is_not_one_leaves_the_closing_not_cross_checked(field):
    # An archive with no rewards: the ledger values none, so its price never reaches the ledger. The check values the
    # archive that observed the balance: a price it cannot convert leaves the closing not cross-checked, a note.
    (base,) = _refs({PAID: {"5A": 0.01}})
    empty = dataclasses.replace(base, document={**base.document, "rewards_by_hotkey": {}, field: BIG})
    assert ob.build_ledger([empty], ceilings=_ceilings(PAID), rails={PAID: 0}).obligations == ()
    refs = _observing([empty], _owed({"5A": 0.004}))
    assert _cross(refs, {"5A": 0.004}) == ([], [
        f"contract order {PAID}: its closing ({pc._utc(CLOSED)}) is not cross-checked against the debt balance "
        f"observed at {pc._utc(empty.settled_at - 60)}: the archive that observed it gives a price that is not one"])


@pytest.mark.parametrize("error", [OverflowError, ZeroDivisionError, ValueError, TypeError])
def test_any_other_figure_the_check_cannot_read_leaves_that_order_alone_not_cross_checked(monkeypatch, error):
    # Whatever an archive or a closing holds, one order's check stops neither the others' nor the plan: an error it
    # did not foresee is a note naming the error's type, and not what the error said.
    read = pc._balance

    def balance(rows, rate):
        if "5Cold-X" in rows:
            raise error("a detail the note does not give")
        return read(rows, rate)
    monkeypatch.setattr(pc, "_balance", balance)
    refs = [dataclasses.replace(r, document={
        **r.document, "outstanding_debts_observed_at": r.settled_at - 60,
        "outstanding_debts_by_coldkey": ({"5Cold-X": {"alpha": 1, "hotkeys": ["5A"]}} if r.task_id == PAID
                                         else _owed({"5A": 0.009}))}) for r in _refs({PAID: {"5A": 0.01},
                                                                                      OTHER: {"5A": 0.01}})]
    closings = {t: ob.Closing(task_id=t, closed_at=CLOSED, residual={"5A": 0.004}) for t in (PAID, OTHER)}
    alerts, notes = pc.closing_crosscheck(refs, closings, ceilings=_ceilings(PAID, OTHER) | {
        t: [ob.Ceiling(miner_alpha_per_period=RATE, max_price_pool_share_per_token=1e-8)] for t in (PAID, OTHER)},
        rails=(PAID, OTHER))
    assert notes == [f"contract order {PAID}: its closing is not cross-checked: a figure in it or in the order's "
                     f"archives cannot be read ({error.__name__})"]
    (said,) = alerts
    assert said.startswith(f"contract order {OTHER}: its closing ({pc._utc(CLOSED)}) takes") and "less than" in said


def test_the_guard_is_narrow_an_error_of_the_code_itself_is_not_a_note(monkeypatch):
    def balance(rows, rate):
        raise KeyError("a mistake in the code, not a figure")
    monkeypatch.setattr(pc, "_balance", balance)
    with pytest.raises(KeyError):
        _cross(_observing(_refs({PAID: {"5A": 0.01}}), _owed({"5A": 0.009})), {"5A": 0.004})


@pytest.mark.parametrize("change", ["a time past year 9999", "a share past what a float can show",
                                    "an int past the float range as the time", "an archive price past the float range"])
def test_a_figure_that_is_not_one_leaves_the_watch_s_plan_whole(payer_journal, change):
    # The plan is given, with a note: a figure the check cannot read never leaves the watch without a verdict.
    debt = {"5A": 0.004}
    closings = {PAID: ob.Closing(task_id=PAID, closed_at=CLOSED, residual=debt)}
    case = Case(payer_journal, closings=closings)
    if change == "a time past year 9999":
        refs = _observing(case.refs, _owed(debt), at=1e300)
    elif change == "a share past what a float can show":
        refs = _observing(case.refs, {"5Cold-A": {"share": 1e308, "unit": "pool_share", "hotkeys": ["5A"]}})
    elif change == "an int past the float range as the time":
        refs = _observing(case.refs, _owed(debt), at=BIG)
    else:
        # An archive with no rewards, written before the closing, that observed the balance last: the ledger never
        # values it, the check does.
        (paid,) = case.refs
        empty = dataclasses.replace(paid, work_period=WORK - 1, entry_period=WORK, settled_at=CLOSED - 60,
                                    document={**paid.document, "rewards_by_hotkey": {}, "max_price_per_token": BIG})
        refs = _observing([paid, empty], _owed(debt), work=WORK - 1, at=CLOSED - 120)
    result = case.watch(archives=Archives(refs, closings=closings), registry=_registry(contract=(PAID,),
                                                                                        retired=(PAID,)))
    assert result.code == w.EXIT_OK and result.unread == [] and result.alerts == [], result
    assert result.verdict() == "allowed"
    _one(result.notes, f"contract order {PAID}: its closing ({pc._utc(CLOSED)}) is not cross-checked")


@pytest.mark.parametrize("case, why", [
    ("none observed","is not cross-checked: none of the order's archives written by then observed its debt balance"),
    ("no time", "is not cross-checked: none of the order's archives written by then observed its debt balance"),
    ("two at once", "is not cross-checked: the order's archives observed two different debt balances at"),
    ("not an object", "cannot be read"),
    ("no hotkeys", "cannot be read"),
    ("two units", "cannot be read"),
    ("negative", "cannot be read"),
    ("a hotkey under two coldkeys", "cannot be read"),
    ("unvalued", "no ceiling of the order values the archive that observed it"),
])
def test_a_closing_with_no_balance_to_read_against_is_a_note_not_cross_checked(case, why):
    two = _refs({PAID: {"5A": 0.01}}, works=(WORK, WORK + 1))
    owed = _owed({"5A": 0.009})
    refs, price = _observing(two, owed), 1e-8
    if case == "none observed":
        refs = two
    elif case == "no time":
        refs = [dataclasses.replace(r, document={**r.document, "outstanding_debts_observed_at": None}) for r in refs]
    elif case == "two at once":
        at = two[0].settled_at - 60
        refs = _observing(_observing(two, owed, at=at), _owed({"5A": 0.004}), work=WORK + 1, at=at)
    elif case == "not an object":
        refs = _observing(two, [owed])
    elif case == "no hotkeys":
        refs = _observing(two, {"5Cold-A": {"alpha": 1.0}})
    elif case == "two units":
        refs = _observing(two, {"5Cold-A": {"alpha": 1.0, "share": 0.1, "unit": "pool_share", "hotkeys": ["5A"]}})
    elif case == "negative":
        refs = _observing(two, {"5Cold-A": {"alpha": -1.0, "hotkeys": ["5A"]}})
    elif case == "a hotkey under two coldkeys":
        refs = _observing(two, {"5Cold-A": {"alpha": 1.0, "hotkeys": ["5A"]},
                                "5Cold-B": {"alpha": 1.0, "hotkeys": ["5A"]}})
    else:
        price = 2e-8
    alerts, (said,) = _cross(refs, {"5A": 0.004}, closed_at=two[1].settled_at + 60, price=price)
    assert alerts == [] and said.startswith(f"contract order {PAID}: its closing") and why in said


def test_only_the_closings_of_collector_rail_orders_are_cross_checked():
    refs = _observing(_refs({PAID: {"5A": 0.01}}), _owed({"5A": 0.009}))
    assert len(_cross(refs, {"5A": 0.004})[0]) == 1
    assert _cross(refs, {"5A": 0.004}, rails=()) == ([], [])


def test_the_watch_says_a_closing_that_takes_less_and_leaves_new_announcements_allowed(payer_journal):
    debt = {"5A": 0.004}
    closings = {PAID: ob.Closing(task_id=PAID, closed_at=CLOSED, residual=debt)}
    case = Case(payer_journal, closings=closings)
    registry = _registry(contract=(PAID,), retired=(PAID,))
    clean = Archives(_observing(case.refs, _owed(debt)), closings=closings)
    result = case.watch(archives=clean, registry=registry)
    assert result.code == w.EXIT_OK and result.alerts == [] and result.verdict() == "allowed", result
    assert not [n for n in result.notes if "its closing" in n]
    owed = Archives(_observing(case.refs, _owed({"5A": 0.006})), closings=closings)
    plan = case.plan(archives=owed, registry=registry)
    (said,) = plan.closing_alerts
    assert plan.alerts == [] and case.check(plan=plan) == []
    result = case.watch(archives=owed, registry=registry)
    assert result.code == w.EXIT_ALERT and result.alerts == [said] and result.overdue == [said]
    # It does not block: the pass pays that order's net, which the collector's coldkey can still reject.
    assert result.blocked_by == set() and result.verdict() == "allowed"
    # A closing that takes more is a note: the run stays clear.
    more = Archives(_observing(case.refs, _owed({"5A": 0.003})), closings=closings)
    result = case.watch(archives=more, registry=registry)
    assert result.code == w.EXIT_OK and result.alerts == [], result
    _one(result.notes, f"contract order {PAID}: its closing ({pc._utc(CLOSED)}) takes")


@pytest.mark.parametrize("change", [{"obligation_ids": []}, {"amount_rao": 0}, {"amount_rao": True}])
def test_a_transfer_with_no_obligation_or_no_amount_is_an_alert(payer_journal, change):
    # A8.
    case = Case(payer_journal)
    empty = copy.deepcopy(case.transfers)
    empty[0].update(change)
    _one(case.check(empty), "names no obligation or no positive amount")


def test_an_announcement_no_receipt_names_stays_an_alert_and_its_obligations_are_owed(payer_journal):
    # A9: nothing published, the plan checks nothing as conforming; its obligations, once late, are said owed too.
    case = Case(payer_journal)
    case.chain.head += w.GRACE_BLOCKS
    result = case.watch(receipts={}, late_seconds=0)
    _one(result.alerts, "is in no published receipt")
    _one(result.alerts, "owed and in no batch")


# --- owed and in no batch -----------------------------------------------------------------------------------------

def _late(case, *, after, covered=()):
    plan = case.plan(covered=covered)
    plan.head_time = max(o.due_at for o in case.obligations) + after
    return pc.late(plan, covered=covered)


def test_what_is_owed_and_in_no_batch_six_hours_after_it_was_due_is_an_alert(payer_journal):
    # P1 (and P4, whatever the reason: a payer out of alpha, passes not running).
    case = Case(payer_journal)
    alerts, _ = _late(case, after=pc.LATE_SECONDS)
    assert len(alerts) == 2 and all("owed and in no batch" in a for a in alerts)
    assert _late(case, after=pc.LATE_SECONDS - 60) == ([], [])
    # Named by a batch: not owed in none.
    assert _late(case, after=pc.LATE_SECONDS, covered=case.ids) == ([], [])


def test_what_waits_under_the_floor_is_a_note(payer_journal):
    # P2: 0.001 of a period at 147.6 alpha is 0.15 alpha, under 0.5 alpha (0.002 TAO at 0.005 TAO, +25 %).
    case = Case(payer_journal, {PAID: {"5A": 0.001, "5B": 0.02}})
    alerts, notes = _late(case, after=pc.LATE_SECONDS)
    assert len(alerts) == 1 and "5ColdB" in alerts[0]
    _one(notes, "waits under the floor")


def test_what_the_pass_holds_for_a_person_is_a_note(payer_journal):
    # P3: no owner at the end of the period, or the subnet owner's coldkey.
    case = Case(payer_journal, {PAID: {"5A": 0.01, "5B": 0.02}})
    plan = case.plan(covered=())
    plan.head_time = max(o.due_at for o in case.obligations) + pc.LATE_SECONDS
    (a, b) = sorted(plan.owners)
    plan.owners[a], plan.owners[b] = None, plan.subnet_owner
    alerts, notes = pc.late(plan, covered=())
    assert alerts == []
    _one(notes, "held: its hotkey had no owner")
    _one(notes, "held for a person: the subnet owner's coldkey")


def test_nothing_due_is_nothing_owed(payer_journal):
    # P5: before the due time, nothing is late, and the watch reads clear.
    case = Case(payer_journal)
    assert _late(case, after=-3600) == ([], [])


# --- what cannot be read ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("break_, said", [
    ({"archives": Archives([], fail=PermissionError("AccessDenied"))}, "AccessDenied"),            # U1
    ({"registry": _registry(present=False)}, "the task registry is not in the bucket"),            # U2
    ({"archives": Archives([], fail=ValueError("period archive truncated"))}, "truncated"),        # U4
])
def test_a_plan_that_cannot_be_recomputed_cannot_read_and_checks_nothing(payer_journal, break_, said):
    case = Case(payer_journal)
    result = case.watch(**break_)
    assert result.code == w.EXIT_UNREAD and result.alerts == []
    _one(result.unread, "the plan could not be recomputed from the archives")
    _one(result.unread, said)


@pytest.mark.parametrize("said", [
    'Could not connect to the endpoint URL: "https://{account}.r2.cloudflarestorage.com/reliquary?list-type=2"',
    'Connect timeout on endpoint URL: "https://{account}.r2.cloudflarestorage.com/reliquary/tasks/registry.json"',
    "Cannot connect to host {account}.r2.cloudflarestorage.com:443 ssl:default [Connection reset by peer]",
    "bucket of account {account} refused the key",
])
def test_a_bucket_error_never_publishes_the_storage_account(payer_journal, monkeypatch, said):
    # The report is a public issue and the run's log is public: the bucket's endpoint names the account.
    account = "0123456789abcdef0123456789abcdef"
    monkeypatch.setenv("R2_ACCOUNT_ID", account)

    class EndpointConnectionError(Exception):
        pass
    case = Case(payer_journal)
    result = case.watch(archives=Archives([], fail=EndpointConnectionError(said.format(account=account))))
    assert result.code == w.EXIT_UNREAD
    text = json.dumps(result.to_dict())
    assert account not in text and "cloudflarestorage" not in text and "https://" not in text
    _one(result.unread, "the plan could not be recomputed from the archives: EndpointConnectionError: ")
    # Without the account in the environment, the endpoint and the URL still go.
    monkeypatch.delenv("R2_ACCOUNT_ID")
    if "r2.cloudflarestorage.com" in said:
        result = case.watch(archives=Archives([], fail=EndpointConnectionError(said.format(account=account))))
        assert account not in json.dumps(result.to_dict())


def test_the_bucket_key_and_its_account_are_secrets_of_the_workflow():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / ".github" / "workflows" / "payout-watch.yml").read_text()
    for name in ("ACCOUNT_ID", "ACCESS_KEY_ID", "SECRET_ACCESS_KEY"):
        assert f"R2_{name}: ${{{{ secrets.PAYOUT_WATCH_R2_{name} }}}}" in text, name
    assert "vars.PAYOUT_WATCH_R2" not in text


@pytest.mark.parametrize("kind", ["unvalued", "invalid"])
def test_a_collector_debt_the_ledger_cannot_value_cannot_read_even_with_no_announcement(payer_journal, kind):
    # No batch stands: today this debt has no obligation, so it vanished from the late check too.
    case = Case(payer_journal)
    case.chain.announcements = []
    refs, registry = case.refs, _registry()
    if kind == "unvalued":
        registry = _registry(price=2e-8)
    else:
        refs = copy.deepcopy(case.refs)
        refs[0].document["rewards_by_hotkey"] = {"5A": "not a share"}
    result = case.watch(receipts={}, archives=Archives(refs), registry=registry, late_seconds=0)
    assert result.code == w.EXIT_UNREAD and result.alerts == []
    said = _one(result.unread, "collector-rail archive(s) cannot be valued")
    assert f"{PAID} period {WORK}" in said and "What the collector owes is not known" in said
    # Off the collector rail or before its first period: the pass never pays it, nothing to know.
    for other in (_registry(price=2e-8, collector=()), _registry(price=2e-8, first=WORK + 1)):
        assert case.watch(receipts={}, registry=other, late_seconds=0).code != w.EXIT_UNREAD


RL_ORDER = "order-rl-collector"


def _with_rl(refs, **recorded):
    """``refs`` and an RL ledger archive of a collector-rail order (``rl_ledger.settle``); ``recorded``: what it
    records of its order's price."""
    doc = {"schema": ob.RL_ARCHIVE_SCHEMA, "task_id": RL_ORDER, "mechanism": ob.RL_MECHANISM, "work_period": WORK,
           "entry_period": WORK + 1, "rewards_by_hotkey": {"5B": 0.02, "5C": 0.01}, "cap": 0.5, "groups": 4,
           "matched_tokens": 10**5, **recorded}
    return [*refs, ob.ArchiveRef(task_id=RL_ORDER, work_period=WORK, entry_period=WORK + 1, document=doc,
                                 settled_at=cp.period_end(WORK) + 900)]


def _rl_registry(*, contract=()):
    corpus = _registry(collector=(PAID, RL_ORDER), contract=contract)

    async def read():
        view = await corpus()
        auction = ob.Ceiling(miner_alpha_per_period=147.60082398718242, max_price_pool_share_per_token=1e-8,
                             pricing=ob.PRICING_AUCTION)
        return dataclasses.replace(view, ceilings={**view.ceilings, RL_ORDER: [auction]})
    return read


@pytest.mark.parametrize("pricing", ["auction", "contract"])
def test_an_rl_collector_archive_at_its_orders_price_is_recomputed_beside_a_corpus_one(payer_journal, pricing):
    case = Case(payer_journal)
    refs = _with_rl(case.refs, max_price_per_token=1e-8, pricing=pricing, payout_rail="collector")
    plan = case.plan(archives=Archives(refs), registry=_rl_registry())
    rl = [o for o in plan.obligations.values() if o.task_id == RL_ORDER]
    assert sorted(o.hotkey for o in rl) == ["5B", "5C"]
    assert all(o.unit_type == ob.UNIT_RL_ROLLOUTS and o.rate_source == ob.RATE_FROZEN for o in rl)
    assert {o.hotkey: o.amount_rao for o in rl} == {"5B": ob.amount_rao(0.02, 147.60082398718242),
                                                    "5C": ob.amount_rao(0.01, 147.60082398718242)}
    # An archive that says it was priced by contract holds its order for a person; an auction's is payable.
    assert {pc._payable_reason(o, plan) is None for o in rl} == {pricing == "auction"}
    # The corpus order's announced batch still checks out, and the watch reads.
    assert case.check(plan=plan) == []
    case.chain.announcements = []
    result = case.watch(receipts={}, archives=Archives(refs), registry=_rl_registry(), late_seconds=0)
    assert result.code != w.EXIT_UNREAD, result


def test_a_legacy_rl_collector_archive_with_no_price_cannot_read_even_under_contract(payer_journal):
    case = Case(payer_journal)
    case.chain.announcements = []
    refs = _with_rl(case.refs)
    result = case.watch(receipts={}, archives=Archives(refs), registry=_rl_registry(), late_seconds=0)
    assert result.code == w.EXIT_UNREAD
    assert f"{RL_ORDER} period {WORK} (unvalued)" in _one(result.unread, "collector-rail archive(s) cannot be valued")
    # Under contract too (#683): its pay is held until its closing, and what the closing leaves cannot be valued.
    held = case.watch(receipts={}, archives=Archives(refs), registry=_rl_registry(contract=(RL_ORDER,)),
                      late_seconds=0)
    assert held.code == w.EXIT_UNREAD, held


def test_an_archive_node_that_cannot_say_an_owner_cannot_read(payer_journal):
    # U3.
    case = Case(payer_journal)

    async def silent(hotkey, block):
        raise TimeoutError("archive node")
    case.chain.hotkey_owner = silent
    result = case.watch()
    assert result.code == w.EXIT_UNREAD
    _one(result.unread, "archive node")


def test_something_wrong_and_a_plan_unread_is_an_alert_and_not_a_complete_observation(payer_journal):
    # U5: the alert first; the report does not count the run as an observation.
    import importlib.util
    from pathlib import Path

    case = Case(payer_journal)
    case.chain.announcements.append({**case.standing, "real": "5Someone"})
    result = case.watch(archives=Archives([], fail=OSError("bucket down")))
    assert result.code == w.EXIT_ALERT and result.unread
    spec = importlib.util.spec_from_file_location(
        "payout_watch_report", Path(__file__).resolve().parents[2] / "scripts" / "payout_watch_report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    printed = {**result.to_dict(), "collector_coldkey": "5" + "C" * 47, "payer": None}
    assert report.complete(printed, result.code) is False


# --- independence -------------------------------------------------------------------------------------------------

def test_what_the_receipt_says_of_its_plan_is_never_read(payer_journal):
    # I1: a receipt whose plan fields lie, its transfers honest, checks out; its transfers lying, it does not.
    case = Case(payer_journal)
    lying = copy.deepcopy(case.receipts)
    receipt = next(iter(lying.values()))
    receipt["planned_transfers"] = [{"coldkey": "5Elsewhere", "amount_rao": 1, "obligation_ids": ["x"]}]
    receipt["plan_digest"] = "0x" + "00" * 32
    assert case.watch(receipts=lying).alerts == []
    receipt["batches"][0]["transfers"][0]["amount_rao"] += 5
    _one(case.watch(receipts=lying).alerts, "(+5 rao)")


def test_the_plan_reads_nothing_the_payer_keeps():
    # I2: no journal, no signer, no payer's receipt fields: only the archives, the registry and the chain.
    source = inspect.getsource(pc)
    for word in ("Journal", "journal.", "planned_transfers\"", "plan_digest\"", "signer"):
        assert word not in source, word


def test_a_period_s_owners_are_read_together_and_once(payer_journal):
    # I4: a day's archives name many obligations of the same hotkeys; the owners at a work period's end are one read.
    case = Case(payer_journal, {PAID: {"5A": 0.01, "5B": 0.02}, OTHER: {"5A": 0.01, "5B": 0.01}},
                works=(WORK - 2, WORK - 1, WORK), collector=(PAID, OTHER))
    reads = []
    real = case.chain.hotkey_owners

    async def counted(hotkeys, block):
        reads.append((sorted(hotkeys), block))
        return await real(hotkeys, block)
    case.chain.hotkey_owners = counted
    plan = case.plan(registry=_registry(collector=(PAID, OTHER)), covered=())
    assert len(plan.owners) == 12 and set(plan.owners.values()) == {OWNERS["5A"], OWNERS["5B"]}
    ends = [asyncio.run(case.chain.block_at(cp.period_end(work))) for work in (WORK - 2, WORK - 1, WORK)]
    assert sorted(reads) == [(["5A", "5B"], block) for block in ends]


def test_a_period_s_owners_refused_for_the_node_s_rate_limit_are_asked_again(payer_journal, monkeypatch):
    # An archive node limits historical reads: a refused read is asked again after a pause, not the whole plan.
    monkeypatch.setattr(pc, "OWNERS_RATE_LIMIT_PAUSE_SECONDS", 0.0)
    case = Case(payer_journal)
    real, refused = case.chain.hotkey_owners, []

    async def limited(hotkeys, block):
        if len(refused) < 3:
            refused.append(block)
            raise po.ChainRateLimited("the node refused the read for its rate limit: Historical work rate limit")
        return await real(hotkeys, block)
    case.chain.hotkey_owners = limited
    plan = case.plan()
    assert len(refused) == 3 and set(plan.owners) == {o.obligation_id for o in case.obligations}


def test_owners_refused_past_the_bound_raise(payer_journal, monkeypatch):
    monkeypatch.setattr(pc, "OWNERS_RATE_LIMIT_PAUSE_SECONDS", 0.0)
    case = Case(payer_journal)

    async def always(hotkeys, block):
        raise po.ChainRateLimited("the node refused the read for its rate limit")
    case.chain.hotkey_owners = always
    with pytest.raises(po.ChainRateLimited):
        case.plan()


def test_only_the_owners_not_read_yet_are_asked_for_again(payer_journal):
    # The standing batch names 5A's work; 5B's, due and in no batch, is read after it, for the same period.
    case = Case(payer_journal)
    reads = []
    real = case.chain.hotkey_owners

    async def counted(hotkeys, block):
        reads.append(sorted(hotkeys))
        return await real(hotkeys, block)
    case.chain.hotkey_owners = counted
    (first,) = [o.obligation_id for o in case.obligations if o.hotkey == "5A"]
    plan = case.plan(wanted=[first], covered=[first])
    assert reads == [["5A"], ["5B"]] and set(plan.owners) == {o.obligation_id for o in case.obligations}


def test_a_batch_announced_again_after_the_chain_paid_it_is_an_alert_at_the_watch(payer_journal):
    # The watch hands the check what the chain shows paid: an announcement of the same call after its execution
    # pays the same obligations a second time.
    case = Case(payer_journal)
    receipts, done = case.execute(payer_journal)
    assert case.chain.announcements == []
    case.chain.announcements.append({**case.standing, "height": case.chain.head})
    result = case.watch(receipts=receipts)
    _one(result.alerts, f"again: {done['extrinsic_hash']}")


def test_two_receipts_that_attribute_one_announcements_transfers_differently_block_new_announcements(payer_journal):
    # Two receipts of one standing announcement (its call, its block), the same transfers, each with the other's
    # obligations: one execution pays one call, so neither says what it pays. Reading only the last of them, the
    # watch once said "allowed" when the right one came last. Now each claim is reconciled (the swapped one does not
    # bear out), and the obligations they dispute stay owed.
    case = Case(payer_journal)
    (key,) = case.receipts
    divergent = copy.deepcopy(case.receipts[key])
    first, second = divergent["batches"][0]["transfers"][:2]
    first["obligation_ids"], second["obligation_ids"] = second["obligation_ids"], first["obligation_ids"]
    again = key.replace("announce.json", "announce-again.json")
    # The index lists the newest receipt first: published after the right one, the divergent one is read first and the
    # right one last (the case the watch once allowed); published before it, the divergent one is read last.
    for later in (60, -60):
        divergent["as_of"] = case.receipts[key]["as_of"] + later
        result = case.watch(receipts={**case.receipts, again: divergent}, late_seconds=0)
        assert result.verdict() == "blocked (receipts, reconciliation)", result.alerts
        said = _one(result.alerts, "different sets of transfers and obligations")
        assert f"none of the {len(case.ids)} obligation(s) they name counts as covered" in said
        # The obligations they dispute stay owed: late, they are said owed and in no batch.
        assert any(a.startswith("owed and in no batch") for a in result.alerts), result.alerts
        # One call, open once.
        assert result.open_rao == sum(t["amount_rao"] for t in case.transfers)
    # Published again the same, or with a later state: one claim, nothing said.
    for state in (None, "failed"):
        same = copy.deepcopy(case.receipts[key])
        if state:
            same["batches"][0]["state"] = state
        result = case.watch(receipts={**case.receipts, again: same}, late_seconds=0)
        assert result.verdict() == "allowed" and not result.alerts, result.alerts


@pytest.mark.parametrize("after", ["executed", "withdrawn"])
def test_receipts_that_disagree_on_an_announcement_gone_from_the_chain_still_block(payer_journal, after):
    # Its announcement no longer stands, executed or withdrawn, and two receipts of it name the obligations of its
    # transfers differently: what was paid is not said once. The watch once compared only standing announcements,
    # and said "allowed".
    case = Case(payer_journal)
    (key,) = case.receipts
    if after == "executed":
        receipts, done = case.execute(payer_journal)
        assert not case.chain.announcements
        # Executed and published the same way twice: one claim, nothing said.
        assert case.watch(receipts=receipts).verdict() == "allowed"
    else:
        receipts, done = dict(case.receipts), case.batch
        case.chain.announcements, case.chain.head = [], case.chain.head + w.GRACE_BLOCKS
    divergent = copy.deepcopy(receipts[key])
    first, second = divergent["batches"][0]["transfers"][:2]
    first["obligation_ids"], second["obligation_ids"] = second["obligation_ids"], first["obligation_ids"]
    again = key.replace("announce.json", "announce-again.json")
    for later in (60, -60):
        divergent["as_of"] = receipts[key]["as_of"] + later
        result = case.watch(receipts={**receipts, again: divergent}, late_seconds=0)
        assert result.verdict() == "blocked (receipts)", result.alerts
        said = _one(result.alerts, "different sets of transfers and obligations")
        assert f"announcement {done['announcement']['call_hash']}" in said
        assert f"none of the {len(case.ids)} obligation(s) they name counts as covered or paid" in said
        # Counted neither paid nor covered: owed again, late.
        owed = result.alerts + result.notes
        assert all(any(oid in text and ("owed and in no batch" in text or "not paid" in text) for text in owed)
                   for oid in case.ids), owed
    # One call announced at another block (one earlier) is another announcement: a receipt that names other
    # obligations for it there is not a second claim on this one.
    elsewhere = copy.deepcopy(divergent)
    elsewhere["as_of"] = receipts[key]["as_of"] + 60
    for batch in elsewhere["batches"]:
        batch["announcement"]["announced_block"] -= 1
    result = case.watch(receipts={**receipts, again: elsewhere}, late_seconds=0)
    assert not [text for text in result.alerts if "different sets of transfers and obligations" in text], result.alerts


STATES = ["standing", "executed", "withdrawn"]


def _in_state(case, journal, after):
    """The case's receipts, and its batch, once its announcement still stands, was executed or was withdrawn."""
    if after == "executed":
        receipts, done = case.execute(journal)
        return copy.deepcopy(receipts), done
    if after == "withdrawn":
        case.chain.announcements, case.chain.head = [], case.chain.head + w.GRACE_BLOCKS
    return copy.deepcopy(case.receipts), case.batch


def _swapped(batch):
    first, second = batch["transfers"][:2]
    first["obligation_ids"], second["obligation_ids"] = second["obligation_ids"], first["obligation_ids"]
    return batch


def _not_landed(batch):
    """A batch whose announcement was refused: it names no block, legitimately."""
    batch["state"] = po.BATCH_BLOCKED
    batch["announcement"].update(announced_block=None, executable_from_block=None, gone_block=None, extrinsics=[])
    return batch


@pytest.mark.parametrize("after", STATES)
@pytest.mark.parametrize("placed", ["absent", None, "text", "list", True, 1.5])
def test_a_receipt_that_says_its_announcement_landed_must_place_it_at_a_whole_block(payer_journal, after, placed):
    # Validated before receipts are compared: a block that is not a whole number (text, a list, a boolean, a
    # fraction), or none where the receipt says its announcement landed, is a receipt problem, and the report goes on.
    # The watch once said "allowed" with no alert for a copy with no block or a block in text, and raised on a list.
    case = Case(payer_journal)
    (key,) = case.receipts
    receipts, _ = _in_state(case, payer_journal, after)
    assert case.watch(receipts=receipts).verdict() == "allowed"
    copy_key = key.replace("announce.json", "announce-copy.json")
    said = ("names no block for its announcement, though it shows it landed" if placed in ("absent", None)
            else "not a whole number")
    for swap in (False, True):
        copied = copy.deepcopy(receipts[key])
        copied["as_of"] += 60
        for batch in copied["batches"]:
            announcement = batch["announcement"]
            if placed == "absent":
                del announcement["announced_block"]
            else:
                block = announcement["announced_block"]
                announcement["announced_block"] = {"text": str(block), "list": [block]}.get(placed, placed)
            if swap:
                _swapped(batch)
        result = case.watch(receipts={**receipts, copy_key: copied})
        assert result.verdict() == "blocked (receipts)", (swap, result.alerts)
        assert copy_key in _one(result.alerts, said)


# Every state a pass writes only of a batch whose announcement landed: standing, being executed or removed, removed,
# removed beside a copy the journal did not make included, kept after an execution failed, refused or never sent, or
# paid.
LANDED = [po.BATCH_ANNOUNCED, po.BATCH_SUBMITTED, po.BATCH_WITHDRAWING, po.BATCH_WITHDRAWN, po.BATCH_SUSPENDED,
          po.BATCH_FAILED, po.BATCH_REFUSED, po.BATCH_UNSENT, po.BATCH_FINALIZED, po.BATCH_MISMATCH]


@pytest.mark.parametrize("signal", [*(f"state {state}" for state in LANDED), "gone block", "executable from",
                                    "landed extrinsic", "announced"])
def test_an_entry_that_says_its_announcement_landed_must_name_its_block(payer_journal, signal):
    # Each way a receipt says an announcement landed, alone, with no block named: a receipt problem. A batch suspended
    # beside a copy the journal did not make was announced: it is not one whose announcement never landed.
    case = Case(payer_journal)
    (key,) = case.receipts
    copied = copy.deepcopy(case.receipts[key])
    copied["as_of"] += 60
    (batch,) = copied["batches"]
    announcement = _not_landed(batch)["announcement"]
    if signal.startswith("state "):
        batch["state"] = signal.removeprefix("state ")
    elif signal == "gone block":
        announcement["gone_block"] = case.head
    elif signal == "executable from":
        announcement["executable_from_block"] = case.head
    elif signal == "landed extrinsic":
        announcement["extrinsics"] = [{"stage": po.STAGE_ANNOUNCE, "outcome": "landed", "nonce": 0,
                                       "extrinsic_hash": "0x01", "block_number": case.head, "fee_tao_rao": 0,
                                       "detail": ""}]
    else:
        copied["batches"] = []
        copied["announced"] = [{"batch_id": batch["batch_id"], "status": po.ANNOUNCEMENT_WAITING, "detail": "",
                                "payer": batch.get("payer"), "announcement": announcement, "blocks_left": None,
                                "published": True, "transfers": batch["transfers"]}]
    copy_key = key.replace("announce.json", "announce-copy.json")
    result = case.watch(receipts={**case.receipts, copy_key: copied})
    assert result.verdict() == "blocked (receipts)", result.alerts
    assert copy_key in _one(result.alerts, "names no block for its announcement, though it shows it landed")


@pytest.mark.parametrize("after", STATES)
def test_a_receipt_whose_announcement_did_not_land_is_not_compared_and_says_nothing(payer_journal, after):
    # A batch whose announcement was refused names no block, legitimately: it stays out of the comparison, whatever
    # obligations it names.
    case = Case(payer_journal)
    (key,) = case.receipts
    receipts, _ = _in_state(case, payer_journal, after)
    refused = copy.deepcopy(receipts[key])
    refused["as_of"] += 60
    for batch in refused["batches"]:
        _swapped(_not_landed(batch))
    refused_key = key.replace("announce.json", "announce-refused.json")
    result = case.watch(receipts={**receipts, refused_key: refused})
    assert result.verdict() == "allowed", result.alerts
    assert not [a for a in result.alerts if refused_key in a], result.alerts


def test_two_attempts_of_one_call_that_did_not_land_are_not_compared_and_cover_nothing(payer_journal):
    # Two attempts to announce one call, both refused (no block, legitimately), that name different obligations: an
    # attempt that did not land is no announcement, so the two are not compared with each other (no receipt problem),
    # and neither covers what it names: nothing stands on the chain, and the obligations stay owed.
    case = Case(payer_journal)
    (key,) = case.receipts
    receipts = copy.deepcopy(case.receipts)
    (batch,) = receipts[key]["batches"]
    _not_landed(batch)
    again = copy.deepcopy(receipts[key])
    again["as_of"] += 60
    _swapped(again["batches"][0])
    receipts[key.replace("announce.json", "announce-again.json")] = again
    case.chain.announcements, case.chain.head = [], case.chain.head + w.GRACE_BLOCKS
    result = case.watch(receipts=receipts, late_seconds=0)
    assert result.verdict() == "allowed", result.alerts
    assert all(a.startswith("owed and in no batch") for a in result.alerts), result.alerts
    assert all(any(oid in a for a in result.alerts) for oid in case.ids), result.alerts


def _expired(batch, announcement):
    """The batch as the pass's receipt lists it once the watch, judged a last time just before the signature is asked
    for, refuses: reserved, never signed, released ``expired`` with its transfers, no inclusion, and no block for an
    announcement that was never made (the pass's ``_batch_receipt(journal.batch(id), BATCH_EXPIRED, None, detail)``).
    """
    return {"batch_id": batch["batch_id"], "kind": batch.get("kind") or po.KIND_TRANSFERS, "burn_rao": None,
            "state": po.BATCH_EXPIRED, "nonce": None, "payer": None, "stage": None, "extrinsic_hash": None,
            "era_block": None, "era_period": None, "block_number": None, "block_hash": None, "fee_tao_rao": None,
            "events": None, "announcement": announcement, "transfers": copy.deepcopy(batch["transfers"]),
            "detail": "never signed: the watch's proof expired after the batch was reserved, before its signature "
                      "was asked for (the announcement watch's last observation is too old)"}


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("section", ["batches", "unreported"])
@pytest.mark.parametrize("announcement", ["none", "its hash, no block"])
def test_a_batch_released_before_its_signature_says_nothing_and_its_obligations_stay_owed(payer_journal, announcement,
                                                                                         section, late):
    # The pass judges the watch a last time just before it asks for the batch's signature. Refused, the batch was
    # reserved and is released ``expired``: never signed, nothing announced. Its receipt, in this pass's batches or
    # reported by a later pass, is legitimate: no receipt problem, no announcement compared or unknown, the batch
    # neither published nor paid. Its obligations stay owed, said owed and in no batch once they are late.
    case = Case(payer_journal)
    (key,) = case.receipts
    receipts = copy.deepcopy(case.receipts)
    (batch,) = receipts[key]["batches"]
    hashed = {**batch["announcement"], "announced_block": None, "executable_from_block": None, "gone_block": None,
              "extrinsics": []}
    receipts[key]["batches"] = []
    receipts[key][section] = [_expired(batch, None if announcement == "none" else hashed)]
    case.chain.announcements, case.chain.head = [], case.chain.head + w.GRACE_BLOCKS
    result = case.watch(receipts=receipts, **({"late_seconds": 0} if late else {}))
    assert result.verdict() == "allowed", result.alerts
    if not late:
        assert result.alerts == []
        return
    assert all(a.startswith("owed and in no batch") for a in result.alerts), result.alerts
    assert all(any(oid in a for a in result.alerts) for oid in case.ids), result.alerts


@pytest.mark.parametrize("after", STATES)
@pytest.mark.parametrize("section", ["batches", "announced"])
def test_one_receipt_that_says_two_things_of_one_announcement_blocks(payer_journal, after, section):
    # Within one receipt: the batch listed twice under one batch id, or among the announcements its pass found
    # standing (``announced``), with other obligations. Every entry is read before any is merged by batch id; the
    # watch once said "allowed" for both.
    case = Case(payer_journal)
    (key,) = case.receipts
    receipts, _ = _in_state(case, payer_journal, after)
    (batch,) = receipts[key]["batches"]
    if section == "batches":
        receipts[key]["batches"].append(_swapped(copy.deepcopy(batch)))
    else:
        receipts[key]["announced"] = [{"batch_id": batch["batch_id"], "status": po.ANNOUNCEMENT_WAITING,
                                       "detail": "", "payer": batch.get("payer"),
                                       "announcement": copy.deepcopy(batch["announcement"]), "blocks_left": 0,
                                       "published": True, "transfers": copy.deepcopy(batch["transfers"])}]
        # Saying the same as the batch: one claim, nothing said.
        assert case.watch(receipts=receipts).verdict() == "allowed"
        _swapped(receipts[key]["announced"][0])
    result = case.watch(receipts=receipts)
    assert result.verdict() == "blocked (receipts)", result.alerts
    assert f"in {section} of {key}" in _one(result.alerts, "different sets of transfers and obligations")


@pytest.mark.parametrize("after", STATES)
def test_receipts_that_differ_only_in_an_amount_are_two_claims(payer_journal, after):
    case = Case(payer_journal)
    (key,) = case.receipts
    receipts, _ = _in_state(case, payer_journal, after)
    other = copy.deepcopy(receipts[key])
    other["as_of"] += 60
    other["batches"][0]["transfers"][0]["amount_rao"] += 1
    result = case.watch(receipts={**receipts, key.replace("announce.json", "announce-other.json"): other})
    assert "receipts" in result.verdict(), result.alerts
    _one(result.alerts, "different sets of transfers and obligations")


def test_a_standing_batch_the_plan_does_not_bear_out_covers_nothing(payer_journal):
    # Placed in its announcement's block and not contested, but the plan does not bear it out (a hotkey changed
    # owner): what it names stays owed.
    case = Case(payer_journal)
    case.chain.owners["5A"] = "5ColdElse"
    result = case.watch(late_seconds=0)
    assert result.verdict() == "blocked (reconciliation)", result.alerts
    assert all(any(oid in a and "owed and in no batch" in a for a in result.alerts) for oid in case.ids), result.alerts


def test_a_standing_announcement_no_receipt_places_in_its_block_is_covered_by_none(payer_journal):
    # Its only receipt places it one block earlier: reconciled all the same, and said once the grace is over, but it
    # covers nothing, so what it names stays owed.
    case = Case(payer_journal)
    (key,) = case.receipts
    receipts = copy.deepcopy(case.receipts)
    for batch in receipts[key]["batches"]:
        batch["announcement"]["announced_block"] -= 1
    result = case.watch(receipts=receipts, late_seconds=0)
    assert all(any(oid in a and "owed and in no batch" in a for a in result.alerts) for oid in case.ids), result.alerts


@pytest.mark.parametrize("other", ["another block", "not landed"])
def test_only_the_receipts_reconciled_with_a_standing_announcement_cover_what_they_name(payer_journal, other):
    # The receipt of the standing announcement's block leaves an obligation out; another names it, placing the same
    # call one block earlier, or as a batch whose announcement did not land. Neither is reconciled with the standing
    # announcement, so what it alone names is not covered: still owed. The watch once counted every receipt of the
    # call.
    case = Case(payer_journal)
    (key,) = case.receipts
    receipts = copy.deepcopy(case.receipts)
    dropped = receipts[key]["batches"][0]["transfers"][0]["obligation_ids"].pop()
    elsewhere = copy.deepcopy(case.receipts[key])
    elsewhere["as_of"] += 60
    for batch in elsewhere["batches"]:
        if other == "another block":
            batch["announcement"]["announced_block"] -= 1
        else:
            _not_landed(batch)
    later = key.replace("announce.json", "announce-later.json")
    result = case.watch(receipts={**receipts, later: elsewhere}, late_seconds=0)
    assert any(dropped in text and "owed and in no batch" in text for text in result.alerts), result.alerts


@pytest.mark.parametrize("after", ["standing", "executed", "withdrawn"])
@pytest.mark.parametrize("placed", ["text", "list", True])
def test_receipts_that_all_place_an_announcement_at_an_unreadable_block_block_and_never_crash(
        payer_journal, after, placed):
    case = Case(payer_journal)
    if after == "executed":
        receipts, _ = case.execute(payer_journal)
    else:
        receipts = copy.deepcopy(case.receipts)
        if after == "withdrawn":
            case.chain.announcements, case.chain.head = [], case.chain.head + w.GRACE_BLOCKS
    receipts = copy.deepcopy(receipts)
    for receipt in receipts.values():
        for batch in receipt.get("batches") or []:
            announcement = batch.get("announcement") or {}
            if "announced_block" in announcement:
                block = announcement["announced_block"]
                announcement["announced_block"] = {"text": str(block), "list": [block]}.get(placed, placed)
    result = case.watch(receipts=receipts)
    assert result.verdict().startswith("blocked (") and "receipts" in result.verdict(), result.alerts
    assert _one(result.alerts, "not a whole number")


def _announced_entry(batch):
    """The batch as a pass lists it among the announcements it found standing."""
    return {"batch_id": batch["batch_id"], "status": po.ANNOUNCEMENT_WAITING, "detail": "", "payer": batch.get("payer"),
            "announcement": copy.deepcopy(batch["announcement"]), "blocks_left": None, "published": True,
            "transfers": copy.deepcopy(batch["transfers"])}


def _no_hash(receipt, head):
    (batch,) = receipt["batches"]
    entry = _swapped(_announced_entry(batch))
    del entry["announcement"]["call_hash"]
    receipt["batches"], receipt["announced"] = [], [entry]
    return receipt


def _placed_at(block):
    def place(receipt, head):
        for batch in receipt["batches"]:
            announcement = batch["announcement"]
            at = block(head)
            announcement["announced_block"], announcement["executable_from_block"] = at, at + announcement["delay"]
        return receipt
    return place


def _batch(change):
    def apply(receipt, head):
        change(receipt["batches"][0])
        return receipt
    return apply


MALFORMED = {
    # The review's three: an announced entry, diverging, without its hash; announced as one object; a negative
    # block whose delay adds up.
    "announced without its hash": _no_hash,
    "announced an object": lambda r, head: {**r, "announced": _announced_entry(r["batches"][0])},
    "a negative block": _placed_at(lambda head: -5),
    "block zero": _placed_at(lambda head: 0),
    "a block past the head": _placed_at(lambda head: head + 1),
    "a short call hash": _batch(lambda b: b["announcement"].update(call_hash="0x12")),
    # The blocks of the announcements an execution consumed, when a receipt names them.
    "consumed blocks a text": _batch(lambda b: b["announcement"].update(consumed_blocks="12")),
    "consumed blocks empty": _batch(lambda b: b["announcement"].update(consumed_blocks=[])),
    "a consumed block a boolean": _batch(lambda b: b["announcement"].update(consumed_blocks=[True])),
    "a consumed block zero": _batch(lambda b: b["announcement"].update(consumed_blocks=[0])),
    "a consumed block past the head": lambda r, head: _batch(
        lambda b: b["announcement"].update(consumed_blocks=[head + 1]))(r, head),
    "the receipt a list": lambda r, head: [r],
    "the receipt a text": lambda r, head: "receipt",
    "batches a text": lambda r, head: {**r, "batches": "batches"},
    "batches an object": lambda r, head: {**r, "batches": r["batches"][0]},
    "a batch that is a text": lambda r, head: {**r, "batches": ["batch"]},
    "transfers a text": _batch(lambda b: b.update(transfers="transfers")),
    "transfers an object": _batch(lambda b: b.update(transfers=b["transfers"][0])),
    "a transfer that is none": _batch(lambda b: b.update(transfers=[None])),
    "a transfer that is a list": _batch(lambda b: b.update(transfers=[["5ColdA", 1]])),
    "obligation ids a number": _batch(lambda b: b["transfers"][0].update(obligation_ids=7)),
    "a transfer without a coldkey": _batch(lambda b: b["transfers"][0].pop("coldkey")),
    "an amount in text": _batch(lambda b: b["transfers"][0].update(amount_rao="1000")),
    "the announcement a text": _batch(lambda b: b.update(announcement="announced")),
    "announced without an announcement": lambda r, head: {
        **r, "announced": [{**_announced_entry(r["batches"][0]), "announcement": None}]},
    "an obligation id a number": _batch(lambda b: b["transfers"][0].update(obligation_ids=[7])),
    # Each bound of a transfer and of the call hash.
    "an empty coldkey": _batch(lambda b: b["transfers"][0].update(coldkey="")),
    "an amount that is a boolean": _batch(lambda b: b["transfers"][0].update(amount_rao=True)),
    "a negative amount": _batch(lambda b: b["transfers"][0].update(amount_rao=-5)),
    "an amount of zero": _batch(lambda b: b["transfers"][0].update(amount_rao=0)),
    "an empty obligation id": _batch(lambda b: b["transfers"][0].update(obligation_ids=[""])),
    "a call hash too long": _batch(lambda b: b["announcement"].update(call_hash="0x" + "a" * 65)),
    "a call hash with text after it": _batch(
        lambda b: b["announcement"].update(call_hash=b["announcement"]["call_hash"] + " and more")),
    # The batch it names, and its state, before payments are filtered and batches merged by id.
    "no batch id": _batch(lambda b: b.update(batch_id=None)),
    "an empty batch id": _batch(lambda b: b.update(batch_id="")),
    "a batch id that is a number": _batch(lambda b: b.update(batch_id=7)),
    "a state that is a list": _batch(lambda b: b.update(state=[po.BATCH_FINALIZED])),
    "a state no pass writes": _batch(lambda b: b.update(state="settled")),
    "no state": _batch(lambda b: b.pop("state")),
    "announced without a batch id": lambda r, head: {
        **r, "announced": [{**_announced_entry(r["batches"][0]), "batch_id": None}]},
}


# What the alert on each says.
SAID = {
    "announced without its hash": "call hash is None",
    "announced an object": "its announced are a dict, not a list",
    "a negative block": "block is -5, not a whole number from 1",
    "block zero": "block is 0, not a whole number from 1",
    "a block past the head": "not a whole number from 1 to the finalized head",
    "a short call hash": "call hash is '0x12'",
    "consumed blocks a text": "its announcement's consumed blocks are '12', not a list of one whole number or more",
    "consumed blocks empty": "its announcement's consumed blocks are [], not a list of one whole number or more",
    "a consumed block a boolean": "its announcement's consumed blocks are [True], not a list",
    "a consumed block zero": "its announcement's consumed blocks are [0], not a list",
    "a consumed block past the head": "not a list of one whole number or more from 1 to the finalized head",
    "the receipt a list": "it is a list, not a receipt object",
    "the receipt a text": "it is a str, not a receipt object",
    "batches a text": "its batches are a str, not a list",
    "batches an object": "its batches are a dict, not a list",
    "a batch that is a text": "it is a str, not an object",
    "transfers a text": "its transfers are 'transfers', not a list",
    "transfers an object": "its transfers are {",
    "a transfer that is none": "its transfer 1 is None, not an object",
    "a transfer that is a list": "its transfer 1 is ['5ColdA', 1], not an object",
    "obligation ids a number": "names obligations 7, not a list",
    "an obligation id a number": "names obligations [7]",
    "a transfer without a coldkey": "names no coldkey",
    "an amount in text": "pays '1000', not a positive whole number",
    "the announcement a text": "its announcement is 'announced', not an object",
    "announced without an announcement": "listed among the announcements found standing, with none",
    "an empty coldkey": "its transfer 1 names no coldkey ('')",
    "an amount that is a boolean": "its transfer 1 pays True, not a positive whole number",
    "a negative amount": "its transfer 1 pays -5, not a positive whole number",
    "an amount of zero": "its transfer 1 pays 0, not a positive whole number",
    "an empty obligation id": "its transfer 1 names obligations [''], not a list of obligation ids",
    "a call hash too long": "call hash is '0x" + "a" * 65 + "', not 0x and 64 hexadecimal digits",
    "a call hash with text after it": " and more', not 0x and 64 hexadecimal digits",
    "no batch id": "its batch id is None, not a text",
    "an empty batch id": "its batch id is '', not a text",
    "a batch id that is a number": "its batch id is 7, not a text",
    "a state that is a list": "its state is ['finalized'], not one a pass writes",
    "a state no pass writes": "its state is 'settled', not one a pass writes",
    "no state": "its state is None, not one a pass writes",
    "announced without a batch id": "its batch id is None, not a text",
}


@pytest.mark.parametrize("after", STATES)
@pytest.mark.parametrize("malformed", sorted(MALFORMED))
def test_a_malformed_receipt_entry_is_said_taken_out_and_the_rest_still_read(payer_journal, after, malformed):
    # Every receipt's form is checked before anything merges, filters or reads it: what is wrong is a receipt
    # problem, never an exception, and is taken out of the comparison, the coverage and what is paid. The well-formed
    # receipt beside it is still read and reconciled: the verdict names receipts alone, and what it covers or paid is
    # not owed. The watch once said "allowed" for the review's three, and raised on the others.
    case = Case(payer_journal)
    (key,) = case.receipts
    receipts, _ = _in_state(case, payer_journal, after)
    bad_key = key.replace("announce.json", "announce-bad.json")
    bad = MALFORMED[malformed](copy.deepcopy(receipts[key]), case.chain.head)
    # The index lists it as the well-formed receipt; what is served at its key is malformed.
    result = case.watch(receipts={**receipts, bad_key: bad}, listed={**receipts, bad_key: receipts[key]},
                        late_seconds=0)
    assert result.verdict() == "blocked (receipts)", result.alerts
    assert any(a.startswith(f"receipts: {bad_key}") and SAID[malformed] in a for a in result.alerts), result.alerts
    owed = [a for a in result.alerts if a.startswith("owed and in no batch")]
    if after == "withdrawn":
        assert owed
    else:
        assert not [a for a in owed if any(oid in a for oid in case.ids)], owed


def test_a_malformed_payment_settles_nothing(payer_journal):
    # The receipt that says the batch was paid names its obligations as a number: taken out, it settles nothing, so
    # they are owed again.
    case = Case(payer_journal)
    receipts, done = _in_state(case, payer_journal, "executed")
    (paid_key,) = [k for k in receipts if k.endswith("execute.json")]
    listed = copy.deepcopy(receipts)
    receipts[paid_key]["batches"][0]["transfers"][0]["obligation_ids"] = 7
    result = case.watch(receipts=receipts, listed=listed, late_seconds=0)
    assert "receipts" in result.verdict(), result.alerts
    assert all(any(oid in a and "owed and in no batch" in a for a in result.alerts) for oid in case.ids), result.alerts


def _receipt(change):
    """A change to what a receipt says of itself."""
    return "receipt", change


def _line(change):
    """A change to a receipt's line in the index."""
    return "line", change


# What a receipt says of itself, and its index line, as its verification reads them; and what the alert says of each.
PUBLISHED_WRONG = {
    # The review's three: each stopped the watch before its report.
    "the schema a list": (_receipt(lambda r: r.update(schema=[r["schema"]])),
                          "its schema is ['reliquary/payout-receipt/v1'], not a payout receipt's"),
    "paid a list": (_receipt(lambda r: r.update(paid=[r["paid"]])), "its paid totals are [{"),
    "paid batches a number": (_line(lambda line: line.update(paid_batches=7)),
                              "its index line lists the paid extrinsics 7, not a list of hashes"),
    # The receipt.
    "no schema": (_receipt(lambda r: r.pop("schema")), "its schema is None, not a payout receipt's"),
    "a schema no publisher writes": (_receipt(lambda r: r.update(schema="reliquary/payout-receipt/v0")),
                                     "its schema is 'reliquary/payout-receipt/v0', not a payout receipt's"),
    "no paid totals": (_receipt(lambda r: r.pop("paid")), "its paid totals are None, not an object"),
    "paid a text": (_receipt(lambda r: r.update(paid="paid")), "its paid totals are 'paid', not an object"),
    "paid rao in text": (_receipt(lambda r: r["paid"].update(rao="0")), "its paid rao is '0', not a whole number"),
    "paid rao negative": (_receipt(lambda r: r["paid"].update(rao=-1)), "its paid rao is -1, not a whole number"),
    "paid transfers a boolean": (_receipt(lambda r: r["paid"].update(transfers=True)),
                                 "its paid transfers is True, not a whole number"),
    "burned a list": (_receipt(lambda r: r.update(burned=[1])), "its burned totals are [1], not an object"),
    "burned rao none": (_receipt(lambda r: r["burned"].update(rao=None)),
                        "its burned rao is None, not a whole number"),
    # Its index line.
    "paid batches a text": (_line(lambda line: line.update(paid_batches="0xab")),
                            "lists the paid extrinsics '0xab', not a list of hashes"),
    "a paid batch that is a number": (_line(lambda line: line.update(paid_batches=[7])),
                                      "lists the paid extrinsics [7], not a list of hashes"),
    "no paid batches": (_line(lambda line: line.pop("paid_batches")),
                        "lists the paid extrinsics None, not a list of hashes"),
    "announced batches a number": (_line(lambda line: line.update(announced_batches=7)),
                                   "lists the announcements 7, not a list"),
    "announced batches an object": (_line(lambda line: line.update(announced_batches={})),
                                    "lists the announcements {}, not a list"),
    "an announced batch that is a text": (_line(lambda line: line.update(announced_batches=["0xab"])),
                                          "lists the announcement '0xab', not a call hash and the block"),
    "an announced batch without its block": (
        _line(lambda line: line["announced_batches"][0].update(announced_block=None)),
        "not a call hash and the block it landed in"),
    "an announced block of zero": (
        _line(lambda line: line["announced_batches"][0].update(announced_block=0)),
        "not a call hash and the block it landed in"),
    "an announced block that is a boolean": (
        _line(lambda line: line["announced_batches"][0].update(announced_block=True)),
        "not a call hash and the block it landed in"),
    "an announced batch with a short hash": (
        _line(lambda line: line["announced_batches"][0].update(call_hash="0x12")),
        "'call_hash': '0x12'"),
    "a listed block in text": (_line(lambda line: line["announced_batches"][0].update(listed_block="5")),
                               "'listed_block': '5'"),
    "rao in text": (_line(lambda line: line.update(rao="0")), "its index line says rao '0', not a whole number"),
    "no transfers": (_line(lambda line: line.update(transfers=None)),
                     "its index line says transfers None, not a whole number"),
    # A proof read before the announcement landed: a pass never writes one.
    "a listed block before its block": (
        _line(lambda line: line["announced_batches"][0].update(
            listed_block=line["announced_batches"][0]["announced_block"] - 1)),
        "with a proof read at block"),
    "a listed block of zero": (_line(lambda line: line["announced_batches"][0].update(listed_block=0)),
                               "with a proof read at block 0, before it landed"),
    # A proof that is a boolean is no block: its form is wrong, before any comparison with the announcement's block.
    "a listed block that is a boolean": (
        _line(lambda line: line["announced_batches"][0].update(listed_block=True)),
        "'listed_block': True}, not a call hash and the block it landed in"),
}
# A line's time (``as_of``) a publication cannot sort the index by (``merge_index``), or that is not a number.
TIMES_WRONG = {"a text": "bad", "an empty text": "", "a number in text": "1764849600", "true": True, "false": False,
               "an empty list": [], "a list": [1764849600], "an empty object": {}, "an object": {"t": 1},
               "NaN": float("nan"), "Infinity": float("inf"), "-Infinity": float("-inf"),
               "too large for a float": 10**400}
TIMES_RIGHT = {"absent": "absent", "null": None, "zero": 0, "zero, a float": 0.0, "a whole number": 1764849600,
               "a float": 1764849600.5, "negative": -1}
PUBLISHED_WRONG.update({
    f"a time that is {name}": (_line(lambda line, value=value: line.update(as_of=copy.deepcopy(value))),
                               f"its index line says as_of {value!r}, not a finite number of seconds")
    for name, value in TIMES_WRONG.items()})


def _changing(where, change, key):
    """The index's change that makes ``change`` to the line of ``key``, when ``where`` is the line."""
    def lines(index):
        if where == "line":
            change(next(line for line in index["receipts"] if line["key"] == key))
        return index
    return lines


@pytest.mark.parametrize("after", STATES)
@pytest.mark.parametrize("wrong", sorted(PUBLISHED_WRONG))
def test_a_receipt_whose_own_totals_or_index_line_are_malformed_is_said_once_and_the_rest_still_read(
        payer_journal, after, wrong):
    # Validated before anything reads the receipts, the receipts' own verification included: a schema, totals or an
    # index line that is wrong is a receipt problem said once with its receipt's key, never an exception; that
    # receipt is taken out whole (it covers and settles nothing), and the others are read and verified. The watch once
    # stopped before its report on the review's three.
    case = Case(payer_journal)
    (key,) = case.receipts
    receipts, _ = _in_state(case, payer_journal, after)
    bad_key = key.replace("announce.json", "announce-bad.json")
    (where, change), expected = PUBLISHED_WRONG[wrong]
    bad = copy.deepcopy(receipts[key])
    listed = {**receipts, bad_key: copy.deepcopy(bad)}
    if where == "receipt":
        change(bad)
    result = case.watch(receipts={**receipts, bad_key: bad}, listed=listed, lines=_changing(where, change, bad_key),
                        late_seconds=0)
    assert result.verdict() == "blocked (receipts)", result.alerts
    said = [a for a in result.alerts if bad_key in a]
    assert len(said) == 1 and said[0].startswith(f"receipts: {bad_key}: ") and expected in said[0], result.alerts
    owed = [a for a in result.alerts if a.startswith("owed and in no batch")]
    if after == "withdrawn":
        assert owed
    else:
        assert not [a for a in owed if any(oid in a for oid in case.ids)], owed


@pytest.mark.parametrize("wrong", ["the schema a list", "paid a list", "paid batches a number",
                                   "a listed block before its block", "a time that is a text"])
def test_a_payment_whose_receipt_or_index_line_is_malformed_settles_nothing(payer_journal, wrong):
    # The execution's own receipt, its schema or totals or its index line wrong: taken out, it settles nothing, so the
    # obligations it paid are owed again.
    case = Case(payer_journal)
    receipts, done = _in_state(case, payer_journal, "executed")
    (paid_key,) = [k for k in receipts if k.endswith("execute.json")]
    (where, change), expected = PUBLISHED_WRONG[wrong]
    listed = copy.deepcopy(receipts)
    if where == "receipt":
        change(receipts[paid_key])
    result = case.watch(receipts=receipts, listed=listed, lines=_changing(where, change, paid_key), late_seconds=0)
    assert result.verdict() == "blocked (receipts)", result.alerts
    _one(result.alerts, expected)
    assert all(any(oid in a and "owed and in no batch" in a for a in result.alerts) for oid in case.ids), result.alerts


# Every field of a receipt, and of its index line, that a reader may read; each made a text, a list, an object, null,
# a number and a boolean in turn.
RECEIPT_FIELDS = ["schema", "mode", "pass_day", "as_of", "paid", "paid.rao", "paid.transfers", "burned", "burned.rao",
                  "burned.burns", "planned", "plan_digest", "payer", "netuid", "stopped", "collector_coldkey"]
LINE_FIELDS = ["key", "schema", "kind", "pass_day", "as_of", "rao", "transfers", "burned_rao", "stopped",
               "paid_batches", "announced_batches"]
SHAPES = {"text": "text", "list": ["a", "list"], "object": {"an": "object"}, "null": None, "number": 7, "boolean": True}


def _set(where, field, value):
    *path, last = field.split(".")
    for part in path:
        where = where[part]
    where[last] = value


@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("field", [f"receipt {f}" for f in RECEIPT_FIELDS] + [f"line {f}" for f in LINE_FIELDS])
def test_no_shape_of_a_receipt_or_index_field_stops_the_watch_or_covers_what_it_should_not(payer_journal, field,
                                                                                         shape):
    # Each field read anywhere of a receipt or its index line, in each shape JSON gives: the watch reports, never
    # raises; what it cannot take as written is a receipt problem (the verdict names receipts alone); the well-formed
    # receipt beside it is still read, so what that one covers is not owed.
    case = Case(payer_journal)
    (key,) = case.receipts
    receipts = copy.deepcopy(case.receipts)
    bad_key = key.replace("announce.json", "announce-bad.json")
    where, name = field.split(" ")
    bad = copy.deepcopy(receipts[key])
    listed = {**receipts, bad_key: copy.deepcopy(bad)}
    if where == "receipt":
        _set(bad, name, copy.deepcopy(SHAPES[shape]))
    result = case.watch(receipts={**receipts, bad_key: bad}, listed=listed, late_seconds=0,
                        lines=_changing(where, lambda line: _set(line, name, copy.deepcopy(SHAPES[shape])), bad_key))
    assert result.unread == [], result.unread
    assert result.verdict() in ("allowed", "blocked (receipts)"), result.alerts
    owed = [a for a in result.alerts if a.startswith("owed and in no batch")]
    assert not [a for a in owed if any(oid in a for oid in case.ids)], owed
    assert all(a.startswith("receipts: ") for a in result.alerts if a not in owed), result.alerts


def test_an_index_line_that_is_not_an_object_leaves_the_receipts_unread_and_the_watch_reports(payer_journal):
    # The index's lines name the receipts to read: one that is not an object names none, and the receipts cannot be
    # read as listed. The watch says so (no verdict: the pass announces nothing); it does not stop.
    case = Case(payer_journal)
    result = case.watch(lines=lambda index: {**index, "receipts": [*index["receipts"], "a line"]})
    assert result.code == w.EXIT_UNREAD, result.to_dict()
    _one(result.unread, "the published receipts could not be read")


def test_the_watch_knows_every_state_a_pass_writes_of_a_batch():
    # A state the pass writes that the watch does not know would make each of its receipts a receipt problem.
    written = {value for name, value in vars(po).items() if name.startswith("BATCH_") and isinstance(value, str)}
    assert set(w.BATCH_STATES) == written


def test_a_receipt_that_lists_a_suspended_batch_is_read_as_the_pass_wrote_it(payer_journal, monkeypatch):
    # A batch whose call stood announced twice: the next pass removes every copy and, none standing at a finalized
    # block, suspends the batch (``payout``). It pays nothing, and its obligations wait on a person. Its receipt is a
    # pass's own: the watch reads it, says nothing of its form, and the pass may announce.
    case = Case(payer_journal)
    due = [o for o in case.obligations if o.task_id in case.collector]
    case.chain.head += 50
    case.chain.announcements.append({"real": COLLECTOR, "call_hash": case.standing["call_hash"],
                                     "height": case.chain.head})
    removed = _delay_pass(due, payer_journal, case.chain, collector=case.collector)
    (entry,) = removed["batches"]
    assert entry["state"] == po.BATCH_SUSPENDED and case.chain.announcements == []
    key = f"{PUBLIC_PREFIX}transfers/{removed['pass_day']}/suspended.json"
    receipts = {**case.receipts, key: json.loads(json.dumps(removed))}
    result = case.watch(receipts=receipts, late_seconds=10**9)
    assert result.code == w.EXIT_OK and result.alerts == [] and result.unread == [], result.alerts
    assert result.verdict() == "allowed"
    # No batch pays its obligations: once late they are said owed, as any debt no batch covers. That stops no
    # announcement, and nothing is said of the receipt.
    late = case.watch(receipts=receipts, late_seconds=0)
    assert late.verdict() == "allowed" and late.unread == []
    assert len(late.alerts) == 2 and all(a.startswith("owed and in no batch") for a in late.alerts), late.alerts
    assert all(any(oid in a for a in late.alerts) for oid in case.ids)
    # A watch that did not know the state would take the entry out of every receipt that lists it, and stop every
    # announcement on it for as long as the receipt is published.
    monkeypatch.setattr(w, "BATCH_STATES", w.BATCH_STATES - {po.BATCH_SUSPENDED})
    unknown = case.watch(receipts=receipts, late_seconds=10**9)
    assert unknown.verdict() == "blocked (receipts)"
    _one(unknown.alerts, f"batches entry 1 (batch {entry['batch_id']}): its state is 'suspended', not one a pass writes")


def test_a_receipt_with_no_burn_totals_and_a_line_with_no_announcements_are_read(payer_journal):
    # A receipt need not total burns (``index_entry`` reads none as none), and an index line written before the index
    # listed announcements has none to compare: both are read as they are, nothing said.
    case = Case(payer_journal)
    (key,) = case.receipts
    receipts = copy.deepcopy(case.receipts)
    receipts[key].pop("burned")

    def lines(index):
        index["receipts"][0].pop("announced_batches")
        return index
    result = case.watch(receipts=receipts, lines=lines)
    assert result.verdict() == "allowed" and result.alerts == [], result.alerts


@pytest.mark.parametrize("named", [None, "", 7])
def test_an_index_line_that_names_no_key_is_said_and_names_no_receipt(payer_journal, named):
    # A line whose key is not a text names no receipt to read: it is said by its place in the index, and the receipt
    # the other line names is read.
    case = Case(payer_journal)
    (key,) = case.receipts
    extra = {**index_entry(case.receipts[key], key), "key": named}
    result = case.watch(lines=lambda index: {**index, "receipts": [*index["receipts"], extra]}, late_seconds=0)
    assert result.verdict() == "blocked (receipts)", result.alerts
    _one(result.alerts, f"receipts: index line 2: its index line names the key {named!r}, not a text")
    assert not [a for a in result.alerts if a.startswith("owed and in no batch")], result.alerts


# What an index object may hold where its list of receipts belongs.
INDEX_LISTS = {"absent": "absent", "null": None, "zero": 0, "a number": 7, "false": False, "a boolean": True,
               "an empty text": "", "a text": "receipts", "an empty object": {}, "an object": {"a": 1}}


@pytest.mark.parametrize("listed", sorted(INDEX_LISTS))
def test_an_index_that_does_not_list_its_receipts_in_a_list_blocks_and_none_is_read(payer_journal, listed):
    # The review's case: ``receipts: null`` was read as an empty list. An index object whose receipts are absent, null
    # or anything but a list is a receipt problem that blocks; no receipt is read, so none covers or settles anything,
    # and what the standing batch names is owed once late.
    case = Case(payer_journal)

    def lines(index):
        if listed == "absent":
            index.pop("receipts")
        else:
            index["receipts"] = copy.deepcopy(INDEX_LISTS[listed])
        return index
    result = case.watch(lines=lines, late_seconds=0)
    assert result.unread == [], result.unread
    assert "receipts" in (result.verdict() or ""), result.alerts
    absent = "absent" if listed == "absent" else repr(INDEX_LISTS[listed])
    _one(result.alerts, f"receipts: the index's receipts are {absent}, not a list: no receipt it names is read")
    assert all(any(oid in a and "owed and in no batch" in a for a in result.alerts) for oid in case.ids), result.alerts


def test_an_index_that_lists_no_receipt_says_nothing_of_its_list(payer_journal):
    # An empty list is a list: nothing is said of it.
    case = Case(payer_journal)
    result = case.watch(lines=lambda index: {**index, "receipts": []})
    assert not [a for a in result.alerts if "the index's receipts" in a], result.alerts


@pytest.mark.parametrize("listed", sorted(INDEX_LISTS))
def test_an_index_that_does_not_list_its_receipts_keeps_none_it_is_handed(listed):
    # The public read fetches no receipt for such an index; the index's own check keeps none either, whoever read them,
    # and the index it hands the receipts' verification lists none.
    index = {"version": 1} if listed == "absent" else {"version": 1, "receipts": copy.deepcopy(INDEX_LISTS[listed])}
    handed = {f"{PUBLIC_PREFIX}2026-11-28.json": {"schema": "reliquary/payout-receipt/v1"}}
    checked, kept, problems = w.valid_index(index, handed)
    assert (checked["receipts"], kept, len(problems)) == ([], {}, 1), (checked, kept, problems)


@pytest.mark.parametrize("after", STATES)
@pytest.mark.parametrize("second", ["identical", "another listed block"])
def test_a_key_the_index_lists_twice_is_said_once_and_its_receipt_is_not_read(payer_journal, after, second):
    # The review's case: two lines of one key, identical or with contradictory proofs (``listed_block``), passed, and
    # the pass could keep the proof it likes. Any key listed more than once is said, once; every line of it and its
    # receipt are taken out before anything is reconciled; the other receipt is still read.
    case = Case(payer_journal)
    (key,) = case.receipts
    receipts, _ = _in_state(case, payer_journal, after)
    bad_key = key.replace("announce.json", "announce-twice.json")
    served = {**receipts, bad_key: copy.deepcopy(receipts[key])}

    def lines(index):
        (line,) = [line for line in index["receipts"] if line["key"] == bad_key]
        line["announced_batches"][0]["listed_block"] = line["announced_batches"][0]["announced_block"]
        again = copy.deepcopy(line)
        if second == "another listed block":
            again["announced_batches"][0]["listed_block"] += w.GRACE_BLOCKS
        index["receipts"].append(again)
        return index
    result = case.watch(receipts=served, lines=lines, late_seconds=0)
    assert result.verdict() == "blocked (receipts)", result.alerts
    said = [a for a in result.alerts if bad_key in a]
    assert said == [f"receipts: {bad_key}: the index lists it 2 times. Its receipt is not read: it covers and settles "
                    "nothing"], result.alerts
    owed = [a for a in result.alerts if a.startswith("owed and in no batch")]
    if after == "withdrawn":
        assert owed
    else:
        assert not [a for a in owed if any(oid in a for oid in case.ids)], owed


def test_a_payment_whose_key_the_index_lists_twice_settles_nothing(payer_journal):
    case = Case(payer_journal)
    receipts, done = _in_state(case, payer_journal, "executed")
    (paid_key,) = [k for k in receipts if k.endswith("execute.json")]

    def lines(index):
        index["receipts"].append(copy.deepcopy(next(line for line in index["receipts"] if line["key"] == paid_key)))
        return index
    result = case.watch(receipts=receipts, lines=lines, late_seconds=0)
    assert result.verdict() == "blocked (receipts)", result.alerts
    _one(result.alerts, f"receipts: {paid_key}: the index lists it 2 times")
    assert all(any(oid in a and "owed and in no batch" in a for a in result.alerts) for oid in case.ids), result.alerts


def test_a_key_listed_twice_whose_receipt_is_malformed_is_said_once(payer_journal):
    # Taken out for its own form, the receipt is said once: its repeated lines go with it.
    case = Case(payer_journal)
    (key,) = case.receipts
    bad_key = key.replace("announce.json", "announce-bad.json")
    bad = copy.deepcopy(case.receipts[key])
    listed = {**case.receipts, bad_key: copy.deepcopy(bad)}
    bad["schema"] = [bad["schema"]]

    def lines(index):
        index["receipts"].append(copy.deepcopy(next(line for line in index["receipts"] if line["key"] == bad_key)))
        return index
    result = case.watch(receipts={**case.receipts, bad_key: bad}, listed=listed, lines=lines, late_seconds=0)
    said = [a for a in result.alerts if bad_key in a]
    assert len(said) == 1 and "its schema is" in said[0], result.alerts


# One announcement listed twice in one index line, each copy with its own proof (``listed_block``): late (past the
# grace), in time (its own block), or none.
LISTED_AGAIN = {"identical": ("in time", "in time", False), "late, then in time": ("late", "in time", False),
                "in time, then late": ("in time", "late", False), "the second in capitals": ("late", "in time", True),
                "none, then in time": ("none", "in time", False)}


@pytest.mark.parametrize("after", STATES)
@pytest.mark.parametrize("again", sorted(LISTED_AGAIN))
def test_an_announcement_one_index_line_lists_twice_is_said_and_its_receipt_is_not_read(payer_journal, after, again):
    # The review's case one level down: one line listing one announcement (its call, its block) twice, with proofs
    # that disagree, passed, and a reader of the index could keep the proof it likes. A pass lists each announcement
    # once in a line: one listed twice, its hash in capitals or not, is a fault of the line; the line and its receipt
    # are taken out, and the other receipt is still read.
    case = Case(payer_journal)
    (key,) = case.receipts
    receipts, _ = _in_state(case, payer_journal, after)
    bad_key = key.replace("announce.json", "announce-again.json")
    served = {**receipts, bad_key: copy.deepcopy(receipts[key])}
    first, second, capitals = LISTED_AGAIN[again]
    proofs = {"in time": 0, "late": w.GRACE_BLOCKS, "none": None}
    listed = {}

    def lines(index):
        (line,) = [line for line in index["receipts"] if line["key"] == bad_key]
        one = line["announced_batches"][0]
        listed.update(call_hash=one["call_hash"].lower(), block=one["announced_block"])
        copies = []
        for proof, upper in ((first, False), (second, capitals)):
            at = proofs[proof]
            copies.append({**one, "call_hash": "0x" + one["call_hash"][2:].upper() if upper else one["call_hash"],
                           "listed_block": None if at is None else one["announced_block"] + at})
        line["announced_batches"][:1] = copies
        return index
    result = case.watch(receipts=served, lines=lines, late_seconds=0)
    assert result.verdict() == "blocked (receipts)", result.alerts
    said = [a for a in result.alerts if bad_key in a]
    assert said == [f"receipts: {bad_key}: its index line lists the announcement {listed['call_hash']} at block "
                    f"{listed['block']} more than once. Its receipt is not read: it covers and settles nothing"], \
        result.alerts
    owed = [a for a in result.alerts if a.startswith("owed and in no batch")]
    if after == "withdrawn":
        assert owed
    else:
        assert not [a for a in owed if any(oid in a for oid in case.ids)], owed


def test_an_index_line_that_lists_its_announcements_once_each_says_nothing_of_them(payer_journal):
    # Two announcements of other calls, or of one call in two blocks, in one line: each listed once, nothing said.
    case = Case(payer_journal)
    (key,) = case.receipts

    def lines(index):
        (line,) = [line for line in index["receipts"] if line["key"] == key]
        one = line["announced_batches"][0]
        line["announced_batches"] += [{**one, "announced_block": one["announced_block"] + 1},
                                      {**one, "call_hash": "0x" + "ab" * 32}]
        return index
    assert not [a for a in case.watch(lines=lines).alerts if "more than once" in a]


@pytest.mark.parametrize("capitals", [False, True], ids=["as written", "the second in capitals"])
def test_a_paid_extrinsic_one_index_line_lists_twice_is_said_and_its_payment_counted_once(payer_journal, monkeypatch,
                                                                                          capitals):
    # The receipts' own check compares a line's paid extrinsics with its receipt's, as a list: one listed twice, in
    # either case, is a line that differs from its receipt, said with its key, and new announcements are blocked. The
    # payment the chain bears out is counted once: the plan pays each obligation once, by its one extrinsic, as it
    # does from the same receipts indexed as a pass writes them.
    case = Case(payer_journal)
    receipts, _ = _in_state(case, payer_journal, "executed")
    (paid_key,) = [k for k in receipts if k.endswith("execute.json")]
    plans = []
    recompute = pc.recompute

    async def recomputed(**reads):
        plans.append(await recompute(**reads))
        return plans[-1]
    monkeypatch.setattr(pc, "recompute", recomputed)

    def lines(index):
        (line,) = [line for line in index["receipts"] if line["key"] == paid_key]
        (paid,) = line["paid_batches"]
        line["paid_batches"] = [paid, "0x" + paid[2:].upper() if capitals else paid]
        return index
    clean = case.watch(receipts=receipts, late_seconds=0)
    result = case.watch(receipts=receipts, lines=lines, late_seconds=0)
    assert (clean.verdict(), clean.alerts) == ("allowed", []), clean.alerts
    assert result.verdict() == "blocked (receipts)", result.alerts
    assert result.alerts == [f"receipts: {paid_key}: the index and the receipt list different paid extrinsics"], \
        result.alerts
    as_written, doubled = plans
    assert doubled.paid == as_written.paid and sorted(doubled.paid) == case.ids, (doubled.paid, as_written.paid)
    assert len(set(doubled.paid.values())) == 1, doubled.paid


@pytest.mark.parametrize("time", sorted(TIMES_RIGHT))
def test_a_line_whose_time_is_none_or_a_finite_number_says_nothing_of_it(payer_journal, time):
    # No time, or a number that reads as a finite float: what a publication sorts the index by, nothing said.
    case = Case(payer_journal)

    def lines(index):
        (line,) = index["receipts"]
        if time == "absent":
            line.pop("as_of", None)
        else:
            line["as_of"] = TIMES_RIGHT[time]
        merge_index(index, [])
        return index
    result = case.watch(lines=lines)
    assert not [a for a in result.alerts if a.startswith("receipts: ")], result.alerts


@pytest.mark.parametrize("time", ["a text", "an object", "too large for a float"])
def test_a_time_the_next_publication_cannot_merge_blocks_the_watch(payer_journal, time):
    # The review's case: ``as_of: "bad"`` left the watch green, and the next publication's merge raised on it.
    case = Case(payer_journal)
    (key,) = case.receipts
    index = merge_index(None, [index_entry(r, k) for k, r in case.receipts.items()])
    index["receipts"][0]["as_of"] = TIMES_WRONG[time]
    with pytest.raises((ValueError, TypeError, OverflowError)):
        merge_index(index, [])
    result = case.watch(lines=lambda served: {**served, "receipts": [{**served["receipts"][0],
                                                                       "as_of": TIMES_WRONG[time]}]})
    assert "receipts" in (result.verdict() or ""), result.alerts
    _one(result.alerts, f"receipts: {key}: its index line says as_of")


# Proofs (``listed_block``) a pass writes: none yet, the block the announcement landed in, or any after it.
PROOFS_RIGHT = {"none": None, "its own block": 0, "the block after": 1, "late": w.GRACE_BLOCKS}


@pytest.mark.parametrize("proof", sorted(PROOFS_RIGHT))
def test_an_announcement_proved_at_or_after_its_block_or_not_yet_says_nothing_of_its_proof(payer_journal, proof):
    case = Case(payer_journal)

    def lines(index):
        (line,) = index["receipts"]
        for listed in line["announced_batches"]:
            at = PROOFS_RIGHT[proof]
            listed["listed_block"] = None if at is None else listed["announced_block"] + at
        return index
    result = case.watch(lines=lines)
    assert not [a for a in result.alerts if a.startswith("receipts: ")], result.alerts


@pytest.mark.parametrize("late_on", ["the announcement's receipt", "the payment's receipt"])
def test_two_receipts_that_prove_one_announcement_differently_are_both_read(payer_journal, late_on):
    # Each line's proof is its own: the announcement's receipt and the payment's may hold different ones, and one in
    # time is enough for the pass. Neither is a receipt problem.
    case = Case(payer_journal)
    receipts, _ = _in_state(case, payer_journal, "executed")
    shown = {}

    def lines(index):
        for line in index["receipts"]:
            late = line["key"].endswith("announce.json") == (late_on == "the announcement's receipt")
            for listed in line["announced_batches"]:
                listed["listed_block"] = listed["announced_block"] + (w.GRACE_BLOCKS if late else 0)
                shown[(listed["call_hash"].lower(), listed["announced_block"])] = None
        shown.update(dict.fromkeys(listed_in_time(index), "in time"))
        return index
    result = case.watch(receipts=receipts, lines=lines, late_seconds=0)
    assert (result.verdict(), result.alerts) == ("allowed", []), result.alerts
    assert list(shown.values()) == ["in time"], shown


def test_a_line_that_lists_an_announcement_twice_or_proves_one_before_it_landed_proves_none_for_the_pass():
    # The rule the watch and the pass's reading share (``announcements_problem``): such a line proves none of its
    # announcements in ``listed_in_time``; another line's proof of one of them still counts.
    one, other = "0x" + "ab" * 32, "0x" + "cd" * 32

    def line(*listed, key="k"):
        return {"key": key, "announced_batches": [
            dict(zip(("call_hash", "announced_block", "listed_block"), item)) for item in listed]}
    good = line((one, 7, 7), (other, 9, 10), (one, 8, 8))
    assert announcements_problem(good) is None
    assert listed_in_time({"receipts": [good]}) == {(one, 7), (other, 9), (one, 8)}
    wrong = {
        "identical": ((one, 7, 7), (one, 7, 7)),
        "late, then in time": ((one, 7, 607), (one, 7, 7)),
        "in time, then late": ((one, 7, 7), (one, 7, 607)),
        "the second in capitals": ((one, 7, 607), ("0x" + one[2:].upper(), 7, 7)),
        "none, then in time": ((one, 7, None), (one, 7, 7)),
    }
    for name, listed in wrong.items():
        bad = line(*listed, (other, 9, 10))
        assert announcements_problem(bad) == f"lists the announcement {one} at block 7 more than once", name
        assert listed_in_time({"receipts": [bad]}) == set(), name
        assert listed_in_time({"receipts": [bad, line((one, 7, 8), key="k2")]}) == {(one, 7)}, name
    for at in (6, 0):
        early = line((other, 9, 10), (one, 7, at))
        assert announcements_problem(early) == (f"lists the announcement {one} at block 7 with a proof read at block "
                                                f"{at}, before it landed")
        assert listed_in_time({"receipts": [early]}) == set()
        assert listed_in_time({"receipts": [early, line((other, 9, 9), key="k2")]}) == {(other, 9)}
    # A line written before the index listed announcements has none: nothing wrong. Any other announcement a pass
    # would not write is the line's fault, and the line proves none of its announcements, valid ones included.
    assert announcements_problem({"key": "k", "paid_batches": []}) is None
    in_time = {"call_hash": other, "announced_block": 9, "listed_block": 9}
    malformed = {"null": {"key": "k", "announced_batches": None},
                 "a number": {"key": "k", "announced_batches": 7}, "a text": {"key": "k", "announced_batches": "0xab"},
                 "an object": {"key": "k", "announced_batches": {"call_hash": one}}}
    malformed.update({f"beside {name}": {"key": "k", "announced_batches": [item, in_time]} for name, item in {
        "a text": "0xab", "a number for a hash": {"call_hash": 1, "announced_block": 7},
        "a short hash": {"call_hash": "0xab", "announced_block": 7}, "no block": {"call_hash": one},
        "a boolean block": {"call_hash": one, "announced_block": True},
        "block 0": {"call_hash": one, "announced_block": 0},
        "a boolean proof": {"call_hash": one, "announced_block": 7, "listed_block": True},
        "a proof in text": {"call_hash": one, "announced_block": 7, "listed_block": "8"}}.items()})
    for name, odd in malformed.items():
        assert announcements_problem(odd) is not None, name
        assert listed_in_time({"receipts": [odd]}) == set(), name
        assert listed_in_time({"receipts": [odd, line((other, 9, 9), key="k2")]}) == {(other, 9)}, name


# An index's schema, as the publisher's own check reads it: its schema, or none on an index that lists nothing yet.
INDEX_SCHEMAS_WRONG = {"absent, with lines": "absent", "null": None, "another version": INDEX_SCHEMA[:-1] + "2",
                       "an empty text": "", "a number": 7, "a list": [INDEX_SCHEMA]}


@pytest.mark.parametrize("schema", sorted(INDEX_SCHEMAS_WRONG))
def test_an_index_whose_schema_is_not_the_publishers_blocks_and_none_is_read(payer_journal, schema):
    case = Case(payer_journal)

    def lines(index):
        if schema == "absent, with lines":
            index.pop("schema")
        else:
            index["schema"] = copy.deepcopy(INDEX_SCHEMAS_WRONG[schema])
        return index
    result = case.watch(lines=lines, late_seconds=0)
    assert result.unread == [], result.unread
    assert "receipts" in (result.verdict() or ""), result.alerts
    said = "absent" if schema == "absent, with lines" else repr(INDEX_SCHEMAS_WRONG[schema])
    _one(result.alerts, f"receipts: the index's schema is {said}, not {INDEX_SCHEMA!r}: no receipt it names is read")
    assert all(any(oid in a and "owed and in no batch" in a for a in result.alerts) for oid in case.ids), result.alerts


def test_an_index_with_a_schema_that_lists_nothing_is_still_its_schemas():
    # Before the first index the bucket reads as listing nothing, with no schema: nothing said. A schema, even on an
    # index that lists nothing, is the publisher's or a problem.
    assert w.valid_index({"receipts": []}, {})[2] == []
    assert w.valid_index({"schema": INDEX_SCHEMA, "receipts": []}, {})[2] == []
    assert w.valid_index({"schema": "x", "receipts": []}, {})[2] == [
        f"the index's schema is 'x', not {INDEX_SCHEMA!r}: no receipt it names is read, and none covers or settles "
        "anything"]
    handed = {f"{PUBLIC_PREFIX}2026-11-28.json": {"schema": "reliquary/payout-receipt/v1"}}
    checked, kept, _ = w.valid_index({"schema": None, "receipts": [{"key": f"{PUBLIC_PREFIX}2026-11-28.json"}]}, handed)
    assert (checked["receipts"], kept) == ([], {})


@pytest.mark.parametrize("listed", sorted(INDEX_LISTS))
def test_the_receipts_verification_fails_on_an_index_that_does_not_list_its_receipts(listed):
    from reliquary.ledger.verify import verify

    index = {"schema": INDEX_SCHEMA}
    if listed != "absent":
        index["receipts"] = copy.deepcopy(INDEX_LISTS[listed])
    verdict = asyncio.run(verify(index, {}))
    said = "absent" if listed == "absent" else repr(INDEX_LISTS[listed])
    assert not verdict.ok and verdict.problems == [
        f"the index's receipts are {said}, not a list: no receipt it names is verified"], verdict.problems
    assert asyncio.run(verify({"schema": INDEX_SCHEMA, "receipts": []}, {})).ok


@pytest.mark.parametrize("listed", ["absent", "null", "an empty object", "a text", "an empty list"])
def test_the_receipts_command_exits_1_on_an_index_that_does_not_list_its_receipts(monkeypatch, listed):
    # The command a stranger runs reads the public index (``read_public``) and fails on one that lists no receipts in a
    # list, where it once said OK; an empty list lists none and passes.
    from typer.testing import CliRunner

    from reliquary.ledger import cli, verify as vf

    index = {"schema": INDEX_SCHEMA}
    if listed == "an empty list":
        index["receipts"] = []
    elif listed != "absent":
        index["receipts"] = copy.deepcopy(INDEX_LISTS[listed])
    asked = []

    def fetch(url):
        asked.append(url)
        return copy.deepcopy(index)
    read_public = vf.read_public
    monkeypatch.setattr(vf, "read_public", lambda base, **_: read_public(base, fetch=fetch))
    result = CliRunner().invoke(cli.ledger_app, ["verify-receipts", "--base-url", "https://pub.example", "--no-chain"])
    assert len(asked) == 1 and asked[0].endswith("index.json"), asked
    if listed == "an empty list":
        assert result.exit_code == 0 and result.output.rstrip().endswith("OK"), result.output
    else:
        assert result.exit_code == 1 and "not a list" in result.output and "NOT OK" in result.output, result.output


def test_the_pass_takes_no_proof_from_a_line_with_a_malformed_announcement_or_a_key_listed_twice():
    # The review's cases on 62e5858c: a proof in time on a line that also lists a malformed announcement, and one on a
    # line whose key the index lists twice, were taken; ``announced_batches`` a number raised. A valid proof on
    # another key the index lists once still counts.
    one, other = "0x" + "ab" * 32, "0x" + "cd" * 32
    proof = {"call_hash": one, "announced_block": 7, "listed_block": 7}
    witness = {"key": "k2", "announced_batches": [{"call_hash": other, "announced_block": 9, "listed_block": 9}]}
    once = {"key": "k1", "announced_batches": [proof]}
    assert listed_in_time({"receipts": [once, witness]}) == {(one, 7), (other, 9)}
    beside = {"key": "k1", "announced_batches": [proof, {"call_hash": "0xab", "announced_block": 8}]}
    assert listed_in_time({"receipts": [beside]}) == set()
    assert listed_in_time({"receipts": [beside, witness]}) == {(other, 9)}
    for again in (copy.deepcopy(once), {"key": "k1", "announced_batches": []}, {"key": "k1"}):
        assert listed_in_time({"receipts": [once, again]}) == set(), again
        assert listed_in_time({"receipts": [again, once, witness]}) == {(other, 9)}, again
    assert listed_in_time({"receipts": [{"key": "k1", "announced_batches": 7}, witness]}) == {(other, 9)}


# Eighteen values JSON, as Python reads it, can put anywhere.
ANY_VALUE = {"null": None, "true": True, "false": False, "zero": 0, "seven": 7, "negative": -1, "a float": 1.5,
             "NaN": float("nan"), "Infinity": float("inf"), "too large for a float": 10**400, "an empty text": "",
             "a text": "text", "a call hash": "0x" + "ef" * 32, "an empty list": [], "a list": [7],
             "a list of a list": [[7]], "an empty object": {}, "an object": {"a": 1}}
# Where in an index the pass's reading of it may meet one.
INDEX_LEVELS = ["index", "receipts", "line", "key", "announced_batches", "announcement", "call_hash", "announced_block",
                "listed_block"]


@pytest.mark.parametrize("value", sorted(ANY_VALUE))
@pytest.mark.parametrize("level", INDEX_LEVELS)
def test_the_pass_reading_of_the_index_never_raises_and_proves_only_from_well_formed_lines(level, value):
    # ``listed_in_time`` alone, not only on what the watch accepts: any value at any level of the index. It never
    # raises; a line that is not as a pass writes it proves none of its announcements; the other line, its key
    # listed once and its proof in time, still proves its own.
    one, other = "0x" + "ab" * 32, "0x" + "cd" * 32
    index = {"schema": INDEX_SCHEMA, "receipts": [
        {"key": "k1", "announced_batches": [{"call_hash": one, "announced_block": 7, "listed_block": 7}]},
        {"key": "k2", "announced_batches": [{"call_hash": other, "announced_block": 9, "listed_block": 9}]}]}
    put = copy.deepcopy(ANY_VALUE[value])
    line = index["receipts"][0]
    if level == "index":
        index = put
    elif level == "receipts":
        index["receipts"] = put
    elif level == "line":
        index["receipts"][0] = put
    elif level in ("key", "announced_batches"):
        line[level] = put
    elif level == "announcement":
        line["announced_batches"][0] = put
    else:
        line["announced_batches"][0][level] = put
    shown = listed_in_time(index)
    if level in ("line", "key", "announced_batches", "announcement", "call_hash", "announced_block", "listed_block"):
        assert isinstance(announcements_problem(index["receipts"][0]), (str, type(None)))
    expected = set() if level in ("index", "receipts") else {(other, 9)}
    well_formed = {"key": isinstance(put, str) and put != "",
                   "call_hash": isinstance(put, str) and put.startswith("0x") and len(put) == 66,
                   "announced_block": type(put) is int and put == 7,
                   "listed_block": type(put) is int and 7 <= put < 7 + 600}.get(level, False)
    if well_formed:
        expected.add((put.lower() if level == "call_hash" else one, 7))
    assert shown == expected, (level, value, shown)


@pytest.mark.parametrize("line", [None, 7, "x", [], True, ["key", "k"]], ids=repr)
def test_the_rule_says_a_line_that_is_not_an_object_is_one(line):
    # The publisher's own check calls the rule line by line: a line that is not an object is a fault it names, never
    # nothing and never an exception.
    assert announcements_problem(line) == f"is {line!r}, not an object"


@pytest.mark.parametrize("proof", [True, False])
def test_a_proof_that_is_a_boolean_is_a_fault_of_form_and_proves_nothing(proof):
    # A boolean is no block, even where it would read as one at or after the announcement's (``True`` as block 1).
    one = "0x" + "ab" * 32
    listed = {"call_hash": one, "announced_block": 1, "listed_block": proof}
    line = {"key": "k1", "announced_batches": [listed]}
    assert announcements_problem(line) == (f"lists the announcement {listed!r}, not a call hash and the block it "
                                           "landed in")
    assert listed_in_time({"receipts": [line]}) == set()
    assert listed_in_time({"receipts": [{**line, "announced_batches": [{**listed, "listed_block": 1}]}]}) == {(one, 1)}


def test_an_expired_session_token_cannot_read_and_no_other_key_is_tried(payer_journal, monkeypatch):
    # The watch's bucket key may be temporary, its session token beside it (R2_SESSION_TOKEN, payout-watch.yml). The
    # watch's bucket reads pass no credential of their own: the client takes the key and its token from the
    # environment. Once the token expires, R2 refuses: the plan cannot be recomputed, the watch says so and checks
    # nothing, and no other client, with another key, is opened.
    import contextlib

    from botocore.exceptions import ClientError

    from reliquary.infrastructure import storage
    from reliquary.ledger import sources

    for name, value in (("R2_ACCESS_KEY_ID", "temporary"), ("R2_SECRET_ACCESS_KEY", "temporary-secret"),
                        ("R2_SESSION_TOKEN", "expired-token")):
        monkeypatch.setenv(name, value)
    expired = {"Error": {"Code": "ExpiredToken", "Message": "The provided token has expired."}}
    opened = []

    class Refused:
        def get_paginator(self, name):
            return self

        async def paginate(self, **kwargs):
            raise ClientError(expired, "ListObjectsV2")
            yield  # an async iterator, as the client's paginator is

        async def get_object(self, **kwargs):
            raise ClientError(expired, "GetObject")

    @contextlib.asynccontextmanager
    async def client(**kwargs):
        opened.append(kwargs)
        yield Refused()
    monkeypatch.setattr(storage, "get_s3_client", client)
    case = Case(payer_journal)
    result = case.watch(archives=sources.BucketArchives())
    assert result.code == w.EXIT_UNREAD and result.alerts == []
    _one(result.unread, "the plan could not be recomputed from the archives: ClientError: ")
    _one(result.unread, "ExpiredToken")
    assert opened == [{}]


@pytest.mark.parametrize("env, named", [
    ({"R2_SESSION_TOKEN": "token-value"}, "R2_SESSION_TOKEN is set without R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY"),
    ({"R2_ACCESS_KEY_ID": "key-value", "R2_SESSION_TOKEN": "token-value"},
     "R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY are set together"),
    ({"R2_SECRET_ACCESS_KEY": "secret-value"}, "R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY are set together"),
    ({"R2_ACCESS_KEY_ID": "  ", "R2_SECRET_ACCESS_KEY": "secret-value", "R2_SESSION_TOKEN": "token-value"},
     "R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY are set together"),
], ids=["token alone", "key without its secret", "secret without its key", "a key of spaces"])
def test_a_partial_identity_cannot_read_and_asks_the_bucket_nothing(payer_journal, monkeypatch, env, named):
    # The watch's job hands the bucket identity in through its environment (payout-watch.yml). One that is partial, a
    # secret missing from its secrets or a token left without its key, is refused before any client is built: the
    # plan cannot be recomputed, the watch says CANNOT READ and checks nothing, no request reaches the bucket, and
    # what it says names the variables, never what they hold.
    from reliquary.infrastructure import storage
    from reliquary.ledger import sources

    for name in ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    built = []
    monkeypatch.setattr(storage, "get_session", lambda: built.append("session"))
    case = Case(payer_journal)
    result = case.watch(archives=sources.BucketArchives())
    assert result.code == w.EXIT_UNREAD and result.alerts == []
    said = _one(result.unread, "the plan could not be recomputed from the archives: ValueError: ")
    assert named in said
    assert built == []
    shown = w.render(result)
    assert "CANNOT READ" in shown
    assert not any(value.strip() and value in shown for value in env.values())


def test_the_watch_asks_the_bucket_only_what_its_key_is_said_to_allow(payer_journal, monkeypatch):
    # The watch's bucket key is limited to what the runbook's setup names (point 4): a request outside it is refused
    # (403) and the watch cannot read. With a corpus task in the registry, the registry's read also reads the corpus
    # tasks' admission: each request the watch makes is one the key is said to allow, and the admission is among them.
    import contextlib
    import io
    import re
    from pathlib import Path

    from botocore.exceptions import ClientError

    from reliquary.infrastructure import storage, task_registry_store
    from reliquary.ledger import sources
    from reliquary.shared.task_registry import render_registry
    from tests.unit.test_corpus_task_registry import _entry as corpus_entry

    runbook = (Path(__file__).resolve().parents[2] / "docs" / "runbooks" / "collector-payouts.md").read_text()
    (setup,) = [line for line in runbook.splitlines() if line.startswith("4. the secret `PAYOUT_WATCH_R2_BUNDLE`")]
    said = re.findall(r"`(reliquary/[^`]+)`", setup)
    prefixes, keys = [p for p in said if p.endswith("/")], [k for k in said if not k.endswith("/")]
    asked = []

    class Body:
        def __init__(self, data):
            self.stream = io.BytesIO(data)

        async def read(self, amt=None):
            return self.stream.read(-1 if amt is None else amt)

    class Bucket:
        def get_paginator(self, name):
            assert name == "list_objects_v2"
            return self

        async def paginate(self, *, Bucket, Prefix, **kwargs):
            asked.append(("LIST", Prefix))
            yield {"Contents": []}

        async def get_object(self, *, Bucket, Key, **kwargs):
            asked.append(("GET", Key))
            if Key != task_registry_store.REGISTRY_KEY:
                raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
            return {"Body": Body(render_registry({"corpus-math": corpus_entry()})), "ETag": '"v1"'}

    @contextlib.asynccontextmanager
    async def client(**kwargs):
        yield Bucket()
    monkeypatch.setattr(storage, "get_s3_client", client)
    monkeypatch.setattr(task_registry_store, "get_s3_client", client)
    Case(payer_journal).watch(archives=sources.BucketArchives(), registry=sources.read_registry_ceilings)
    assert ("GET", task_registry_store.ADMISSION_KEY) in asked and ("GET", task_registry_store.REGISTRY_KEY) in asked
    assert any(kind == "LIST" for kind, _ in asked)
    for kind, path in asked:
        allowed = path in prefixes if kind == "LIST" else path in keys or path.startswith(tuple(prefixes))
        assert allowed, (kind, path, said)
