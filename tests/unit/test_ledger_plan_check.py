"""The watch's own plan: each announced batch's transfers against what the archives owe, at the rao, and what is owed
in no batch. The plan is recomputed from the archives, the registry and the chain, never from what the payer wrote."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import inspect
import json

import pytest

from reliquary.ledger import obligations as ob
from reliquary.ledger import payout as po
from reliquary.ledger import plan_check as pc
from reliquary.ledger import watch as w
from reliquary.ledger.receipts import INDEX_KEY, PUBLIC_PREFIX, index_entry, merge_index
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
    WORK,
    DelayChain,
    _ceilings,
    _delay_pass,
)
from tests.unit.test_ledger_payout import payer_journal  # noqa: F401  (fixture)
from tests.unit.test_ledger_watch import BASE, compose, _fetch

DAY = w.PAYER_DELAY_BLOCKS
OTHER = "order-gen-collector-2"
# Whose execution the plan checks on the chain.
KEYS = {"collector_coldkey": COLLECTOR, "collector_hotkey": COLLECTOR_HOT, "netuid": 81}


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

    def __init__(self, refs, *, fail=None):
        self.refs_, self.fail = refs, fail

    async def refs(self, *, work_from, full_tasks=(), **_):
        if self.fail:
            raise self.fail
        return [copy.deepcopy(r) for r in self.refs_]


def _registry(*, collector=(PAID,), first=0, rate=None, price=1e-8, present=True, contract=()):
    ceilings = {task: [ob.Ceiling(miner_alpha_per_period=rate or 147.60082398718242,
                                  max_price_pool_share_per_token=price)] for task in (PAID, OTHER, NATIVE)}

    async def read():
        return RegistryView(ceilings=ceilings, pay_ceilings={}, floored=[], collector_tasks=list(collector),
                            collector_from={task: first for task in collector}, present=present,
                            contract_tasks=tuple(contract))
    return read


class Case:
    """A pass that announced one batch from archives, its chain set to the pass's time, and the published
    receipt."""

    def __init__(self, journal, rewards=None, *, works=(WORK,), owners=None, collector=(PAID,)):
        self.refs = _refs(rewards or {PAID: {"5A": 0.01, "5B": 0.02}}, works=works)
        self.obligations = ob.build_ledger(self.refs, ceilings=_ceilings(PAID, OTHER, NATIVE)).obligations
        self.chain = DelayChain(stake_rao=10**12, owners={**OWNERS, **(owners or {})})
        self.collector = collector
        self.announced = _delay_pass([o for o in self.obligations if o.task_id in collector], journal, self.chain,
                                     collector=collector)
        (self.standing,) = self.chain.announcements
        self.head = self.chain.head
        head = self.head

        async def block_time(block):
            return NOW + 12 * (block - head)
        self.chain.block_time = block_time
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
            heights=[self.standing["height"]], **KEYS))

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

    def watch(self, receipts=None, **kwargs):
        receipts = self.receipts if receipts is None else receipts
        index = merge_index(None, [index_entry(r, k) for k, r in receipts.items()])

        archives, registry = kwargs.pop("archives", Archives(self.refs)), kwargs.pop("registry", _registry())

        async def plan(**reads):
            return await pc.recompute(archives=archives, registry=registry, chain=self.chain, **KEYS, **reads)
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


def _forged(case, batch, **change):
    """The published receipts plus one that shows ``batch`` paid, changed by ``change``."""
    paid = {**copy.deepcopy(batch), "state": po.BATCH_FINALIZED, "batch_id": "forged", **change}
    return {**case.receipts, f"{PUBLIC_PREFIX}transfers/2026-11-27/paid.json": {"batches": [paid]}}


@pytest.mark.parametrize("change, said", [
    ({"extrinsic_hash": "0x" + "cd" * 32, "block_number": 5}, "is not in block 5"),
    ({"extrinsic_hash": None}, "names no extrinsic and block"),
    ("later", "past the finalized head"),
    ("failed", "did not succeed"),
    ("other destination", "StakeTransferred destinations"),
])
def test_a_receipt_that_says_paid_pays_nothing_until_the_chain_bears_it_out(payer_journal, change, said):
    # Codex's rule: an obligation counts paid only on a finalized execution whose transfer events match.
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


def test_a_batch_the_receipt_itself_says_mismatched_is_a_note_and_pays_nothing(payer_journal):
    case = Case(payer_journal)
    _, done = case.execute(payer_journal)
    plan = case.plan(receipts=_forged(case, done, state=po.BATCH_MISMATCH, transfers=[
        {**t, "coldkey": "5Elsewhere"} for t in done["transfers"]]))
    assert plan.paid == {} and plan.alerts == []
    _one(plan.notes, "shown mismatch: the chain does not bear it out")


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


def test_an_order_under_contract_or_a_rate_not_frozen_is_an_alert(payer_journal):
    # A7: the pass holds both for a person.
    case = Case(payer_journal, {PAID: {"5A": 0.01}})
    _one(case.check(plan=case.plan(registry=_registry(contract=(PAID,)))), "an order under contract")
    plan = case.plan()
    plan.obligations = {oid: dataclasses.replace(o, rate_source=ob.RATE_FROZEN_LATEST)
                        for oid, o in plan.obligations.items()}
    _one(case.check(plan=plan), "not at its order's frozen rate")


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
    _one(result.unread, f"the plan could not be recomputed from the archives")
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
    # Off the collector rail, before its first period, or under contract: the pass never pays it, nothing to know.
    for other in (_registry(price=2e-8, collector=()), _registry(price=2e-8, first=WORK + 1),
                  _registry(price=2e-8, contract=(PAID,))):
        assert case.watch(receipts={}, registry=other, late_seconds=0).code != w.EXIT_UNREAD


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


def test_each_owner_is_read_once_per_hotkey_and_block(payer_journal):
    # I4: a day's archives name many obligations of the same hotkeys; their owners are read once each.
    case = Case(payer_journal, {PAID: {"5A": 0.01, "5B": 0.02}, OTHER: {"5A": 0.01, "5B": 0.01}},
                works=(WORK - 2, WORK - 1, WORK), collector=(PAID, OTHER))
    reads = []
    real = case.chain.hotkey_owner

    async def counted(hotkey, block):
        reads.append((hotkey, block))
        return await real(hotkey, block)
    case.chain.hotkey_owner = counted
    plan = case.plan(registry=_registry(collector=(PAID, OTHER)), covered=())
    assert len(plan.owners) == 12 and len(reads) == len(set(reads)) == 6


def test_a_batch_announced_again_after_the_chain_paid_it_is_an_alert_at_the_watch(payer_journal):
    # The watch hands the check what the chain shows paid: an announcement of the same call after its execution
    # pays the same obligations a second time.
    case = Case(payer_journal)
    receipts, done = case.execute(payer_journal)
    assert case.chain.announcements == []
    case.chain.announcements.append({**case.standing, "height": case.chain.head})
    result = case.watch(receipts=receipts)
    _one(result.alerts, f"again: {done['extrinsic_hash']}")
