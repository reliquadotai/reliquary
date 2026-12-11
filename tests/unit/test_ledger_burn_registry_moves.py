"""The task registry moves while the collector's surplus is computed: an order's cap is sized again every few minutes,
orders start and end. The registry is read again once the balance is. A move to the burn account is not given up for
what orders do all day: each collector-rail order keeps the larger of its two reserves, and one declared in between
its own. It is given up when what past work is owed may have changed, which no write of the registry does, or when
the surplus is short. The pass, the burn command and the watch read it so, each with its own arithmetic."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from reliquary.ledger import obligations as ob
from reliquary.ledger import payout as po
from reliquary.ledger import sources
from reliquary.ledger import surplus as sp
from reliquary.shared import task_registry as tr
from reliquary.validator import corpus_periods as cp
from tests.unit.test_ledger_payout import DAY_BLOCKS, NOW, OWNERS, PAID
from tests.unit.test_ledger_payout import _named_accounts  # noqa: F401  (autouse fixture: named accounts)
from tests.unit.test_ledger_payout_burn_transfer import (
    ALPHA,
    NO_PERIODS,
    BurnChain,
    _burn_batch,
    _burn_pass,
    _rule,
    payer_journal,  # noqa: F401  (fixture)
)
from tests.unit.test_order_terms_frozen import EMISSION, _again
from tests.unit.test_payout_rail import NATIVE, WORK
from tests.unit.test_rail_ceiling_not_raised import ALLOWED, REFUSED, _sized, _with

NEW = "order-gen-new"
CURRENT = cp.period_of(NOW)
# What the sized order keeps a period: the cap it asked for (0.02) at its frozen rate.
CEILING = ob.amount_rao(0.02, EMISSION)


def _view(**entries):
    return sources.registry_ceilings({entry.task_id: entry for entry in entries.values()})


def _declared(first=CURRENT, **params):
    return _sized(NEW, payout_rail_from=first, **params)


# -- what past work is owed ------------------------------------------------------------------------------------


def test_what_past_work_is_owed_holds_under_every_write_the_registry_takes():
    paid, native = _sized(), _sized(NATIVE, collector=False)
    before = {PAID: paid, NATIVE: native}
    writes = {name: {**before, PAID: _with(paid, **params)} for name, params in ALLOWED.items()}
    writes |= {
        "the order retired": tr.retire_task(before, PAID, 7),
        "another order declared": {**before, NEW: _declared()},
        "an order the weights pay changed": {**before, NATIVE: _with(native, cap=0.9, cap_max=None, pricing=None)},
        "an order the weights pay gone": {PAID: paid},
    }
    for name, after in writes.items():
        tr.require_payout_rail_unchanged({PAID: paid}, after)
        tr.require_order_terms_unchanged(before, after)
        tr.require_rail_ceiling_not_raised(before, after)
        view, latest = sources.registry_ceilings(before), sources.registry_ceilings(after)
        assert sources.terms_changed(view, latest) is None, name


def test_what_no_write_may_do_to_a_collector_order_is_told():
    paid = _sized()
    writes = {name: (_with(paid, **params), "the most a period") for name, (params, _) in REFUSED.items()}
    writes |= {
        "another rate": (_with(paid, **_again(miner_alpha_per_period=EMISSION + 1)), "pays under changed"),
        "the same rate set another day": (_with(paid, max_price_set_at=1.0), "pays under changed"),
        "no longer by contract": (_with(paid, pricing="auction"), "pays under changed"),
        "another first period": (_with(paid, payout_rail_from=WORK - 1), f"from period {WORK}"),
        "off the rail": (_with(paid, payout_rail=None, payout_rail_from=None), f"from period {WORK}"),
    }
    view = _view(paid=paid)
    for name, (after, said) in writes.items():
        why = sources.terms_changed(view, _view(paid=after, other=_sized(NATIVE, collector=False)))
        assert why is not None and said in why and PAID in why, (name, why)
    assert f"from period {WORK}" in sources.terms_changed(view, _view(other=_sized(NATIVE, collector=False)))
    assert "not in the bucket" in sources.terms_changed(view, sources.registry_ceilings({}))


def test_a_cap_raised_over_an_archive_that_was_held_to_it_is_told():
    # The sizer raises the cap after the registry was read; the period is settled at the raised cap before the
    # archives are. Valued at the cap first read, the archive is held to it: what it is owed is not known.
    view, latest = _view(paid=_sized(cap=0.01)), _view(paid=_sized(cap=0.02))
    document = {"task_id": PAID, "work_period": WORK, "rewards_by_hotkey": {"5A": 0.015}, "cap": 0.02,
                "budget": 0.02, "max_price_per_token": view.ceilings[PAID][0].max_price_pool_share_per_token,
                "max_price_input_per_token": view.ceilings[PAID][0].max_price_input_pool_share_per_token}
    ref = ob.ArchiveRef(task_id=PAID, work_period=WORK, entry_period=WORK + 1, document=document, settled_at=0.0)

    def ledger(registry):
        return ob.build_ledger([ref], ceilings=registry.ceilings, pay_ceilings=registry.pay_ceilings)

    short, whole = ledger(view), ledger(latest)
    assert sum(o.amount_rao for o in short.obligations) < sum(o.amount_rao for o in whole.obligations)
    assert "was held to rose" in sources.terms_changed(view, latest, short.anomalies)
    # Not held to it, the same raise changes nothing it is owed; nor does a cap lowered.
    assert whole.anomalies == () and sources.terms_changed(view, latest, whole.anomalies) is None
    assert sources.terms_changed(latest, _view(paid=_with(_sized(cap=0.005), tail_cap=0.02)), short.anomalies) is None


# -- what the work to come keeps -------------------------------------------------------------------------------


def _terms(view, *, settled=(), closings=(), jobs=None, drained=()):
    read = {"settled": list(settled), "closings": list(closings), "jobs": jobs or {}, "drained": set(drained),
            "now": NOW}
    unsettled, bounds, unbounded, _ = sp.reserve_terms(view.collector_from, view, [], **read)
    assert unbounded == []
    return unsettled, bounds, read


def _again_under(view, latest, **evidence):
    unsettled, bounds, read = _terms(view, **evidence)
    return (unsettled, bounds), sp.reserve_again(view.collector_from, view, latest, [], unsettled, bounds, **read)


def _kept(unsettled, bounds):
    return {task: unsettled.get(task, 0) + left["ahead_rao"] for task, left in sp.bound_left(bounds).items()}


def test_a_cap_sized_again_or_an_order_that_ends_keeps_what_it_kept():
    paid = _sized()
    every = [(PAID, period) for period in range(WORK, CURRENT)]
    for name, after in {**{name: _with(paid, **params) for name, params in ALLOWED.items()},
                        "retired": tr.retire_task({PAID: paid}, PAID, 7)[PAID]}.items():
        first, again = _again_under(_view(paid=paid), _view(paid=after), settled=every)
        assert again == first, name
    assert _kept(*first) == {PAID: CEILING + 40 * (CEILING + 1)}


def test_an_order_declared_in_between_keeps_its_own_reserve():
    paid = _sized()
    for start, awaiting, ahead in ((CURRENT, 1, 40), (CURRENT - 3, 4, 40), (CURRENT + 1, 0, 40),
                                   (CURRENT + 39, 0, 2), (CURRENT + 100, 0, 0)):
        view, latest = _view(paid=paid), _view(paid=paid, new=_declared(start))
        first, (unsettled, bounds) = _again_under(view, latest, settled=[(PAID, CURRENT)])
        assert {task: bounds[task] for task in first[1]} == first[1]
        assert _kept(unsettled, bounds) == {**_kept(*first), NEW: awaiting * CEILING + ahead * (CEILING + 1)}, start
    # Nothing is made up for one that cannot be bounded, nor for work older than the window, which nobody read.
    for new, said in ((_with(_declared(), cap_max="much more"), f"nothing bounds what task {NEW}"),
                      (_declared(CURRENT - 141), "before the audit window")):
        with pytest.raises(po.RailsChanged, match=said):
            _again_under(_view(paid=paid), _view(paid=paid, new=new))


def test_an_order_opened_again_or_retired_undrained_keeps_the_larger_reserve():
    paid = _sized()
    closed = _with(paid, cap=0.0, floor=0.0, tail_cap=0.01)
    # Closed for longer than the audit window, then opened again: its periods count again.
    old = [(PAID, WORK)]
    later = {"now": NOW + 8 * 86_400}
    view, latest = _view(paid=closed), _view(paid=paid)
    read = {"settled": old, "closings": [], "jobs": {}, "drained": set(), **later}
    unsettled, bounds, _, ended = sp.reserve_terms(view.collector_from, view, [], **read)
    assert ended[PAID].released and _kept(unsettled, bounds) == {PAID: 0}
    opened = sp.reserve_again(view.collector_from, view, latest, [], unsettled, bounds, **read)
    assert _kept(*opened) == {PAID: 141 * CEILING + 40 * (CEILING + 1)}
    # Closed, then retired: no status was read for its job, which is not known to have drained.
    retired = _view(paid=replace(closed, status="retired", retired_at=7))
    undrained = sp.reserve_again(view.collector_from, view, retired, [], unsettled, bounds, **read)
    assert _kept(*undrained) == {PAID: 141 * CEILING}
    # With its closing, it is: the closing was written after its last archive.
    drained = {**read, "closings": [PAID], "drained": {PAID}}
    done = sp.reserve_again(view.collector_from, view, retired, [], unsettled, bounds, **drained)
    assert _kept(*done) == {PAID: 0}


# -- the pass --------------------------------------------------------------------------------------------------


def _moving(*, keeps):
    """A burn rule whose registry is read again: ``keeps``, what each read finds an order declared since to keep,
    or what it raises."""
    reads = []

    async def reread():
        found = keeps[min(len(reads), len(keeps) - 1)]
        reads.append(found)
        if isinstance(found, Exception):
            raise found
        return {NEW: found}, {PAID: NO_PERIODS, NEW: replace(NO_PERIODS, window_from=WORK)}

    return _rule(reread=reread), reads


@pytest.mark.parametrize("keeps, executed, said", [
    ([0], True, None),
    ([80 * ALPHA], True, None),                                     # 100 - 80 - the move: it is still there
    ([95 * ALPHA], False, "never executed short of its surplus"),
    ([0, 95 * ALPHA], False, "never executed short of its surplus"),  # declared while the blocks were scanned
    ([po.RailsChanged("what task order-x pays under changed")], False, "pays under changed"),
    ([0, po.RailsChanged("what task order-x pays under changed")], False, "pays under changed"),
    ([0, OSError("no answer")], False, "could not be reread (OSError)"),
])
def test_a_move_is_executed_while_the_orders_declared_since_leave_its_surplus(payer_journal, keeps,  # noqa: F811
                                                                              executed, said):
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    _burn_pass([], payer_journal, chain)
    move = _burn_batch(payer_journal)
    chain.head += DAY_BLOCKS
    rule, reads = _moving(keeps=keeps)
    receipt = _burn_pass([], payer_journal, chain, now=NOW + 86_400, burn=rule)
    (item,) = [a for a in receipt["announced"] if a["batch_id"] == move["batch_id"]]
    state = payer_journal.batch(move["batch_id"])["state"]
    if executed:
        assert state == po.BATCH_FINALIZED and chain.burn_stake == 10 * ALPHA and len(reads) >= 2
    else:
        assert state == po.BATCH_WITHDRAWN and chain.burn_stake == 0 and said in item["detail"], item
        # Nothing is announced again in the same pass out of a surplus that moved.
        assert len(payer_journal.burn_transfers()) == 1 or "short of its surplus" in item["burn_check"]


def test_a_move_is_planned_out_of_what_an_order_declared_since_leaves(payer_journal):  # noqa: F811
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    for keeps, said in ((po.RailsChanged("what task order-x pays under changed"),
                         "while the balance was read: what task order-x pays under changed"),
                        (OSError("no answer"), "could not be reread (OSError)")):
        burn = _burn_pass([], payer_journal, chain, burn=_moving(keeps=[keeps])[0])["burn"]
        assert burn["planned_rao"] == 0 and said in burn["held"] and chain.submitted == []
    burn = _burn_pass([], payer_journal, chain, burn=_moving(keeps=[94 * ALPHA])[0])["burn"]
    # The order is a line of the receipt like the others, and the next pass keeps room for it under the ceilings.
    assert burn["planned_rao"] == 6 * ALPHA == burn["surplus_rao"] and burn["kept_rao"] == 94 * ALPHA
    assert burn["kept_by_task"][NEW]["kept_rao"] == 94 * ALPHA == burn["next_pass_provision_rao"]


# -- what the pass and the burn command read -------------------------------------------------------------------


@pytest.fixture()
def registry(monkeypatch):
    """The registry's views, one a read, the last one kept."""
    views = []

    async def read(**_):
        return views.pop(0) if len(views) > 1 else views[0]

    async def none_paid(**_):
        return 0

    class Archives:
        async def refs(self, **_):
            return []

        async def closings(self, tasks, **_):
            return sources.ClosingsRead(found={})

    from reliquary.ledger import cli

    monkeypatch.setattr(sources, "read_registry_ceilings", read)
    monkeypatch.setattr(sources, "BucketArchives", Archives)
    monkeypatch.setattr(cli, "_published_transfers", none_paid)
    return views


def _burn_rule(journal, pay_rails):
    from reliquary.ledger import cli

    return asyncio.run(cli.burn_rule(journal, now=NOW, archives="r2", prices="registry", assume_collector=(),
                                     index=None, max_rao=10 * ALPHA, weekday=None, pay_rails=pay_rails))


def test_the_rule_a_pass_reads_keeps_for_the_orders_declared_after_its_payments_and_its_balance(
        payer_journal, registry, monkeypatch):  # noqa: F811
    monkeypatch.setattr("reliquary.constants.PAYOUT_BURN_COLDKEY", "5BurnAccount")
    paid, other = _sized(), _sized("order-gen-other", payout_rail_from=CURRENT)
    # The payments were read before ``other`` was declared; ``NEW`` is declared once the balance is read.
    registry += [_view(paid=paid, other=other), _view(paid=paid, other=other, new=_declared())]
    rule = _burn_rule(payer_journal, {PAID: WORK})
    assert rule.cannot_know == () and set(rule.bounds) == {PAID, other.task_id}
    latest, why = asyncio.run(po.burn_reread(rule))
    assert why is None and set(latest.bounds) == {PAID, other.task_id, NEW}
    assert _kept(latest.unsettled, latest.bounds) == {
        **_kept(rule.unsettled, rule.bounds), NEW: CEILING + 40 * (CEILING + 1)}
    # A rail that left, or started at another period, after the payments were read still holds every move.
    for pay_rails in ({PAID: WORK - 1}, {PAID: WORK, "order-gone": WORK}):
        registry[:] = [_view(paid=paid)]
        assert "after the payments were read" in _burn_rule(payer_journal, pay_rails).cannot_know[0]


# -- the watch -------------------------------------------------------------------------------------------------


def _watched(view, latest, *, stake=10_000 * ALPHA, jobs=None, refs=()):
    from reliquary.ledger import plan_check as pc

    async def read():
        return latest

    async def balance(head):
        return stake + po.BURN_BUFFER_RAO

    ledger = SimpleNamespace(anomalies=[], obligations=())
    plan = pc.Plan({}, dict(view.collector_from), {}, None, 21_000, NOW)
    return asyncio.run(pc.read_burn_surplus(
        plan, ledger, view, list(refs), list(refs), (sources.ClosingsRead(found={}), jobs or {}),
        chain=SimpleNamespace(collector_stake_rao=balance), registry=read))


def test_the_watch_keeps_as_much_as_the_pass_under_a_registry_that_moved():
    paid = _sized()
    still = _view(paid=paid)
    moved = {name: _view(paid=_with(paid, **params)) for name, params in ALLOWED.items()}
    moved |= {"retired": _view(paid=tr.retire_task({PAID: paid}, PAID, 7)[PAID]),
              "another order": _view(paid=paid, new=_declared()),
              "another order, its rail three periods old": _view(paid=paid, new=_declared(CURRENT - 3))}
    for name, latest in moved.items():
        _, again = _again_under(still, latest)
        assert _watched(still, latest) == 10_000 * ALPHA - sum(_kept(*again).values()), name
    assert _watched(still, moved["another order"]) == _watched(still, still) - CEILING - 40 * (CEILING + 1)


def test_the_watch_gives_no_surplus_when_past_work_may_be_owed_more_or_a_new_order_cannot_be_bounded():
    paid = _sized()
    view = _view(paid=paid)
    for latest, said in ((_view(paid=_with(paid, **_again(miner_alpha_per_period=EMISSION + 1))), "pays under"),
                         (_view(paid=_with(paid, cap_max=0.03)), "may pay rose"),
                         (sources.registry_ceilings({}), "not in the bucket"),
                         (_view(paid=paid, new=_with(_declared(), cap_max="much more")), "no bound"),
                         (_view(paid=paid, new=_declared(CURRENT - 141)), "before the audit window")):
        with pytest.raises(LookupError, match=said):
            _watched(view, latest)


def test_the_watch_does_not_take_a_job_retired_since_for_a_drained_one():
    # Capped at 0 with no archive in the audit window: released, as long as its job is not retired undrained.
    closed = _with(_sized(), cap=0.0, floor=0.0, tail_cap=0.01, payout_rail_from=CURRENT - 200)
    still, retired = _view(paid=closed), _view(paid=replace(closed, status="retired", retired_at=7))
    assert _watched(still, still) == 10_000 * ALPHA
    assert _watched(still, retired) == 10_000 * ALPHA - 141 * CEILING
    assert _watched(retired, retired, jobs={PAID: (True, "state 'drained'", None)}) == 10_000 * ALPHA


def test_what_a_new_orders_archive_shows_is_kept_whole_by_the_watch():
    # Settled between the two reads: what it owes is not in the debts, so its period stays at the ceiling.
    document = {"task_id": NEW, "work_period": CURRENT - 1, "rewards_by_hotkey": {"5A": 0.01}, "verdicts": 1}
    ref = ob.ArchiveRef(task_id=NEW, work_period=CURRENT - 1, entry_period=CURRENT, document=document,
                        settled_at=NOW - 60)
    still, latest = _view(paid=_sized()), _view(paid=_sized(), new=_declared(CURRENT - 1))
    assert _watched(still, latest, refs=[ref]) == _watched(still, latest)
