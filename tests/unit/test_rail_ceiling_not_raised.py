"""The most one work period of an order on the collector rail may pay never rises once the order is declared.

The collector's surplus is burned keeping, for each period of the rail, that ceiling at the order's frozen rate
(``ledger.surplus.rail_bounds``). A part of an old period that settles later is paid at the cap the order holds
then, so a ceiling raised after a burn would pay it more than the burn kept, from a stake the burn has already
reduced. The cap may still be lowered, or move up to the cap the order asked for; a higher ceiling is another
order. An order the weights pay is not held to this."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from reliquary.validator import corpus_periods as cp
from tests.unit.test_jobs_cli import bucket, registry  # noqa: F401
from tests.unit.test_order_terms_frozen import _order, _store
from tests.unit.test_payout_rail import NATIVE, PAID

RATE = 118.8


def _sized(task_id=PAID, *, collector=True, cap=0.01, cap_max=0.02, **params):
    """An order whose cap is sized: it holds ``cap`` and asked for ``cap_max``."""
    return _order(task_id, collector=collector, cap=cap, floor=cap, cap_max=cap_max, **params)


def _with(entry, **params):
    kept = {k: v for k, v in entry.params.items() if params.get(k, 0) is not None}
    return replace(entry, params={**kept, **{k: v for k, v in params.items() if v is not None}})


def test_the_ceiling_is_the_pay_ceiling_or_the_cap_the_order_asked_for():
    from reliquary.admin import cap_sizing
    from reliquary.ledger.sources import registry_ceilings

    assert cap_sizing.CAP_MAX_PARAM == cp.CAP_MAX_PARAM == "cap_max"
    sized = _sized()
    assert cp.pay_ceiling(sized.params) == 0.01 and cp.period_ceiling(sized.params) == 0.02
    # The highest cap it was paid at counts as well, when it is higher than both.
    assert cp.period_ceiling(_with(sized, tail_cap=0.03).params) == 0.03
    assert cp.period_ceiling(_with(sized, cap_max=None).params) == 0.01
    # No cap, or a requested cap that does not read as a number: nothing bounds it.
    for unread in (float("nan"), float("inf"), True, "0.02"):
        assert cp.period_ceiling(_with(sized, cap_max=unread).params) is None, unread
    assert cp.period_ceiling({"cap_max": 0.02}) is None and cp.period_ceiling(None) is None
    # What the burn's bound is computed from is this, task by task.
    view = registry_ceilings({PAID: sized, NATIVE: _sized(NATIVE, collector=False, cap=0.03, cap_max=0.05)})
    assert view.period_ceilings == {PAID: 0.02, NATIVE: 0.05} and view.pay_ceilings == {PAID: 0.01, NATIVE: 0.03}


# The writes an operator, or the sizer, may make to an order on the collector rail.
ALLOWED = {
    "the sizer moves the cap up to the cap asked for": {"cap": 0.02, "floor": 0.02},
    "the cap lowered (the highest it had kept as its tail)": {"cap": 0.005, "floor": 0.005, "tail_cap": 0.01},
    "the order closed": {"cap": 0.0, "floor": 0.0, "tail_cap": 0.01},
    "the cap asked for lowered": {"cap_max": 0.015},
    "the same write again": {},
}
# The writes that would pay a late part of a period more than a burn kept for it.
REFUSED = {
    "the cap raised past the cap asked for": ({"cap": 0.04, "floor": 0.04}, "0.02 -> 0.04"),
    "the cap asked for raised": ({"cap_max": 0.03}, "0.02 -> 0.03"),
    "a tail above the ceiling": ({"tail_cap": 0.05}, "0.02 -> 0.05"),
    "the cap removed": ({"cap": None, "floor": None}, "0.02 -> none"),
    "the cap asked for made unreadable": ({"cap_max": "much more"}, "0.02 -> none"),
}


def test_no_write_raises_the_ceiling_of_an_order_on_the_collector_rail():
    from reliquary.shared.task_registry import RegistryError, require_rail_ceiling_not_raised, set_cap

    paid, native = _sized(), _sized(NATIVE, collector=False)
    before = {PAID: paid, NATIVE: native}
    for name, params in ALLOWED.items():
        after = {**before, PAID: _with(paid, **params)}
        require_rail_ceiling_not_raised(before, after)
        # What a late part of any period is then paid at stays within what every burn kept for it.
        assert cp.pay_ceiling(after[PAID].params) <= cp.period_ceiling(after[PAID].params) <= 0.02, name
    for name, (params, said) in REFUSED.items():
        with pytest.raises(RegistryError) as refused:
            require_rail_ceiling_not_raised(before, {**before, PAID: _with(paid, **params)})
        assert all(part in str(refused.value) for part in (repr(PAID), "paid by the collector", said)), name
        # The same write on an order the weights pay is the operator's to make.
        require_rail_ceiling_not_raised(before, {**before, NATIVE: _with(native, **params)})
    # The registry's own cap write says so before any store does.
    with pytest.raises(RegistryError, match=r"\(0\.02 -> 0\.04\)"):
        set_cap(before, PAID, 0.04)
    assert set_cap(before, PAID, 0.02)[PAID].params["cap"] == 0.02
    # The order is held by the rail it was on before the write, whatever the write says of it.
    with pytest.raises(RegistryError, match="cannot rise"):
        require_rail_ceiling_not_raised(before, {PAID: _with(paid, cap=0.04, payout_rail=None,
                                                             payout_rail_from=None)})
    # A new order names its ceiling; a removal is the rail guard's; one whose ceiling did not read is not held
    # (no burn runs while one is unbounded).
    require_rail_ceiling_not_raised({NATIVE: native}, before)
    require_rail_ceiling_not_raised(before, {NATIVE: native})
    unread = _with(paid, cap_max="much more")
    require_rail_ceiling_not_raised({PAID: unread}, {PAID: _with(paid, cap=0.04, floor=0.04)})


def test_the_registry_store_refuses_a_raise_whatever_writes_it(monkeypatch):
    from reliquary.shared.task_registry import RegistryError

    paid = _sized()
    store, held = _store(monkeypatch, {PAID: paid})
    # The ordinary cap write: a cap of 0.04 while the order asked for 0.02.
    with pytest.raises(RegistryError, match=r"cannot rise once declared \(0\.02 -> 0\.04\)"):
        asyncio.run(store.set_task_cap(PAID, 0.04))
    # Any change function, one that does not go through ``set_cap`` included.
    raised = lambda entries: {PAID: _with(paid, cap_max=0.03)}  # noqa: E731
    with pytest.raises(RegistryError, match="cannot rise"):
        asyncio.run(store._mutate(raised, attempts=1))
    assert held["written"] == [] and held["entries"][PAID] == paid
    # The sizer's raise up to the cap asked for, and a lower cap, are written.
    asyncio.run(store.set_task_cap(PAID, 0.02))
    asyncio.run(store.set_task_cap(PAID, 0.005))
    assert [w[PAID].params["cap"] for w in held["written"]] == [0.02, 0.005]
    assert cp.period_ceiling(held["entries"][PAID].params) == 0.02


def test_the_admin_command_cannot_raise_a_collector_orders_cap_past_what_it_asked_for(registry):  # noqa: F811
    from typer.testing import CliRunner

    from reliquary.cli.main import app

    registry["entries"] = {PAID: _sized(), NATIVE: _sized(NATIVE, collector=False)}
    run = CliRunner().invoke
    refused = run(app, ["tasks", "set-cap", "--task-id", PAID, "--cap", "0.04"])
    assert refused.exit_code == 1 and "cannot rise" in refused.output, refused.output
    assert registry["entries"][PAID].params["cap"] == 0.01
    # Up to the cap the order asked for, and on an order the weights pay, the cap is the operator's.
    for task_id, cap in ((PAID, "0.02"), (NATIVE, "0.04")):
        ok = run(app, ["tasks", "set-cap", "--task-id", task_id, "--cap", cap])
        assert ok.exit_code == 0, ok.output
        assert registry["entries"][task_id].params["cap"] == float(cap)


def test_a_late_part_is_never_paid_more_than_a_burn_kept_for_its_period():
    """What a burn keeps for each period of a rail, against what any write the registry accepts afterwards lets a
    late part of that period be paid."""
    from reliquary.ledger import obligations as ob
    from reliquary.ledger.surplus import rail_bounds
    from reliquary.shared.task_registry import RegistryError, require_rail_ceiling_not_raised

    paid = _sized()
    bounds, unbounded = rail_bounds({PAID: 100}, period_ceilings={PAID: cp.period_ceiling(paid.params)},
                                    rates={PAID: RATE}, now=cp.period_end(110), ahead_days=0)
    assert unbounded == [] and bounds[PAID].per_period_rao == ob.amount_rao(0.02, RATE) + 1
    accepted = 0
    for params in [*ALLOWED.values(), *(change for change, _ in REFUSED.values())]:
        after = _with(paid, **params)
        try:
            require_rail_ceiling_not_raised({PAID: paid}, {PAID: after})
        except RegistryError:
            continue
        accepted += 1
        # The settler pays a late part at the cap the order holds then; the ledger holds a period to it.
        assert ob.amount_rao(cp.pay_ceiling(after.params), RATE) < bounds[PAID].per_period_rao
    assert accepted == len(ALLOWED)
