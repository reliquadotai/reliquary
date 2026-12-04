"""The whole unpaid share to the collector (fraction 1.0), with the fixed share on: a valid vector, the
fixed share and the tasks untouched, the burn UID left only what the fixed share does not pay."""

from __future__ import annotations

import pytest

from tests.unit.test_weight_only_fixed_share import _vector
from tests.unit.test_weight_only_payout_routing import COLLECTOR, _logged


def _valid(vector):
    assert all(w >= 0.0 for w in vector.values()) and sum(vector.values()) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(("tasks", "fixed", "expected"), [
    # Tasks 0.4, fixed share fully paid 0.10: the collector takes all of 1 - 0.10 - 0.4; nothing burns.
    ({"alice": 0.4}, {"alice": 0.06, "5FReader": 0.04}, {10: 0.46, 237: 0.04, 77: 0.5}),
    # The fixed share paid 0.08 of 0.10: its unpaid 0.02 still burns, never routed.
    ({"alice": 0.4}, {"alice": 0.05, "5FReader": 0.03}, {10: 0.45, 237: 0.03, 77: 0.5, 42: 0.02}),
    # No task paid at all (no order served): the collector takes 0.9, the fixed share 0.10.
    ({}, {"alice": 0.06, "5FReader": 0.04}, {10: 0.06, 237: 0.04, 77: 0.9}),
    # Nothing at all to split: 0.9 to the collector, the fixed share's whole 0.10 burns.
    ({}, {}, {77: 0.9, 42: 0.1}),
])
async def test_the_whole_unpaid_share_goes_to_the_collector_and_the_fixed_share_is_untouched(tasks, fixed, expected):
    vector = await _vector(tasks, fixed=fixed, payout=COLLECTOR, tiers=((1_000, 1.0),))
    _valid(vector)
    assert vector == pytest.approx(expected)
    # The tasks and the fixed share are what they are with no collector at all.
    without = await _vector(tasks, fixed=fixed, payout=None, tiers=())
    for uid in (10, 237):
        assert vector.get(uid, 0.0) == pytest.approx(without.get(uid, 0.0))
    assert vector.get(77, 0.0) + vector.get(42, 0.0) == pytest.approx(without.get(42, 0.0))


async def test_with_the_fixed_share_off_the_whole_unpaid_share_routes_and_the_burn_uid_is_not_needed():
    vector = await _vector({"alice": 0.4}, fixed={}, share=0.0, payout=COLLECTOR, tiers=((1_000, 1.0),))
    _valid(vector)
    assert vector == pytest.approx({10: 0.4, 77: 0.6})


async def test_a_full_tier_before_its_block_or_without_a_uid_burns_instead_of_raising():
    before = await _vector({"alice": 0.4}, fixed={"alice": 0.1}, payout=COLLECTOR, tiers=((1_001, 1.0),))
    assert before == pytest.approx({10: 0.5, 42: 0.5})
    with _logged() as logger:
        missing = await _vector({"alice": 0.4}, fixed={"alice": 0.1}, payout="5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty",
                                tiers=((1_000, 1.0),))
    _valid(missing)
    assert missing == pytest.approx({10: 0.5, 42: 0.5}) and logger.error.called


async def test_one_percent_then_all_one_tempo_later():
    tiers = ((1_000, 0.01), (1_361, 1.0))
    first = await _vector({"alice": 0.4}, fixed={"alice": 0.1}, payout=COLLECTOR, tiers=tiers, epoch=1_000)
    then = await _vector({"alice": 0.4}, fixed={"alice": 0.1}, payout=COLLECTOR, tiers=tiers, epoch=1_361)
    _valid(first), _valid(then)
    assert first == pytest.approx({10: 0.5, 77: 0.005, 42: 0.495})
    assert then == pytest.approx({10: 0.5, 77: 0.5})
