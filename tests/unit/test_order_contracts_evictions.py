"""Order contracts, evictions measured against what the miner delivers: lapses among many deliveries, leases that
cover a hotkey's slow tail, a signed-episode order's longer window, and the reason a miner is told."""
from __future__ import annotations

from tests.unit.test_order_contracts_exits import _contract, _pace_for, _show_up, _two_miners, _vanish
from tests.unit.contract_helpers import lease, share
from reliquary.corpus.order_contracts import DISAPPEAR_SECONDS, LEASE_FLOOR_SECONDS, PACE_SECONDS


def test_two_lapses_among_many_deliveries_are_not_a_disappearance():
    # 2026-12-11: 5 miners lost a 7-slot contract for 2 lapses in 15 min while delivering ~50 leases.
    c, clock, _, _ = _two_miners()
    _show_up(c)
    for _ in range(20):
        c.observe_delivery("A", 120.0, tokens=1000)
    _vanish(c, lapses=2)
    assert _contract(c, "A")["state"] == "active"


def test_lapses_that_outnumber_deliveries_are_a_disappearance():
    c, clock, _, _ = _two_miners()
    _show_up(c)
    for _ in range(2):
        c.observe_delivery("A", 120.0, tokens=1000)
    _vanish(c, lapses=3)
    assert _contract(c, "A") is None
    assert c.view("A")["ended_by"] == "lapses"


def test_a_lease_covers_the_hotkeys_slow_tail_not_only_its_median():
    c, clock, _, _ = _two_miners()
    for seconds in [100.0] * 8 + [400.0] * 2:
        c.observe_delivery("A", seconds)
    # Median 100 s (2 x = 200 s, under the floor) but one delivery in five takes 400 s.
    assert c.lease_seconds("A", 3600) == 1.5 * 400.0 > LEASE_FLOOR_SECONDS


def test_a_signed_episode_order_measures_its_rate_over_its_own_window():
    window = 6000.0                                              # two episode leases
    c, clock, _, book = _two_miners(disappear_seconds=window)
    lease(c, book, "A")
    _pace_for(c, clock, 2 * DISAPPEAR_SECONDS)
    assert _contract(c, "A")["state"] == "active"               # 30 min without a delivery: an episode still runs
    _pace_for(c, clock, window - 2 * DISAPPEAR_SECONDS + PACE_SECONDS)
    assert _contract(c, "A") is None
    assert c.view("A")["ended_by"] == "rate"


def test_a_signed_episode_orders_lapses_count_over_its_window():
    c, clock, _, _ = _two_miners(disappear_seconds=6000.0)
    _show_up(c)
    c.lease_ended("A", share(0.1), 1.0)
    clock.now += 2 * DISAPPEAR_SECONDS
    _vanish(c, lapses=1)
    assert _contract(c, "A") is None                             # both within the order's window, nothing delivered
