"""Order contracts, evictions measured against what the miner delivers: lapses among many deliveries, leases that
cover a hotkey's slow tail, a signed-episode order's longer window, and the reason a miner is told."""
from __future__ import annotations

from tests.unit.test_order_contracts_exits import _contract, _pace_for, _show_up, _two_miners, _vanish
from tests.unit.contract_helpers import lease, share
from reliquary.corpus.order_contracts import DISAPPEAR_SECONDS, LEASE_FLOOR_SECONDS, LEASE_NO_HISTORY_SECONDS, PACE_SECONDS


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
    # Committed from a lease after its first lease, over the whole window.
    _pace_for(c, clock, LEASE_NO_HISTORY_SECONDS + window - 2 * DISAPPEAR_SECONDS + PACE_SECONDS)
    assert _contract(c, "A") is None
    assert c.view("A")["ended_by"] == "rate"


def test_a_signed_episode_orders_lapses_count_over_its_window():
    c, clock, _, _ = _two_miners(disappear_seconds=6000.0)
    _show_up(c)
    c.lease_ended("A", share(0.1), 1.0)
    clock.now += 2 * DISAPPEAR_SECONDS
    _vanish(c, lapses=1)
    assert _contract(c, "A") is None                             # both within the order's window, nothing delivered


# 2026-12-11: an order of 32k-token samples (16 rollouts each, its own lease 4 h) lost 8 contracts by rate and
# 7 as no-shows within the first hour: every contract clock was 15 min, whatever the order's samples.
ORDER_LEASE = 3600.0


def test_a_new_hotkey_leases_for_the_orders_own_lease_time():
    c, clock, _, _ = _two_miners(job_lease_seconds=ORDER_LEASE)
    assert c.lease_seconds("A", ORDER_LEASE) == ORDER_LEASE      # not the 900 s of an order of short samples
    for _ in range(8):
        c.observe_delivery("A", 400.0)
    assert c.lease_seconds("A", ORDER_LEASE) == 800.0             # its history shortens it, as before


def test_a_new_hotkey_on_a_fast_order_leases_for_what_the_order_really_takes():
    # Orders declaring 16 x 32k tokens whose model stops early deliver in ~300 s: a newcomer leases for that,
    # not for the 4 h the declared limit allows.
    c, clock, _, _ = _two_miners(job_lease_seconds=4 * ORDER_LEASE)
    for _ in range(8):
        c.observe_delivery("B", 200.0)
    assert c.lease_seconds("C", 4 * ORDER_LEASE) == 400.0


def test_a_long_order_measures_rate_over_two_of_a_hotkeys_leases():
    c, clock, _, book = _two_miners(job_lease_seconds=ORDER_LEASE)
    lease(c, book, "A")
    _pace_for(c, clock, ORDER_LEASE + 2 * ORDER_LEASE - 2 * PACE_SECONDS)
    assert _contract(c, "A")["state"] == "active"                 # a lease of decoding, then two of commitment
    _pace_for(c, clock, 2 * PACE_SECONDS)
    assert _contract(c, "A") is None
    assert c.view("A")["ended_by"] == "rate"


def test_a_hotkey_loading_a_new_model_is_not_a_no_show_after_15_minutes():
    from reliquary.corpus.order_contracts import NO_SHOW_SECONDS

    c, clock, _, _ = _two_miners(job_lease_seconds=ORDER_LEASE, no_show_seconds=NO_SHOW_SECONDS)
    _pace_for(c, clock, NO_SHOW_SECONDS - PACE_SECONDS)
    assert NO_SHOW_SECONDS > DISAPPEAR_SECONDS and _contract(c, "A")["state"] == "active"
    _pace_for(c, clock, PACE_SECONDS)
    assert _contract(c, "A") is None
    assert c.view("A")["ended_by"] == "no-show"


def test_without_standing_bids_only_a_miner_that_bid_on_the_order_is_contracted():
    # 2026-12-11, 7 days of orders: 489 contracts from standing offers, 107 delivered (22%; 1 of 35 on the Affine
    # order), against 82% for bids; no miner delivered only through standing offers.
    from tests.unit.contract_helpers import close_window, make_contracts

    c, clock, standing, _ = make_contracts(slots=8, standing_bids=False)
    standing.post_standing("A", "hotkey:A", "m", 0.1, 4)
    c.post_ask("C", 0.2, 4)
    close_window(c, clock)
    assert _contract(c, "A") is None and c.view("A")["waitlisted"] is False
    assert _contract(c, "C")["slots"] == 4


def test_a_restored_waitlist_row_from_a_standing_offer_is_never_taken_without_standing_bids(tmp_path):
    from tests.unit.contract_helpers import FakeDemand, close_window, make_contracts

    path = tmp_path / "job.json"
    need = FakeDemand(2)
    c, clock, standing, book = make_contracts(slots=2, demand=need, state_path=path)
    standing.post_standing("A", "hotkey:A", "m", 0.1, 2)          # waitlisted from its standing offer
    c.post_ask("B", 0.05, 2)
    close_window(c, clock)
    assert c.view("A")["waitlisted"] is True
    c.save(force=True)
    again, _, _, _ = make_contracts(slots=2, demand=need, state_path=path, clock=clock, standing=standing, book=book,
                                    standing_bids=False)
    assert again._eligible(again._waitlist) == []
