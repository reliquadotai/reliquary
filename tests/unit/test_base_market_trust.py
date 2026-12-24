"""Trust ramp of the per-base market (LoRA market phase 1)."""
import pytest

from reliquary.base_market.trust import TrustRamp


def test_new_hotkey_starts_at_trust_start_and_grows_on_verified():
    t = TrustRamp(start_units=20_000.0, growth=1.2, max_over_measured=4.0)
    assert t.allowance("a", measured_inflight=1e9) == 20_000.0
    t.verified("a")
    t.verified("a")
    assert t.allowance("a", measured_inflight=1e9) == 20_000.0 * 1.2 * 1.2


def test_growth_capped_by_measured_inflight():
    t = TrustRamp(start_units=1000.0, growth=2.0, max_over_measured=4.0)
    for _ in range(10):
        t.verified("a")
    assert t.allowance("a", measured_inflight=500.0) == 2000.0


def test_failure_resets_trust():
    t = TrustRamp(start_units=100.0, growth=2.0)
    t.verified("a")
    t.failed("a")
    assert t.allowance("a", measured_inflight=1e9) == 100.0


def test_snapshot_restore():
    t = TrustRamp(start_units=100.0, growth=2.0)
    t.verified("a")
    u = TrustRamp(start_units=100.0, growth=2.0)
    u.restore(t.snapshot())
    assert u.allowance("a", 1e9) == 200.0


def test_default_start_holds_two_rl_batches():
    # an RL batch is 32 groups x 8 x (prompt + 2048) ~ 590k units, and the async loop keeps two in flight
    assert TrustRamp().allowance("new", measured_inflight=0.0) >= 2 * 32 * 8 * 2300


def test_capacity_follows_the_measured_rate_not_what_is_held():
    t = TrustRamp(start_units=1000.0, growth=2.0, max_over_measured=4.0, hold_s=100.0)
    for _ in range(40):
        t.verified("a")
    assert t.capacity("a", 0.0) == 1000.0, "full trust but nothing delivered: the start"
    assert t.capacity("a", 10.0) == 4 * 10.0 * 100.0


def _proven():
    t = TrustRamp(start_units=10.0, growth=2.0, max_over_measured=4.0, hold_s=1.0, lapse_window_s=4500.0)
    for _ in range(40):
        t.verified("a")
    return t


@pytest.mark.parametrize("lapsed, capacity", [(0, 400.0), (5, 400.0), (6, 200.0), (60, 200.0)])
def test_the_multiple_follows_the_share_of_the_leased_work_that_lapses(lapsed, capacity):
    t = _proven()
    for _ in range(lapsed):
        t.lapsed("a", now=0.0, leased=1.0)
    t.landed("a", now=30.0, leased=100.0 - lapsed, delivered=0.0)
    assert t.capacity("a", 100.0, now=4_140.0) == capacity, "until the longest lease is over (69 min)"
    assert t.capacity("a", 100.0, now=4_500.0) == 400.0, "the window passed"


def test_a_long_lease_weighs_more_than_a_short_one():
    t = _proven()
    t.landed("a", now=0.0, leased=3_200 * 500.0, delivered=0.0)
    for _ in range(64):
        t.lapsed("a", now=0.0, leased=32_768.0)
    assert t.capacity("a", 100.0, now=0.0) == 200.0, "64 leases of 3,264, but more than half of the work"


def test_an_hour_of_deliveries_covers_a_pause():
    t = _proven()
    for minute in range(120):
        t.landed("a", now=minute * 60.0, leased=0.0, delivered=6_000.0)
    end = 119 * 60.0
    assert t.capacity("a", 0.0, now=end) == pytest.approx(400.0), "100 a second"
    assert t.capacity("a", 0.0, now=end + 600) == pytest.approx(400.0 * 50 / 60)
    assert t.capacity("a", 0.0, now=end + 1_800) == pytest.approx(400.0 * 30 / 60)
    assert t.capacity("a", 0.0, now=end + 3_600) == 10.0, "nothing for an hour: the start"
    assert t.capacity("a", 200.0, now=end) == 800.0, "it rises at once"
    t.failed("a")
    assert t.capacity("a", 200.0, now=end) == 10.0, "a confirmed failure counts at once"


def test_work_handed_in_at_once_is_not_a_rate():
    t = _proven()
    t.landed("a", now=0.0, leased=0.0, delivered=36_000.0)
    assert t.capacity("a", 36_000 / 300, now=0.0) == 480.0
    assert t.capacity("a", 0.0, now=301.0) == 40.0, "its mean over the hour, once the 5 minutes have passed"
