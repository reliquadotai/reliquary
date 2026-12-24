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


def _proven(**kw):
    t = TrustRamp(**({"start_units": 10.0, "growth": 2.0, "max_over_measured": 4.0, "hold_s": 600.0} | kw))
    for _ in range(40):
        t.verified("a")
    return t


def test_capacity_follows_what_is_delivered_not_what_is_held():
    t = _proven()
    assert t.capacity("a", 0.0) == 10.0, "full trust but nothing delivered: the start"
    t.landed("a", 0.0, 3_000.0)                             # 10 a second over 5 minutes
    assert t.capacity("a", 0.0) == 4 * 10.0 * 600
    t.lapsed("a", 0.0, 3_000.0)
    assert t.capacity("a", 0.0) == 2 * 10.0 * 600, "half of the work it leased lapsed"


@pytest.mark.parametrize("lapsed, multiple", [(0, 4), (5, 4), (6, 2), (60, 2)])
def test_the_multiple_follows_the_share_of_the_leased_work_that_lapses(lapsed, multiple):
    t = _proven()
    for _ in range(lapsed):
        t.lapsed("a", 0.0, 1.0)
    t.landed("a", 30.0, 100.0 - lapsed)
    assert t.allowance("a", 100.0, now=4_140.0) == multiple * 100.0, "until the longest lease is over (69 min)"
    assert t.allowance("a", 100.0, now=4_500.0) == 400.0, "the window passed"


def test_a_long_lease_weighs_more_than_a_short_one():
    t = _proven()
    t.landed("a", 0.0, 3_200 * 500.0)
    for _ in range(64):
        t.lapsed("a", 0.0, 32_768.0)
    assert t.allowance("a", 100.0, now=0.0) == 200.0, "64 leases of 3,264, but more than half of the work"


def test_an_hour_of_deliveries_covers_a_pause():
    t = _proven()
    for minute in range(120):
        t.landed("a", minute * 60.0, 6_000.0)               # 100 a second
    end, full = 119 * 60.0, 4 * 100.0 * 600
    assert t.capacity("a", end) == pytest.approx(full)
    assert t.capacity("a", end + 600) == pytest.approx(full * 50 / 60)
    assert t.capacity("a", end + 1_800) == pytest.approx(full * 30 / 60)
    assert t.capacity("a", end + 3_600) == 10.0, "nothing for an hour: the start"
    for minute in range(5):
        t.landed("a", end + 3_600 + minute * 60.0, 12_000.0)
    assert t.capacity("a", end + 3_600 + 240) == pytest.approx(2 * full), "it rises at once"
    t.failed("a")
    assert t.capacity("a", end + 3_600 + 240) == 10.0, "a confirmed failure counts at once"


def test_work_handed_in_at_once_is_not_a_rate():
    t = _proven()
    t.landed("a", 0.0, 36_000.0)
    assert t.capacity("a", 0.0) == 4 * 36_000 / 300 * 600
    assert t.capacity("a", 301.0) == 4 * 36_000 / 3_600 * 600, "its mean over the hour, once the 5 minutes have passed"
