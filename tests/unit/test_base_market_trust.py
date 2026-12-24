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


def _proven(**kw):
    t = TrustRamp(start_units=10.0, growth=2.0, max_over_measured=4.0, hold_s=1.0, lapse_window_s=100.0, **kw)
    for _ in range(40):
        t.verified("a")
    return t


@pytest.mark.parametrize("lapsed, capacity", [(0, 400.0), (2, 400.0), (3, 200.0), (10, 200.0), (11, 100.0), (60, 100.0)])
def test_the_multiple_follows_the_share_of_leases_that_lapse(lapsed, capacity):
    t = _proven()
    for k in range(100):
        (t.lapsed if k < lapsed else t.landed)("a", now=k / 100)
    assert t.capacity("a", 100.0, now=1.0) == capacity
    assert t.capacity("a", 100.0, now=200.0) == 400.0, "the window passed"


def test_any_number_of_lapses_is_counted():
    t = _proven()
    for k in range(5_000):
        t.lapsed("a", now=k / 5_000)
    assert t.capacity("a", 100.0, now=1.0) == 100.0, "never under what it delivers"


def test_steady_capacity_falls_slowly_and_rises_at_once():
    t = _proven(drop_step_s=300.0)
    assert t.steady_capacity("a", 100.0, now=0.0) == 400.0
    assert t.steady_capacity("a", 0.0, now=60.0) == 360.0, "nothing delivered for a while: a tenth less"
    assert t.steady_capacity("a", 0.0, now=120.0) == 360.0, "one step every 5 min"
    assert t.steady_capacity("a", 0.0, now=360.0) == pytest.approx(324.0)
    assert t.steady_capacity("a", 200.0, now=361.0) == 800.0
    t.failed("a")
    assert t.steady_capacity("a", 200.0, now=362.0) == 10.0, "a confirmed failure counts at once"
