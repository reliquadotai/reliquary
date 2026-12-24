"""Trust ramp of the per-base market (LoRA market phase 1)."""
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


def test_a_lapse_halves_the_multiple_for_a_while():
    t = TrustRamp(start_units=10.0, growth=2.0, max_over_measured=4.0, hold_s=1.0, lapse_window_s=100.0)
    for _ in range(40):
        t.verified("a")
    t.lapsed("a", now=0.0)
    assert t.capacity("a", 100.0, now=1.0) == 200.0
    t.lapsed("a", now=2.0)
    t.lapsed("a", now=3.0)
    assert t.capacity("a", 100.0, now=4.0) == 100.0, "never under what it delivers"
    assert t.capacity("a", 100.0, now=200.0) == 400.0, "the window passed"
