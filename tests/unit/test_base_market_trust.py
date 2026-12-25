"""Trust ramp of the per-base market (LoRA market phase 1)."""
import pytest

from reliquary.base_market.trust import CREDIT_UNITS, HALF_LIFE_S, LATE_S, PAUSE_MAX_S, PAUSE_S, TrustRamp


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


def _wave(t, hk, at, units=100.0, jobs=3, lease_s=300.0):
    """``jobs`` leased together at ``at``, their leases ending without them, then delivered by another miner."""
    for k in range(jobs):
        t.let_go(hk, units, leased_at=at, ended_at=at + lease_s + k, now=at + lease_s + 60.0 + k)
    return at + lease_s                                   # when the first lease ended


def test_letting_go_of_everything_in_hand_once_pauses_nobody():
    t = TrustRamp()
    end = _wave(t, "a", at=0.0, jobs=50)
    assert not t.paused("a", now=end + 1) and not t.paused("never seen", now=0.0)


def test_letting_go_twice_in_a_row_is_a_pause():
    t = TrustRamp()
    end = _wave(t, "a", at=_wave(t, "a", at=0.0))
    assert t.paused("a", now=end + PAUSE_S - 1) and not t.paused("a", now=end + PAUSE_S)
    t.verified("a")
    assert t.counted_on("a", now=end + PAUSE_S - 1) < 0 < t.counted_on("a", now=end + PAUSE_S)
    for k in range(6):                                    # those it still had in hand
        assert t.paused("a", now=end + 100 + k)
        t.delivered("a", 100.0, now=end + 100 + k)
    t.delivered("a", 1.0, now=end + 110)
    assert not t.paused("a", now=end + 110), "it has delivered as much as it let go"


def test_a_few_jobs_lost_while_it_makes_up_for_a_failure_are_no_second_one():
    t = TrustRamp()
    end = _wave(t, "a", at=0.0, jobs=50)
    for _ in range(10):
        t.delivered("a", 100.0, now=end + 100)
    end = _wave(t, "a", at=end + 100, jobs=6)
    assert not t.paused("a", now=end + 100), "it has delivered more than that since"
    end = _wave(t, "a", at=end + 100, jobs=5)
    assert t.paused("a", now=end + 100), "eleven lost, ten delivered"


def test_from_the_third_time_a_hotkey_starts_again_with_one_job():
    t = TrustRamp()
    end = _wave(t, "a", at=_wave(t, "a", at=0.0))
    assert not t.paused("a", now=end + PAUSE_S, held=1e9), "twice"
    back = _wave(t, "a", at=end) + 2 * PAUSE_S
    assert t.paused("a", now=back - 1)
    assert not t.paused("a", now=back) and t.paused("a", now=back, held=100.0)
    t.delivered("a", 100.0, now=back + 60)
    assert not t.paused("a", now=back + 60, held=100.0) and t.paused("a", now=back + 60, held=101.0)
    t.delivered("a", 800.0, now=back + 120)
    assert not t.paused("a", now=back + 120, held=1e9), "it has delivered as much as it let go"


def test_a_hotkey_makes_up_for_what_it_let_go_with_verified_work_only():
    t = TrustRamp()
    assert not t.makes_up("5A", 0.0)
    t.verified("5A")
    t.delivered("5A", 5.0, now=0.0)
    assert not t.makes_up("5A", 0.0), "it let nothing go"
    for hk in ("5A", "5New"):
        t.let_go(hk, 100.0, leased_at=0.0, ended_at=60.0, now=60.0)
    assert t.makes_up("5A", 0.0) and not t.makes_up("5A", 0.1) and not t.makes_up("5New", 0.0)
    t.delivered("5A", 7.0, now=61.0)
    assert t.makes_up("5A", 7.0) and not t.makes_up("5A", 7.1)
    t.delivered("5A", 90.0, now=62.0)
    assert not t.makes_up("5A", 0.0), "it has made up for it"


def test_a_hotkey_is_new_until_it_delivers_or_lets_go_of_a_customers_job():
    t = TrustRamp()
    t.verified("a")
    assert t.new("a") and t.new("b"), "the base task does not count"
    t.delivered("a", 100.0, now=1.0)
    t.let_go("b", 100.0, leased_at=0.0, ended_at=5.0, now=10.0)
    assert not t.new("a") and not t.new("b")
    t.failed("a")
    assert not t.new("a")
    t.failed("c")
    assert not t.new("c"), "on the base task too"
    t.verified("c")
    assert t.new("c")


def test_after_a_confirmed_failure_a_hotkey_makes_up_again_from_one_job():
    t = TrustRamp()
    end = _wave(t, "a", at=_wave(t, "a", at=_wave(t, "a", at=0.0)))
    t.verified("a")
    t.delivered("a", 500.0, now=end)
    now = end + 2 * PAUSE_S
    assert t.makes_up("a", 500.0) and not t.paused("a", now=now, held=500.0)
    t.failed("a")
    t.verified("a")
    assert t.makes_up("a", 0.0) and not t.makes_up("a", 1.0) and t.paused("a", now=now, held=1.0)


@pytest.mark.parametrize("late_s, logged", [(PAUSE_S - 1, True), (PAUSE_S, False)])
def test_a_pause_is_logged_only_while_it_lasts(caplog, late_s, logged):
    """What it let go counts once another miner has delivered it, whenever that is."""
    t = TrustRamp()
    end = _wave(t, "a", at=0.0)
    with caplog.at_level("INFO", logger="reliquary.base_market.trust"):
        t.let_go("a", 100.0, leased_at=end, ended_at=end + 60, now=end + 60 + late_s)
    assert ("it pauses" in caplog.text) == logged


def test_a_hotkey_that_delivers_more_than_it_lets_go_never_pauses():
    t, at = TrustRamp(), 0.0
    for _ in range(20):                                   # one job in three lost, wave after wave
        for _ in range(2):
            t.delivered("a", 100.0, now=at)
        at = _wave(t, "a", at=at, jobs=1)
        assert not t.paused("a", now=at)


def test_the_pause_doubles_up_to_a_day():
    t, at, waits = TrustRamp(), 0.0, []
    for _ in range(1200):                                 # and never overflows
        at = _wave(t, "a", at=at, jobs=1)
        waits.append(next(w for w in (0.0, *(PAUSE_S * 2 ** k for k in range(8)), PAUSE_MAX_S)
                          if not t.paused("a", now=at + w)))
    assert waits[:5] == [0.0, PAUSE_S, 2 * PAUSE_S, 4 * PAUSE_S, 8 * PAUSE_S]
    assert max(waits) == waits[-1] == PAUSE_MAX_S


def test_a_hotkey_is_counted_on_for_what_it_delivered_less_what_it_let_go():
    t = TrustRamp()
    assert t.counted_on("a", now=0.0) == 0.0
    t.delivered("a", 300.0, now=0.0)
    t.let_go("a", 100.0, leased_at=0.0, ended_at=5.0, now=10.0)
    assert t.counted_on("a", now=10.0) == pytest.approx(200.0, rel=1e-3)
    assert t.counted_on("a", now=10.0 + HALF_LIFE_S) == pytest.approx(100.0, rel=1e-3), "an old record counts less"
    t.delivered("b", 300.0, now=0.0)
    t.delivered("b", 100.0, now=HALF_LIFE_S)
    assert t.counted_on("b", now=HALF_LIFE_S) == pytest.approx(250.0)


def test_verified_work_counts_for_a_few_customers_jobs():
    t = TrustRamp()
    t.verified("a")
    assert t.counted_on("a", now=0.0) == CREDIT_UNITS
    t.let_go("a", 100.0, leased_at=0.0, ended_at=5.0, now=10.0)
    assert t.counted_on("a", now=10.0) == CREDIT_UNITS - 100.0


def test_a_confirmed_failure_leaves_a_hotkey_with_what_it_let_go():
    t = TrustRamp()
    t.verified("a")
    t.delivered("a", 300.0, now=0.0)
    t.let_go("a", 100.0, leased_at=0.0, ended_at=5.0, now=10.0)
    t.failed("a")
    assert t.counted_on("a", now=10.0) == 0.0, "it owes nothing for what it had made up for"
    t.let_go("a", 100.0, leased_at=20.0, ended_at=25.0, now=30.0)
    t.failed("a")
    assert t.counted_on("a", now=30.0) == pytest.approx(-100.0, rel=1e-3)
    t.failed("never seen")


def test_a_hotkey_with_a_late_job_is_not_counted_on_while_it_delivers_none():
    t = TrustRamp()
    t.verified("a")
    assert t.counted_on("a", now=0.0, late=True) < 0
    t.delivered("a", 1000.0, now=0.0)
    assert t.counted_on("a", now=LATE_S, late=True) == t.counted_on("a", now=LATE_S) > CREDIT_UNITS
    assert t.counted_on("a", now=LATE_S + 1, late=True) < 0


def test_the_record_survives_a_restart():
    t = TrustRamp()
    end = _wave(t, "a", at=_wave(t, "a", at=0.0))
    t.delivered("b", 100.0, now=end)
    u = TrustRamp()
    u.restore_work(t.work_snapshot())
    assert u.paused("a", now=end + 1) and not u.paused("a", now=end + PAUSE_S)
    assert u.counted_on("b", now=end, late=True) == 100.0
