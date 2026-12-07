import pytest

from reliquary.corpus.miner_standing import (
    Q_MIN, Standing, floor_slots, market_size_b, operator_id, shared_standing,
)


class Clock:
    now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def standing(tmp_path, clock):
    return Standing(tmp_path / "standing.json", clock=clock)


def test_prior_reliability_is_0_8(standing):
    assert standing.reliability("coldkey:A") == pytest.approx(0.8)


def test_counters_halve_in_a_week(standing, clock):
    standing.committed("coldkey:A", 10e6)
    standing.delivered("coldkey:A", 0)
    clock.now += 7 * 86400
    assert standing.reliability("coldkey:A") == pytest.approx(8e6 / 15e6)


def test_q_new_coldkey_is_one_and_falls_with_clean_audits(standing):
    assert standing.q("coldkey:A", 0.1, held=1e9) == 1.0
    standing.audited("coldkey:A", 50e6, clean=True)
    assert standing.q("coldkey:A", 0.1, record_value=1.0, held=1e9) == pytest.approx(Q_MIN, abs=1e-3)


def test_q_without_ledger_never_below_order_q(standing):
    standing.audited("coldkey:A", 50e6, clean=True)
    assert standing.q("coldkey:A", 0.1) == 0.1


def test_q_third_term_dominates_when_record_is_large(standing):
    standing.audited("coldkey:A", 50e6, clean=True)
    assert standing.q("coldkey:A", 0.1, record_value=5e8, held=1e9) == pytest.approx(0.5)
    assert standing.q("coldkey:A", 0.1, held=1e9) == pytest.approx(Q_MIN, abs=1e-3)


def test_failed_audit_resets_trust(standing):
    standing.audited("coldkey:A", 50e6, clean=True)
    standing.audited("coldkey:A", 1e6, clean=False)
    assert standing.q("coldkey:A", 0.1, held=1e9) == 1.0


def test_eval_order_q_is_one(standing):
    standing.audited("coldkey:A", 50e6, clean=True)
    assert standing.q("coldkey:A", 1.0, held=1e9) == 1.0


def test_cap_slots_new_and_peak(standing, clock):
    assert standing.cap_slots("coldkey:A", "m") == 16
    standing.note_busy("coldkey:A", "m", 40)
    assert standing.cap_slots("coldkey:A", "m") == 60
    clock.now += 8 * 86400
    assert standing.cap_slots("coldkey:A", "m") == 16


@pytest.mark.parametrize("market, size", [
    ("Qwen/Qwen3.5-9B|turn", 9.0), ("Qwen/Qwen3.8-27B|turn", 27.0), ("Qwen/Qwen3-30B-A3B|turn", 30.0),
    ("Qwen/Qwen3.5-9B|episode", None), ("rl|gsm8k", None), ("m", None), ("org/model|turn", None),
])
def test_market_size(market, size):
    assert market_size_b(market) == size


def test_floor_is_half_a_gpu_batch_on_sized_single_turn_markets():
    assert floor_slots("Qwen/Qwen3.5-9B|turn") == 128
    assert floor_slots("Qwen/Qwen3.8-27B|turn") == 43
    assert floor_slots("org/Big-405B|turn") == 16
    assert floor_slots("Qwen/Qwen3.5-9B|episode") == 16
    assert floor_slots("rl|gsm8k") == 16


def test_new_coldkey_starts_at_the_floor_and_grows_past_it(standing):
    assert standing.cap_slots("coldkey:A", "Qwen/Qwen3.5-9B|turn") == 128
    standing.note_busy("coldkey:A", "Qwen/Qwen3.5-9B|turn", 120)
    assert standing.cap_slots("coldkey:A", "Qwen/Qwen3.5-9B|turn") == 180


def test_cap_carries_over_between_single_turn_markets_scaled_by_size(standing, clock):
    standing.note_busy("coldkey:A", "Qwen/Qwen3.5-9B|turn", 264)            # cap 396 on the 9B
    assert standing.cap_slots("coldkey:A", "Qwen/Qwen3.8-27B|turn") == 66   # floor(0.5 x 396 x 9 / 27)
    assert standing.cap_slots("coldkey:B", "Qwen/Qwen3.8-27B|turn") == 43   # another coldkey: the floor
    standing.note_busy("coldkey:A", "Qwen/Qwen3.8-27B|turn", 100)
    assert standing.cap_slots("coldkey:A", "Qwen/Qwen3.8-27B|turn") == 150  # its own peak wins
    assert standing.cap_slots("coldkey:A", "Qwen/Qwen3.5-9B|turn") == 396   # its own 396 > floor(0.5 x 150 x 27 / 9) = 225
    clock.now += 8 * 86400
    assert standing.cap_slots("coldkey:A", "Qwen/Qwen3.8-27B|turn") == 43


def test_no_carry_over_to_or_from_episodes_and_rl(standing):
    standing.note_busy("coldkey:A", "Qwen/Qwen3.5-9B|turn", 264)
    assert standing.cap_slots("coldkey:A", "Qwen/Qwen3.5-9B|episode") == 16
    assert standing.cap_slots("coldkey:A", "rl|gsm8k") == 16
    standing.note_busy("coldkey:B", "Qwen/Qwen3.5-9B|episode", 200)
    assert standing.cap_slots("coldkey:B", "Qwen/Qwen3.8-27B|turn") == 43


def test_capacity_reserved_across_contracts(standing):
    standing.reserve("coldkey:A", "m", "c1", 6)
    assert standing.free_slots("coldkey:A", "m", 10) == 4
    standing.reserve("coldkey:A", "m", "c2", 9)
    assert standing.free_slots("coldkey:A", "m", 10) == 0
    standing.release("c1")
    standing.release("c2")
    assert standing.free_slots("coldkey:A", "m", 10) == 10


def test_standing_offers_post_and_withdraw(standing):
    standing.post_standing("hk1", "coldkey:A", "m", 0.5, 8)
    assert standing.standing_offers("m") == {"hk1": (0.5, 8)}
    standing.post_standing("hk1", "coldkey:A", "m", 0.5, 0)
    assert standing.standing_offers("m") == {}


def test_two_processes_share_the_file(tmp_path, clock):
    a = Standing(tmp_path / "s.json", clock=clock)
    b = Standing(tmp_path / "s.json", clock=clock)
    a.committed("coldkey:A", 10e6)
    assert b.reliability("coldkey:A") == pytest.approx(8e6 / 20e6)
    b.post_standing("hk", "coldkey:A", "m", 1.0, 3)
    assert a.standing_offers("m") == {"hk": (1.0, 3)}
    a.delivered("coldkey:A", 10e6)
    assert b.reliability("coldkey:A") == pytest.approx(18e6 / 20e6)


def test_in_memory_without_path(clock):
    s = Standing(None, clock=clock)
    s.committed("coldkey:A", 10e6)
    assert s.reliability("coldkey:A") == pytest.approx(0.4)


def test_unknown_coldkey_falls_back_to_hotkey():
    assert operator_id("5H", lambda h: None) == "hotkey:5H"
    assert operator_id("5H", None) == "hotkey:5H"
    assert operator_id("5H", lambda h: "5C") == "coldkey:5C"


def test_shared_standing_uses_state_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("RELIQUARY_AUCTION_STATE_DIR", str(tmp_path))
    s = shared_standing()
    assert s is shared_standing()
    s.committed("coldkey:A", 1e6)
    assert (tmp_path / "standing.json").exists()


def test_unreadable_file_aborts_mutation_and_is_left_alone(tmp_path, clock):
    path = tmp_path / "s.json"
    path.write_bytes(b"{not json")
    s = Standing(path, clock=clock)
    with pytest.raises(ValueError):
        s.committed("coldkey:A", 1e6)
    assert path.read_bytes() == b"{not json"
    assert s.reliability("coldkey:A") == pytest.approx(0.8)  # reads keep working


def test_held_by_market_coldkey_and_hotkey(standing):
    standing.reserve("coldkey:A", "m", "j1:h1:0", 8, hotkey="h1")
    standing.reserve("coldkey:A", "m", "j2:h2:0", 4, hotkey="h2")
    standing.reserve("coldkey:A", "other", "j3:h1:0", 2, hotkey="h1")
    standing.reserve("coldkey:B", "m", "j4:x:0", 3)
    assert standing.held("m") == 15
    assert standing.held("m", op="coldkey:A") == 12
    assert standing.held("m", hotkey="h1") == 8
    assert standing.held("m", op="coldkey:A", hotkey="h2") == 4
    assert standing.free_slots("coldkey:A", "m", 20) == 8


def test_a_replayed_older_post_never_revives_a_withdrawn_offer(tmp_path, clock):
    from reliquary.corpus.miner_standing import STALE_ASK

    a = Standing(tmp_path / "s.json", clock=clock)
    b = Standing(tmp_path / "s.json", clock=clock)
    assert a.post_standing("hk", "coldkey:A", "m", 0.5, 4, issued_at=100) is None
    assert b.post_standing("hk", "coldkey:A", "m", 0.5, 0, issued_at=101) is None
    # The first post replayed, through the other process: refused, the offer stays withdrawn.
    assert a.post_standing("hk", "coldkey:A", "m", 0.5, 4, issued_at=100) == STALE_ASK
    assert b.post_standing("hk", "coldkey:A", "m", 0.5, 4, issued_at=101) == STALE_ASK
    assert a.standing_offers("m") == {} and b.standing_offers("m") == {}
    assert a.post_standing("hk", "coldkey:A", "m", 0.4, 2, issued_at=102) is None
    assert b.standing_offers("m") == {"hk": (0.4, 2)}
    # Per (hotkey, market): another market keeps its own order.
    assert b.post_standing("hk", "coldkey:A", "other", 0.4, 2, issued_at=50) is None
