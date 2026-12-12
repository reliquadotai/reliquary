"""Order contracts, a cold card's arrival: its commitment starts after its first lease, the no-show delay follows its
model's size and the miners' observed arrivals, and a coldkey that arrives fast ranks first at a close price."""
from __future__ import annotations

import time

import pytest

from reliquary.corpus import arrival as arrival_rule
from reliquary.corpus.miner_standing import ARRIVAL_NEUTRAL, Standing
from reliquary.corpus.order_contracts import (
    ARRIVAL_WEIGHT,
    DISAPPEAR_SECONDS,
    PACE_SECONDS,
    Candidate,
    adjusted_price,
    select,
)
from tests.unit.contract_helpers import (
    Clock,
    FakeDemand,
    close_window,
    lease,
    make_contracts,
    share,
)

NINE_B = arrival_rule.ARRIVAL_BASE_SECONDS + 18e9 / arrival_rule.ARRIVAL_BYTES_PER_SECOND     # 780 s
TWENTY_SEVEN_B = arrival_rule.ARRIVAL_BASE_SECONDS + 54e9 / arrival_rule.ARRIVAL_BYTES_PER_SECOND  # 1140 s


def _pace_for(c, clock, seconds, each=None):
    for _ in range(int(seconds // PACE_SECONDS)):
        clock.now += PACE_SECONDS
        if each is not None:
            each(clock.now)
        c.tick()


def _contract(c, hotkey):
    return c.view(hotkey)["contract"]


def _cold(**kw):
    """A contracted for 6 slots on a 9B order (arrival delay ``NINE_B``), B waitlisted."""
    c, clock, standing, book = make_contracts(slots=6, held_of=lambda h: 1.0, arrival=lambda: NINE_B,
                                              model="Qwen/Qwen3.5-9B", **kw)
    c.post_ask("A", 0.1, 6)
    c.post_ask("B", 0.3, 6)
    close_window(c, clock)
    assert _contract(c, "A")["slots"] == 6
    return c, clock, standing, book


def _deliverer(c, hotkey, slots, *, every, tokens, start, lease=None):
    """Each slot of ``hotkey`` delivers ``tokens`` every ``every`` seconds from ``start + every``, each delivery
    ``lease`` seconds after its grant (``every`` by default)."""
    def each(now):
        if now >= start + every and int(now - start) % int(every) < PACE_SECONDS:
            for _ in range(slots):
                c.observe_delivery(hotkey, float(lease or every), tokens=tokens)
    return each


# ------------------------------------------------------------------ the arrival delay


def test_a_9b_order_gives_less_time_than_a_27b_one():
    assert arrival_rule.base_seconds(arrival_rule.weight_bytes("Qwen/Qwen3.5-9B", lookup=False)) == NINE_B
    assert arrival_rule.base_seconds(arrival_rule.weight_bytes("Qwen/Qwen3.8-27B", lookup=False)) == TWENTY_SEVEN_B
    assert NINE_B == pytest.approx(13 * 60) and TWENTY_SEVEN_B == pytest.approx(19 * 60)


def test_a_model_of_unknown_size_gets_a_27b_delay():
    assert arrival_rule.base_seconds(arrival_rule.weight_bytes("org/mystery-model", lookup=False)) == TWENTY_SEVEN_B
    assert arrival_rule.base_seconds(None) == TWENTY_SEVEN_B


def test_the_hubs_weight_size_replaces_the_names_guess(monkeypatch):
    monkeypatch.setenv(arrival_rule.HUB_LOOKUP_ENV, "1")
    monkeypatch.setattr(arrival_rule, "_hub_weight_bytes", lambda repo, revision: 20_000_000_000)
    key = ("org/hub-sized-9B", "rev-test")
    arrival_rule._sizes.pop(key, None)
    arrival_rule._asked.discard(key)
    assert arrival_rule.weight_bytes(*key) == 18_000_000_000             # the name's guess while the Hub answers
    for _ in range(200):
        if key in arrival_rule._sizes:
            break
        time.sleep(0.01)
    assert arrival_rule.weight_bytes(*key) == 20_000_000_000


def test_observed_arrivals_raise_the_delay_within_twice_the_base():
    assert arrival_rule.arrival_seconds(NINE_B) == NINE_B                    # nothing observed: the base
    assert arrival_rule.arrival_seconds(NINE_B, [120.0] * 5) == NINE_B       # fast arrivals never lower it
    assert arrival_rule.arrival_seconds(NINE_B, [300.0, 500.0, 600.0]) == 1000.0   # 2 x median 500 s
    assert arrival_rule.arrival_seconds(NINE_B, [1200.0] * 5) == 2 * NINE_B  # capped at twice the base


def test_a_models_observed_arrivals_move_its_orders_delay():
    clock = Clock()
    standing = Standing(None, clock=clock)

    def delay():
        return arrival_rule.arrival_seconds(NINE_B, standing.arrival_delays("Qwen/Qwen3.5-9B"))

    c, clock, _, book = make_contracts(slots=6, clock=clock, standing=standing, arrival=delay,
                                       model="Qwen/Qwen3.5-9B")
    assert c.view()["arrival_seconds"] == NINE_B                         # published to the miners
    c.post_ask("A", 0.1, 6)
    close_window(c, clock)
    clock.now += 600.0
    lease(c, book, "A")
    _pace_for(c, clock, PACE_SECONDS)
    assert standing.arrival_delays("Qwen/Qwen3.5-9B") == [600.0]        # signature to first lease
    assert c.view()["arrival_seconds"] == 1200.0                         # 2 x its median, within [780, 1560]
    assert standing.arrival_delays("Qwen/Qwen3.8-27B") == []             # another model's delay is its own


# ------------------------------------------------------------------ arrival and no-show


def test_a_cold_contract_that_arrives_within_its_delay_is_never_ejected():
    c, clock, standing, book = _cold()
    _pace_for(c, clock, NINE_B - 2 * PACE_SECONDS)                      # its card starts: nothing owed
    assert _contract(c, "A")["state"] == "active"
    assert standing.reliability("hotkey:A") == pytest.approx(0.8)
    start = clock.now
    for _ in range(6):
        lease(c, book, "A")
    each = _deliverer(c, "A", 6, every=300.0, tokens=600, start=start)  # 2 tokens per lease-second
    _pace_for(c, clock, 3 * 3600, each)
    assert _contract(c, "A")["state"] == "active"
    assert c.view("A")["ended_by"] is None


def test_a_contract_without_a_lease_within_its_delay_is_a_no_show():
    c, clock, standing, _ = _cold()
    _pace_for(c, clock, NINE_B - 2 * PACE_SECONDS)
    assert _contract(c, "A")["state"] == "active"
    _pace_for(c, clock, 2 * PACE_SECONDS)
    assert _contract(c, "A") is None
    assert c.view("A", own=False)["ended_by"] == "no-show"              # its miner is told, even unsigned
    assert standing.arrival("hotkey:A") == pytest.approx((1.0 + ARRIVAL_NEUTRAL) / 2)
    assert standing.reliability("hotkey:A") < 0.8                       # as before: the delay it held is owed


def test_an_arrived_contract_delivering_under_half_is_ejected_for_rate():
    c, clock, _, book = _cold()
    clock.now += 300.0
    for _ in range(6):
        lease(c, book, "A")
    steady = _deliverer(c, "A", 6, every=300.0, tokens=600, start=clock.now)
    _pace_for(c, clock, 3600, steady)
    assert _contract(c, "A")["state"] == "active"
    # Then a third of its leases deliver (each as fast as before): 30 % of its own rate.
    slow = _deliverer(c, "A", 6, every=1000.0, tokens=600, start=clock.now, lease=300.0)
    _pace_for(c, clock, 3600, slow)
    assert _contract(c, "A") is None
    assert c.view("A")["ended_by"] == "rate"


def test_the_first_lease_tells_the_standing_how_fast_its_coldkey_arrived():
    c, clock, standing, book = _cold()
    clock.now += 195.0                                                   # a quarter of its 780 s
    lease(c, book, "A")
    _pace_for(c, clock, PACE_SECONDS)
    share_ = 195.0 / NINE_B
    assert standing.arrival("hotkey:A") == pytest.approx((share_ + ARRIVAL_NEUTRAL) / 2, abs=1e-3)
    _pace_for(c, clock, 10 * PACE_SECONDS)
    assert standing.arrival("hotkey:A") == pytest.approx((share_ + ARRIVAL_NEUTRAL) / 2, abs=1e-3)  # told once


def test_an_arrival_is_told_once_across_a_restart(tmp_path):
    path = tmp_path / "job.json"
    c, clock, standing, book = _cold(state_path=path)
    clock.now += 300.0
    lease(c, book, "A")
    _pace_for(c, clock, PACE_SECONDS)
    told = standing.arrival("hotkey:A")
    c.save(force=True)
    again, _, _, _ = make_contracts(slots=6, clock=clock, standing=standing, book=book, state_path=path,
                                    held_of=lambda h: 1.0, arrival=lambda: NINE_B, model="Qwen/Qwen3.5-9B")
    _pace_for(again, clock, 4 * PACE_SECONDS)
    assert standing.arrival("hotkey:A") == pytest.approx(told, abs=1e-4)   # only its decay since


# ------------------------------------------------------------------ 2026-12-12: order-gen-05175326 (Qwen3.5-9B)


def test_replay_05175326_a_rented_5090_arriving_10_min_late_keeps_its_contract():
    """hotkey4 won a 9B contract, rented a 5090 and took its first lease 10 min later; an H100 miner had set the
    order's rate. The validator ended it 16 min after it won (04:09 for 03:43; 04:56 for 04:40), by rate: 15 min of
    the H100's rate were owed from the signature, its start among them. Now it owes from a lease after its first
    lease, and a 5090 at 60 % of the H100 keeps it."""
    c, clock, standing, book = make_contracts(slots=12, held_of=lambda h: 1.0, arrival=lambda: NINE_B,
                                              model="Qwen/Qwen3.5-9B", job_lease_seconds=1800.0)
    c.post_ask("H", 0.1, 6)                                              # the H100, already serving the model
    c.post_ask("A", 0.1, 6)                                              # hotkey4: no card yet
    close_window(c, clock)
    won = clock.now
    for _ in range(6):
        lease(c, book, "H")
    h_rate = 20.0                                                        # tokens per lease-second
    fast = _deliverer(c, "H", 6, every=150.0, tokens=int(150 * h_rate), start=won)
    _pace_for(c, clock, 600.0, fast)                                     # 10 min: rented, model loading
    assert _contract(c, "A")["state"] == "active"
    for _ in range(6):
        lease(c, book, "A")                                              # 03:53: its first leases
    slow = _deliverer(c, "A", 6, every=300.0, tokens=int(300 * 0.6 * h_rate), start=clock.now)

    def both(now):
        fast(now)
        slow(now)

    _pace_for(c, clock, 16 * 60 - 600.0, both)                          # 04:09: where it was ended
    assert _contract(c, "A")["state"] == "active"
    _pace_for(c, clock, 3 * 3600, both)                                  # and for the rest of the order
    assert _contract(c, "A")["state"] == "active"
    assert _contract(c, "H")["state"] == "active"
    assert standing.arrival("hotkey:A") > standing.arrival("hotkey:H")  # it arrived later than the H100


# ------------------------------------------------------------------ ranking


def _ranked_first(standing, *candidates):
    chosen, _ = select(list(candidates), 4, standing, market="m", order_q=1.0, audit_cost=0.0, kind="order")
    return chosen[0].hotkey


def test_at_the_same_price_the_coldkey_that_arrives_fast_ranks_first():
    standing = Standing(None, clock=Clock())
    for _ in range(5):
        standing.note_arrival("coldkey:fast", 0.1)
        standing.note_arrival("coldkey:slow", 0.9)
    fast = Candidate("F", "coldkey:fast", share(0.1), 4)
    slow = Candidate("S", "coldkey:slow", share(0.1), 4)
    assert _ranked_first(standing, slow, fast) == "F"
    assert _ranked_first(standing, fast, slow) == "F"
    chosen, _ = select([slow, fast], 8, standing, market="m", order_q=1.0, audit_cost=0.0, kind="order")
    assert {c.hotkey: c.price for c in chosen} == {"F": share(0.1), "S": share(0.1)}   # each paid its own price


def test_a_clearly_lower_price_still_beats_a_fast_arrival():
    standing = Standing(None, clock=Clock())
    for _ in range(5):
        standing.note_arrival("coldkey:fast", 0.0)
        standing.note_arrival("coldkey:slow", 1.0)
    fast = Candidate("F", "coldkey:fast", share(0.1), 4)
    slow = Candidate("S", "coldkey:slow", share(0.08), 4)               # 20 % cheaper
    assert _ranked_first(standing, fast, slow) == "S"


def test_the_arrival_factor_is_bounded_and_a_new_coldkey_is_neutral():
    standing = Standing(None, clock=Clock())
    new = Candidate("N", "coldkey:new", 1.0, 4)
    base = 1.0 * (2.0 - standing.reliability("coldkey:new"))
    assert adjusted_price(new, standing, order_q=1.0, audit_cost=0.0, kind="order") == pytest.approx(
        base * (1 + ARRIVAL_WEIGHT * ARRIVAL_NEUTRAL))
    for _ in range(200):
        standing.note_arrival("coldkey:new", 1.0)
    assert adjusted_price(new, standing, order_q=1.0, audit_cost=0.0, kind="order") <= base * (1 + ARRIVAL_WEIGHT)


def test_arrival_decays_back_toward_neutral():
    clock = Clock()
    standing = Standing(None, clock=clock)
    standing.note_arrival("coldkey:x", 1.0)
    late = standing.arrival("coldkey:x")
    clock.now += 30 * 86400
    assert ARRIVAL_NEUTRAL < standing.arrival("coldkey:x") < late


# ------------------------------------------------------------------ RL is untouched


def test_rl_ranks_and_counts_no_arrival():
    standing = Standing(None, clock=Clock())
    standing.note_arrival("coldkey:slow", 1.0)
    slow = Candidate("S", "coldkey:slow", 1.0, 4)
    assert adjusted_price(slow, standing, order_q=1.0, audit_cost=0.0, kind="rl") == pytest.approx(
        2.0 - standing.reliability("coldkey:slow"))
    c, clock, standing, book = make_contracts(kind="rl", demand=FakeDemand(6), held_of=lambda h: 1.0)
    c.post_ask("A", 0.1, 6)
    close_window(c, clock)
    clock.now += 300.0
    lease(c, book, "A")
    _pace_for(c, clock, PACE_SECONDS)
    assert standing._read()["arrival"] == {}
    assert c.view()["arrival_seconds"] == DISAPPEAR_SECONDS              # RL keeps its no-show clock
