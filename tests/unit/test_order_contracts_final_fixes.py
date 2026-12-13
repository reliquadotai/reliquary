"""Order contracts, final review fixes: reservations that end, standing offers that respect held contracts, honest
commitment, coldkey caps over a market, distinct-operator twins, the sealed own view and the outstanding debts."""
from __future__ import annotations

import os
import threading
import time

import pytest

from tests.unit.contract_helpers import EMISSION, Clock, FakeDemand, close_window, lease, make_contracts, settle, share
from reliquary.corpus import miner_standing as ms
from reliquary.corpus import order_contracts as oc
from reliquary.corpus.miner_standing import R_PRIOR_COMMITTED, R_PRIOR_DELIVERED, Standing
from reliquary.corpus.order_contracts import DISAPPEAR_SECONDS, EXITING, NOT_CONTRACTED, PACE_SECONDS, WINDOW_OPEN

PRIOR = R_PRIOR_DELIVERED / R_PRIOR_COMMITTED
NO_SHOW_WITHDRAW = getattr(ms, "NO_SHOW_WITHDRAW", 3)
RESERVATION_TTL_SECONDS = getattr(ms, "RESERVATION_TTL_SECONDS", 3600)


def _contract(c, hotkey):
    return c.view(hotkey)["contract"]


def _keep_ticking(c, clock, seconds, step=PACE_SECONDS):
    for _ in range(int(seconds // step)):
        clock.now += step
        c.tick()


# ------------------------------------------------------------------ C1: reservations end


def test_reservation_of_a_task_never_ended_is_swept_at_the_next_start():
    """The reviewer's repro: order 1 is never ended; a day later order 2 on the market still contracts A."""
    clock = Clock()
    standing = Standing(None, clock=clock)
    standing.post_standing("A", "hotkey:A", "m", 0.1, 4)
    first, _, _, _ = make_contracts(slots=4, clock=clock, standing=standing, job_id="j1")
    close_window(first, clock)
    assert _contract(first, "A")["slots"] == 4
    clock.now += 86400
    second, _, _, _ = make_contracts(slots=4, clock=clock, standing=standing, job_id="j2")
    close_window(second, clock)
    assert _contract(second, "A")["slots"] == 4
    assert set(standing._read()["reserved"]) == {"j2:A:0"}


def test_a_live_contract_keeps_its_reservation_through_sweeps():
    clock = Clock()
    standing = Standing(None, clock=clock)
    c, _, _, book = make_contracts(slots=4, clock=clock, standing=standing, job_id="j1")
    c.post_ask("A", 0.1, 4)
    close_window(c, clock)
    for _ in range(4):
        lease(c, book, "A")
    for _ in range(int(3 * RESERVATION_TTL_SECONDS // 300)):
        for _ in range(4):
            c.observe_delivery("A", 300.0, tokens=1000)
        clock.now += 300
        c.tick()
        standing.sweep()
    assert standing.held("m", hotkey="A") == 4


def test_a_reservation_lost_by_a_sweep_is_written_again_at_the_next_pace():
    c, clock, standing, book = make_contracts(slots=4)
    c.post_ask("A", 0.1, 4)
    close_window(c, clock)
    standing.release("job:A:0")
    clock.now += PACE_SECONDS
    c.tick()
    assert standing.held("m", hotkey="A") == 4


def test_a_full_order_gives_its_reservations_back_until_a_slot_reopens():
    c, clock, standing, book = make_contracts(slots=4)
    c.post_ask("A", 0.1, 4)
    close_window(c, clock)
    c.note_progress(10, 10)
    clock.now += PACE_SECONDS
    c.tick()
    assert standing.held("m", hotkey="A") == 0 and _contract(c, "A")["state"] == "active"
    c.note_progress(9, 10)                         # an audit failure reopened a slot
    clock.now += PACE_SECONDS
    c.tick()
    assert standing.held("m", hotkey="A") == 4


# ------------------------------------------------------------------ I1: a held contract keeps a standing offer home


def test_standing_offer_skipped_while_its_hotkey_holds_a_contract_on_the_market():
    clock = Clock()
    standing = Standing(None, clock=clock)
    standing.post_standing("A", "hotkey:A", "m", 0.1, 8)
    standing.post_standing("B", "hotkey:B", "m", 0.2, 8)
    first, _, _, _ = make_contracts(slots=4, clock=clock, standing=standing, job_id="j1")
    close_window(first, clock)
    assert _contract(first, "A")["slots"] == 4
    second, _, _, _ = make_contracts(slots=4, clock=clock, standing=standing, job_id="j2")
    close_window(second, clock)
    view = second.view("A")
    assert view["contract"] is None and view["waitlisted"] is False
    assert _contract(second, "B")["slots"] == 4


def test_an_explicit_bid_still_counts_while_holding_a_contract():
    clock = Clock()
    standing = Standing(None, clock=clock)
    standing.post_standing("A", "hotkey:A", "m", 0.1, 8)
    first, _, _, _ = make_contracts(slots=4, clock=clock, standing=standing, job_id="j1")
    close_window(first, clock)
    second, _, _, _ = make_contracts(slots=4, clock=clock, standing=standing, job_id="j2")
    second.post_ask("A", 0.1, 8)
    close_window(second, clock)
    assert _contract(second, "A")["slots"] == 4     # its 8 GPUs, 4 held on j1


def test_waitlisted_standing_offer_not_taken_once_contracted_elsewhere_or_withdrawn():
    clock = Clock()
    standing = Standing(None, clock=clock)
    need = FakeDemand(2)
    for hotkey, alpha in (("A", 0.1), ("B", 0.2), ("C", 0.3)):
        standing.post_standing(hotkey, f"hotkey:{hotkey}", "m", alpha, 2)
    c, _, _, _ = make_contracts(clock=clock, standing=standing, demand=need, job_id="j1")
    close_window(c, clock)
    assert _contract(c, "A") is not None and c.view("B")["waitlisted"] and c.view("C")["waitlisted"]
    other, _, _, _ = make_contracts(slots=2, clock=clock, standing=standing, job_id="j2")
    other.post_ask("B", 0.2, 2)
    close_window(other, clock)
    assert _contract(other, "B") is not None
    standing.post_standing("C", "hotkey:C", "m", 0.3, 0)        # withdrawn
    need.slots = 6
    clock.now += PACE_SECONDS
    c.tick()
    assert _contract(c, "B") is None and _contract(c, "C") is None


# ------------------------------------------------------------------ I4: commitment only on what can be leased


def test_no_commitment_nor_no_show_when_the_order_has_no_free_slot():
    c, clock, standing, book = make_contracts(slots=12)
    c.post_ask("A", 0.1, 6)
    c.post_ask("B", 0.2, 6)
    close_window(c, clock)
    book.held["B"] = 6
    c.note_progress(4, 10)                     # 4 filled, B holds the other 6: nothing left for A
    _keep_ticking(c, clock, DISAPPEAR_SECONDS + 4 * PACE_SECONDS)
    assert _contract(c, "A") is not None
    assert standing.reliability("hotkey:A") == pytest.approx(PRIOR)


def test_commitment_counts_only_held_plus_free_slots():
    c, clock, standing, book = make_contracts(slots=6)
    c.post_ask("A", 0.1, 6)
    close_window(c, clock)
    lease(c, book, "A")
    settle(c, clock, "A")                      # arrived: its commitment counts
    c.note_progress(8, 10)                     # 2 left: A holds 1, 1 free
    rate = c.slot_rate()
    clock.now += PACE_SECONDS
    c.tick()
    committed = standing._read()["ops"]["hotkey:A"]["c"]
    assert committed == pytest.approx(2 * rate * PACE_SECONDS)


# ------------------------------------------------------------------ I5: the coldkey's cap over the market


def test_coldkey_busy_peak_sums_its_hotkeys_over_the_tasks_of_a_market():
    clock = Clock()
    standing = Standing(None, clock=clock)
    coldkey = {"A1": "X", "A2": "X"}.get
    first, _, _, book1 = make_contracts(slots=20, clock=clock, standing=standing, coldkey_of=coldkey, job_id="j1")
    second, _, _, book2 = make_contracts(slots=20, clock=clock, standing=standing, coldkey_of=coldkey, job_id="j2")
    first.post_ask("A1", 0.1, 10)
    second.post_ask("A2", 0.1, 12)
    close_window(first, clock)
    close_window(second, clock)
    book1.held["A1"] = 10
    book2.held["A2"] = 12
    first.observe_delivery("A1", 100.0, tokens=1000)
    second.observe_delivery("A2", 100.0, tokens=1000)
    assert standing.cap_slots("coldkey:X", "m") == 33          # 1.5 x (10 + 12)


# ------------------------------------------------------------------ I6: twins from two operators, never the lapser's


def test_tail_pair_never_the_lapsers_coldkey_and_two_distinct_operators():
    coldkey = {"A1": "X", "A2": "X", "B": "Y", "C": "Z"}.get
    c, clock, _, _ = make_contracts(slots=12, coldkey_of=coldkey)
    for hotkey in ("A1", "A2", "B", "C"):
        c.post_ask(hotkey, 0.1, 3)
    close_window(c, clock)
    by_hotkey = {k.hotkey: k for k in c._contracts}
    for hotkey, rate in (("A1", 9.0), ("A2", 8.0), ("B", 5.0), ("C", 3.0)):
        contract = by_hotkey[hotkey]
        contract.deliveries, contract.lease_seconds, contract.delivered_tokens = 8, 100.0, 100.0 * rate
    assert c.tail_pair() == ("A1", "B")                       # A2 shares A1's coldkey
    assert c.tail_pair(exclude=("A1",)) == ("B", "C")          # nor the lapser's coldkey


# ------------------------------------------------------------------ M1: one selection at a time per market


def test_two_tasks_of_a_market_closing_at_once_never_count_the_same_capacity(monkeypatch):
    clock = Clock()
    standing = Standing(None, clock=clock)
    first, _, _, _ = make_contracts(slots=4, clock=clock, standing=standing, job_id="j1", market="race")
    second, _, _, _ = make_contracts(slots=4, clock=clock, standing=standing, job_id="j2", market="race")
    first.post_ask("A", 0.1, 4)
    second.post_ask("A", 0.1, 4)
    real = oc.select

    def slow(*a, **kw):
        out = real(*a, **kw)
        time.sleep(0.2)
        return out

    monkeypatch.setattr(oc, "select", slow)
    clock.now = first.view()["window_ends_at"] + 1
    threads = [threading.Thread(target=c.tick) for c in (first, second)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert standing.held("race", hotkey="A") == 4


# ------------------------------------------------------------------ M2, M8: the standing


def test_reliability_never_above_one():
    standing = Standing(None, clock=Clock())
    standing.delivered("op", 1e9)
    assert standing.reliability("op") == 1.0


def _no_show(standing, clock, job_id):
    c, _, _, _ = make_contracts(slots=2, clock=clock, standing=standing, job_id=job_id)
    close_window(c, clock)
    assert _contract(c, "A") is not None
    _keep_ticking(c, clock, DISAPPEAR_SECONDS + 2 * PACE_SECONDS)
    assert _contract(c, "A") is None
    return c


def test_standing_offer_withdrawn_after_consecutive_no_shows():
    clock = Clock()
    standing = Standing(None, clock=clock)
    standing.post_standing("A", "hotkey:A", "m", 0.1, 2)
    for i in range(NO_SHOW_WITHDRAW - 1):
        _no_show(standing, clock, f"j{i}")
        assert "A" in standing.standing_offers("m")
    _no_show(standing, clock, "last")
    assert "A" not in standing.standing_offers("m")


def test_a_delivery_resets_the_no_show_count():
    clock = Clock()
    standing = Standing(None, clock=clock)
    standing.post_standing("A", "hotkey:A", "m", 0.1, 2)
    for i in range(NO_SHOW_WITHDRAW - 1):
        _no_show(standing, clock, f"j{i}")
    c, _, _, book = make_contracts(slots=2, clock=clock, standing=standing, job_id="shows")
    close_window(c, clock)
    lease(c, book, "A")
    c.observe_delivery("A", 100.0, tokens=1000)
    c.end()
    _no_show(standing, clock, "again")
    assert "A" in standing.standing_offers("m")


def test_a_no_show_halves_what_the_hotkey_may_take_next():
    clock = Clock()
    standing = Standing(None, clock=clock)
    standing.post_standing("A", "hotkey:A", "m", 0.1, 8)
    c, _, _, _ = make_contracts(slots=8, clock=clock, standing=standing, job_id="j0")
    close_window(c, clock)
    assert _contract(c, "A")["slots"] == 8
    _keep_ticking(c, clock, DISAPPEAR_SECONDS + 2 * PACE_SECONDS)
    assert _contract(c, "A") is None
    assert standing.lease_cap("A", "m") == 4
    nxt, _, _, _ = make_contracts(slots=8, clock=clock, standing=standing, job_id="j1")
    close_window(nxt, clock)
    assert _contract(nxt, "A")["slots"] == 4


def test_the_lease_cap_doubles_once_held_and_lifts_after_a_week():
    clock = Clock()
    standing = Standing(None, clock=clock)
    standing.post_standing("A", "hotkey:A", "m", 0.1, 8)
    standing.note_no_show("A", "m", 8)
    c, _, _, book = make_contracts(slots=8, clock=clock, standing=standing, job_id="j1")
    close_window(c, clock)
    for _ in range(4):
        lease(c, book, "A")
    c.observe_delivery("A", 100.0, tokens=1000)
    assert standing.lease_cap("A", "m") == 8
    clock.now += ms.NO_SHOW_CAP_SECONDS
    assert standing.lease_cap("A", "m") is None


def test_a_second_no_show_halves_the_cap_not_the_signed_slots():
    clock = Clock()
    standing = Standing(None, clock=clock)
    standing.note_no_show("A", "m", 40)
    standing.note_no_show("A", "m", 40)
    assert standing.lease_cap("A", "m") == 10
    standing.note_no_show("B", "m", 1)
    assert standing.lease_cap("B", "m") == 1


# ------------------------------------------------------------------ I2: the unsigned own view


def test_unsigned_own_view_tells_only_whether_a_contract_is_held():
    c, clock, _, book = make_contracts(slots=4, held_of=lambda h: 1.0)
    c.post_ask("A", 0.1, 4)
    close_window(c, clock)
    c.lease_ended("A", share(0.1), 1.0)                       # a debt
    seen = c.view("A", own=False)
    assert seen["contract"] == {"state": "active"}
    for key in ("price_alpha_per_mtoken", "debt_alpha", "reliability", "q", "allowance", "waitlisted", "held"):
        assert key not in seen
    assert c.view("B", own=False)["contract"] is None
    full = c.view("A")
    assert full["contract"]["price_alpha_per_mtoken"] == pytest.approx(0.1) and full["debt_alpha"] > 0


# ------------------------------------------------------------------ I3: debts not taken yet


def test_outstanding_debts_listed_per_coldkey_with_contract_ids():
    coldkey = {"A": "X"}.get
    c, clock, _, _ = make_contracts(slots=4, coldkey_of=coldkey, mean_tokens=1000.0)
    c.post_ask("A", 0.1, 4)
    close_window(c, clock)
    c.lease_ended("A", share(0.1), 1.0)
    owed = share(0.1) * 1000.0
    out = c.outstanding_debts_by_coldkey()
    assert out == {"coldkey:X": {"alpha": pytest.approx(owed * EMISSION), "job_id": "job", "hotkeys": ["A"],
                                 "contracts": ["job:A:0"]}}
    c.take_debit("A", owed / 2)
    assert c.outstanding_debts_by_coldkey()["coldkey:X"]["alpha"] == pytest.approx(owed / 2 * EMISSION)
    c.take_debit("A", owed)
    assert c.outstanding_debts_by_coldkey() == {}


# ------------------------------------------------------------------ M6: why a fenced RL lease is refused


def test_contract_refusal_names_window_contract_or_exit():
    c, clock, _, _ = make_contracts(slots=4)
    c.post_ask("A", 0.1, 4)
    assert c.contract_refusal("A") == WINDOW_OPEN
    close_window(c, clock)
    assert c.contract_refusal("A") is None
    assert c.contract_refusal("B") == NOT_CONTRACTED
    c.exit("A")
    assert c.contract_refusal("A") == EXITING


# ------------------------------------------------------------------ re-review: restarts and idle contracts


def test_a_restart_after_a_long_downtime_never_frees_a_live_contracts_hotkey(tmp_path):
    clock = Clock()
    path = tmp_path / "standing.json"
    standing = Standing(path, clock=clock)
    standing.post_standing("A", "hotkey:A", "m", 0.1, 4)
    first, _, _, _ = make_contracts(slots=4, clock=clock, standing=standing, job_id="j1",
                                    state_path=tmp_path / "j1.json")
    close_window(first, clock)
    assert _contract(first, "A")["slots"] == 4
    clock.now += 2 * RESERVATION_TTL_SECONDS                   # the process was down for two hours
    again = Standing(path, clock=clock)                        # a fresh process on the same file
    # Another task of the market starts before j1 is restored: its sweep keeps j1's reservation.
    second, _, _, _ = make_contracts(slots=4, clock=clock, standing=again, job_id="j2",
                                     state_path=tmp_path / "j2.json")
    close_window(second, clock)
    assert second.view("A")["contract"] is None
    restored, _, _, _ = make_contracts(slots=4, clock=clock, standing=again, job_id="j1",
                                       state_path=tmp_path / "j1.json")
    assert _contract(restored, "A")["slots"] == 4 and again.held("m", hotkey="A") == 4


def test_a_stale_reservation_whose_task_state_is_gone_is_swept(tmp_path):
    clock = Clock()
    standing = Standing(tmp_path / "standing.json", clock=clock)
    first, _, _, _ = make_contracts(slots=4, clock=clock, standing=standing, job_id="j1",
                                    state_path=tmp_path / "j1.json")
    first.post_ask("A", 0.1, 4)
    close_window(first, clock)
    (tmp_path / "j1.json").unlink()
    clock.now += 2 * RESERVATION_TTL_SECONDS
    assert standing.sweep() == 1 and standing.held("m", hotkey="A") == 0


def test_an_idle_contract_busy_elsewhere_when_a_slot_reopens_is_released_uncharged():
    clock = Clock()
    standing = Standing(None, clock=clock)
    standing.post_standing("A", "hotkey:A", "m", 0.1, 4)
    first, _, _, _ = make_contracts(slots=4, clock=clock, standing=standing, job_id="j1",
                                    held_of=lambda h: 1.0)
    close_window(first, clock)
    first.note_progress(10, 10)
    _keep_ticking(first, clock, PACE_SECONDS)
    assert standing.held("m", hotkey="A") == 0                 # idle: its GPUs are free
    second, _, _, _ = make_contracts(slots=4, clock=clock, standing=standing, job_id="j2")
    close_window(second, clock)
    assert _contract(second, "A")["slots"] == 4                # contracted elsewhere at full capacity
    first.note_progress(9, 10)                                 # a slot reopens on j1
    _keep_ticking(first, clock, DISAPPEAR_SECONDS + 4 * PACE_SECONDS)
    assert _contract(first, "A") is None and first.view("A")["waitlisted"] is True
    assert first.debt_alpha("A") == 0
    assert standing.held("m", hotkey="A") == 4                 # only j2's
    assert standing.reliability("hotkey:A") == pytest.approx(PRIOR)


def test_an_idle_contract_owes_nothing_and_comes_back_when_its_gpus_are_free():
    c, clock, standing, book = make_contracts(slots=4)
    c.post_ask("A", 0.1, 4)
    close_window(c, clock)
    c.note_progress(10, 10)
    _keep_ticking(c, clock, 3 * DISAPPEAR_SECONDS)
    assert _contract(c, "A")["state"] == "active"
    assert standing.reliability("hotkey:A") == pytest.approx(PRIOR)
    c.note_progress(9, 10)
    _keep_ticking(c, clock, PACE_SECONDS)
    assert standing.held("m", hotkey="A") == 4
    _keep_ticking(c, clock, DISAPPEAR_SECONDS - 4 * PACE_SECONDS)   # its no-show clock started on its return
    assert _contract(c, "A") is not None


def test_free_slots_are_shared_not_owed_by_each_contract():
    c, clock, standing, _ = make_contracts(slots=12)
    c.post_ask("A", 0.1, 6)
    c.post_ask("B", 0.2, 6)
    close_window(c, clock)
    settle(c, clock, "A", "B")
    c.note_progress(8, 10)                                     # two free slots, nobody holds any
    rate = c.slot_rate()
    clock.now += PACE_SECONDS
    c.tick()
    ops = standing._read()["ops"]
    owed = sum(ops.get(op, {}).get("c", 0.0) for op in ("hotkey:A", "hotkey:B"))
    assert owed == pytest.approx(2 * rate * PACE_SECONDS)


def test_saved_debt_snapshot_keeps_the_states_timestamp(tmp_path):
    state = tmp_path / "saved.json"
    assert oc.outstanding_from_file(state, job_id="order", emission=1000) is None
    state.write_text('{}')
    assert oc.outstanding_from_file(state, job_id="order", emission=1000) is None
    state.write_text('{"debt":{}}')
    os.utime(state, (100, 100))
    assert oc.outstanding_from_file(state, job_id="order", emission=1000) == ({}, 100)
