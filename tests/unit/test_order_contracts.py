"""Order contracts, core: a sealed window, selection by adjusted price, pay-as-bid leases, the public view and the
state over a restart."""
from __future__ import annotations

import pytest

from tests.unit.contract_helpers import Clock, close_window, lease, make_contracts, share
from reliquary.corpus.miner_standing import Standing
from reliquary.corpus.order_contracts import (
    EXITING,
    LEASE_FLOOR_SECONDS,
    LEASE_NO_HISTORY_SECONDS,
    NOT_CONTRACTED,
    WINDOW_CLOSED,
    WINDOW_OPEN,
    Candidate,
    select,
)
from reliquary.corpus.token_auction import ALLOWANCE_FULL, ASK_ABOVE_PRICE, Terms


def _slots(contracts):
    return {h: v["contract"]["slots"] for h in "ABCDE" if (v := contracts.view(h))["contract"] is not None}


def test_leases_refused_during_window():
    c, clock, _, _ = make_contracts()
    c.post_ask("A", 0.2, 4)
    assert c.phase == "bidding"
    assert c.admit("A") == WINDOW_OPEN
    clock.now += 119
    assert c.admit("A") == WINDOW_OPEN
    clock.now += 2
    assert isinstance(c.admit("A"), Terms)
    assert c.phase == "running"


def test_sealed_bid_replaced_and_hidden():
    c, clock, _, _ = make_contracts(slots=4)
    assert c.post_ask("A", 0.3, 4) is None
    assert c.post_ask("A", 0.2, 4) is None
    c.post_ask("B", 0.25, 4)
    assert c.ask_of("A") == pytest.approx(share(0.2))
    seen = c.view("B")
    assert c.params.alpha_of(share(0.2)) not in [v for v in seen.values() if isinstance(v, float)]
    assert seen["price_alpha_per_mtoken"] is None
    close_window(c, clock)
    assert _slots(c) == {"A": 4}
    assert c.view("B")["contract"] is None and c.view("B")["waitlisted"] is True
    assert c.view("B")["price_alpha_per_mtoken"] is None
    assert c.post_ask("A", 0.1, 4) == WINDOW_CLOSED


def test_bid_above_ceiling_refused():
    c, _, _, _ = make_contracts(ceiling_alpha=0.5)
    assert c.post_ask("A", 0.6, 4) == ASK_ABOVE_PRICE
    assert c.post_ask("A", 0.5, 4) is None
    assert c.post_ask("A", 0, 4) == "invalid_ask"


def test_bid_at_the_rounded_ceiling_is_the_ceiling():
    ceiling = 10.457725533505187
    c, _, _, _ = make_contracts(ceiling_alpha=ceiling)
    assert c.post_ask("A", round(ceiling * 1e6) / 1e6, 4) is None      # one micro-alpha step over, rounded up
    assert c.ask_of("A") == c.params.ceiling
    assert c.post_ask("A", (round(ceiling * 1e6) + 1) / 1e6, 4) == ASK_ABOVE_PRICE


def test_selection_cheapest_adjusted_first_last_partial():
    c, clock, _, _ = make_contracts(slots=10)
    c.post_ask("A", 0.2, 6)
    c.post_ask("B", 0.1, 6)
    c.post_ask("C", 0.3, 6)
    close_window(c, clock)
    assert _slots(c) == {"B": 6, "A": 4}
    view = c.view("C")
    assert view["contracts"] == 2 and view["waitlist"] == 1 and view["waitlisted"] is True
    assert view["budget"] == 10


def test_select_is_pure_and_ranked():
    standing = Standing(None, clock=Clock())
    cands = [Candidate("A", "hotkey:A", share(0.2), 6), Candidate("B", "hotkey:B", share(0.1), 6),
             Candidate("C", "hotkey:C", share(0.3), 6)]
    chosen, waitlist = select(cands, 10, standing, market="m", order_q=1.0, audit_cost=0.0, kind="order")
    assert [(k.hotkey, k.slots, k.price) for k in chosen] == [("B", 6, share(0.1)), ("A", 4, share(0.2))]
    assert [w.hotkey for w in waitlist] == ["C"]
    assert standing.free_slots("hotkey:B", "m", 6) == 6      # nothing reserved by the pure function


def test_audit_cost_weighs_by_q():
    standing = Standing(None, clock=Clock())
    standing.audited("hotkey:A", 1e9, clean=True)              # trusted: q at its floor
    cands = [Candidate("A", "hotkey:A", share(0.2), 6), Candidate("B", "hotkey:B", share(0.15), 6)]
    chosen, _ = select(cands, 6, standing, market="m", order_q=0.1, audit_cost=share(0.2), kind="order")
    assert [k.hotkey for k in chosen] == ["A"]
    chosen, _ = select(cands, 6, standing, market="m", order_q=0.1, audit_cost=share(0.2), kind="rl")
    assert [k.hotkey for k in chosen] == ["B"]


def test_unreliable_miner_ranks_behind():
    c, clock, standing, _ = make_contracts(slots=4)
    standing.committed("hotkey:A", 10_000_000)                 # r = 8M / 20M = 0.4
    standing.delivered("hotkey:B", 1_000_000)                  # r = 9M / 10M = 0.9
    c.post_ask("A", 0.2, 4)
    c.post_ask("B", 0.2, 4)
    close_window(c, clock)
    assert _slots(c) == {"B": 4}
    assert c.view("A")["reliability"] == pytest.approx(0.4, rel=1e-3)


def test_standing_offer_counts_when_no_bid():
    c, clock, standing, _ = make_contracts(slots=8)
    standing.post_standing("A", "hotkey:A", "m", 0.1, 4)        # alpha per Mtoken, like a bid
    standing.post_standing("B", "hotkey:B", "m", 0.1, 4)
    standing.post_standing("D", "hotkey:D", "other", 0.01, 4)   # another market
    c.post_ask("B", 0.3, 4)                                     # a bid replaces its standing offer here
    c.post_ask("C", 0.2, 4)
    close_window(c, clock)
    assert _slots(c) == {"A": 4, "C": 4}
    assert c.admit("A").price == pytest.approx(share(0.1))
    assert c.view("B")["waitlisted"] is True


def test_second_window_sees_only_free_capacity():
    clock = Clock()
    standing = Standing(None, clock=clock)
    coldkey = {"A1": "ck", "A2": "ck"}.get
    first, _, _, _ = make_contracts(slots=10, clock=clock, standing=standing, coldkey_of=coldkey, job_id="j1")
    second, _, _, _ = make_contracts(slots=10, clock=clock, standing=standing, coldkey_of=coldkey, job_id="j2")
    first.post_ask("A1", 0.1, 12)
    second.post_ask("A2", 0.1, 12)
    second.post_ask("B", 0.3, 12)
    close_window(first, clock)
    assert first.view("A1")["contract"]["slots"] == 10
    second.tick()
    assert second.view("A2")["contract"]["slots"] == 6           # its own 12 free; the coldkey's cap 16 - 10
    assert second.view("B")["contract"]["slots"] == 4
    first.end()
    assert standing.held("m", op="coldkey:ck") == 6


def test_same_hotkey_second_window_sees_only_its_free_gpus():
    clock = Clock()
    standing = Standing(None, clock=clock)
    first, _, _, _ = make_contracts(slots=10, clock=clock, standing=standing, job_id="j1")
    second, _, _, _ = make_contracts(slots=10, clock=clock, standing=standing, job_id="j2")
    first.post_ask("A", 0.1, 12)
    second.post_ask("A", 0.1, 12)
    close_window(first, clock)
    second.tick()
    assert second.view("A")["contract"]["slots"] == 2            # 12 declared, 10 held in the first task


def test_pays_own_offer():
    c, clock, _, book = make_contracts(slots=10)
    c.post_ask("A", 0.2, 6)
    c.post_ask("B", 0.1, 6)
    close_window(c, clock)
    t = lease(c, book, "A")
    assert t.price == pytest.approx(share(0.2)) and t.offer == t.price
    assert lease(c, book, "B").price == pytest.approx(share(0.1))
    for _ in range(3):
        assert isinstance(lease(c, book, "A"), Terms)
    assert c.admit("A") == ALLOWANCE_FULL                        # 4 slots
    assert c.admit("Z") == NOT_CONTRACTED


def test_lease_carries_q_for_orders_not_rl():
    order, clock, standing, _ = make_contracts(order_q=0.3)
    standing.audited("hotkey:A", 1e9, clean=True)
    order.post_ask("A", 0.2, 4)
    close_window(order, clock)
    assert order.admit("A").q == pytest.approx(0.3)
    assert order.view("A")["q"] == pytest.approx(0.3)
    rl, clock, _, _ = make_contracts(kind="rl", order_q=0.3)
    rl.post_ask("A", 0.2, 4)
    close_window(rl, clock)
    assert rl.admit("A").q is None


def test_lease_seconds_short():
    c, clock, _, _ = make_contracts()
    c.post_ask("A", 0.2, 4)
    close_window(c, clock)
    assert c.lease_seconds("A", 3600) == LEASE_NO_HISTORY_SECONDS == 900
    assert c.lease_seconds("A", 600) == 600
    for _ in range(8):
        c.observe_delivery("A", 100.0)
    assert c.lease_seconds("A", 3600) == LEASE_FLOOR_SECONDS == 300
    for _ in range(9):
        c.observe_delivery("A", 400.0)
    assert c.lease_seconds("A", 3600) == 800


def test_delivery_feeds_contract_and_standing():
    c, clock, standing, book = make_contracts()
    c.post_ask("A", 0.2, 4)
    close_window(c, clock)
    lease(c, book, "A")
    lease(c, book, "A")
    c.observe_delivery("A", 60.0, offer=share(0.2), tokens=1000)
    assert standing.reliability("hotkey:A") == pytest.approx((8_000_000 + 1000) / 10_000_000)
    assert standing.cap_slots("hotkey:A", "m") == 16              # max(16, 1.5 * 2)
    snap = c.snapshot()["contracts"][0]
    assert snap["delivered_tokens"] == 1000 and snap["delivered_value"] == pytest.approx(1000 * share(0.2))


def test_debts_taken_and_refunded():
    c, clock, _, _ = make_contracts()
    c.post_ask("A", 0.2, 4)
    close_window(c, clock)
    c.lease_ended("A", share(0.2), 1.0)
    owed = share(0.2) * 1000
    assert c.debt_alpha("A") == pytest.approx(owed * 100.0)
    assert c.take_debit("A", owed / 4) == pytest.approx(owed / 4)
    c.refund_debit("A", owed / 4)
    assert c.take_debit("A", owed * 2) == pytest.approx(owed)
    assert c.debt_alpha("A") == 0


def test_exit_refuses_new_leases():
    c, clock, _, _ = make_contracts()
    c.post_ask("A", 0.2, 4)
    assert c.exit("A") == NOT_CONTRACTED
    close_window(c, clock)
    assert c.exit("A") is None
    assert c.admit("A") == EXITING


def test_set_aside_gets_no_lease():
    c, clock, _, _ = make_contracts()
    c.post_ask("A", 0.2, 4)
    close_window(c, clock)
    c.set_aside("A", clock.now + 60)
    assert c.admit("A") == ALLOWANCE_FULL
    clock.now += 61
    assert isinstance(c.admit("A"), Terms)


def test_restart_during_window_reopens_full_length(tmp_path):
    path = tmp_path / "job.json"
    c, clock, standing, _ = make_contracts(state_path=path)
    c.post_ask("A", 0.2, 4)
    c.save(force=True)
    clock.now += 100
    again, _, _, _ = make_contracts(state_path=path, clock=clock, standing=standing)
    assert again.phase == "bidding"
    assert again.view()["window_ends_at"] == clock.now + 120
    clock.now += 119
    assert again.admit("A") == WINDOW_OPEN
    clock.now += 2
    assert again.admit("A").price == pytest.approx(share(0.2))


def test_restart_keeps_contracts_and_debts(tmp_path):
    path = tmp_path / "job.json"
    c, clock, standing, book = make_contracts(state_path=path, slots=6)
    c.post_ask("A", 0.2, 4)
    c.post_ask("B", 0.1, 4)
    c.post_ask("C", 0.3, 4)
    close_window(c, clock)
    lease(c, book, "A")
    c.lease_ended("A", share(0.2), 1.0)
    for _ in range(8):
        c.observe_delivery("B", 100.0)
    c.save(force=True)
    before = c.snapshot()
    clock.now += 30
    again, _, _, _ = make_contracts(state_path=path, clock=clock, standing=Standing(None, clock=clock), book=book,
                                    slots=6)
    assert again.phase == "running"
    assert again.snapshot()["contracts"] == before["contracts"]
    assert again.debt_alpha("A") == pytest.approx(c.debt_alpha("A"))
    assert again.view("C")["waitlisted"] is True
    assert again.lease_seconds("B", 3600) == 300
    assert again.admit("A").price == pytest.approx(share(0.2))
    assert again._standing.free_slots("hotkey:B", "m", 4) == 0   # reservations restored
    again.end()
    again2, _, _, _ = make_contracts(state_path=path, clock=clock, standing=standing, book=book)
    assert again2.phase == "ended"


def test_contract_ids_stable_and_unique(tmp_path):
    path = tmp_path / "job.json"
    c, clock, standing, _ = make_contracts(job_id="j9", state_path=path)
    c.post_ask("A", 0.2, 4)
    c.post_ask("B", 0.2, 4)
    close_window(c, clock)
    assert [k["contract_id"] for k in c.snapshot()["contracts"]] == ["j9:A:0", "j9:B:1"]
    again, _, _, _ = make_contracts(job_id="j9", state_path=path, clock=clock, standing=standing)
    assert [k["contract_id"] for k in again.snapshot()["contracts"]] == ["j9:A:0", "j9:B:1"]
    assert again.snapshot()["serial"] == 2


def test_two_hotkeys_of_one_coldkey_in_one_window():
    coldkey = {"H1": "ck", "H2": "ck"}.get
    c, clock, standing, _ = make_contracts(slots=16, coldkey_of=coldkey)
    c.post_ask("H1", 0.1, 8)
    c.post_ask("H2", 0.1, 8)
    close_window(c, clock)
    assert c.view("H1")["contract"]["slots"] == 8 and c.view("H2")["contract"]["slots"] == 8
    assert standing.free_slots("coldkey:ck", "m", 16) == 0


def test_two_hotkeys_of_one_coldkey_across_two_windows():
    clock = Clock()
    standing = Standing(None, clock=clock)
    coldkey = {"H1": "ck", "H2": "ck"}.get
    first, _, _, _ = make_contracts(slots=8, clock=clock, standing=standing, coldkey_of=coldkey, job_id="j1")
    second, _, _, _ = make_contracts(slots=16, clock=clock, standing=standing, coldkey_of=coldkey, job_id="j2")
    for task in (first, second):
        task.post_ask("H1", 0.1, 8)
        task.post_ask("H2", 0.1, 8)
    close_window(first, clock)
    assert first.view("H1")["contract"]["slots"] == 8 and first.view("H2")["contract"] is None
    second.tick()
    assert second.view("H1")["contract"] is None                # its 8 are held in the first task
    assert second.view("H2")["contract"]["slots"] == 8          # the coldkey's cap: 16 - 8


def test_sibling_holding_elsewhere_leaves_a_hotkey_its_own_gpus():
    clock = Clock()
    standing = Standing(None, clock=clock)
    coldkey = {"H1": "ck", "H2": "ck"}.get
    first, _, _, _ = make_contracts(slots=8, clock=clock, standing=standing, coldkey_of=coldkey, job_id="j1")
    second, _, _, _ = make_contracts(slots=8, clock=clock, standing=standing, coldkey_of=coldkey, job_id="j2")
    first.post_ask("H1", 0.1, 8)
    second.post_ask("H2", 0.1, 8)
    close_window(first, clock)
    second.tick()
    assert second.view("H2")["contract"]["slots"] == 8
    assert standing.held("m", op="coldkey:ck") == 16


def test_new_coldkey_cap_shared_across_tasks():
    clock = Clock()
    standing = Standing(None, clock=clock)
    first, _, _, _ = make_contracts(slots=20, clock=clock, standing=standing, job_id="j1")
    second, _, _, _ = make_contracts(slots=20, clock=clock, standing=standing, job_id="j2")
    first.post_ask("A", 0.1, 40)
    second.post_ask("A", 0.1, 40)
    close_window(first, clock)
    assert first.view("A")["contract"]["slots"] == 16           # NEW_COLDKEY_SLOTS
    second.tick()
    assert second.view("A")["contract"] is None                 # its cap is used up elsewhere


def test_view_after_end_publishes_distribution_only():
    c, clock, standing, _ = make_contracts(slots=12)
    c.post_ask("A", 0.1, 4)
    c.post_ask("B", 0.2, 4)
    c.post_ask("C", 0.4, 4)
    close_window(c, clock)
    view = c.view()
    assert view["pricing"] == "contract" and view["phase"] == "running"
    assert "accepted_offers" not in view
    c.end()
    view = c.view()
    assert view["phase"] == "ended"
    assert view["accepted_offers"] == {"min": pytest.approx(0.1), "median": pytest.approx(0.2),
                                       "max": pytest.approx(0.4), "count": 3}
    assert view["exits"] == 0
    assert view["contracts"] == 0
    assert standing.free_slots("hotkey:A", "m", 4) == 4
    assert c.admit("A") == NOT_CONTRACTED
    assert c.post_ask("A", 0.1, 4) == WINDOW_CLOSED


def test_capacity_facts_count_produced_and_validated_tokens():
    """What sizes the task's audit cards (``corpus.audit_capacity``): every token delivered on its leases, ended
    contracts included, and its filled slots at its mean record."""
    c, clock, _, book = make_contracts()
    assert c.capacity_facts() == {"validated_tokens": None, "produced_tokens": 0.0}
    c.post_ask("A", 0.2, 4)
    c.post_ask("B", 0.3, 4)
    close_window(c, clock)
    lease(c, book, "A")
    lease(c, book, "B")
    c.observe_delivery("A", 60.0, offer=share(0.2), tokens=1000)
    c.observe_delivery("B", 60.0, offer=share(0.3), tokens=500)
    c.note_progress(3, 10)
    facts = c.capacity_facts()
    assert facts["produced_tokens"] == pytest.approx(1500.0)
    assert facts["validated_tokens"] == pytest.approx(3 * c.mean_tokens)
