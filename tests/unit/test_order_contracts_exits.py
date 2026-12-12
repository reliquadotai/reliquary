"""Order contracts, exits: announced exits, disappearance, the replacement debt, lapse charges and the restart grace."""
from __future__ import annotations

import pytest

from tests.unit import contract_helpers
from tests.unit.contract_helpers import EMISSION, Clock, FakeDemand, close_window, lease, share
from reliquary.corpus.miner_standing import Standing
from reliquary.corpus.order_contracts import (
    DISAPPEAR_SECONDS,
    EXIT_HORIZON_SECONDS,
    EXIT_NOTICE_SECONDS,
    EXITING,
    LEASE_NO_HISTORY_SECONDS,
    NOT_CONTRACTED,
    PACE_SECONDS,
    REPLACEMENT_WINDOW_SECONDS,
)

V = 1_000_000.0                       # tokens left on the order
MEAN = 1000.0                         # the contracts' starting mean record (tokens)


def make_contracts(**kw):
    """The helper's contracts, with every test miner's free abandon already spent: these tests price the debt."""
    built = contract_helpers.make_contracts(**kw)
    for hotkey in "ABCW":
        built[2].take_free_abandon(f"hotkey:{hotkey}", built[1].now)
    return built


def _contract(c, hotkey):
    return c.view(hotkey)["contract"]


def _debt(c, hotkey):
    return c.debt_alpha(hotkey) / EMISSION


def _claims(c):
    return c.snapshot()["claims"]


def _fills(claim):
    return [(int(s), pytest.approx(p)) for s, p in claim["fills"]]


def _two_miners(own=0.1, other=0.3, held=1.0, **kw):
    """A contracted at ``own`` for 6 slots, B waitlisted at ``other``; the order has ``V`` tokens left."""
    kw.setdefault("held_of", lambda h: held)
    kw.setdefault("remaining_tokens", lambda: V)
    c, clock, standing, book = make_contracts(slots=6, **kw)
    c.post_ask("A", own, 6)
    c.post_ask("B", other, 6)
    close_window(c, clock)
    assert _contract(c, "A")["slots"] == 6 and c.view("B")["waitlisted"] is True
    return c, clock, standing, book


def _announce(c, clock, hotkey="A"):
    assert c.exit(hotkey) is None
    clock.now += EXIT_NOTICE_SECONDS
    c.tick()


def _show_up(c):
    """Every contracted miner takes a lease: none is a no-show."""
    for hotkey in "ABCW":
        terms = c.admit(hotkey) if _contract(c, hotkey) else None
        if terms is not None and not isinstance(terms, str):
            c.unreserve(terms)


def _keep_up(c, clock, seconds, step=300):
    """Time passes while every contracted miner shows up and delivers one record per slot per ``step``."""
    _show_up(c)
    for _ in range(int(seconds // step)):
        for hotkey in "ABCW":
            for _ in range((_contract(c, hotkey) or {}).get("allowance", 0)):
                c.observe_delivery(hotkey, float(step), tokens=1000)
        clock.now += step
        c.tick()


def _resolve(c, clock):
    _keep_up(c, clock, REPLACEMENT_WINDOW_SECONDS)


def _vanish(c, hotkey="A", price=0.1, lapses=2):
    for _ in range(lapses):
        c.lease_ended(hotkey, share(price), 1.0)
    c.tick()


def test_announced_exit_finishes_held_leases_then_refills_from_waitlist():
    c, clock, standing, book = make_contracts(slots=6)
    c.post_ask("A", 0.1, 6)
    c.post_ask("B", 0.2, 4)
    close_window(c, clock)
    lease(c, book, "A")
    assert c.exit("A") is None
    assert c.admit("A") == EXITING
    clock.now += EXIT_NOTICE_SECONDS - 1
    c.tick()
    assert _contract(c, "A")["state"] == "exiting"
    assert _contract(c, "B") is None                            # its place is kept through the notice
    assert standing.held("m", hotkey="A") == 6
    c.observe_delivery("A", 100.0, tokens=1000)                 # its held lease finishes
    book.held["A"] = 0
    clock.now += 1
    c.tick()
    assert _contract(c, "A") is None and c.admit("A") == NOT_CONTRACTED
    assert standing.held("m", hotkey="A") == 0
    assert _contract(c, "B")["slots"] == 4
    assert c.admit("B").price == pytest.approx(share(0.2))
    [claim] = _claims(c)
    assert claim["announced"] is True and claim["slots"] == 6
    assert _fills(claim) == [(4, share(0.2))]
    assert c.phase == "topup"                                   # orders: a window for the 2 slots left


def test_exit_debt_is_price_gap_times_volume_left():
    c, clock, _, _ = _two_miners(own=0.1, other=0.3)
    _announce(c, clock)
    [claim] = _claims(c)
    assert claim["volume_left"] == pytest.approx(V)              # A held the order's whole contracted rate
    assert _fills(claim) == [(6, share(0.3))]
    assert _debt(c, "A") == 0
    _resolve(c, clock)
    assert _debt(c, "A") == pytest.approx((share(0.3) - share(0.1)) * V)
    assert _claims(c) == []
    taken = c.take_debit("A", 1.0)
    assert taken == pytest.approx((share(0.3) - share(0.1)) * V)


def test_a_leavers_slots_are_refilled_at_the_existing_contract_price():
    c, clock, _, _ = make_contracts(slots=6, held_of=lambda h: 1.0, remaining_tokens=lambda: V)
    c.post_ask("A", 0.1, 5)
    c.post_ask("B", 0.2, 12)
    c.post_ask("C", 0.4, 12)
    close_window(c, clock)
    assert _contract(c, "B")["slots"] == 1

    _announce(c, clock)
    assert _contract(c, "B")["slots"] == 6
    assert _contract(c, "C") is None
    assert _fills(_claims(c)[0]) == [(5, share(0.2))]


def test_an_exit_on_a_full_order_does_not_take_a_waitlisted_bid():
    c, clock, _, _ = _two_miners()
    c.note_progress(10, 10)
    _announce(c, clock)
    assert c.phase == "running"
    assert _contract(c, "B") is None
    assert _claims(c)[0]["fills"] == []


def test_volume_left_is_contract_share_of_remaining():
    c, clock, _, _ = make_contracts(slots=10, held_of=lambda h: 1.0, remaining_tokens=lambda: V)
    c.post_ask("A", 0.1, 6)
    c.post_ask("B", 0.2, 4)
    close_window(c, clock)
    _announce(c, clock, "B")
    [claim] = _claims(c)
    assert claim["volume_left"] == pytest.approx(V * 4 / 10)


def test_rl_volume_left_is_the_horizon():
    c, clock, _, _ = make_contracts(kind="rl", slots=6, held_of=lambda h: 1.0)
    c.post_ask("A", 0.1, 6)
    close_window(c, clock)
    _announce(c, clock)
    [claim] = _claims(c)
    assert claim["volume_left"] == pytest.approx(6 * MEAN / LEASE_NO_HISTORY_SECONDS * EXIT_HORIZON_SECONDS)


def test_replacement_cheaper_costs_nothing():
    clock = Clock()
    standing = Standing(None, clock=clock)
    standing.committed("hotkey:B", 70_000_000)                  # r = 0.1: B's lower price ranks behind A
    c, clock, _, _ = _two_miners(own=0.3, other=0.2, clock=clock, standing=standing)
    _announce(c, clock)
    assert _fills(_claims(c)[0]) == [(6, share(0.2))]
    _resolve(c, clock)
    assert _debt(c, "A") == 0


def test_unfilled_because_demand_fell_costs_zero():
    demand = FakeDemand(6)
    c, clock, _, _ = make_contracts(demand=demand, held_of=lambda h: 1.0, remaining_tokens=lambda: V)
    c.post_ask("A", 0.1, 6)
    close_window(c, clock)
    _announce(c, clock)
    assert _fills(_claims(c)[0]) == []
    demand.slots = 0
    _resolve(c, clock)
    assert _debt(c, "A") == 0 and _claims(c) == []


def test_unfilled_nobody_available_costs_ceiling():
    c, clock, _, _ = make_contracts(slots=6, ceiling_alpha=0.5, held_of=lambda h: 1.0, remaining_tokens=lambda: V)
    c.post_ask("A", 0.1, 6)
    close_window(c, clock)
    _announce(c, clock)
    assert c.phase == "topup"
    _resolve(c, clock)
    assert _debt(c, "A") == pytest.approx((share(0.5) - share(0.1)) * V)


def test_contracted_miner_with_room_fills_at_its_price():
    demand = FakeDemand(12)
    c, clock, _, _ = make_contracts(demand=demand, held_of=lambda h: 1.0, remaining_tokens=lambda: V)
    c.post_ask("A", 0.1, 4)
    c.post_ask("B", 0.3, 8)
    close_window(c, clock)
    demand.slots = 8
    clock.now += PACE_SECONDS
    c.tick()
    assert _contract(c, "B")["allowance"] == 4                   # B has 4 contracted slots of room
    _announce(c, clock)
    assert _contract(c, "B")["allowance"] == 8
    [claim] = _claims(c)
    assert _fills(claim) == [(4, share(0.3))]
    assert c.phase == "running"


def test_debt_capped_by_held():
    c, clock, _, _ = _two_miners(own=0.1, other=0.3, held=1e-4)
    _announce(c, clock)
    _resolve(c, clock)
    assert _debt(c, "A") == pytest.approx(1e-4)


def test_debt_capped_by_delivered_value_without_held():
    c, clock, _, book = _two_miners(own=0.1, other=0.3, held_of=None)
    c.observe_delivery("A", 100.0, tokens=50_000)
    _announce(c, clock)
    _resolve(c, clock)
    assert _debt(c, "A") == pytest.approx(50_000 * share(0.1))


def _leave(vanish):
    c, clock, standing, book = _two_miners(own=0.1, other=0.3)
    lease(c, book, "A")
    lease(c, book, "A")
    book.held["A"] = 0
    if vanish:
        _vanish(c)
    else:
        assert c.exit("A") is None
        clock.now += EXIT_NOTICE_SECONDS
        c.tick()
    assert _contract(c, "A") is None
    assert _fills(_claims(c)[0]) == [(6, share(0.3))]
    r = standing.reliability("hotkey:A")
    _resolve(c, clock)
    return _debt(c, "A"), r


def test_disappearance_by_lapses_costs_more_than_announced_exit():
    exit_debt, exit_r = _leave(vanish=False)
    gone_debt, gone_r = _leave(vanish=True)
    assert gone_debt == pytest.approx(exit_debt + 2 * share(0.1) * MEAN)   # the two lapses on top
    assert exit_debt == pytest.approx((share(0.3) - share(0.1)) * V)
    assert exit_r == pytest.approx(0.8)                          # nothing committed and left undelivered
    assert gone_r == pytest.approx(8_000_000 / (10_000_000 + V))  # the volume left counts as not delivered
    assert gone_r < exit_r


def test_lapse_during_notice_counts_its_volume():
    c, clock, standing, book = _two_miners()
    lease(c, book, "A")
    c.exit("A")
    c.lease_ended("A", share(0.1), 1.0)
    c.lease_ended("A", share(0.1), 1.0)
    assert _contract(c, "A")["state"] == "exiting"               # an announced exit is no disappearance
    assert standing.reliability("hotkey:A") == pytest.approx(8_000_000 / (10_000_000 + 2 * MEAN))
    assert _debt(c, "A") == pytest.approx(2 * share(0.1) * MEAN)


def test_one_lapse_is_not_a_disappearance():
    c, clock, _, _ = _two_miners()
    _show_up(c)
    c.lease_ended("A", share(0.1), 1.0)
    _keep_up(c, clock, DISAPPEAR_SECONDS + 300)
    _vanish(c, lapses=1)
    assert _contract(c, "A")["state"] == "active"
    assert _debt(c, "A") == pytest.approx(2 * share(0.1) * MEAN)
    _vanish(c, lapses=1)
    assert _contract(c, "A")["state"] == "active"                # two lapses among its window's deliveries
    clock.now += DISAPPEAR_SECONDS                               # its deliveries leave the window
    _vanish(c, lapses=2)
    assert _contract(c, "A") is None


def _pace_for(c, clock, seconds):
    for _ in range(int(seconds // PACE_SECONDS)):
        clock.now += PACE_SECONDS
        c.tick()


def test_disappearance_by_slow_rate():
    c, clock, standing, book = _two_miners(own=0.1, other=0.3)
    lease(c, book, "A")
    # Its commitment starts a lease after its first lease; one full window of it under half is a disappearance.
    _pace_for(c, clock, LEASE_NO_HISTORY_SECONDS + DISAPPEAR_SECONDS - 2 * PACE_SECONDS)
    assert _contract(c, "A")["state"] == "active"
    _pace_for(c, clock, PACE_SECONDS)                            # one window under half its commitment
    assert _contract(c, "A") is None
    [claim] = _claims(c)
    assert claim["announced"] is False
    assert claim["volume_left"] == pytest.approx(V)              # priced before the refill
    assert _fills(claim) == [(6, share(0.3))]                    # pacing never fills a leaver's hole
    assert standing.reliability("hotkey:A") < 8_000_000 / (10_000_000 + V)
    _resolve(c, clock)
    assert _debt(c, "A") == pytest.approx((share(0.3) - share(0.1)) * V)   # as an announced exit


def test_rate_check_waits_a_lease_after_the_first_lease():
    c, clock, _, book = _two_miners()
    _pace_for(c, clock, 600)                                     # its start owes nothing
    lease(c, book, "A")
    _pace_for(c, clock, LEASE_NO_HISTORY_SECONDS + DISAPPEAR_SECONDS - 2 * PACE_SECONDS)
    assert _contract(c, "A")["state"] == "active"
    _pace_for(c, clock, PACE_SECONDS)
    assert _contract(c, "A") is None


def test_delivering_miner_does_not_disappear():
    c, clock, _, book = _two_miners()
    lease(c, book, "A")
    for i in range(3 * DISAPPEAR_SECONDS // PACE_SECONDS):
        clock.now += PACE_SECONDS
        if i % 5 == 0:                                           # 6 slots, one record each per 150 s
            for _ in range(6):
                c.observe_delivery("A", 150.0, tokens=1000)
        c.tick()
    assert _contract(c, "A")["state"] == "active"


def test_no_disappearance_during_outage():
    down = [True]
    c, clock, _, book = _two_miners(outage=lambda: down[0])
    lease(c, book, "A")
    _vanish(c)
    assert _contract(c, "A")["state"] == "active"
    assert _debt(c, "A") == 0
    _pace_for(c, clock, 3 * DISAPPEAR_SECONDS)
    assert _contract(c, "A")["state"] == "active"
    assert _claims(c) == []


def test_no_show_is_a_disappearance():
    c, clock, standing, _ = _two_miners(own=0.1, other=0.3)
    _pace_for(c, clock, DISAPPEAR_SECONDS - PACE_SECONDS)
    assert _contract(c, "A")["state"] == "active"
    _pace_for(c, clock, PACE_SECONDS)
    assert _contract(c, "A") is None
    [claim] = _claims(c)
    assert claim["announced"] is False and claim["volume_left"] == pytest.approx(V)
    assert _fills(claim) == [(6, share(0.3))]
    assert standing.reliability("hotkey:A") < 8_000_000 / (10_000_000 + V)
    _resolve(c, clock)
    assert _debt(c, "A") == pytest.approx((share(0.3) - share(0.1)) * V)


def test_no_show_measured_after_outage_and_restart(tmp_path):
    down = [False]
    path = tmp_path / "job.json"
    c, clock, standing, _ = _two_miners(state_path=path, outage=lambda: down[0])
    _pace_for(c, clock, 600)
    down[0] = True
    _pace_for(c, clock, PACE_SECONDS)
    down[0] = False
    _pace_for(c, clock, DISAPPEAR_SECONDS - PACE_SECONDS)
    assert _contract(c, "A")["state"] == "active"                # counted from the outage, not the start
    c.save(force=True)
    again, _, _, _ = make_contracts(slots=6, state_path=path, clock=clock, standing=standing,
                                    held_of=lambda h: 1.0, remaining_tokens=lambda: V)
    _pace_for(again, clock, DISAPPEAR_SECONDS - PACE_SECONDS)
    assert _contract(again, "A")["state"] == "active"            # counted from the restart
    _pace_for(again, clock, PACE_SECONDS)
    assert _contract(again, "A") is None


def _held_elsewhere(clock, standing, hotkey, slots):
    """A task where ``hotkey`` holds ``slots`` of its own GPUs."""
    other, _, _, _ = make_contracts(slots=slots, clock=clock, standing=standing, job_id="other")
    other.post_ask(hotkey, 0.1, slots)
    close_window(other, clock)
    return other


def _hole_left_open(demand):
    """C (3 slots) has disappeared while W, waitlisted, had its GPUs held elsewhere: C's hole stays unfilled."""
    clock = Clock()
    standing = Standing(None, clock=clock)
    other = _held_elsewhere(clock, standing, "W", 6)
    c, _, _, _ = make_contracts(demand=demand, clock=clock, standing=standing, held_of=lambda h: 1.0,
                                remaining_tokens=lambda: V)
    c.post_ask("C", 0.1, 3)
    c.post_ask("A", 0.15, 3)
    c.post_ask("W", 0.3, 6)
    close_window(c, clock)
    assert c.view("W")["waitlisted"] is True
    _vanish(c, "C")
    assert _contract(c, "C") is None and c.phase == "topup"
    clock.now += 200
    c.tick()                                                     # nobody bid
    assert c.phase == "running" and _fills(_claims(c)[0]) == []
    other.end()                                                  # W's GPUs free up
    return c, clock


def test_a_refill_fills_its_own_claim_only():
    demand = FakeDemand(6)
    c, clock = _hole_left_open(demand)
    demand.slots = 3                                             # C's hole is no longer needed
    _pace_for(c, clock, PACE_SECONDS)
    _announce(c, clock, "A")
    claims = {k["hotkey"]: k for k in _claims(c)}
    assert _fills(claims["A"]) == [(3, share(0.3))]
    assert _fills(claims["C"]) == []                             # A's departure leaves C's debt alone


def test_demand_growth_is_not_a_fill():
    demand = FakeDemand(6)
    c, clock = _hole_left_open(demand)
    demand.slots = 12
    _pace_for(c, clock, PACE_SECONDS)
    assert _contract(c, "W")["slots"] == 6
    [claim] = _claims(c)
    assert _fills(claim) == [(3, share(0.3))]                    # the hole's 3 slots; the other 3 are growth


def _restart(c, clock, standing, book, path):
    c.save(force=True)
    again, _, _, _ = make_contracts(slots=6, state_path=path, clock=clock, standing=standing, book=book,
                                    held_of=lambda h: 1.0, remaining_tokens=lambda: V)
    return again


def test_lapses_after_restart_not_charged(tmp_path):
    path = tmp_path / "job.json"
    c, clock, standing, book = _two_miners(state_path=path)
    assert c.lease_seconds("A", 3600) == LEASE_NO_HISTORY_SECONDS   # leases granted for up to 3600 s
    clock.now += 50
    again = _restart(c, clock, standing, book, path)               # A took no lease yet, before or after
    _vanish(again)
    assert _contract(again, "A")["state"] == "active"
    _keep_up(again, clock, LEASE_NO_HISTORY_SECONDS)
    _vanish(again)
    assert _contract(again, "A")["state"] == "active" and _debt(again, "A") == 0
    _keep_up(again, clock, 3600 - LEASE_NO_HISTORY_SECONDS)
    _vanish(again, lapses=1)
    assert _debt(again, "A") == pytest.approx(share(0.1) * MEAN)
    assert _contract(again, "A")["state"] == "active"


def test_full_allowance_held_across_restart_is_not_a_no_show(tmp_path):
    path = tmp_path / "job.json"
    c, clock, standing, book = _two_miners(state_path=path)
    book.held["A"] = 6                                           # its whole allowance, held over the restart,
    again = _restart(c, clock, standing, book, path)             # with no record of it taking them
    assert again.snapshot()["first_lease"] == {}
    _pace_for(again, clock, DISAPPEAR_SECONDS)
    assert _contract(again, "A")["state"] == "active"            # holding is showing up
    _keep_up(again, clock, 2 * DISAPPEAR_SECONDS)                # it delivers; no new lease fits its allowance
    assert _contract(again, "A")["state"] == "active"


def test_full_allowance_held_without_delivery_is_slow():
    c, clock, _, book = _two_miners()
    book.held["A"] = 6
    _pace_for(c, clock, DISAPPEAR_SECONDS + LEASE_NO_HISTORY_SECONDS)
    assert _contract(c, "A") is None                             # held is no free pass: the rate rule applies


def test_first_lease_survives_restart(tmp_path):
    path = tmp_path / "job.json"
    c, clock, standing, book = _two_miners(state_path=path)
    lease(c, book, "A")
    book.held["A"] = 0
    again = _restart(c, clock, standing, book, path)
    assert again.snapshot()["first_lease"] == c.snapshot()["first_lease"] != {}


def test_rl_no_show_clock_starts_when_allowance_returns():
    demand = FakeDemand(6)
    c, clock, _, _ = make_contracts(demand=demand, kind="rl", held_of=lambda h: 1.0)
    c.post_ask("A", 0.1, 6)
    close_window(c, clock)
    demand.slots = 0
    _pace_for(c, clock, 1200)
    assert _contract(c, "A")["allowance"] == 0
    demand.slots = 6
    _pace_for(c, clock, PACE_SECONDS)                            # its allowance comes back
    _pace_for(c, clock, DISAPPEAR_SECONDS - PACE_SECONDS)
    assert _contract(c, "A")["state"] == "active" and _claims(c) == []
    _pace_for(c, clock, PACE_SECONDS)
    assert _contract(c, "A") is None                             # a full no-show since its allowance came back


def test_two_leavers_in_one_pass_get_the_same_volume_left():
    c, clock, _, _ = make_contracts(slots=6, held_of=lambda h: 1.0, remaining_tokens=lambda: V)
    c.post_ask("A", 0.1, 3)
    c.post_ask("C", 0.1, 3)
    close_window(c, clock)
    c.exit("A")
    c.exit("C")
    clock.now += EXIT_NOTICE_SECONDS
    c.tick()
    assert [k["volume_left"] for k in _claims(c)] == [pytest.approx(V / 2)] * 2


def test_open_claim_survives_restart(tmp_path):
    path = tmp_path / "job.json"
    c, clock, standing, _ = _two_miners(state_path=path)
    _announce(c, clock)
    c.save(force=True)
    again, _, _, _ = make_contracts(slots=6, state_path=path, clock=clock, standing=standing,
                                    held_of=lambda h: 1.0, remaining_tokens=lambda: V)
    assert _claims(again) == _claims(c)
    _resolve(again, clock)
    assert _debt(again, "A") == pytest.approx((share(0.3) - share(0.1)) * V)


def test_leaver_cannot_fill_its_own_hole():
    c, clock, _, _ = make_contracts(slots=6, held_of=lambda h: 1.0, remaining_tokens=lambda: V)
    c.post_ask("A", 0.1, 6)
    close_window(c, clock)
    _vanish(c)
    assert c.phase == "topup"
    assert c.post_ask("A", 0.1, 6) is None
    clock.now += 200
    c.tick()
    assert _contract(c, "A") is None


def test_task_end_resolves_open_claims_with_fills_so_far():
    c, clock, _, _ = _two_miners()
    _announce(c, clock)
    assert len(_claims(c)) == 1
    assert _fills(_claims(c)[0]) == [(6, share(0.3))]     # B took A's slots at its dearer price
    c.end()
    assert _claims(c) == []
    assert _debt(c, "A") == pytest.approx((share(0.3) - share(0.1)) * V)
    _resolve(c, clock)
    assert _debt(c, "A") == pytest.approx((share(0.3) - share(0.1)) * V)   # resolved once


def test_task_end_charges_no_unfilled_slot():
    c, clock, _, _ = make_contracts(slots=6, held_of=lambda h: 1.0, remaining_tokens=lambda: V)
    c.post_ask("A", 0.1, 6)
    close_window(c, clock)
    _announce(c, clock)                    # nobody to refill A: the slots stay open
    c.end()
    assert _debt(c, "A") == 0
