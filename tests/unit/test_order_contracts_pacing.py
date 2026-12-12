"""Order contracts, pacing: allowances follow demand, release, waitlist take-up, top-up and committed volume."""
from __future__ import annotations

import pytest

from tests.unit.contract_helpers import Clock, FakeDemand, close_window, lease, make_contracts, settle, share
from reliquary.corpus.contract_demand import Limiter
from reliquary.corpus.miner_standing import Standing
from reliquary.corpus.order_contracts import (
    CONTRACTED,
    LEASE_NO_HISTORY_SECONDS,
    PACE_SECONDS,
    TOPUP_AFTER_SECONDS,
    TOPUP_WINDOW_SECONDS,
    EMPTY_TOPUP_AFTER_SECONDS,
)
from reliquary.corpus.token_auction import ALLOWANCE_FULL, Terms


class LimitedDemand(FakeDemand):
    """A raw demand through the real ``Limiter``, as ``OrderDemand`` gives it."""

    def __init__(self, slots, waiting=0):
        super().__init__(slots, waiting)
        self._limiter = Limiter()

    def needed_slots(self, now):
        return self._limiter.apply(now, self.slots)


class ShortDemand(FakeDemand):
    """Waits like ``OrderDemand``: since the demand rose above the committed slots it is told of."""

    def __init__(self, slots, clock):
        super().__init__(slots)
        self.clock, self.committed, self.since = clock, 0, None

    def needed_slots(self, now):
        self._track()
        return self.slots

    def note_committed(self, slots):
        self.committed = slots
        self._track()

    def _track(self):
        if self.slots is None or self.slots <= self.committed:
            self.since = None
        elif self.since is None:
            self.since = self.clock.now

    def waiting_seconds(self, now):
        return 0.0 if self.since is None else now - self.since


def _contract(c, hotkey):
    return c.view(hotkey)["contract"]


def _allowances(c, hotkeys):
    return {h: (_contract(c, h) or {}).get("allowance") for h in hotkeys}


def _pace(c, clock, seconds=PACE_SECONDS):
    clock.now += seconds
    c.tick()


def test_slow_card_minute_keeps_leases():
    demand = LimitedDemand(10)
    c, clock, _, _ = make_contracts(demand=demand)
    c.post_ask("A", 0.1, 6)
    c.post_ask("B", 0.2, 4)
    close_window(c, clock)
    demand.slots = 9                                            # inside the dead band
    _pace(c, clock)
    assert _allowances(c, "AB") == {"A": 6, "B": 4}
    assert _contract(c, "B")["state"] == "active"
    demand.slots = 10
    _pace(c, clock)
    assert _allowances(c, "AB") == {"A": 6, "B": 4}


def test_pacing_runs_at_most_every_30_s():
    demand = FakeDemand(10)
    c, clock, _, _ = make_contracts(demand=demand)
    c.post_ask("A", 0.1, 10)
    close_window(c, clock)
    demand.slots = 5
    _pace(c, clock, PACE_SECONDS - 1)
    assert _allowances(c, "A") == {"A": 10}
    _pace(c, clock, 1)
    assert _allowances(c, "A") == {"A": 5}


def test_demand_down_releases_dearest_first():
    demand = FakeDemand(10)
    c, clock, standing, book = make_contracts(demand=demand)
    c.post_ask("A", 0.1, 6)
    c.post_ask("B", 0.2, 4)
    close_window(c, clock)
    lease(c, book, "B")
    demand.slots = 8
    _pace(c, clock)
    assert _allowances(c, "AB") == {"A": 6, "B": 2}             # the last one in part
    demand.slots = 6
    _pace(c, clock)
    assert _allowances(c, "AB") == {"A": 6, "B": 0}
    assert _contract(c, "B")["state"] == "releasing"
    assert c.admit("B") == ALLOWANCE_FULL
    assert standing.held("m", hotkey="B") == 4                  # its held lease finishes first
    r_b = standing.reliability("hotkey:B")
    _pace(c, clock, 300)
    # nothing committed after the release (a commit here would move r by ~1e-4; the half-life alone, ~1e-8)
    assert standing.reliability("hotkey:B") == pytest.approx(r_b, abs=1e-7)
    assert c.debt_alpha("B") == 0
    book.held["B"] = 0
    _pace(c, clock)
    assert _contract(c, "B") is None
    assert standing.held("m", hotkey="B") == 0
    assert c.view("B")["waitlisted"] is True
    assert c.snapshot()["contracts"][1]["state"] == "ended"


def test_released_contract_comes_back_before_waitlist():
    demand = FakeDemand(10)
    c, clock, _, book = make_contracts(demand=demand)
    c.post_ask("A", 0.1, 6)
    c.post_ask("B", 0.2, 4)
    c.post_ask("C", 0.3, 4)
    close_window(c, clock)
    lease(c, book, "B")
    demand.slots = 6
    _pace(c, clock)
    assert _contract(c, "B")["state"] == "releasing"
    demand.slots = 10
    _pace(c, clock)
    assert _contract(c, "B")["state"] == "active" and _allowances(c, "B") == {"B": 4}
    assert _contract(c, "C") is None


def test_demand_up_takes_waitlist_at_own_price():
    demand = FakeDemand(6)
    c, clock, _, _ = make_contracts(demand=demand)
    c.post_ask("A", 0.1, 6)
    c.post_ask("B", 0.2, 4)
    c.post_ask("C", 0.3, 4)
    close_window(c, clock)
    assert _contract(c, "B") is None and c.view("B")["waitlisted"] is True
    demand.slots = 12
    _pace(c, clock)
    assert {h: _contract(c, h)["slots"] for h in "ABC"} == {"A": 6, "B": 4, "C": 2}
    assert c.admit("B").price == pytest.approx(share(0.2))
    assert c.admit("C").price == pytest.approx(share(0.3))
    view = c.view()
    assert view["waitlist"] == 0 and view["budget"] == 12


def test_rl_scales_everyone_keeps_place():
    demand = FakeDemand(10)
    c, clock, _, _ = make_contracts(kind="rl", demand=demand)
    c.post_ask("A", 0.1, 6)
    c.post_ask("B", 0.2, 4)
    c.post_ask("C", 0.3, 4)
    close_window(c, clock)
    demand.slots = 5
    _pace(c, clock)
    assert _allowances(c, "AB") == {"A": 3, "B": 2}
    demand.slots = 1
    _pace(c, clock)
    assert _allowances(c, "AB") == {"A": 1, "B": 1}             # at least 1 while the trainer wants any
    demand.slots = 0
    _pace(c, clock)
    assert _allowances(c, "AB") == {"A": 0, "B": 0}
    assert {_contract(c, h)["state"] for h in "AB"} == {"active"}
    demand.slots = 20
    _pace(c, clock)
    assert _allowances(c, "AB") == {"A": 6, "B": 4}
    assert _contract(c, "C") is None                             # the trainer has not waited


def test_rl_waitlist_only_after_trainer_waits():
    demand = FakeDemand(6)
    c, clock, _, _ = make_contracts(kind="rl", demand=demand)
    c.post_ask("A", 0.1, 6)
    c.post_ask("C", 0.3, 4)
    close_window(c, clock)
    demand.slots = 10
    demand.waiting = TOPUP_AFTER_SECONDS - 1
    _pace(c, clock)
    assert _contract(c, "C") is None
    demand.waiting = TOPUP_AFTER_SECONDS
    _pace(c, clock)
    assert _contract(c, "C")["slots"] == 4
    assert c.admit("C").price == pytest.approx(share(0.3))
    assert c.phase == "running"


def test_empty_window_opens_topup():
    clock = Clock()
    c, clock, _, _ = make_contracts(demand=ShortDemand(4, clock), clock=clock)
    close_window(c, clock)
    assert c.phase == "running" and c.view()["contracts"] == 0
    _pace(c, clock, TOPUP_AFTER_SECONDS - 1)
    assert c.phase == "running"
    _pace(c, clock, PACE_SECONDS)
    assert c.phase == "topup"
    assert c.view()["window_ends_at"] == clock.now + TOPUP_WINDOW_SECONDS
    assert c.post_ask("D", 0.2, 8) is None
    _pace(c, clock, TOPUP_WINDOW_SECONDS)
    assert c.phase == "running"
    assert _contract(c, "D")["slots"] == 4
    assert isinstance(c.admit("D"), Terms)


def test_a_full_order_stops_opening_topups_until_a_slot_reopens():
    demand = FakeDemand(None)
    c, clock, _, _ = make_contracts(demand=demand)
    close_window(c, clock)
    c.note_progress(10, 10)
    _pace(c, clock)
    _pace(c, clock, EMPTY_TOPUP_AFTER_SECONDS)
    assert c.phase == "running"
    assert c.view()["budget"] == 0

    c.note_progress(9, 10)
    _pace(c, clock)
    _pace(c, clock, EMPTY_TOPUP_AFTER_SECONDS)
    assert c.phase == "topup"


def test_a_full_order_cancels_an_open_topup_without_taking_its_bids():
    demand = FakeDemand(4, waiting=TOPUP_AFTER_SECONDS)
    c, clock, _, _ = make_contracts(demand=demand)
    close_window(c, clock)
    _pace(c, clock)
    assert c.phase == "topup"
    assert c.post_ask("A", 0.1, 4) is None
    c.note_progress(10, 10)
    _pace(c, clock, TOPUP_WINDOW_SECONDS)
    assert c.phase == "running"
    assert c.snapshot()["contracts"] == []
    assert c.view()["budget"] == 0


def test_completion_after_selection_prevents_a_new_contract(monkeypatch):
    demand = FakeDemand(1, waiting=TOPUP_AFTER_SECONDS)
    c, clock, _, _ = make_contracts(demand=demand)
    c.post_ask("A", 0.1, 1)
    c.post_ask("B", 0.2, 1)
    close_window(c, clock)
    c.note_progress(9, 10)
    choose = c._choose_fill

    def finish_during_selection(*args):
        chosen = choose(*args)
        assert [bid.hotkey for bid in chosen] == ["B"]
        c.note_progress(10, 10)
        return chosen

    monkeypatch.setattr(c, "_choose_fill", finish_during_selection)
    demand.slots = 2
    _pace(c, clock)
    assert _contract(c, "B") is None
    assert c.phase == "running"
    assert c.view()["budget"] == 0


def test_a_partial_award_competes_with_the_waitlist_at_its_frozen_price():
    demand = FakeDemand(1, waiting=TOPUP_AFTER_SECONDS)
    market = "org/Frozen|turn"
    c, clock, standing, _ = make_contracts(demand=demand, market=market)
    c.post_ask("A", 0.1, 96)
    c.post_ask("B", 0.2, 96)
    close_window(c, clock)
    original = c.snapshot()["contracts"][0]["contract_id"]
    assert _contract(c, "A")["slots"] == 1

    demand.slots = 98
    _pace(c, clock)
    assert c.phase == "running"
    assert _contract(c, "A")["slots"] == 96
    assert _contract(c, "B")["slots"] == 2
    assert c.snapshot()["contracts"][0]["contract_id"] == original
    assert c.admit("A").price == pytest.approx(share(0.1))
    assert standing.held(market, hotkey="A") == 96


def test_partial_award_growth_uses_only_unreserved_market_capacity(tmp_path):
    path = tmp_path / "job.json"
    demand = FakeDemand(1, waiting=TOPUP_AFTER_SECONDS)
    market = "org/Frozen|turn"
    c, clock, standing, _ = make_contracts(demand=demand, state_path=path, market=market)
    c.post_ask("A", 0.1, 96)
    close_window(c, clock)
    standing.reserve("hotkey:A", market, "other:A:0", 90, hotkey="A")
    again, _, _, _ = make_contracts(demand=demand, state_path=path, standing=standing, clock=clock, market=market)
    demand.slots = 20
    _pace(again, clock)
    assert _contract(again, "A")["slots"] == 6
    assert standing.held(market, hotkey="A") == 96
    assert again.phase == "topup"
    assert again.snapshot()["topup_needed"] == 14


def test_partial_award_growth_respects_other_hotkeys_under_the_same_cap():
    demand = FakeDemand(1, waiting=TOPUP_AFTER_SECONDS)
    c, clock, standing, _ = make_contracts(demand=demand, coldkey_of=lambda _: "5Cold")
    c.post_ask("A", 0.1, 96)
    c.post_ask("B", 0.2, 96)
    close_window(c, clock)
    operator = c.snapshot()["contracts"][0]["operator"]
    cap = standing.cap_slots(operator, "m")
    assert cap is not None and cap > 2
    standing.reserve(operator, "m", "other:C:0", cap - 2, hotkey="C")
    demand.slots = 20
    _pace(c, clock)
    assert _contract(c, "A")["slots"] == 2
    assert _contract(c, "B") is None
    assert standing.held("m", op=operator) == cap
    assert c.snapshot()["topup_needed"] == 18


def test_a_standing_offer_can_withdraw_its_unassigned_remainder():
    demand = FakeDemand(1, waiting=TOPUP_AFTER_SECONDS)
    c, clock, standing, _ = make_contracts(demand=demand)
    standing.post_standing("A", "hotkey:A", "m", 0.1, 8)
    c.post_ask("B", 0.2, 8)
    close_window(c, clock)
    assert _contract(c, "A")["slots"] == 1

    standing.post_standing("A", "hotkey:A", "m", 0.1, 0)
    demand.slots = 5
    _pace(c, clock)
    assert _contract(c, "A")["slots"] == 1
    assert _contract(c, "B")["slots"] == 4


def test_topup_never_replaces_contracted_miner():
    clock = Clock()
    c, clock, _, book = make_contracts(demand=ShortDemand(4, clock), clock=clock)
    c.post_ask("A", 0.4, 2)
    close_window(c, clock)
    lease(c, book, "A")                                          # A shows up and delivers
    _pace(c, clock, TOPUP_AFTER_SECONDS / 2)
    c.observe_delivery("A", 100.0, tokens=2000)
    _pace(c, clock, TOPUP_AFTER_SECONDS / 2)
    assert c.phase == "topup"
    assert c.post_ask("A", 0.05, 8) == CONTRACTED
    assert c.post_ask("B", 0.1, 8) is None
    assert c.admit("A").price == pytest.approx(share(0.4))       # leases go on during the window
    _pace(c, clock, TOPUP_WINDOW_SECONDS)
    assert c.phase == "running"
    assert _contract(c, "A")["slots"] == 2 and _contract(c, "A")["price_alpha_per_mtoken"] == pytest.approx(0.4)
    assert _contract(c, "B")["slots"] == 2                       # the missing slots only
    assert c.view("B")["waitlisted"] is False


def test_topup_restart_reopens_full_length(tmp_path):
    path = tmp_path / "job.json"
    clock = Clock()
    c, clock, standing, _ = make_contracts(demand=ShortDemand(4, clock), clock=clock, state_path=path)
    close_window(c, clock)
    _pace(c, clock, TOPUP_AFTER_SECONDS)
    assert c.phase == "topup"
    c.post_ask("D", 0.2, 8)
    c.save(force=True)
    clock.now += 100
    again, _, _, _ = make_contracts(slots=4, state_path=path, clock=clock, standing=standing)
    assert again.phase == "topup"
    assert again.view()["window_ends_at"] == clock.now + TOPUP_WINDOW_SECONDS
    _pace(again, clock, TOPUP_WINDOW_SECONDS)
    assert _contract(again, "D")["slots"] == 4


def test_outage_counts_no_commitment():
    down = [False]
    c, clock, standing, _ = make_contracts(slots=4, outage=lambda: down[0])
    c.post_ask("A", 0.2, 4)
    close_window(c, clock)
    settle(c, clock, "A")
    down[0] = True
    _pace(c, clock, 60)
    assert standing.reliability("hotkey:A") == pytest.approx(0.8)
    down[0] = False
    _pace(c, clock, 60)
    committed = 4 * (1000.0 / LEASE_NO_HISTORY_SECONDS) * 60    # no history: mean tokens per no-history lease
    assert standing.reliability("hotkey:A") == pytest.approx(8_000_000 / (10_000_000 + committed))


def test_commitment_follows_measured_slot_rate():
    c, clock, standing, _ = make_contracts(slots=4)
    c.post_ask("A", 0.2, 4)
    close_window(c, clock)
    settle(c, clock, "A")
    for _ in range(8):
        c.observe_delivery("A", 100.0, tokens=1000)              # 10 tokens per lease-second
    _pace(c, clock, 60)
    delivered, committed = 8000, 4 * 10.0 * 60
    assert standing.reliability("hotkey:A") == pytest.approx(
        (8_000_000 + delivered) / (10_000_000 + committed))


def test_target_unknown_keeps_allowances():
    demand = FakeDemand(10)
    c, clock, _, _ = make_contracts(demand=demand)
    c.post_ask("A", 0.1, 6)
    c.post_ask("B", 0.2, 4)
    close_window(c, clock)
    demand.slots = None
    _pace(c, clock, 300)
    assert _allowances(c, "AB") == {"A": 6, "B": 4}
    assert {_contract(c, h)["state"] for h in "AB"} == {"active"}


def test_release_ends_only_at_a_later_pace():
    demand = FakeDemand(10)
    c, clock, standing, _ = make_contracts(demand=demand)
    c.post_ask("A", 0.1, 6)
    c.post_ask("B", 0.2, 4)
    close_window(c, clock)
    demand.slots = 6
    _pace(c, clock)                                              # holds nothing, but read before the release
    assert _contract(c, "B")["state"] == "releasing"
    _pace(c, clock)
    assert _contract(c, "B") is None and standing.held("m", hotkey="B") == 0


def _held_elsewhere(clock, standing, hotkey, slots):
    """A task where ``hotkey`` holds ``slots`` of its own GPUs."""
    other, _, _, _ = make_contracts(slots=slots, clock=clock, standing=standing, job_id="other")
    other.post_ask(hotkey, 0.1, slots)
    close_window(other, clock)
    return other


def test_order_topup_when_waitlist_unusable():
    clock = Clock()
    standing = Standing(None, clock=clock)
    other = _held_elsewhere(clock, standing, "W", 8)
    c, _, _, _ = make_contracts(demand=ShortDemand(4, clock), clock=clock, standing=standing)
    c.post_ask("W", 0.1, 8)
    close_window(c, clock)
    assert c.view("W")["waitlisted"] is True and c.view()["contracts"] == 0
    _pace(c, clock, TOPUP_AFTER_SECONDS)
    assert c.phase == "topup"
    other.end()


def test_topup_bidder_from_waitlist_holds_one_contract():
    clock = Clock()
    standing = Standing(None, clock=clock)
    other = _held_elsewhere(clock, standing, "W", 8)
    demand = ShortDemand(4, clock)
    c, _, _, _ = make_contracts(demand=demand, clock=clock, standing=standing)
    c.post_ask("W", 0.1, 8)                                      # its GPUs are held elsewhere: waitlisted
    close_window(c, clock)
    _pace(c, clock, TOPUP_AFTER_SECONDS)
    assert c.phase == "topup"
    other.end()                                                  # its GPUs free up
    assert c.post_ask("W", 0.1, 8) is None
    _pace(c, clock, TOPUP_WINDOW_SECONDS)
    assert _contract(c, "W")["slots"] == 4
    assert c.view("W")["waitlisted"] is False
    demand.slots = 8
    _pace(c, clock)
    _pace(c, clock)
    live = [k for k in c.snapshot()["contracts"] if k["hotkey"] == "W" and k["state"] != "ended"]
    assert len(live) == 1


# -- a window waits while the order refuses bids ----------------------------------------------------------------------------

class Outage:
    def __init__(self, on=False):
        self.on = on

    def __call__(self):
        return self.on


def test_the_bidding_window_waits_while_the_order_refuses_bids_and_then_runs_its_full_length():
    # An order held awaiting its audit card refuses every bid: its window must not close empty meanwhile.
    outage = Outage(True)
    c, clock, _, _ = make_contracts(bids_refused=outage)
    length = c.view()["window_ends_at"] - clock.now
    for _ in range(5):                                          # held well past the window's length
        clock.now += length
        c.tick()
        assert c.phase == "bidding"
    outage.on = False                                           # the card is up: the order admits miners
    clock.now += 1
    c.tick()
    assert c.phase == "bidding" and c.view()["window_ends_at"] == pytest.approx(clock.now - 1 + length)
    assert c.post_ask("A", 0.1, 6) is None
    clock.now += length
    c.tick()
    assert c.phase == "running" and _contract(c, "A") is not None


def test_a_window_with_no_outage_closes_on_time():
    c, clock, _, _ = make_contracts(bids_refused=Outage(False))
    ends = c.view()["window_ends_at"]
    c.post_ask("A", 0.1, 6)
    clock.now = ends + 1
    c.tick()
    assert c.phase == "running"


def test_a_topup_window_waits_while_bids_are_refused_too():
    outage = Outage(False)
    clock = Clock()
    demand = ShortDemand(10, clock)
    c, clock, _, _ = make_contracts(demand=demand, clock=clock, bids_refused=outage)
    c.post_ask("A", 0.1, 4)
    close_window(c, clock)
    _pace(c, clock, TOPUP_AFTER_SECONDS + PACE_SECONDS)         # a lasting shortfall opens a top-up
    if c.phase != "topup":
        _pace(c, clock)
    assert c.phase == "topup"
    outage.on = True
    _pace(c, clock, TOPUP_WINDOW_SECONDS + 1)
    assert c.phase == "topup"                                   # held open while we are down
    outage.on = False
    c.post_ask("B", 0.2, 6)
    _pace(c, clock, TOPUP_WINDOW_SECONDS + 1)
    # It closed once the order admitted bids again, and took B (a later shortfall may open another).
    assert _contract(c, "B") is not None and _contract(c, "B")["state"] == "active"


class Unmeasured(FakeDemand):
    """``OrderDemand`` on a card that has audited nothing yet: no measure, so no demand and no wait."""
    def __init__(self):
        super().__init__(None)


def test_an_order_with_nobody_under_contract_and_no_measure_tops_up_for_its_initial_leases():
    # The window closed with nobody; the card measures only what it audits, so the demand stays unknown.
    c, clock, _, _ = make_contracts(demand=Unmeasured())
    close_window(c, clock)
    assert c.phase == "running" and c.view()["contracts"] == 0
    _pace(c, clock)                                             # nobody since now
    assert c.phase == "running"
    _pace(c, clock, EMPTY_TOPUP_AFTER_SECONDS)
    assert c.phase == "topup"
    c.post_ask("A", 0.1, 6)
    _pace(c, clock, TOPUP_WINDOW_SECONDS + 1)
    assert _contract(c, "A") is not None and _contract(c, "A")["state"] == "active"
    # Someone under contract: no more empty top-ups.
    _pace(c, clock, EMPTY_TOPUP_AFTER_SECONDS + PACE_SECONDS)
    assert c.phase == "running"


def test_an_empty_top_up_that_takes_nobody_opens_again_later():
    c, clock, _, _ = make_contracts(demand=Unmeasured())
    close_window(c, clock)
    _pace(c, clock)
    _pace(c, clock, EMPTY_TOPUP_AFTER_SECONDS)
    assert c.phase == "topup"
    _pace(c, clock, TOPUP_WINDOW_SECONDS + 1)                   # nobody bid
    assert c.phase == "running"
    _pace(c, clock)
    assert c.phase == "running"                                 # not at once: after the empty delay again
    _pace(c, clock, EMPTY_TOPUP_AFTER_SECONDS)
    assert c.phase == "topup"
