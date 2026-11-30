"""Contracts first: a base order refuses ``contracted_elsewhere`` to a coldkey a contract still needs."""
from __future__ import annotations

from reliquary.corpus.base_order import CONTRACTED_ELSEWHERE
from reliquary.corpus.miner_standing import Standing
from reliquary.corpus.order_contracts import DISAPPEAR_SECONDS, PACE_SECONDS, SHORT_TOUCH_SECONDS
from reliquary.corpus.token_auction import Terms
from tests.unit.contract_helpers import Book, Clock, close_window, lease, make_base_order, make_contracts
from tests.unit.test_base_leases import _book


def _tick(c, clock, seconds=PACE_SECONDS):
    for _ in range(max(1, int(seconds // PACE_SECONDS))):
        clock.now += PACE_SECONDS
        c.tick()


def _take(order, book, hotkey):
    terms = order.admit(hotkey)
    if isinstance(terms, Terms):
        book.take(terms)
        order.unreserve(terms)
    return terms


def test_short_coldkey_refused_on_every_hotkey():
    clock = Clock()
    standing = Standing(None, clock=clock)
    standing.mark_short("coldkey:A", until=clock.now + 900)
    order, _, _, _ = make_base_order(clock=clock, standing=standing,
                                     coldkey_of={"a1": "A", "a2": "A", "b1": "B"}.get)
    assert order.admit("a1") == CONTRACTED_ELSEWHERE
    assert order.admit("a2") == CONTRACTED_ELSEWHERE
    assert isinstance(order.admit("b1"), Terms)
    clock.now += 901                                            # not refreshed: the mark expires
    assert isinstance(order.admit("a2"), Terms)


def test_short_mark_is_per_contract_and_shared_across_processes(tmp_path):
    clock = Clock()
    path = tmp_path / "standing.json"
    one = Standing(path, clock=clock)
    one.mark_short("coldkey:A", clock.now + 900, contract_id="j1:a1:0")
    one.mark_short("coldkey:A", clock.now + 900, contract_id="j2:a2:0")
    other = Standing(path, clock=clock)
    assert other.short("coldkey:A") and not other.short("coldkey:B")
    other.mark_short("coldkey:A", 0.0, contract_id="j1:a1:0")
    assert one.short("coldkey:A")                               # j2 still under its rate
    one.mark_short("coldkey:A", 0.0, contract_id="j2:a2:0")
    assert not other.short("coldkey:A")
    assert not other.short("coldkey:A", now=clock.now)


def test_capacity_left_after_contract_slots():
    order, clock, standing, book = make_base_order()
    standing.post_standing("a1", "hotkey:a1", "m", 0.1, 6)
    standing.post_standing("a1", "hotkey:a1", "other", 0.1, 3)  # the largest capacity counts
    standing.reserve("hotkey:a1", "m", "j:a1:0", 4, hotkey="a1")
    assert standing.declared_capacity("a1") == 6 and standing.held_by_hotkey("a1") == 4
    assert isinstance(_take(order, book, "a1"), Terms)
    assert isinstance(_take(order, book, "a1"), Terms)
    assert _take(order, book, "a1") == CONTRACTED_ELSEWHERE    # 4 reserved + 2 base = 6
    standing.release("j:a1:0")
    assert isinstance(_take(order, book, "a1"), Terms)
    # No standing offer: no capacity rule (the lease book's own per-hotkey cap applies).
    assert standing.declared_capacity("b1") is None
    standing.audited("hotkey:b1", 5_000_000, clean=True)       # not new: past the 16-slot cap
    assert all(isinstance(_take(order, book, "b1"), Terms) for _ in range(20))


def test_idle_contract_may_take_base_leases():
    clock = Clock()
    standing = Standing(None, clock=clock)
    contracts, _, _, cbook = make_contracts(slots=4, clock=clock, standing=standing)
    contracts.post_ask("A", 0.1, 4)
    close_window(contracts, clock)
    _tick(contracts, clock, 2 * PACE_SECONDS)
    order, _, _, _ = make_base_order(clock=clock, standing=standing)
    assert standing.short("hotkey:A")                           # contracted, leasing nothing
    assert order.admit("A") == CONTRACTED_ELSEWHERE
    contracts.note_progress(10, 10)                             # nothing left to lease: reservation given back
    _tick(contracts, clock, 2 * PACE_SECONDS)
    assert standing.held_by_hotkey("A") == 0 and not standing.short("hotkey:A")
    assert isinstance(order.admit("A"), Terms)


def test_check_rates_marks_and_clears_short():
    clock = Clock()
    standing = Standing(None, clock=clock)
    contracts, _, _, book = make_contracts(slots=4, clock=clock, standing=standing)
    contracts.post_ask("A", 0.1, 4)
    contracts.post_ask("B", 0.1, 4)
    close_window(contracts, clock)
    _tick(contracts, clock, 2 * PACE_SECONDS)
    assert standing.short("hotkey:A")                           # allowance 4, nothing held
    for _ in range(4):
        assert isinstance(lease(contracts, book, "A"), Terms)
    _tick(contracts, clock)
    assert not standing.short("hotkey:A")                       # back at rate: cleared at once
    book.held["A"] = 2                                          # two slots left empty: past the tolerance
    _tick(contracts, clock)
    assert not standing.short("hotkey:A")                       # one pass is a dip
    _tick(contracts, clock)
    assert standing.short("hotkey:A")
    contracts.end()
    assert not standing.short("hotkey:A") and not standing.short("hotkey:B")


def test_short_mark_expires_unless_refreshed(tmp_path):
    clock = Clock()
    standing = Standing(tmp_path / "standing.json", clock=clock)
    contracts, _, _, _ = make_contracts(slots=4, clock=clock, standing=standing)
    contracts.post_ask("A", 0.1, 4)
    close_window(contracts, clock)
    _tick(contracts, clock, 2 * PACE_SECONDS)
    assert standing.short("hotkey:A")
    # Still short much later: refreshed while it lasts (its no-show ends it at DISAPPEAR_SECONDS).
    _tick(contracts, clock, DISAPPEAR_SECONDS - 4 * PACE_SECONDS)
    assert contracts.view("A")["contract"] is not None and standing.short("hotkey:A")
    # Its process gone: nothing refreshes the mark, which expires DISAPPEAR_SECONDS after its last write.
    assert standing.short("hotkey:A", now=clock.now + DISAPPEAR_SECONDS - SHORT_TOUCH_SECONDS)
    assert not standing.short("hotkey:A", now=clock.now + DISAPPEAR_SECONDS + 1)


def test_contracted_miner_switch_drops_base_leases_free():
    clock = Clock()
    standing = Standing(None, clock=clock)
    leases, lclock, calls, free, _ = _book(free_drops=True)
    held = [leases.grant("A", free) for _ in range(3)]          # A serves the base order
    base = Book()
    order, _, _, _ = make_base_order(clock=clock, standing=standing, book=base)
    assert isinstance(order.admit("A"), Terms)
    contracts, _, _, cbook = make_contracts(slots=4, clock=clock, standing=standing)
    contracts.post_ask("A", 0.1, 4)
    close_window(contracts, clock)
    _tick(contracts, clock, 2 * PACE_SECONDS)
    assert order.admit("A") == CONTRACTED_ELSEWHERE             # its contract comes first
    for lease_ in held:                                         # it moves its GPUs over: base leases drop free
        lclock.now += 10
        assert leases.release("A", lease_.lease_id)
    assert calls == [] and not leases._unused and not leases._lapsed
    for _ in range(4):
        assert isinstance(lease(contracts, cbook, "A"), Terms)
    _tick(contracts, clock)
    assert not standing.short("hotkey:A")


def _at_rate(slots, clock, standing):
    contracts, _, _, book = make_contracts(slots=slots, clock=clock, standing=standing)
    contracts.post_ask("A", 0.1, slots)
    close_window(contracts, clock)
    for _ in range(slots):
        assert isinstance(lease(contracts, book, "A"), Terms)
    _tick(contracts, clock)
    assert not standing.short("hotkey:A")
    return contracts, book


def test_one_pass_dip_does_not_mark_short():
    clock = Clock()
    standing = Standing(None, clock=clock)
    contracts, book = _at_rate(4, clock, standing)
    book.held["A"] = 0                                          # a submit-then-lease gap, one pass long
    _tick(contracts, clock)
    assert not standing.short("hotkey:A")
    book.held["A"] = 4
    _tick(contracts, clock)
    book.held["A"] = 0                                          # not consecutive: counts afresh
    _tick(contracts, clock)
    assert not standing.short("hotkey:A")


def test_shortfall_within_tolerance_never_marks():
    clock = Clock()
    standing = Standing(None, clock=clock)
    contracts, book = _at_rate(16, clock, standing)              # 16: a new coldkey's cap
    book.held["A"] = 14                                         # 16 - max(1, ceil(1.6)) = 14: within tolerance
    _tick(contracts, clock, 5 * PACE_SECONDS)
    assert not standing.short("hotkey:A")
    book.held["A"] = 13
    _tick(contracts, clock, 2 * PACE_SECONDS)
    assert standing.short("hotkey:A")


def test_sustained_shortfall_marks_and_recovery_clears():
    clock = Clock()
    standing = Standing(None, clock=clock)
    contracts, book = _at_rate(4, clock, standing)
    book.held["A"] = 1
    _tick(contracts, clock, 2 * PACE_SECONDS)
    assert standing.short("hotkey:A")
    book.held["A"] = 3                                          # within tolerance: cleared on the first pass
    _tick(contracts, clock)
    assert not standing.short("hotkey:A")
