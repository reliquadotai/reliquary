"""Order contracts, working share: a hotkey's leases are cut to the batch it really runs.

A lease's time is ``wait + tokens / v``: on a GPU that works every lease it holds the wait is a second or two
(seen on order d903874f, 2026-12-08: 94-99 % of every hotkey's lease time was generation); a hotkey holding 32
leases for a batch of 16 makes each wait about one generation, even a short one."""
from __future__ import annotations

import itertools

import pytest

from tests.unit.contract_helpers import Clock, FakeDemand, close_window, make_contracts
from reliquary.corpus.miner_standing import NEW_COLDKEY_SLOTS, Standing
from reliquary.corpus.order_contracts import (
    PACE_SECONDS,
    WORK_DELIVERIES,
    WORK_GROW,
    Candidate,
    select,
    working_share,
)

TURN = "org/Model-9B|turn"
LENGTHS = [150, 400, 900, 1400, 2048, 300, 700, 1800, 2048, 1100]


def _samples(n, *, v=20.0, wait=1.0):
    """``n`` deliveries ``(tokens, seconds)`` of a card at ``v`` tokens/s per sequence, each waiting ``wait``."""
    return [(t, wait + t / v) for t in itertools.islice(itertools.cycle(LENGTHS), n)]


def _hoarded(n, *, v=20.0):
    """Leases held at twice the batch, served in order: each waits about one mean generation first."""
    mean_gen = sum(LENGTHS) / len(LENGTHS) / v
    return _samples(n, v=v, wait=mean_gen)


def test_an_honest_card_works_nearly_all_its_lease_time():
    assert working_share(_samples(WORK_DELIVERIES)) == pytest.approx(1.0, abs=0.05)


def test_a_slow_honest_card_too():
    assert working_share(_samples(WORK_DELIVERIES, v=6.0, wait=2.0)) > 0.95


def test_a_hoarder_at_twice_its_batch_works_half_of_it():
    assert working_share(_hoarded(WORK_DELIVERIES)) == pytest.approx(0.5, abs=0.05)


def test_no_verdict_without_enough_deliveries_or_length_spread():
    assert working_share(_samples(WORK_DELIVERIES - 1)) is None
    assert working_share([(2048, 100.0 + i % 3) for i in range(WORK_DELIVERIES)]) is None


def _contracted(*, market=TURN, slots=32, held=32):
    c, clock, standing, book = make_contracts(slots=slots, market=market, demand=FakeDemand(slots))
    c.post_ask("A", 0.1, slots)
    close_window(c, clock)
    book.held["A"] = held
    return c, clock, book


def _deliver(c, samples):
    for tokens, seconds in samples:
        c.observe_delivery("A", seconds, tokens=tokens)


def _allowance(c, clock):
    clock.now += PACE_SECONDS
    c.tick()
    return c.view("A")["contract"]["allowance"]


def test_a_hoarder_is_cut_to_the_batch_it_runs():
    c, clock, _ = _contracted()
    assert _allowance(c, clock) == 32
    _deliver(c, _hoarded(WORK_DELIVERIES))
    assert _allowance(c, clock) == 16
    assert c.view("A")["contract"]["slots"] == 32          # its contract stands; only its allowance is cut


def test_an_honest_card_keeps_its_whole_allowance():
    c, clock, _ = _contracted()
    _deliver(c, _samples(3 * WORK_DELIVERIES))
    assert _allowance(c, clock) == 32


def test_a_cut_hotkey_grows_back_while_it_works_every_lease():
    c, clock, book = _contracted()
    _deliver(c, _hoarded(WORK_DELIVERIES))
    assert _allowance(c, clock) == 16
    book.held["A"] = 16
    _deliver(c, _samples(WORK_DELIVERIES))
    assert _allowance(c, clock) == int(16 * WORK_GROW)
    _deliver(c, _samples(4 * WORK_DELIVERIES))
    assert _allowance(c, clock) == 32                      # never past its contract


def test_the_cut_holds_over_a_restart():
    c, clock, _ = _contracted()
    _deliver(c, _hoarded(WORK_DELIVERIES))
    assert _allowance(c, clock) == 16
    again, clock2, _, book2 = make_contracts(slots=32, market=TURN, demand=FakeDemand(32), clock=clock)
    again.restore(c.snapshot())
    book2.held["A"] = 16
    assert _allowance(again, clock2) == 16


def test_episodes_are_never_judged_by_their_lengths():
    c, clock, _ = _contracted(market="org/Model-9B|episode", slots=16, held=16)
    _deliver(c, _hoarded(WORK_DELIVERIES))
    assert _allowance(c, clock) == 16


def test_a_single_turn_market_has_no_operator_cap():
    standing = Standing(None, clock=Clock())
    chosen, _ = select([Candidate("A", "coldkey:X", 1e-9, 500)], 1000, standing, market=TURN, order_q=1.0,
                       audit_cost=0.0, kind="order")
    assert [k.slots for k in chosen] == [500]


def test_episodes_and_rl_keep_the_operator_cap():
    standing = Standing(None, clock=Clock())
    for market in ("org/Model-9B|episode", "rl|gsm8k"):
        chosen, _ = select([Candidate("A", "coldkey:X", 1e-9, 500)], 1000, standing, market=market, order_q=1.0,
                           audit_cost=0.0, kind="order")
        assert [k.slots for k in chosen] == [NEW_COLDKEY_SLOTS]
