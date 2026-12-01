"""The base order (docs/design/2026-11-29-base-task-design.md sections 6-9): pricing mode ``base``, paid nothing,
paced on the audit backlog, scarce leases shared per coldkey."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from reliquary.corpus.miner_standing import Q_MIN, Standing
from reliquary.corpus.token_auction import (
    ALLOWANCE_FULL, PRICING_BASE, PRICING_MODES, Terms, auction_params, job_auction, pricing_mode,
)
from reliquary.shared.task_registry import (
    MECHANISM_CORPUS_GENERATION, MECHANISM_RL_DISCOVERED_PRICE, RegistryError, TaskEntry, _validate_pricing,
    validate_entry,
)
from reliquary.corpus.base_order import CONTRACTED_ELSEWHERE
from tests.unit.contract_helpers import Book, Clock, make_base_order


def _base_entry(**params):
    base = {"start": 0.0, "decay": 0.98, "rounds_per_step": 1000, "deadband": 0.80, "snap": 1.20, "floor": 0.0,
            "cap": 0.0, "median_rounds": 4800, "last_good_fills": 50, "settlement": "period-ema-v1",
            "pricing": "base"}
    base.update(params)
    return TaskEntry(task_id="order-base", profile_id="corpus-v1", profile_sha256="a" * 64,
                     mechanism=MECHANISM_CORPUS_GENERATION, params=base, status="active", retired_at=None,
                     job_id="order-base-v1")


# -- the registry --------------------------------------------------------------


def test_registry_accepts_a_base_task():
    assert PRICING_BASE == "base" and PRICING_BASE in PRICING_MODES
    validate_entry(_base_entry())
    validate_entry(_base_entry(auction_initial_leases=32, auction_backlog_low=100, auction_backlog_high=1000))


def test_registry_refuses_base_with_cap_or_price():
    from reliquary.validator.corpus_periods import price_params

    with pytest.raises(RegistryError, match="cap 0"):
        validate_entry(_base_entry(cap=0.05, floor=0.05, start=0.05))
    with pytest.raises(RegistryError):
        validate_entry(_base_entry(**price_params(1.0, 100.0, 1.0)))
    with pytest.raises(RegistryError):
        validate_entry(_base_entry(contract_window_seconds=60))
    with pytest.raises(RegistryError):
        validate_entry(_base_entry(auction_backlog_low=10, auction_backlog_high=10))


def test_registry_refuses_base_on_the_collector_rail():
    # A base order pays nothing: the collector has nothing to pay. The native rail stays allowed.
    validate_entry(_base_entry(payout_rail="native"))
    with pytest.raises(RegistryError, match="collector"):
        validate_entry(_base_entry(payout_rail="collector", payout_rail_from=23_817))


def test_registry_refuses_base_on_rl():
    entry = replace(_base_entry(), mechanism=MECHANISM_RL_DISCOVERED_PRICE, job_id=None)
    with pytest.raises(RegistryError, match="corpus"):
        _validate_pricing(entry)


def test_base_declares_no_price_and_builds_a_base_order():
    from reliquary.corpus.base_order import BaseOrder

    params = {"pricing": "base", "auction_initial_leases": 32}
    assert pricing_mode(params) == PRICING_BASE
    assert auction_params(params) is None
    job = SimpleNamespace(job_id="order-base-v1", checkpoint_repo="org/Teacher", episode=None)
    order = job_auction(params, backlog=lambda: 0, job=job, coldkey_of=lambda h: "BASE-T1-COLD", order_q=Q_MIN)
    assert isinstance(order, BaseOrder)
    view = order.view()
    assert view["pricing"] == "base" and view["target_leases"] == 32 and view["live_leases"] == 0
    terms = order.admit("hk")
    assert isinstance(terms, Terms) and terms.price == 0.0 and terms.q == 1.0


def test_a_bad_base_declaration_is_not_run():
    assert job_auction({"pricing": "base", "auction_initial_leases": 1}) is None


# -- terms ---------------------------------------------------------------------


def test_base_admit_pays_nothing_and_carries_q():
    order, _, standing, _ = make_base_order(order_q=Q_MIN, coldkey_of={"hk-old": "OLD"}.get)
    terms = order.admit("hk-new")
    assert terms.price == 0.0 and terms.q == 1.0            # new coldkey: full audit
    order.unreserve(terms)
    standing.audited("coldkey:OLD", 500_000_000, clean=True)
    assert order.admit("hk-old").q == pytest.approx(Q_MIN, abs=1e-3)


def test_base_is_free_and_writes_no_standing(monkeypatch):
    order, _, standing, book = make_base_order()
    touched = []
    for name in ("committed", "delivered", "note_busy", "reserve", "release", "showed_up"):
        monkeypatch.setattr(standing, name, lambda *a, _n=name, **k: touched.append(_n))
    terms = order.admit("hk")
    book.take(terms)
    order.unreserve(terms)
    assert order.lease_seconds("hk", 1938.4, held=1) == 1938.4
    order.observe_tokens(900)
    order.observe_delivery("hk", 120.0, offer=0.0, tokens=900)
    order.lease_ended("hk", 0.0, 1.0)
    assert order.take_debit("hk", 1.0) == 0.0
    order.refund_debit("hk", 1.0)
    assert order.debt_alpha("hk") == 0.0
    assert order.post_ask("hk", 0.1, 4) == "not_priced_by_auction"
    assert order.merit is False and order.measures is True and order.swaps("hk") is False
    order.bind_merit(audit=lambda: None, q=lambda: 1.0)
    assert order.params.alpha_of(terms.price) == 0.0
    assert touched == []


# -- pacing --------------------------------------------------------------------


def test_base_paces_on_audit_backlog():
    backlog = [0]
    order, clock, _, _ = make_base_order(backlog=lambda: backlog[0], initial_leases=32, backlog_low=100,
                                         backlog_high=1000)
    assert order.view()["target_leases"] == 32
    backlog[0] = 5000
    clock.now += 300
    order.tick()
    assert order.view()["target_leases"] == 29             # over high: -round(10 %), once per 5 min
    clock.now += 299
    order.tick()
    assert order.view()["target_leases"] == 29
    backlog[0] = 1050                                      # within the dead band over high: held
    clock.now += 600
    order.tick()
    assert order.view()["target_leases"] == 29


def test_base_steps_down_by_one_at_small_targets_to_the_floor():
    order, clock, _, _ = make_base_order(backlog=lambda: 5000, initial_leases=5, backlog_low=100,
                                         backlog_high=1000)
    seen = []
    for _ in range(6):
        order.tick()
        seen.append(order.view()["target_leases"])
        clock.now += 300
    assert seen == [4, 3, 2, 1, 1, 1]                      # never stalls, never under one lease per coldkey


def test_base_grows_only_under_low_with_its_target_reached():
    backlog = [0]
    order, clock, _, book = make_base_order(backlog=lambda: backlog[0], initial_leases=4, backlog_low=100,
                                            backlog_high=1000)
    clock.now += 300
    order.tick()
    assert order.view()["target_leases"] == 4              # nobody wants more: no growth
    book.held = {"a": 4}
    terms = order.admit("b")                               # the target is reached: +1 at least, at once
    assert not isinstance(terms, str) and order.view()["target_leases"] == 5
    book.take(terms)
    order.unreserve(terms)
    assert order.admit("c") == ALLOWANCE_FULL
    clock.now += 299
    order.tick()
    assert order.view()["target_leases"] == 5              # once per 5 min
    clock.now += 1
    order.tick()
    assert order.view()["target_leases"] == 6
    backlog[0] = 95                                        # under low, within its dead band: held
    clock.now += 300
    order.tick()
    assert order.view()["target_leases"] == 6


def test_base_falls_to_one_lease_per_coldkey_without_an_audit_card():
    backlog = [0]
    order, clock, _, book = make_base_order(backlog=lambda: backlog[0], initial_leases=32,
                                            coldkey_of={"a1": "A", "a2": "A", "b1": "B"}.get)
    book.held = {"a1": 3, "a2": 2, "b1": 1}
    backlog[0] = None
    order.tick()
    view = order.view()
    assert view["target_leases"] == 2 and view["backlog"] is None
    assert order.admit("b1") == ALLOWANCE_FULL


# -- sharing -------------------------------------------------------------------


def test_base_shares_scarce_leases_per_coldkey():
    # The audit queue between its marks: the target holds.
    order, _, _, book = make_base_order(initial_leases=4, backlog=lambda: 10,
                                        coldkey_of={"a1": "A", "a2": "A", "b1": "B"}.get)
    book.held = {"a1": 3, "b1": 1}
    assert order.admit("a2") == ALLOWANCE_FULL             # the target is reached: leases are scarce
    book.held = {"a1": 2, "b1": 1}
    assert isinstance(order.admit("a2"), str)             # coldkey A already holds half
    assert not isinstance(order.admit("b1"), str)


def test_base_is_first_come_while_leases_are_plenty():
    order, _, _, book = make_base_order(initial_leases=4, backlog=lambda: 10,
                                        coldkey_of={"a1": "A", "a2": "A", "b1": "B"}.get)
    book.held = {"a1": 2, "b1": 1}
    assert not isinstance(order.admit("a2"), str)


def test_a_new_coldkey_holds_at_most_16_base_slots_over_its_hotkeys():
    from reliquary.corpus.miner_standing import NEW_COLDKEY_SLOTS, Q_T0

    order, _, standing, book = make_base_order(coldkey_of={"a1": "A", "a2": "A", "b1": "B"}.get)
    assert NEW_COLDKEY_SLOTS == 16
    for i in range(10):
        terms = order.admit("a1")
        book.take(terms)
        order.unreserve(terms)
    pending = [order.admit("a2") for _ in range(6)]       # reservations count too
    assert all(isinstance(t, Terms) for t in pending)
    assert order.admit("a1") == ALLOWANCE_FULL and order.admit("a2") == ALLOWANCE_FULL
    assert isinstance(order.admit("b1"), Terms)            # another coldkey is not held back
    standing.audited("coldkey:A", Q_T0, clean=True)         # no longer new: the cap lifts
    assert isinstance(order.admit("a2"), Terms)


def test_a_coldkey_refused_contracted_elsewhere_is_not_active():
    order, clock, standing, book = make_base_order(initial_leases=4, backlog_low=0, backlog=lambda: 10,
                                                   coldkey_of={"a1": "A", "b1": "B"}.get)
    standing.mark_short("coldkey:A", clock.now + 900)
    book.held = {"b1": 4}
    assert order.admit("b1") == ALLOWANCE_FULL             # the target is reached: leases are scarce
    assert order.admit("a1") == CONTRACTED_ELSEWHERE
    book.held = {"b1": 3}
    assert isinstance(order.admit("b1"), Terms)            # B is the only active coldkey: the whole target


def test_base_set_aside_and_end_refuse():
    order, clock, _, _ = make_base_order()
    order.set_aside("hk", clock.now + 60)
    assert order.admit("hk") == ALLOWANCE_FULL
    clock.now += 61
    terms = order.admit("hk")
    assert not isinstance(terms, str)
    order.unreserve(terms)
    order.end()
    assert order.admit("hk") == "ended" and order.view()["ended"] is True


def test_base_view_says_ended_once_every_slot_is_filled():
    order, _, _, _ = make_base_order()
    order.note_progress(9, 10)
    assert order.view()["ended"] is False
    order.note_progress(10, 10)
    assert order.view()["ended"] is True


# -- state ---------------------------------------------------------------------


def test_base_end_and_restore_round_trip(tmp_path):
    path = tmp_path / "order-base.json"
    backlog = [5000]
    clock = Clock()
    standing = Standing(None, clock=clock)
    order, _, _, _ = make_base_order(clock=clock, standing=standing, backlog=lambda: backlog[0],
                                     initial_leases=32, backlog_low=100, backlog_high=1000, state_path=path)
    assert order.state_path == path
    clock.now += 300
    order.tick()
    order.observe_tokens(2000)
    order.save(force=True)
    again, _, _, _ = make_base_order(clock=clock, standing=standing, book=Book(), backlog=lambda: backlog[0],
                                     initial_leases=32, backlog_low=100, backlog_high=1000, state_path=path)
    assert again.snapshot() == order.snapshot() and again.snapshot()["target"] == 29
    assert again.view()["target_leases"] == 26             # a restart steers again at once on the backlog
    order.end()
    ended, _, _, _ = make_base_order(clock=clock, standing=standing, state_path=path)
    assert ended.admit("hk") == "ended"


def test_the_corpus_validator_refuses_base_pricing():
    from reliquary.validator.corpus_validator import refuse_contract_pricing

    with pytest.raises(ValueError, match="order control"):
        refuse_contract_pricing({"pricing": "base"})


# -- the CLI and the admin -----------------------------------------------------


def test_the_cli_sets_base_pricing_at_cap_zero(monkeypatch):
    from typer.testing import CliRunner

    from reliquary.cli.main import app
    from reliquary.infrastructure import task_registry_store as store

    calls = []

    async def _set(task_id, cap, *, floor=None, **kwargs):
        calls.append((task_id, cap, kwargs.get("pricing")))

    monkeypatch.setattr(store, "set_task_cap", _set)
    run = CliRunner().invoke
    ok = run(app, ["tasks", "set-cap", "--task-id", "order-base", "--pricing", "base",
                   "--auction-initial-leases", "32"])
    assert ok.exit_code == 0, ok.output
    assert calls == [("order-base", 0.0, {"pricing": "base", "auction_initial_leases": 32})]
    for extra in (["--cap", "0.05"], ["--max-price-alpha-per-mtoken", "1.0"],
                  ["--contract-window-seconds", "60"]):
        refused = run(app, ["tasks", "set-cap", "--task-id", "order-base", "--pricing", "base", *extra])
        assert refused.exit_code == 1, refused.output
    assert len(calls) == 1


def test_base_order_calls_run_off_the_event_loop():
    import asyncio
    import threading

    from reliquary.validator.corpus_service import _blocks, _off_loop

    order, _, _, _ = make_base_order()
    threads = []
    view = order.view

    def spy(*args, **kwargs):
        threads.append(threading.current_thread())
        return view(*args, **kwargs)

    order.view = spy
    answer = asyncio.run(_off_loop(order, order.view, "hk"))
    assert answer["pricing"] == "base" and threads and threads[0] is not threading.main_thread()
    assert _blocks(order) and not _blocks(None)
