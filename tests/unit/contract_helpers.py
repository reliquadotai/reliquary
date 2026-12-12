"""Shared fixtures for the order contracts tests: a clock, a fixed demand, and a contracts object on one market."""
from __future__ import annotations

from reliquary.corpus.miner_standing import Standing
from reliquary.corpus.order_contracts import OrderContracts
from reliquary.corpus.token_auction import AuctionParams

EMISSION = 100.0                     # miner alpha per period


class Clock:
    def __init__(self, now=6000.0):
        self.now = now

    def __call__(self):
        return self.now


class FakeDemand:
    def __init__(self, slots, waiting=0):
        self.slots = slots
        self.waiting = waiting

    def needed_slots(self, now):
        return self.slots

    def waiting_seconds(self, now):
        return self.waiting


class Book:
    """Live leases per hotkey, as ``DrawLeases.counts`` reports them."""

    def __init__(self):
        self.held = {}

    def __call__(self):
        return dict(self.held)

    def take(self, terms):
        self.held[terms.hotkey] = self.held.get(terms.hotkey, 0) + 1


def share(alpha_per_mtoken):
    """Alpha per Mtoken as a pool share per token, at ``EMISSION``."""
    return alpha_per_mtoken / 1e6 / EMISSION


def make_contracts(*, ceiling_alpha=0.5, slots=10, demand=None, clock=None, standing=None, book=None,
                   kind="order", job_id="job", market="m", **kw):
    """``(contracts, clock, standing, book)``: an ``OrderContracts`` whose window just opened."""
    clock = clock or Clock()
    standing = standing if standing is not None else Standing(None, clock=clock)
    book = book or Book()
    params = AuctionParams(ceiling=share(ceiling_alpha), miner_alpha_per_period=EMISSION)
    contracts = OrderContracts(params, kind=kind, job_id=job_id, market=market,
                               demand=demand if demand is not None else FakeDemand(slots),
                               standing=standing, holdings=book, clock=clock, **kw)
    return contracts, clock, standing, book


def close_window(contracts, clock):
    """Move past the window and let the close run."""
    clock.now = contracts.view()["window_ends_at"] + 1
    contracts.tick()


def lease(contracts, book, hotkey):
    """A lease as the route grants it: reserve, count as held, give the reservation back."""
    terms = contracts.admit(hotkey)
    if not isinstance(terms, str):
        book.take(terms)
        contracts.unreserve(terms)
    return terms


def settle(contracts, clock, *hotkeys):
    """``hotkeys`` took their first lease one no-history lease ago: their commitment counts from now."""
    from reliquary.corpus.order_contracts import LEASE_NO_HISTORY_SECONDS

    for hotkey in hotkeys:
        contract = contracts._live(hotkey)
        contracts._first_lease[contract.contract_id] = clock.now - LEASE_NO_HISTORY_SECONDS


def make_base_order(*, clock=None, standing=None, book=None, backlog=None, coldkey_of=None, order_q=1.0,
                    initial_leases=64, backlog_low=8, backlog_high=32, **kw):
    """``(order, clock, standing, book)``: a ``BaseOrder`` on a fresh in-memory standing."""
    from reliquary.corpus.base_order import BaseOrder, BaseParams

    clock = clock or Clock()
    standing = standing if standing is not None else Standing(None, clock=clock)
    book = book or Book()
    params = BaseParams(initial_leases=initial_leases, backlog_low=backlog_low, backlog_high=backlog_high)
    order = BaseOrder(params, standing=standing, coldkey_of=coldkey_of, order_q=order_q,
                      backlog=backlog if backlog is not None else (lambda: 0), holdings=book, clock=clock, **kw)
    return order, clock, standing, book
