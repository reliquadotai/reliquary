"""Order contracts (docs/design/2026-11-27-order-contracts-design.md): the pricing mode ``contract``.

A task opens with a sealed window: each miner posts one offer ``(price, capacity)``, unseen by the others. At its
close the offers (and the market's standing offers of miners that posted nothing) are ranked by adjusted price
(``select``); the cheapest are contracted until the task's demand is covered, the rest wait in ranked order. Every
lease pays its holder's own frozen offer. Same public calls as ``TokenAuction``.

While the task runs, ``tick`` paces the contracts on demand: orders release the dearest first and take the
waitlist when it rises; RL scales every contract and keeps every place. A lasting shortfall the waitlist cannot
cover opens a short top-up window for the missing slots only.

A miner leaves with notice (``exit``) or disappears (lapses, or a rate far under its contract). Its slots are refilled
(waitlist, then contracted miners with room, then, for orders, a top-up window) and an ``ExitClaim`` records what
replaced it; after ``REPLACEMENT_WINDOW_SECONDS`` the price gap times its volume left becomes its debt.
"""
from __future__ import annotations

import collections
import json
import logging
import math
import os
import statistics
import threading
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Callable, Literal, Mapping

from reliquary.corpus import lease_allocator as la
from reliquary.corpus.contract_demand import Demand, OrderDemand
from reliquary.corpus.miner_standing import Standing, operator_id, single_turn
from reliquary.corpus.token_auction import (
    ALLOWANCE_FULL,
    ASK_ABOVE_PRICE,
    CONTRACT_WINDOW_SECONDS,
    DELIVERIES_KEPT,
    MAX_ASK_ALPHA_PER_MTOKEN,
    MAX_CAPACITY,
    PRICING_CONTRACT,
    SAVE_SECONDS,
    TOKENS_EMA_WEIGHT,
    AuctionParams,
    Terms,
)

logger = logging.getLogger(__name__)

LEASE_FLOOR_SECONDS = 300.0
LEASE_NO_HISTORY_SECONDS = 900.0
LEASE_HISTORY_NEEDED = 8               # deliveries before the lease follows the hotkey's median
# Working share (single-turn markets): a lease's time is ``wait + tokens / v``. Over a hotkey's last WORK_DELIVERIES
# deliveries, the share of its lease time spent generating is ``sum(tokens / v) / sum(seconds)``, with ``1 / v`` the
# slope of seconds on tokens. Honest cards sit at 94-99 % (order d903874f, 2026-12-08); a hotkey holding twice its
# batch waits one generation per lease, ~50 %. Under WORK_SHARE_MIN its allowance is cut to the leases it works
# (held x share); at WORK_SHARE_GROW or more a cut one grows by WORK_GROW per verdict, up to its contract.
WORK_DELIVERIES = 30
WORK_SHARE_MIN = 0.8
WORK_SHARE_GROW = 0.9
WORK_GROW = 1.25
WORK_MIN_SPREAD = 0.2                  # lengths' coefficient of variation needed for a slope (no verdict under it)
EXIT_NOTICE_SECONDS = 600
EXIT_HORIZON_SECONDS = 7200            # RL: the volume left of a leaver is its rate over this horizon
DISAPPEAR_SECONDS = 900
DISAPPEAR_RATE = 0.5
# A hotkey under a new contract may first have to download and load the order's model: it is a no-show only past
# this (RL; an order built by ``token_auction`` follows its model's arrival delay, ``corpus.arrival``).
NO_SHOW_SECONDS = 1800.0
# An order's ranking: a coldkey that arrives late on its contracts ranks as up to this much dearer (its arrival
# share x ARRIVAL_WEIGHT); never what it is paid.
ARRIVAL_WEIGHT = 0.2
LAPSE_SHARE = 0.5                       # lapses past this share of a contract's ended leases in the window: gone
LEASE_TAIL_QUANTILE = 0.9               # a lease also covers 1.5 x this quantile of the hotkey's deliveries
LEASE_TAIL_FACTOR = 1.5
# On an order that gives its longest sample, a lease also covers that sample at the hotkey's own pace:
# LEASE_TAIL_FACTOR x (wait + longest / v), fitted on its last LEASE_FIT_DELIVERIES deliveries. Delivery times
# alone follow the order's median sample: on a long tail they force a miner to run few requests at once.
LEASE_FIT_DELIVERIES = 32
REPLACEMENT_WINDOW_SECONDS = 1800
PACE_SECONDS = 30                      # allowances move at most this often
SHORT_TOUCH_SECONDS = 300              # a short mark is written again at most this often while it lasts
SHORT_TOLERANCE = 0.10                 # a contract is short past max(1, ceil(10 %)) of its allowance unheld...
SHORT_PASSES = 2                       # ...on this many paces in a row (a submit-then-lease gap is no shortfall)
TOPUP_AFTER_SECONDS = 900
TOPUP_WINDOW_SECONDS = 120
# A running task with nobody under contract opens a top-up after this long: its demand may never be measured (a
# card measures only what it audits), and nobody works on it meanwhile.
EMPTY_TOPUP_AFTER_SECONDS = 120
TAIL_SHARE = 0.02                      # an order's last share of slots: a lapsed prompt goes to two miners at once
TAIL_RELIABILITY = 0.8                 # the reliability a twin's holder needs

# Refusals (``admit``, ``post_ask``, ``exit``).
WINDOW_OPEN = "bidding"
NOT_CONTRACTED = "not_contracted"
WINDOW_CLOSED = "window_closed"
EXITING = "exiting"
CONTRACTED = "contracted"              # a top-up bid from a hotkey that holds a contract here

Phase = Literal["bidding", "running", "topup", "ended"]
BIDDING, RUNNING, TOPUP, ENDED = "bidding", "running", "topup", "ended"
LIVE_STATES = ("active", "releasing", "exiting")


@dataclass
class Contract:
    contract_id: str
    hotkey: str
    operator: str
    price: float                        # pool share per token: the holder's own offer, frozen
    slots: int
    started_at: float
    state: str                          # active | releasing | exiting | ended
    allowance: int = 0
    exit_at: float | None = None
    delivered_tokens: float = 0.0
    delivered_value: float = 0.0
    replaces: str | None = None
    deliveries: int = 0                 # deliveries with a token count, and their lease-seconds: the slot rate
    lease_seconds: float = 0.0
    work_cap: int | None = None         # its allowance's cap from its working share (None: its slots)
    offered_slots: int | None = None    # declared capacity at its frozen price (None for older saved contracts)
    standing_offer: bool = False
    ended_by: str | None = None         # a disappearance's cause (no-show, rate, lapses), told to its miner


@dataclass
class ExitClaim:
    """What a leaver owes once its slots are refilled: ``fills`` are ``(slots, price)`` of what replaced it."""
    claim_id: str                       # the leaver's contract id
    hotkey: str
    operator: str
    own_price: float                    # pool share per token
    slots: int
    volume_left: float                  # tokens
    at: float
    announced: bool
    fills: list[tuple[int, float]]


@dataclass(frozen=True)
class Candidate:
    hotkey: str
    operator: str
    price: float                        # pool share per token
    capacity: int
    standing: bool = False              # counted from the market's standing offer, not a bid for this task


_market_locks: dict[str, threading.RLock] = {}
_market_locks_guard = threading.Lock()


def _market_lock(market: str) -> threading.RLock:
    """One lock per market in this process: a selection and the reservations it writes are one step, so two tasks
    of a market never both count the same free capacity."""
    with _market_locks_guard:
        return _market_locks.setdefault(market, threading.RLock())


def _guarded(read: Callable | None, *args, what: str):
    if read is None:
        return None
    try:
        return read(*args)
    except Exception:                   # a status read never stops a task
        logger.exception("order contracts: %s unavailable", what)
        return None


def lease_q(standing: Standing, op: str, hotkey: str, order_q: float, held_of) -> float:
    """The audit share a lease of ``op`` carries on an order."""
    return standing.q(op, order_q, held=_guarded(held_of, hotkey, what="held value"))


def adjusted_price(offer: Candidate | Contract, standing: Standing, *, order_q: float, audit_cost: float, kind: str,
                   held_of=None) -> float:
    """``(price * (2 - r) + q * audit_cost) * (1 + ARRIVAL_WEIGHT * arrival)`` on an order; ``price * (2 - r)`` on
    RL. Ranks only: a contract pays its own price."""
    if kind != "order":
        return offer.price * (2.0 - standing.reliability(offer.operator))
    q = lease_q(standing, offer.operator, offer.hotkey, order_q, held_of)
    arrival = _guarded(getattr(standing, "arrival", None), offer.operator, what="arrival")
    late = 1.0 + ARRIVAL_WEIGHT * min(1.0, max(0.0, 0.5 if arrival is None else float(arrival)))
    return (offer.price * (2.0 - standing.reliability(offer.operator)) + q * audit_cost) * late


def pace(samples) -> tuple[float, float] | None:
    """``(wait, 1 / v)`` from ``(tokens, seconds)`` deliveries: the line of seconds on tokens. None with lengths
    too alike to give a slope, or no slope."""
    tokens = [float(t) for t, _ in samples]
    seconds = [float(s) for _, s in samples]
    n = len(tokens)
    if n < 2:
        return None
    mean_t, mean_s = sum(tokens) / n, sum(seconds) / n
    var = sum((t - mean_t) ** 2 for t in tokens) / n
    if mean_t <= 0 or mean_s <= 0 or math.sqrt(var) < WORK_MIN_SPREAD * mean_t:
        return None
    slope = sum((t - mean_t) * (s - mean_s) for t, s in zip(tokens, seconds)) / n / var
    if slope <= 0:
        return None
    return max(0.0, mean_s - slope * mean_t), slope


def working_share(samples: list[tuple[float, float]]) -> float | None:
    """The share of a hotkey's lease time spent generating, from ``(tokens, seconds)`` deliveries: the slope of
    seconds on tokens is ``1 / v``, its pure generation time per token, so the share is ``sum(tokens / v) /
    sum(seconds)``. None with fewer than ``WORK_DELIVERIES`` or no ``pace``."""
    if len(samples) < WORK_DELIVERIES:
        return None
    fit = pace(samples)
    if fit is None:
        return None
    return min(1.0, fit[1] * sum(float(t) for t, _ in samples) / sum(float(s) for _, s in samples))


def select(candidates: list[Candidate], needed: int, standing: Standing, *, market: str, order_q: float,
           audit_cost: float, kind: str, held_of=None,
           incumbents: Mapping[str, Contract] | None = None) -> tuple[list[Contract], list[Candidate]]:
    """Rank by ``adjusted_price`` and contract the cheapest until ``needed`` slots
    are covered, the last one maybe in part. A hotkey's capacity is its own GPUs: it takes at most that, net of
    what it holds in other contracts on the market; a coldkey's cap is shared by its hotkeys, net of what the
    coldkey holds in other contracts and of what its other hotkeys take here. Pure: the contracts come back without id or start
    (the caller writes and reserves them); the rest is the waitlist, in ranking order. An incumbent's unused
    reservation can be assigned first within its bid without taking additional capacity from its hotkey or operator."""
    def adjusted(c: Candidate) -> float:
        return adjusted_price(c, standing, order_q=order_q, audit_cost=audit_cost, kind=kind, held_of=held_of)

    ranked = sorted(candidates, key=lambda c: (adjusted(c), c.hotkey))
    chosen: list[Contract] = []
    waitlist: list[Candidate] = []
    caps = {op: standing.cap_slots(op, market) for op in {c.operator for c in candidates}}
    cap_left = {op: math.inf if cap is None else cap - standing.held(market, op=op) for op, cap in caps.items()}
    left = max(0, int(needed))
    for cand in ranked:
        if left > 0:
            op = cand.operator
            current = (incumbents or {}).get(cand.hotkey)
            extra = max(0, min(cand.capacity - standing.held(market, hotkey=cand.hotkey), cap_left[op]))
            lease_cap = standing.lease_cap(cand.hotkey, market)
            if lease_cap is not None:                     # a recent no-show: at most its lease cap in all
                extra = min(extra, max(0, lease_cap - standing.held(market, hotkey=cand.hotkey)))
            reserved = 0
            if current is not None:
                reserved = max(0, current.slots - current.allowance)
                extra = min(extra, max(0, cand.capacity - current.slots))
                if current.work_cap is not None:
                    reserved = min(reserved, max(0, current.work_cap - current.allowance))
                    extra = min(extra, max(0, current.work_cap - current.slots))
            usable = reserved + extra
            if usable > 0:
                slots = int(min(usable, left))
                chosen.append(Contract("", cand.hotkey, cand.operator, cand.price, slots, 0.0, "active",
                                       allowance=slots, offered_slots=cand.capacity, standing_offer=cand.standing))
                cap_left[op] -= max(0, slots - reserved)
                left -= slots
                continue
        waitlist.append(cand)
    return chosen, waitlist


SHADOW_ENV = "RELIQUARY_CONTRACT_SHADOW"


def log_shadow_selection(auction, *, job_id: str, market: str, standing: Standing, coldkey_of, order_q: float,
                         audit_cost: float, kind: str = "order") -> None:
    """Log what ``select`` would contract from an auction's live offers. Changes nothing; never raises."""
    try:
        offers = auction.live_offers()
        needed = int(auction.view().get("budget") or auction.params.initial_leases)
        candidates = [Candidate(h, operator_id(h, coldkey_of), price, cap) for h, (price, cap) in offers.items()]
        contracts, waitlist = select(candidates, needed, standing, market=market, order_q=order_q,
                                     audit_cost=audit_cost, kind=kind)
        prices = [auction.params.alpha_of(c.price) for c in contracts]
        median = statistics.median(prices) if prices else 0.0
        logger.info("contract shadow job=%s contracted=%d waitlist=%d median_price=%.6g",
                    job_id, len(contracts), len(waitlist), median)
    except Exception:
        logger.exception("contract shadow failed for job %s", job_id)


def schedule_shadow(auction, *, job_id: str, delay: float, **kw) -> threading.Timer | None:
    """With ``RELIQUARY_CONTRACT_SHADOW=1``, run ``log_shadow_selection`` once after ``delay`` seconds, on a daemon
    timer. None (nothing scheduled) otherwise."""
    if os.environ.get(SHADOW_ENV) != "1":
        return None
    timer = threading.Timer(delay, log_shadow_selection, args=(auction,), kwargs={"job_id": job_id, **kw})
    timer.daemon = True
    timer.start()
    return timer


def _covering(times) -> float:
    """A lease covering these delivery times: twice their median or ``LEASE_TAIL_FACTOR`` x their
    ``LEASE_TAIL_QUANTILE`` (a slow tail), at least ``LEASE_FLOOR_SECONDS``."""
    ordered = sorted(times)
    tail = ordered[max(0, math.ceil(LEASE_TAIL_QUANTILE * len(ordered)) - 1)]
    return max(LEASE_FLOOR_SECONDS, 2.0 * statistics.median(ordered), LEASE_TAIL_FACTOR * tail)


class OrderContracts:
    def __init__(self, params: AuctionParams, *, kind: Literal["order", "rl"], job_id: str, market: str,
                 demand: Demand, standing: Standing, coldkey_of: Callable[[str], str | None] | None = None,
                 order_q: float = 1.0, audit_cost: float = 0.0, window_seconds: int = CONTRACT_WINDOW_SECONDS,
                 remaining_tokens: Callable[[], float | None] | None = None,
                 held_of: Callable[[str], float | None] | None = None,
                 holdings: Callable[[], Mapping[str, int]] | None = None,
                 outage: Callable[[], bool] | None = None, clock: Callable[[], float] = time.time,
                 mean_tokens: float = 1000.0, state_path: str | os.PathLike | None = None,
                 bids_refused: Callable[[], bool] | None = None,
                 disappear_seconds: float = DISAPPEAR_SECONDS, job_lease_seconds: float | None = None,
                 no_show_seconds: float = DISAPPEAR_SECONDS, standing_bids: bool = True,
                 max_sample_tokens: float | None = None, arrival: Callable[[], float] | None = None,
                 model: str | None = None) -> None:
        if kind not in ("order", "rl"):
            raise ValueError(f"unknown contract kind {kind!r}")
        self.params = params
        self._kind = kind
        self._job = str(job_id)
        self._market = str(market)
        self._demand = demand
        self._standing = standing
        self._coldkey_of = coldkey_of
        self._order_q = float(order_q)
        self._audit_cost = float(audit_cost)
        self._window_seconds = int(window_seconds)
        self._remaining_tokens = remaining_tokens
        self._held_of = held_of
        self._holdings = holdings
        self._outage = outage
        # True while the task refuses every bid (an order paused, or held awaiting its audit card): a window does
        # not run then (``tick``). None: bids are always taken (RL, whose trainer start is no reason to wait).
        self._bids_refused = bids_refused
        # How far back a disappearance (rate, lapses) is measured: ``DISAPPEAR_SECONDS``, or longer on a signed
        # episode order whose one episode may take hours (``token_auction``: two of its leases).
        self._window = max(float(DISAPPEAR_SECONDS), float(disappear_seconds))
        # The order's own lease (``draw_leases.lease_seconds``: a slow honest miner's longest sample). Given, a new
        # hotkey leases for it and a contract's rate and lapses are measured over two of its leases, never less
        # than the window: an order of 32k-token samples is not judged on a 15 min clock.
        self._job_lease = float(job_lease_seconds) if job_lease_seconds else None
        # The order's longest sample (tokens): given, a lease covers it at the hotkey's pace.
        self._longest = float(max_sample_tokens) if max_sample_tokens else None
        self._no_show_seconds = max(float(DISAPPEAR_SECONDS), float(no_show_seconds))
        # An order's arrival delay (``corpus.arrival``: its model's size and observed arrivals), read at each pace;
        # without it, ``no_show_seconds``. ``model``: whose observed delays an arrival adds to.
        self._arrival = arrival
        self._model = model
        self._arrival_now: float | None = None              # the delay of the last pace (not saved)
        # Whether a hotkey's standing offer on the market bids for this task. False (an order): only a miner that
        # bid on the order is contracted; a standing offer outlives the model its miner serves (2026-12-11).
        self._standing_bids = bool(standing_bids)
        self._clock = clock
        self._lock = threading.RLock()
        self._phase: str = BIDDING
        self._opened_at = float(clock())
        self._bids: dict[str, tuple[float, int]] = {}          # hotkey -> (pool share per token, capacity)
        self._contracts: list[Contract] = []
        self._waitlist: list[Candidate] = []
        self._serial = 0
        self._needed: int | None = None
        self._exits = 0
        self._aside: dict[str, float] = {}
        self._reserved: collections.Counter = collections.Counter()
        self._debt: dict[str, float] = {}
        self._deliveries: dict[str, collections.deque] = {}
        self._work: dict[str, collections.deque] = {}          # hotkey -> its last (tokens, seconds), not saved
        self._paces: dict[str, collections.deque] = {}         # hotkey -> its last (tokens, seconds), the lease's
        self._progress: tuple[int, int] | None = None
        self._paced_at = 0.0
        self._committed_at: float | None = None             # not saved: a restart counts nothing before it
        self._topup_opened_at = 0.0
        self._topup_needed = 0
        self._empty_since: float | None = None              # running with nobody under contract since (not saved)
        self._mean_tokens = float(mean_tokens)
        self._claims: list[ExitClaim] = []
        self._leaving: list[str] = []                       # claims (contract ids) whose hole awaits ``_refill``
        self._refilling: set[str] = set()                   # not saved
        self._remaining_seen: float | None = None           # the order's remaining tokens, last read
        self._first_lease: dict[str, float] = {}            # contract id -> when it first showed up
        self._arrived: set[str] = set()                     # contract ids whose arrival the standing was told
        self._woke_at: dict[str, float] = {}                # contract id -> its allowance last rose from 0 (not saved)
        self._lapses: dict[str, collections.deque] = {}      # contract id -> recent lapse times (not saved)
        self._committed_log: dict[str, collections.deque] = {}   # contract id -> (t, seconds, tokens) committed
        self._delivered_log: dict[str, collections.deque] = {}   # contract id -> (t, tokens) delivered
        self._lease_default: float | None = self._job_lease  # the longest lease asked for: the restart grace
        self._restored_at = -math.inf
        self._outage_seen_at = -math.inf                    # the last pace that saw ``outage()`` (not saved)
        self._no_slot_seen_at = -math.inf                   # the last pace with no slot left to lease (not saved)
        self._idle: set[str] = set()                        # contracts that gave their reservation back (full)
        self._short_marks: dict[str, float] = {}            # contract id -> its short mark's end, as written
        self._shorts_checked = False                        # not saved: a restart clears the marks it left
        self._short_passes: dict[str, int] = {}             # contract id -> paces in a row past the tolerance
        self._state_path = Path(state_path) if state_path is not None else None
        self._saved_at = 0.0
        self._dirty = False
        self._load()
        # A start: reservations of tasks no process runs any more go.
        _guarded(self._standing.sweep, what="reservation sweep")

    # -- TokenAuction's calls without meaning here ------------------------------

    def bind_holdings(self, holdings: Callable[[], Mapping[str, int]]) -> None:
        with self._lock:
            self._holdings = holdings

    @property
    def merit(self) -> bool:
        return False

    @property
    def measures(self) -> bool:
        return False

    def bind_merit(self, **kw) -> None:
        pass

    def note_progress(self, filled: int, total: int) -> None:
        with self._lock:
            self._progress = (int(filled), int(total))
            if self._order_full():
                self._needed = 0
                self._empty_since = None

    def _order_full(self) -> bool:
        """The last observed ledger has no slots left. Read under the contract lock."""
        return self._kind == "order" and self._progress is not None and self._progress[0] >= self._progress[1]

    def swaps(self, hotkey: str) -> bool:
        return False

    # -- the order's tail (spec section 12) ---------------------------------------

    def in_tail(self) -> bool:
        """An order whose filled slots reached ``1 - TAIL_SHARE`` of its total (at the last ``note_progress``)."""
        with self._lock:
            progress = self._progress
        if self._kind != "order" or progress is None or progress[1] <= 0:
            return False
        return progress[0] / progress[1] >= 1 - TAIL_SHARE

    def tail_pair(self, exclude: tuple[str, ...] = ()) -> tuple[str, str] | None:
        """The two fastest active contracted hotkeys (measured slot rate) of two distinct operators whose
        reliability is at least ``TAIL_RELIABILITY``, none of ``exclude``'s operators nor set aside; None without
        two."""
        now = self._clock()
        with self._lock:
            barred = {c.operator for c in self._contracts if c.hotkey in exclude}
            rows = [(c.hotkey, c.operator, self._slot_rate(c)) for c in self._contracts
                    if c.state == "active" and c.hotkey not in exclude
                    and self._aside.get(c.hotkey, -math.inf) <= now]
        barred |= {self._op(h) for h in exclude}
        reliable = [(rate, hotkey, op) for hotkey, op, rate in rows
                    if op not in barred and self._standing.reliability(op) >= TAIL_RELIABILITY]
        reliable.sort(key=lambda row: (-row[0], row[1]))
        pair: list[str] = []
        ops: set[str] = set()
        for _, hotkey, op in reliable:
            if op not in ops and hotkey not in pair:
                pair.append(hotkey)
                ops.add(op)
            if len(pair) == 2:
                return pair[0], pair[1]
        return None

    def twin_terms(self, hotkey: str) -> Terms | None:
        """A twin lease's terms: its holder's own frozen price and audit share, outside its allowance."""
        with self._lock:
            contract = self._live(hotkey)
            if contract is None:
                return None
            price, op = contract.price, contract.operator
        return Terms(price, hotkey, offer=price, q=self._lease_q(hotkey, op))

    def note_request(self, hotkey: str) -> None:
        pass

    # -- the window -------------------------------------------------------------

    @property
    def phase(self) -> Phase:
        return self._phase

    def _window_ends_at(self) -> float:
        if self._phase == TOPUP:
            return self._topup_opened_at + TOPUP_WINDOW_SECONDS
        return self._opened_at + self._window_seconds

    def tick(self) -> None:
        """The task's clock: closes a window when due, paces the contracts at most every ``PACE_SECONDS``.

        A window does not run while the task refuses every bid (``bids_refused``: an order paused, or held awaiting
        its audit card): it opens again for its full length at each tick that sees it, and runs its whole length
        once the task takes bids. Else a window could close with nobody, every bid refused, and the order wait
        for a top-up."""
        now = self._clock()
        stopped = self._phase in (BIDDING, TOPUP) and bool(_guarded(self._bids_refused, what="bids refused"))
        with self._lock:
            if self._phase == TOPUP and self._order_full():
                self._phase = RUNNING
                self._topup_needed = 0
                self._bids.clear()
                self._changed(force=True)
            if stopped and self._phase == BIDDING:
                self._opened_at = max(self._opened_at, now)
            elif stopped and self._phase == TOPUP:
                self._topup_opened_at = max(self._topup_opened_at, now)
            closing = self._phase in (BIDDING, TOPUP) and now >= self._window_ends_at()
            phase = self._phase
            bids = dict(self._bids)
            pacing = self._phase in (RUNNING, TOPUP) and now - self._paced_at >= PACE_SECONDS
        if closing and phase == BIDDING:
            self._close(now, bids)
            return
        if closing:
            self._close_topup(now, bids)
        if pacing:
            self._pace(now)
        self._settle(now)

    def _within_ceiling(self, price: float) -> bool:
        return price <= self.params.ceiling * (1 + 1e-9)

    def _op(self, hotkey: str) -> str:
        return operator_id(hotkey, self._coldkey_of)

    def _candidates(self, bids: Mapping[str, tuple[float, int]]) -> list[Candidate]:
        found = [Candidate(h, self._op(h), price, cap) for h, (price, cap) in bids.items()]
        if not self._standing_bids:
            return found
        # Standing offers are alpha per Mtoken (they span tasks of different emissions). A hotkey holding a live
        # contract on the market is busy there: its standing offer bids nowhere else (a bid for this task does).
        for hotkey, (alpha, cap) in self._standing.standing_offers(self._market).items():
            price = self.params.ask_share(alpha)
            if hotkey in bids or not 0 < price or not self._within_ceiling(price) or int(cap) < 1:
                continue
            if self._standing.held(self._market, hotkey=hotkey) > 0:
                continue
            found.append(Candidate(hotkey, self._op(hotkey), price, min(int(cap), MAX_CAPACITY), standing=True))
        return found

    def _eligible(self, rows: list[Candidate]) -> list[Candidate]:
        """The waitlist rows that may be taken now: a row from a standing offer only while that offer stands and its
        hotkey holds no contract on the market. Outside this object's lock (the standing is a file)."""
        if not any(row.standing for row in rows):
            return rows
        if not self._standing_bids:                 # a row a standing offer left in a saved waitlist
            return [row for row in rows if not row.standing]
        offers = self._standing.standing_offers(self._market)
        return [row for row in rows if not row.standing
                or (row.hotkey in offers and self._standing.held(self._market, hotkey=row.hotkey) <= 0)]

    def _read_remaining(self) -> None:
        """Keep the order's remaining tokens at hand: a leaver's volume left is priced on it under the lock."""
        if self._kind == "order":
            remaining = _guarded(self._remaining_tokens, what="remaining tokens")
            if remaining is not None:
                self._remaining_seen = float(remaining)

    def _close(self, now: float, bids: Mapping[str, tuple[float, int]]) -> None:
        """Selection and contracts. Every outside read runs before this object's lock."""
        self._read_remaining()
        needed = _guarded(self._demand.needed_slots, now, what="demand")
        needed = max(0, int(self.params.initial_leases if needed is None else needed))
        with _market_lock(self._market):
            chosen, waitlist = select(self._candidates(bids), needed, self._standing, market=self._market,
                                      order_q=self._order_q, audit_cost=self._audit_cost, kind=self._kind,
                                      held_of=self._held_of)
            with self._lock:
                if self._phase != BIDDING:
                    return                                      # another caller closed it first
                if self._order_full():
                    needed, chosen, waitlist = 0, [], []
                for contract in chosen:
                    self._write_contract(contract, now)
                self._waitlist = waitlist
                self._needed = needed
                self._phase = RUNNING
                self._paced_at = self._committed_at = now
                logger.info("contracts closed job=%s needed=%d contracted=%d slots=%d waitlist=%d", self._job,
                            needed, len(chosen), sum(c.slots for c in chosen), len(waitlist))
                self._changed(force=True)

    def _write_contract(self, contract: Contract, now: float) -> Contract:
        written = replace(contract, contract_id=f"{self._job}:{contract.hotkey}:{self._serial}", started_at=now)
        self._serial += 1
        self._standing.reserve(written.operator, self._market, written.contract_id, written.slots,
                               hotkey=written.hotkey)
        self._contracts.append(written)
        return written

    # -- pacing -----------------------------------------------------------------

    def _slot_rate(self, contract: Contract | None = None) -> float:
        """Tokens per lease-second on ``contract``'s deliveries; the task's median before it has
        ``LEASE_HISTORY_NEEDED`` (or without ``contract``), and a mean record per no-history lease before anyone
        has."""
        def measured(c: Contract) -> float | None:
            if c.deliveries < LEASE_HISTORY_NEEDED or c.lease_seconds <= 0:
                return None
            return c.delivered_tokens / c.lease_seconds

        own = None if contract is None else measured(contract)
        if own is not None:
            return own
        rates = [r for r in map(measured, self._contracts) if r is not None]
        return statistics.median(rates) if rates else self._mean_tokens / LEASE_NO_HISTORY_SECONDS

    def _free_slots(self, held: Mapping[str, int]) -> int | None:
        """An order's slots nobody fills nor holds (at the last ``note_progress``); None when unknown (RL)."""
        if self._kind != "order" or self._progress is None:
            return None
        filled, total = self._progress
        return max(0, total - filled - sum(held.values()))

    def _commit_from(self, contract: Contract) -> float | None:
        """When ``contract``'s commitment starts: one lease after its first lease (its first leases still decode),
        None before it showed up. A card loading the order's model owes nothing; it has its arrival delay."""
        first = self._first_lease.get(contract.contract_id)
        if first is None:
            return None
        return first + self._lease_rule(contract.hotkey, self._lease_default or LEASE_NO_HISTORY_SECONDS)

    def _commit(self, now: float, outage: bool, held: Mapping[str, int] | None = None) -> None:
        """Committed volume since the last call: each active contract's allowance x slot rate x dt, its allowance
        bounded by what it can lease (its held leases plus the order's free slots), from one lease after its first
        lease (``_commit_from``). Our outages count nothing."""
        since, self._committed_at = self._committed_at, now
        if outage or since is None or now <= since:
            return
        held = held or {}
        free = self._free_slots(held)
        if free is not None and free <= 0:
            self._no_slot_seen_at = now                     # nothing to lease: no-show clocks start again
        owed: dict[str, float] = collections.defaultdict(float)
        for contract in self._contracts:
            if contract.state != "active" or contract.contract_id in self._idle:
                continue                                # an idle contract gave its GPUs back: owes nothing
            begin = self._commit_from(contract)
            if begin is None or now <= begin:
                continue                                # not arrived, or its first leases still decode
            seconds = now - max(since, begin)
            slots = contract.allowance
            if free is not None:
                # Its held leases, plus a share of the free slots: one free slot is never owed twice.
                own = min(slots, held.get(contract.hotkey, 0))
                extra = min(slots - own, free)
                free -= extra
                slots = own + extra
            if slots > 0:
                tokens = slots * self._slot_rate(contract) * seconds
                owed[contract.operator] += tokens
                self._committed_log.setdefault(contract.contract_id, collections.deque()).append(
                    (now, seconds, tokens))
        for op, tokens in owed.items():
            self._standing.committed(op, tokens)

    def _plan(self, now: float, target: int, paced: list[Contract]) -> tuple[dict[str, int], int, bool]:
        """Each paced contract's allowance (by id), the slots still missing, and whether the waitlist may be taken.
        Runs outside the lock (the ranking reads ``held_of``)."""
        if self._kind == "rl":
            total = sum(c.slots for c in paced)
            scale = min(1.0, target / total) if total else 0.0
            allowances = {c.contract_id: 0 if target <= 0 else max(1, round(c.slots * scale)) for c in paced}
            return allowances, max(0, target - total), self._waited(now)
        ranked = sorted(paced, key=lambda c: (adjusted_price(c, self._standing, order_q=self._order_q,
                                                             audit_cost=self._audit_cost, kind=self._kind,
                                                             held_of=self._held_of), c.started_at, c.hotkey))
        allowances, left = {}, target
        for contract in ranked:
            cap = contract.slots if contract.work_cap is None else min(contract.slots, contract.work_cap)
            allowances[contract.contract_id] = min(cap, left)
            left -= allowances[contract.contract_id]
        return allowances, left, True

    def _waited(self, now: float) -> bool:
        """Demand has gone unmet for ``TOPUP_AFTER_SECONDS``, by the demand's own measure, or the task has run with
        nobody under contract for ``EMPTY_TOPUP_AFTER_SECONDS``."""
        if self._empty_since is not None and now - self._empty_since >= EMPTY_TOPUP_AFTER_SECONDS:
            return True
        waited = _guarded(self._demand.waiting_seconds, now, what="demand wait") or 0.0
        return waited >= TOPUP_AFTER_SECONDS

    def _live_hotkeys(self) -> set[str]:
        return {c.hotkey for c in self._contracts if c.state in LIVE_STATES}

    def _choose_fill(self, waitlist: list[Candidate], incumbents: Mapping[str, Contract],
                     missing: int) -> list[Contract]:
        """Rank the waitlist and live contracts' spare slots together. Hold the market lock."""
        candidates = self._eligible(waitlist)
        offers = self._standing.standing_offers(self._market) if any(c.standing_offer for c in incumbents.values()) else {}
        for c in incumbents.values():
            declared = c.offered_slots if c.offered_slots is not None else c.slots
            if c.standing_offer:
                offer = offers.get(c.hotkey)
                declared = (min(declared, offer[1]) if offer and self.params.ask_share(offer[0]) <= c.price
                            else c.slots)
            if c.allowance < c.slots or declared > c.slots:
                candidates.append(Candidate(c.hotkey, c.operator, c.price, declared, standing=c.standing_offer))
        chosen, _ = select(candidates, missing, self._standing, market=self._market, order_q=self._order_q,
                           audit_cost=self._audit_cost, kind=self._kind, held_of=self._held_of, incumbents=incumbents)
        return chosen

    def _take(self, chosen: list[Contract], now: float, claim: ExitClaim | None = None,
              *, incumbents: Mapping[str, Contract] | None = None) -> list[Contract]:
        """Reserve new contracts or extend the selected live contracts under both locks. Record only the slots
        added, at their price, on ``claim`` when given (a refill), else on the open holes."""
        live = {c.hotkey: c for c in self._contracts if c.state in LIVE_STATES}
        written = []
        for c in chosen:
            current, before = live.get(c.hotkey), (incumbents or {}).get(c.hotkey)
            if before is None:
                if current is None:
                    written.append(self._write_contract(c, now))
                continue
            if (current is None or current.contract_id != before.contract_id or current.state != "active"
                    or current.contract_id in self._idle):
                continue
            limit = max(current.slots, c.offered_slots or 0)
            if current.work_cap is not None:
                limit = min(limit, current.work_cap)
            added = min(c.slots, max(0, limit - current.allowance))
            if not added:
                continue
            allowance = current.allowance + added
            if allowance > current.slots:
                self._standing.reserve(current.operator, self._market, current.contract_id, allowance,
                                       hotkey=current.hotkey)
                current.slots = allowance
            if current.allowance <= 0:
                self._woke_at[current.contract_id] = now
            current.allowance = allowance
            written.append(replace(current, slots=added, allowance=added))
        taken = {c.hotkey for c in written}
        self._waitlist = [w for w in self._waitlist if w.hotkey not in taken]
        if claim is not None:
            claim.fills.extend((c.slots, c.price) for c in written)
        else:
            self._note_fills(written, now)
        return written

    def _wait(self, rows: list[Candidate]) -> None:
        """Merge ``rows`` into the waitlist by hotkey, the newer offer replacing the older; never a live hotkey."""
        live = self._live_hotkeys()
        for row in rows:
            if row.hotkey in live:
                continue
            for i, w in enumerate(self._waitlist):
                if w.hotkey == row.hotkey:
                    self._waitlist[i] = row
                    break
            else:
                self._waitlist.append(row)

    def _pace(self, now: float) -> None:
        """Commit volume, end released contracts that hold nothing, set allowances from demand, take the waitlist,
        open a top-up on a lasting shortfall. Every outside read runs before this object's lock."""
        target = _guarded(self._demand.needed_slots, now, what="demand")
        held = self._held()
        outage = bool(_guarded(self._outage, what="outage"))
        self._read_remaining()
        arrival = self.arrival_seconds()
        with self._lock:
            if self._phase not in (RUNNING, TOPUP) or now - self._paced_at < PACE_SECONDS:
                return                                          # another caller paced it first
            self._arrival_now = arrival
            self._paced_at = now
            self._commit(now, outage, held)
            self._check_rates(now, outage, held)
            self._keep_reserved(held)
            if self._order_full():
                # Keep live contracts idle while pending audits can still reopen a slot.
                self._end_released(held)
                self._changed()
                return
            nobody = not self._live_hotkeys()
            if not nobody or self._phase != RUNNING:
                self._empty_since = None
            elif self._empty_since is None:
                self._empty_since = now
            if target is None and nobody:
                # A card measures only what it audits: with nobody under contract the demand stays unknown, and the
                # task would wait for it forever. Ask for its initial leases, as the window's close does.
                target = self.params.initial_leases
            if target is None:
                self._end_released(held)
                self._changed()
                return
            target = max(0, int(target))
            self._needed = target
            paced = [replace(c) for c in self._contracts if c.state in ("active", "releasing")]
            idle = set(self._idle)
            # An exiting contract keeps its place through the notice, a leaver's until ``_refill``: only that fills it.
            leaving = set(self._leaving)
            target = max(0, target - sum(c.allowance for c in self._contracts
                                         if c.state == "exiting" or c.contract_id in leaving))
            live = self._live_hotkeys()
            waitlist = [w for w in self._waitlist if w.hotkey not in live]
        allowances, missing, take = self._plan(now, target, paced)
        with _market_lock(self._market):
            incumbents = {c.hotkey: replace(c, allowance=allowances[c.contract_id]) for c in paced
                          if c.contract_id not in idle and allowances[c.contract_id] > 0}
            chosen = self._choose_fill(waitlist, incumbents, missing) if missing > 0 and take else []
            with self._lock:
                if self._phase not in (RUNNING, TOPUP) or self._order_full():
                    return
                states = [c.state for c in self._contracts]
                released: set[str] = set()
                for contract in self._contracts:
                    if contract.contract_id in allowances and contract.state in ("active", "releasing"):
                        if contract.allowance <= 0 < allowances[contract.contract_id]:
                            self._woke_at[contract.contract_id] = now
                        contract.allowance = allowances[contract.contract_id]
                        if self._kind == "order":
                            state = "active" if contract.allowance > 0 else "releasing"
                            if state == "releasing" and contract.state == "active":
                                released.add(contract.contract_id)
                            contract.state = state
                written = self._take(chosen, now, incumbents=incumbents)
                missing -= sum(c.slots for c in written)
                # ``held`` was read before this pace: a contract released now ends at a later one.
                self._end_released(held, skip=released)
                committed = sum(c.slots for c in self._contracts if c.state == "active")
                if written:
                    logger.info("contracts took job=%s from available offers=%d slots=%d", self._job, len(written),
                                sum(c.slots for c in written))
                self._changed(force=bool(written) or states != [c.state for c in self._contracts[:len(states)]])
        note = getattr(self._demand, "note_committed", None)
        if note is not None:
            _guarded(note, committed, what="committed slots")
        if missing > 0 and self._waited(now):
            self._open_topup(now, missing)

    def _keep_reserved(self, held: Mapping[str, int]) -> None:
        """The live contracts hold their reservations (written again if lost, refreshed so no sweep drops them);
        an order with no slot left to fill (every one filled, the hotkey holding none) gives a contract's back for
        now, so its GPUs may serve another order of the market. Under this object's lock."""
        full = self._order_full()
        now = self._clock()
        for contract in list(self._contracts):
            cid, busy = contract.contract_id, held.get(contract.hotkey, 0) > 0
            if contract.state not in LIVE_STATES:
                self._idle.discard(cid)
            elif full and not busy:
                if cid not in self._idle:
                    self._idle.add(cid)
                    self._committed_log.pop(cid, None)
                    self._delivered_log.pop(cid, None)
            elif cid in self._idle and (busy or self._room(contract) >= contract.slots):
                # Back: it took a lease, or its GPUs are free again. Its no-show clock starts now.
                self._idle.discard(cid)
                self._woke_at[cid] = now
            elif cid in self._idle:
                # Its GPUs serve another task now: released without charge, back on the waitlist.
                self._idle.discard(cid)
                contract.state = "ended"
                contract.allowance = 0
                self._standing.release(cid)
                self._wait([Candidate(contract.hotkey, contract.operator, contract.price, contract.slots)])
                logger.info("contracts idle contract released job=%s hotkey=%s: busy on the market", self._job,
                            contract.hotkey[:12])
                self._dirty = True
        live = [(c.contract_id, c.operator, self._market, c.slots, c.hotkey) for c in self._contracts
                if c.state in LIVE_STATES]
        _guarded(self._standing.keep_reserved, live, set(self._idle), what="reservations")

    def _room(self, contract: Contract) -> int:
        """``contract``'s hotkey's capacity on the market (its bid, else its standing offer, else its contract) net
        of what its other contracts there hold."""
        bid = self._bids.get(contract.hotkey)
        offer = self._standing.standing_offers(self._market).get(contract.hotkey)
        capacity = max(contract.slots, 0 if bid is None else int(bid[1]), 0 if offer is None else int(offer[1]))
        return capacity - self._standing.held(self._market, hotkey=contract.hotkey)

    def _end_released(self, held: Mapping[str, int], skip: set[str] = frozenset()) -> None:
        """A released contract whose leases have all finished ends; its hotkey goes back to the waitlist."""
        for contract in self._contracts:
            if (contract.state == "releasing" and contract.contract_id not in skip
                    and held.get(contract.hotkey, 0) <= 0):
                contract.state = "ended"
                contract.allowance = 0
                self._standing.release(contract.contract_id)
                bid = self._bids.get(contract.hotkey)
                self._wait([Candidate(contract.hotkey, contract.operator, contract.price,
                                      contract.slots if bid is None else bid[1])])

    def _open_topup(self, now: float, missing: int, *, refill: bool = False) -> None:
        """Slots the waitlist could not fill have been missing for ``TOPUP_AFTER_SECONDS`` (or a leaver's slots
        nobody could refill): a short window opens for them only."""
        with self._lock:
            if self._order_full():
                return
            if refill and self._phase == TOPUP:
                self._topup_needed += missing                   # the open window takes them too
                self._changed(force=True)
                return
            if self._phase != RUNNING:
                return
            self._phase = TOPUP
            self._topup_opened_at = now
            self._topup_needed = missing
            self._bids.clear()
            logger.info("contracts top-up job=%s missing=%d", self._job, missing)
            self._changed(force=True)

    def _close_topup(self, now: float, bids: Mapping[str, tuple[float, int]]) -> None:
        """Contract the top-up bids up to the slots still missing; contracted hotkeys are never replaced."""
        target = _guarded(self._demand.needed_slots, now, what="demand")
        with self._lock:
            # Live hotkeys are never replaced; a leaver does not refill its own slots.
            barred = self._live_hotkeys() | {claim.hotkey for claim in self._claims}
            committed = sum(c.slots for c in self._contracts if c.state == "active")
            needed = self._topup_needed
        if target is not None:
            needed = min(needed, max(0, int(target) - committed))
        with _market_lock(self._market):
            candidates = [c for c in self._candidates(bids) if c.hotkey not in barred]
            chosen, waitlist = select(candidates, needed, self._standing, market=self._market,
                                      order_q=self._order_q, audit_cost=self._audit_cost, kind=self._kind,
                                      held_of=self._held_of)
            with self._lock:
                if self._phase != TOPUP:
                    return
                if self._order_full():
                    needed, chosen, waitlist = 0, [], []
                written = self._take(chosen, now)
                self._wait(waitlist)
                self._bids.clear()
                self._phase = RUNNING
                self._empty_since = None                        # an empty task waits the delay again
                logger.info("contracts top-up closed job=%s needed=%d contracted=%d slots=%d", self._job, needed,
                            len(written), sum(c.slots for c in written))
                self._changed(force=True)

    # -- leavers ----------------------------------------------------------------

    def _served(self) -> dict[str, float]:
        """Each serving (active or exiting) contract's contracted rate, tokens per second."""
        return {c.contract_id: c.slots * self._slot_rate(c) for c in self._contracts
                if c.state in ("active", "exiting")}

    def _check_rates(self, now: float, outage: bool, held: Mapping[str, int]) -> None:
        """An active contract that delivered under ``DISAPPEAR_RATE`` of its commitment over the last window
        (``DISAPPEAR_SECONDS``, longer on a signed episode order) has disappeared. Its commitment starts one lease
        after its first lease (``_commit_from``) and the window must be all commitment, so the card's start, its
        first leases, our outages (and a restart) measure nothing. A contract with an allowance that took no lease
        within its arrival delay (``arrival_seconds``) since its start, its allowance last rising from 0, our last
        outage or a restart, whichever is latest, is a no-show. A held lease or a delivery is showing up; an
        order's first one tells the standing how fast its coldkey arrived."""
        if outage:
            self._outage_seen_at = now
            return
        served = self._served()                                 # priced before anyone ends in this pass
        for contract in list(self._contracts):
            cid = contract.contract_id
            if contract.state != "active" or cid in self._idle:
                continue
            if held.get(contract.hotkey, 0) > 0:
                self._first_lease.setdefault(cid, now)
            start = max(contract.started_at, self._woke_at.get(cid, -math.inf), self._restored_at,
                        self._outage_seen_at, self._no_slot_seen_at)
            allowed = self._arrival_now if self._arrival_now is not None else self._no_show_seconds
            if cid not in self._first_lease and contract.allowance > 0 and now >= start + allowed:
                # Its reliability pays for the delay it was given: what its allowance owed over it.
                self._standing.committed(contract.operator, contract.allowance * self._slot_rate(contract) * allowed)
                self._vanish(contract, now, "no-show", served)
                continue
            if cid in self._first_lease and cid not in self._arrived:
                self._note_arrival(contract, max(0.0, self._first_lease[cid] - start), allowed)
            log = self._committed_log.get(cid)
            if not log:
                continue
            window = self._window_of(contract)
            while log and log[0][0] <= now - window:
                log.popleft()
            delivered = self._delivered_log.get(cid, collections.deque())
            while delivered and delivered[0][0] <= now - window:
                delivered.popleft()
            begin = self._commit_from(contract)
            if begin is None or now < begin:
                continue
            covered = sum(seconds for _, seconds, _ in log)
            committed = sum(tokens for _, _, tokens in log)
            if (covered >= window - PACE_SECONDS and committed > 0
                    and sum(tokens for _, tokens in delivered) < DISAPPEAR_RATE * committed):
                self._vanish(contract, now, "rate", served)
        self._mark_shorts(now, held)

    def _note_arrival(self, contract: Contract, delay: float, allowed: float) -> None:
        """An order's contract arrived ``delay`` seconds after its start, of ``allowed``: its coldkey's arrival
        share, and one of its model's observed delays. RL keeps no arrival."""
        self._arrived.add(contract.contract_id)
        self._dirty = True
        if self._kind != "order":
            return
        note = getattr(self._standing, "note_arrival", None)
        if note is not None:
            share = delay / allowed if allowed > 0 else 1.0
            _guarded(lambda: note(contract.operator, share, model=self._model, delay=delay), what="arrival")

    def arrival_seconds(self) -> float:
        """How long a contract has to take its first lease: the order's arrival delay, else ``no_show_seconds``."""
        if self._arrival is None:
            return self._no_show_seconds
        allowed = _guarded(self._arrival, what="arrival delay")
        return self._no_show_seconds if allowed is None or allowed <= 0 else float(allowed)

    def _short(self, held: Mapping[str, int]) -> set[str]:
        """The live, not idle contracts leasing fewer slots than they could (their allowance, bounded by the
        order's free slots as in ``_commit``) by more than ``SHORT_TOLERANCE``: under their contracted rate."""
        free = self._free_slots(held)
        short = set()
        for contract in self._contracts:
            if contract.state != "active" or contract.contract_id in self._idle or contract.allowance <= 0:
                continue
            own = min(contract.allowance, held.get(contract.hotkey, 0))
            extra = contract.allowance - own if free is None else min(contract.allowance - own, free)
            if free is not None:
                free -= extra
            if extra > max(1, math.ceil(SHORT_TOLERANCE * contract.allowance)):
                short.add(contract.contract_id)
        return short

    def _mark_shorts(self, now: float, held: Mapping[str, int]) -> None:
        """Contracts first: an operator under its rate on a contract is marked short in the standing (refreshed
        while it lasts, expiring ``DISAPPEAR_SECONDS`` after), so no base order leases to it; the mark goes once
        the contract is back within tolerance, idle or over. Marked after ``SHORT_PASSES`` short paces in a row."""
        below = self._short(held)
        self._short_passes = {cid: self._short_passes.get(cid, 0) + 1 for cid in below}
        short = {cid for cid, n in self._short_passes.items() if n >= SHORT_PASSES}
        for contract in self._contracts:
            cid = contract.contract_id
            if cid in short:
                if self._short_marks.get(cid, -math.inf) < now + DISAPPEAR_SECONDS - SHORT_TOUCH_SECONDS:
                    if self._mark_short(contract.operator, now + DISAPPEAR_SECONDS, cid):
                        self._short_marks[cid] = now + DISAPPEAR_SECONDS
            elif (cid in self._short_marks or not self._shorts_checked) and self._mark_short(
                    contract.operator, 0.0, cid):
                self._short_marks.pop(cid, None)
        self._shorts_checked = True

    def _mark_short(self, op: str, until: float, cid: str) -> bool:
        try:
            self._standing.mark_short(op, until, contract_id=cid)
            return True
        except Exception:                   # a standing write never stops a task
            logger.exception("order contracts: short mark of %s not written", cid)
            return False

    def _vanish(self, contract: Contract, now: float, why: str, served: Mapping[str, float] | None = None) -> None:
        """A disappearance: the contract ends at once (its held leases are left to expire) and its claim opens;
        the refill runs at the next ``_settle``."""
        if self._phase not in (RUNNING, TOPUP):
            return
        served = self._served() if served is None else served
        contract.ended_by = why
        self._end_contract(contract)
        self._open_claim(contract, False, now, served)
        logger.info("contracts disappearance job=%s hotkey=%s by=%s", self._job, contract.hotkey[:12], why)
        if why == "no-show" and self._kind == "order":
            _guarded(getattr(self._standing, "note_arrival", None), contract.operator, 1.0, what="arrival")
        if why == "no-show" and _guarded(self._standing.note_no_show, contract.hotkey, self._market, contract.slots,
                                         what="no-show count"):
            logger.info("contracts standing offer withdrawn market=%s hotkey=%s: no-shows in a row", self._market,
                        contract.hotkey[:12])

    def _end_contract(self, contract: Contract) -> None:
        contract.state = "ended"
        self._standing.release(contract.contract_id)
        for log in (self._lapses, self._committed_log, self._delivered_log, self._first_lease, self._woke_at):
            log.pop(contract.contract_id, None)
        self._arrived.discard(contract.contract_id)

    def _open_claim(self, leaver: Contract, announced: bool, at: float, served: Mapping[str, float]) -> ExitClaim:
        """The leaver's claim, priced before anything refills it. ``volume_left`` = its contracted rate x the
        remaining time: the order's remaining tokens over the contracted rate it was served at (``served``: the
        active and exiting contracts, the leaver among them, before anyone ended), or ``EXIT_HORIZON_SECONDS`` (RL,
        or remaining unknown)."""
        rate = served.get(leaver.contract_id, leaver.slots * self._slot_rate(leaver))
        if self._kind == "order" and self._remaining_seen is not None:
            total = sum(served.values()) + (0.0 if leaver.contract_id in served else rate)
            volume_left = max(0.0, self._remaining_seen) * rate / total if total > 0 else 0.0
        else:
            volume_left = rate * EXIT_HORIZON_SECONDS
        claim = ExitClaim(leaver.contract_id, leaver.hotkey, leaver.operator, leaver.price, leaver.slots,
                          volume_left, at, announced, [])
        self._claims.append(claim)
        self._leaving.append(claim.claim_id)
        if not announced:
            # A disappearance: all the committed volume left counts as not delivered.
            self._standing.committed(leaver.operator, volume_left)
        self._changed(force=True)
        return claim

    def _settle(self, now: float) -> None:
        """End announced exits whose notice is over, refill every leaver's hole, resolve claims whose replacement
        window is over. Every outside read runs before this object's lock."""
        with self._lock:
            if self._phase not in (RUNNING, TOPUP):
                return
            exits = any(c.state == "exiting" and c.exit_at is not None and c.exit_at <= now for c in self._contracts)
            due = [c for c in self._claims if now >= c.at + REPLACEMENT_WINDOW_SECONDS]
            if not exits and not self._leaving and not due:
                return
        if exits:
            self._read_remaining()
        with self._lock:
            if self._phase not in (RUNNING, TOPUP):
                return
            served = self._served()
            for contract in sorted(self._contracts, key=lambda c: c.exit_at or 0.0):
                if contract.state == "exiting" and contract.exit_at is not None and contract.exit_at <= now:
                    self._end_contract(contract)
                    self._open_claim(contract, True, contract.exit_at, served)
            leaving = [cid for cid in self._leaving if cid not in self._refilling]
            self._refilling.update(leaving)
        target = _guarded(self._demand.needed_slots, now, what="demand")
        target = None if target is None else max(0, int(target))
        for cid in leaving:
            try:
                self._refill(now, cid, target)
            finally:
                with self._lock:
                    self._refilling.discard(cid)
        if due:
            self._resolve(due, target)

    def _refill(self, now: float, cid: str, target: int | None) -> None:
        """Fill the leaver's hole at ranked prices from the waitlist and contracted miners with room, then open
        a top-up for the rest (orders only). Record each fill on the leaver's claim."""
        with self._lock:
            claim = next((c for c in self._claims if c.claim_id == cid), None)
            leaver = next((c for c in self._contracts if c.contract_id == cid), None)
            if claim is None or leaver is None or cid not in self._leaving or self._phase not in (RUNNING, TOPUP):
                if cid in self._leaving:
                    self._leaving.remove(cid)
                return
            in_use = sum(c.allowance for c in self._contracts if c.state in LIVE_STATES)
            if self._order_full():
                target = 0
            missing = claim.slots if target is None else min(claim.slots, max(0, target - in_use))
            live = self._live_hotkeys()
            waitlist = [w for w in self._waitlist if w.hotkey not in live and w.hotkey != claim.hotkey]
            incumbents = {c.hotkey: replace(c) for c in self._contracts
                          if c.state == "active" and c.contract_id not in self._idle and c.hotkey != claim.hotkey}
        with _market_lock(self._market):
            chosen = self._choose_fill(waitlist, incumbents, missing) if missing > 0 else []
            with self._lock:
                if cid not in self._leaving:
                    return                                      # the task ended meanwhile
                if self._order_full():
                    missing, chosen = 0, []
                written = self._take(chosen, now, claim, incumbents=incumbents)
                missing -= sum(c.slots for c in written)
                leaver.allowance = 0
                self._leaving.remove(cid)
                logger.info("contracts leaver job=%s hotkey=%s announced=%s slots=%d volume_left=%.0f "
                            "unfilled=%d", self._job, claim.hotkey[:12], claim.announced, claim.slots,
                            claim.volume_left, missing)
                self._changed(force=True)
        if missing > 0 and self._kind == "order":
            self._open_topup(now, missing, refill=True)

    def _note_fills(self, written: list[Contract], now: float) -> None:
        """A later take fills open holes (refilled claims' unfilled slots, oldest first) at its price, at most the
        slots those holes still miss; the rest is demand growth."""
        left = {c.contract_id: c.slots for c in written}
        for claim in self._claims:
            if now > claim.at + REPLACEMENT_WINDOW_SECONDS or claim.claim_id in self._leaving:
                continue
            unfilled = claim.slots - sum(s for s, _ in claim.fills)
            for contract in written:
                if unfilled <= 0:
                    break
                n = min(unfilled, left[contract.contract_id])
                if n > 0 and contract.hotkey != claim.hotkey:
                    claim.fills.append((n, contract.price))
                    left[contract.contract_id] -= n
                    unfilled -= n

    def _resolve(self, due: list[ExitClaim], target: int | None) -> None:
        """``debt = max(0, replacement_price - own_price) x volume_left``, capped by what the leaver held (its
        delivered value here when ``held_of`` gives nothing). Unfilled slots cost the ceiling up to the shortfall
        still open (nobody was available), 0 beyond it (demand fell)."""
        held = {c.hotkey: _guarded(self._held_of, c.hotkey, what="held value") for c in due}
        owed: list[tuple[ExitClaim, float, float]] = []
        with self._lock:
            in_use = sum(c.allowance for c in self._contracts if c.state in LIVE_STATES)
            shortfall = 0 if target is None or self._order_full() else max(0, target - in_use)
            by_id = {c.contract_id: c for c in self._contracts}
            for claim in due:
                if claim not in self._claims:
                    continue                                    # another caller resolved it
                self._claims.remove(claim)
                filled = sum(s for s, _ in claim.fills)
                dear = min(max(0, claim.slots - filled), shortfall)
                shortfall -= dear
                cost = sum(s * p for s, p in claim.fills) + dear * self.params.ceiling
                replacement = cost / claim.slots if claim.slots > 0 else 0.0
                debt = max(0.0, replacement - claim.own_price) * claim.volume_left
                cap = held[claim.hotkey]
                if cap is None:
                    contract = by_id.get(claim.claim_id)
                    cap = 0.0 if contract is None else contract.delivered_value
                debt = min(debt, max(0.0, float(cap)))
                owed.append((claim, replacement, debt))
        # The standing write takes a file lock: never under self._lock.
        waived = {id(claim) for claim, _, debt in owed
                  if debt > 0 and self._kind == "order"
                  and _guarded(self._standing.take_free_abandon, claim.operator, claim.at, claim.claim_id,
                               what="free abandon") is True}
        with self._lock:
            for claim, replacement, debt in owed:
                if id(claim) in waived:
                    logger.info("contracts claim waived job=%s hotkey=%s debt=%.3e",
                                self._job, claim.hotkey[:12], debt)
                    debt = 0.0
                elif debt > 0:
                    self._debt[claim.hotkey] = self._debt.get(claim.hotkey, 0.0) + debt
                logger.info("contracts claim resolved job=%s hotkey=%s replacement=%.3e own=%.3e debt=%.3e",
                            self._job, claim.hotkey[:12], replacement, claim.own_price, debt)
            self._changed(force=True)

    def end(self) -> None:
        """The task is over: every contract ends and its reservation is released; open exit claims are resolved
        with what filled them so far (slots left unfilled cost nothing: the demand is gone)."""
        with self._lock:
            open_claims = list(self._claims) if self._phase != ENDED else []
        if open_claims:
            self._resolve(open_claims, None)
        with self._lock:
            self._claims = []
            self._leaving = []
            for contract in self._contracts:
                if contract.state != "ended":
                    contract.state = "ended"
                    self._standing.release(contract.contract_id)
            self._mark_shorts(self._clock(), {})
            self._phase = ENDED
            self._bids.clear()
            self._waitlist = []
            self._changed(force=True)

    def exit(self, hotkey: str) -> str | None:
        """``hotkey`` leaves with notice: no new leases from now; its held ones finish. Its contract ends and its
        slots are refilled after ``EXIT_NOTICE_SECONDS``."""
        self.tick()
        with self._lock:
            contract = self._live(hotkey)
            if contract is None:
                return NOT_CONTRACTED
            if contract.state == "exiting":
                return None
            contract.state = "exiting"
            contract.exit_at = self._clock() + EXIT_NOTICE_SECONDS
            self._exits += 1
            self._changed(force=True)
            return None

    # -- offers -----------------------------------------------------------------

    def post_ask(self, hotkey: str, alpha_per_mtoken: float, capacity: int | None = None,
                 swap: bool = False) -> str | None:
        """A sealed bid for this task while its window is open; it replaces the hotkey's earlier one."""
        try:
            alpha = float(alpha_per_mtoken)
            cap = 1 if capacity is None else int(capacity)
        except (TypeError, ValueError):
            return "invalid_ask"
        if not (math.isfinite(alpha) and 0 < alpha <= MAX_ASK_ALPHA_PER_MTOKEN and 1 <= cap <= MAX_CAPACITY):
            return "invalid_ask"
        self.tick()
        price = self.params.ask_share(alpha)
        with self._lock:
            if self._phase not in (BIDDING, TOPUP) or self._order_full():
                return WINDOW_CLOSED
            if not self._within_ceiling(price):
                return ASK_ABOVE_PRICE
            if self._phase == TOPUP and self._live(hotkey) is not None:
                return CONTRACTED
            self._bids[hotkey] = (price, cap)
            self._changed(force=True)
        return None

    def ask_of(self, hotkey: str) -> float | None:
        """``hotkey``'s contract price, else its bid in the window (pool share per token), or None."""
        with self._lock:
            contract = self._live(hotkey)
            if contract is not None:
                return contract.price
            bid = self._bids.get(hotkey)
            return None if bid is None else bid[0]

    # -- leases -----------------------------------------------------------------

    def _held(self) -> Mapping[str, int]:
        return _guarded(self._holdings, what="lease holdings") or {}

    def _live(self, hotkey: str) -> Contract | None:
        for contract in reversed(self._contracts):
            if contract.hotkey == hotkey and contract.state in LIVE_STATES:
                return contract
        return None

    def _latest(self, hotkey: str) -> Contract | None:
        for contract in reversed(self._contracts):
            if contract.hotkey == hotkey:
                return contract
        return None

    def _lease_q(self, hotkey: str, op: str) -> float | None:
        if self._kind != "order":
            return None
        return lease_q(self._standing, op, hotkey, self._order_q, self._held_of)

    def admit(self, hotkey: str) -> Terms | str:
        """Reserve one lease for ``hotkey`` under its contract's allowance, at its own price. Every reservation is
        given back with ``unreserve`` once its lease is granted or not."""
        # Read before this lock: the leases call this object under their own lock (an expiry's charge).
        held = self._held()
        self.tick()
        with self._lock:
            if self._phase == BIDDING:
                return WINDOW_OPEN
            contract = self._live(hotkey)
            if contract is None:
                return NOT_CONTRACTED
            if contract.state == "exiting":
                return EXITING
            if self._aside.get(hotkey, -math.inf) > self._clock():
                return ALLOWANCE_FULL
            if held.get(hotkey, 0) + self._reserved[hotkey] >= contract.allowance:
                return ALLOWANCE_FULL
            self._reserved[hotkey] += 1
            if contract.contract_id not in self._first_lease:
                self._first_lease[contract.contract_id] = self._clock()
                self._dirty = True                              # saved with the next write
            price, op = contract.price, contract.operator
        # Read after this lock: ``held_of`` may take the ledger's.
        return Terms(price, hotkey, offer=price, q=self._lease_q(hotkey, op))

    def set_aside(self, hotkey: str, until: float) -> None:
        """``hotkey`` gets no lease until ``until`` (unix seconds)."""
        with self._lock:
            now = self._clock()
            self._aside = {h: t for h, t in self._aside.items() if t > now}
            if until > now:
                self._aside[hotkey] = float(until)

    def unreserve(self, terms: Terms) -> None:
        with self._lock:
            if self._reserved[terms.hotkey] > 0:
                self._reserved[terms.hotkey] -= 1
            if self._reserved[terms.hotkey] <= 0:
                del self._reserved[terms.hotkey]

    def lease_seconds(self, hotkey: str, default: float, held: int = 0) -> float:
        """Short leases: twice the hotkey's median delivery or ``LEASE_TAIL_FACTOR`` x its ``LEASE_TAIL_QUANTILE``
        (a slow tail), within [floor, ``default``]; until it has delivered ``LEASE_HISTORY_NEEDED`` times,
        ``LEASE_NO_HISTORY_SECONDS``. On an order that gives its longest sample, at least ``_token_lease``."""
        with self._lock:
            if float(default) > (self._lease_default or 0.0):
                self._lease_default = float(default)
                self._changed()
            return self._lease_rule(hotkey, default)

    def _lease_rule(self, hotkey: str, default: float) -> float:
        times = self._deliveries.get(hotkey)
        if not times or len(times) < LEASE_HISTORY_NEEDED:
            if self._job_lease is None:
                return min(float(default), LEASE_NO_HISTORY_SECONDS)
            # Without its own history, on an order that knows its lease: what the order's deliveries take (all
            # hotkeys), else (a new order) its own lease, the declared limit's.
            pooled = [s for d in self._deliveries.values() for s in d]
            if len(pooled) < LEASE_HISTORY_NEEDED:
                return float(default)
            return min(float(default), max(_covering(pooled), self._token_lease(hotkey)))
        return min(float(default), max(_covering(times), self._token_lease(hotkey)))

    def _token_lease(self, hotkey: str) -> float:
        """``LEASE_TAIL_FACTOR x (wait + longest / v)`` at the hotkey's pace (every hotkey's before it has
        ``LEASE_HISTORY_NEEDED`` deliveries); 0 without the order's longest sample or a pace."""
        if self._longest is None:
            return 0.0
        samples = self._paces.get(hotkey) or ()
        if len(samples) < LEASE_HISTORY_NEEDED:
            samples = [x for d in self._paces.values() for x in d]
            if len(samples) < LEASE_HISTORY_NEEDED:
                return 0.0
        fit = pace(samples)
        if fit is None:
            return 0.0
        wait, per_token = fit
        return max(LEASE_FLOOR_SECONDS, LEASE_TAIL_FACTOR * (wait + self._longest * per_token))

    def _window_of(self, contract: Contract) -> float:
        """How far back ``contract``'s rate and lapses are measured: the window, or two of its hotkey's leases on an
        order that knows its own lease."""
        if self._job_lease is None:
            return self._window
        return max(self._window, 2.0 * self._lease_rule(contract.hotkey, self._lease_default or self._job_lease))

    def observe_delivery(self, hotkey: str, seconds: float, offer: float | None = None,
                         tokens: int | None = None) -> None:
        """A lease of ``hotkey`` delivered ``seconds`` after its grant, ``tokens`` long."""
        if not math.isfinite(seconds) or seconds < 0:
            return
        held = self._held().get(hotkey, 0)
        with self._lock:
            self._deliveries.setdefault(hotkey, collections.deque(maxlen=DELIVERIES_KEPT)).append(float(seconds))
            if tokens is not None and tokens > 0:
                self._paces.setdefault(hotkey, collections.deque(maxlen=LEASE_FIT_DELIVERIES)).append(
                    (float(tokens), float(seconds)))
            contract = self._latest(hotkey)
            if contract is not None:
                if tokens is not None and tokens > 0:
                    contract.delivered_tokens += float(tokens)
                    contract.delivered_value += float(tokens) * contract.price
                    contract.deliveries += 1
                    contract.lease_seconds += float(seconds)
                    if contract.state == "active":
                        self._first_lease.setdefault(contract.contract_id, self._clock())
                        self._delivered_log.setdefault(contract.contract_id, collections.deque()).append(
                            (self._clock(), float(tokens)))
                    self._standing.delivered(contract.operator, float(tokens))
                    self._standing.showed_up(hotkey, self._market)
                    self._standing.grow_lease_cap(hotkey, self._market, held)
                    if contract.state == "active" and single_turn(self._market):
                        self._judge_work(contract, float(tokens), float(seconds), held)
                # The coldkey's cap counts its leases on the market over all its hotkeys and tasks.
                self._standing.note_busy(contract.operator, self._market, held, contract_id=contract.contract_id)
            self._changed()

    def _judge_work(self, contract: Contract, tokens: float, seconds: float, held: int) -> None:
        """Add a delivery to its hotkey's working share; every ``WORK_DELIVERIES`` a verdict: under
        ``WORK_SHARE_MIN`` its allowance is cut to the leases it works (``held x share``), at ``WORK_SHARE_GROW`` or
        more a cut one grows by ``WORK_GROW``, up to its contract. Each verdict starts a fresh sample. Under the lock."""
        samples = self._work.setdefault(contract.hotkey, collections.deque(maxlen=WORK_DELIVERIES))
        samples.append((tokens, seconds))
        if len(samples) < WORK_DELIVERIES:
            return
        share = working_share(list(samples))
        samples.clear()
        if share is None:
            return
        cap = contract.slots if contract.work_cap is None else contract.work_cap
        new = cap
        if share < WORK_SHARE_MIN:
            new = max(1, min(cap, round((held if held > 0 else cap) * share)))
        elif share >= WORK_SHARE_GROW and contract.work_cap is not None:
            new = min(contract.slots, max(cap + 1, int(cap * WORK_GROW)))
        if new == cap:
            return
        contract.work_cap = None if new >= contract.slots else new
        logger.info("contracts working share job=%s hotkey=%s share=%.2f held=%d allowance cap %d -> %d", self._job,
                    contract.hotkey[:12], share, held, cap, new)

    def lease_ended(self, hotkey: str, price: float | None, held_fraction: float) -> None:
        """A lease ended without a submission (expired: ``held_fraction`` 1; released: the share of its time held).
        Charged ``price x mean_tokens x fraction`` (the lapse penalty), except in our outages: during ``outage()``
        and within the longest lease after a restart. Two lapses or more within the window, past ``LAPSE_SHARE``
        of the contract's leases ended in it (lapsed or delivered), are a disappearance; a lapse during an exit notice counts its volume as committed and not delivered."""
        if price is None:
            return
        fraction = min(1.0, max(0.0, float(held_fraction)))
        # Called under the leases' lock: only a flag read here, the refill runs at the next tick.
        outage = bool(_guarded(self._outage, what="outage"))
        with self._lock:
            now = self._clock()
            if outage or now < self._restored_at + (self._lease_default or LEASE_NO_HISTORY_SECONDS):
                return
            owed = float(price) * self._mean_tokens * fraction
            if owed > 0:
                self._debt[hotkey] = self._debt.get(hotkey, 0.0) + owed
            contract = self._latest(hotkey)
            if contract is not None and contract.exit_at is not None:
                # Announced: a lease granted before the exit and not delivered.
                self._standing.committed(contract.operator, self._mean_tokens * fraction)
            elif contract is not None and fraction >= 1.0 and contract.state == "active":
                lapses = self._lapses.setdefault(contract.contract_id, collections.deque())
                lapses.append(now)
                window = self._window_of(contract)
                while lapses and lapses[0] < now - window:
                    lapses.popleft()
                delivered = sum(1 for t, _ in self._delivered_log.get(contract.contract_id, ())
                                if t >= now - window)
                if len(lapses) >= 2 and len(lapses) > LAPSE_SHARE * (len(lapses) + delivered):
                    self._vanish(contract, now, "lapses")
            self._changed(force=True)

    # -- submissions ------------------------------------------------------------

    def take_debit(self, hotkey: str, value: float) -> float:
        """Take up to ``value`` (pool share) of ``hotkey``'s debt against an accepted submission worth ``value``."""
        with self._lock:
            owed = self._debt.get(hotkey, 0.0)
            taken = min(owed, max(0.0, float(value)))
            if taken > 0:
                left = owed - taken
                if left > 1e-18:
                    self._debt[hotkey] = left
                else:
                    del self._debt[hotkey]
                self._changed(force=True)
            return taken

    def refund_debit(self, hotkey: str, amount: float) -> None:
        if amount > 0:
            with self._lock:
                self._debt[hotkey] = self._debt.get(hotkey, 0.0) + float(amount)
                self._changed(force=True)

    def observe_tokens(self, token_count: int) -> None:
        with self._lock:
            self._mean_tokens += TOKENS_EMA_WEIGHT * (float(token_count) - self._mean_tokens)

    # -- views ------------------------------------------------------------------

    def debt_alpha(self, hotkey: str) -> float:
        with self._lock:
            return self._debt.get(hotkey, 0.0) * self.params.miner_alpha_per_period

    def debt_by_hotkey(self) -> dict[str, float]:
        """The debts not taken yet, per hotkey, in pool share (above zero only)."""
        with self._lock:
            return {h: v for h, v in self._debt.items() if v > 0}

    def outstanding_debts_by_coldkey(self) -> dict:
        """The debts not taken from pay yet, per operator (``outstanding_debts``)."""
        return outstanding_debts(self.snapshot(), job_id=self._job, emission=self.params.miner_alpha_per_period,
                                 coldkey_of=self._coldkey_of)

    def observed_market(self) -> dict:
        """Read the last ledger and count explicit bids without advancing a window or disclosing terms."""
        with self._lock:
            result = {}
            if self._kind == "order" and self._progress is not None:
                result["filledSlots"], result["totalSlots"] = self._progress
            if self._phase in (BIDDING, TOPUP):
                result["directBids"] = len(self._bids)
                result["windowEndsAt"] = round(self._window_ends_at() * 1000)
            return result

    def contract_refusal(self, hotkey: str) -> str | None:
        """Why ``hotkey`` gets no lease whatever the demand: the window open, no contract, or leaving it."""
        with self._lock:
            if self._phase == BIDDING:
                return WINDOW_OPEN
            contract = self._live(hotkey)
            if contract is None:
                return NOT_CONTRACTED
            return EXITING if contract.state == "exiting" else None

    def view(self, hotkey: str | None = None, *, own: bool = True) -> dict:
        """The public state. Never another hotkey's offer; with ``hotkey``, its own contract, allowance and debt
        (``own``: the caller proved it is ``hotkey``), else only whether it holds a contract and its state. Once
        the task ends, the distribution of the accepted offers."""
        held = self._held()
        self.tick()
        q = None if hotkey is None or not own else self._lease_q(hotkey, self._op(hotkey))
        arrival = self.arrival_seconds()
        alpha = self.params.alpha_of
        with self._lock:
            view = {
                "pricing": PRICING_CONTRACT,
                "phase": self._phase,
                "window_ends_at": self._window_ends_at(),
                "ceiling_alpha_per_mtoken": alpha(self.params.ceiling),
                "contracts": sum(1 for c in self._contracts if c.state in LIVE_STATES),
                "waitlist": len(self._waitlist),
                "budget": self._needed,
                "leased": sum(held.values()),
                "arrival_seconds": arrival,     # a new contract's time to take its first lease, else a no-show
            }
            if self._phase == ENDED:
                prices = [alpha(c.price) for c in self._contracts]
                view["accepted_offers"] = {
                    "min": min(prices, default=None), "median": statistics.median(prices) if prices else None,
                    "max": max(prices, default=None), "count": len(prices)}
                view["exits"] = self._exits
            if hotkey is not None and not own:
                # Unsigned: anyone may ask, so nothing sealed (price, slots, debt, standing) is told.
                contract = self._live(hotkey)
                view["contract"] = None if contract is None else {"state": contract.state}
                # Why its last contract ended (no-show, rate, lapses): no sealed term, and its miner needs it.
                view["ended_by"] = None if contract is not None else getattr(self._latest(hotkey), "ended_by", None)
            elif hotkey is not None:
                contract = self._live(hotkey)
                op = self._op(hotkey)
                view.update(
                    contract=None if contract is None else {
                        "price_alpha_per_mtoken": alpha(contract.price), "slots": contract.slots,
                        "allowance": contract.allowance, "state": contract.state},
                    waitlisted=any(w.hotkey == hotkey for w in self._waitlist),
                    ended_by=None if contract is not None else getattr(self._latest(hotkey), "ended_by", None),
                    allowance=0 if contract is None else contract.allowance,
                    held=held.get(hotkey, 0),
                    debt_alpha=self._debt.get(hotkey, 0.0) * self.params.miner_alpha_per_period,
                    q=q,
                    reliability=self._standing.reliability(op),
                    price_alpha_per_mtoken=None if contract is None else alpha(contract.price))
            return view

    # -- the order's pace (``order_demand``) ------------------------------------

    def slot_rate(self) -> float:
        """Tokens per second one lease slot of this task delivers."""
        with self._lock:
            return self._slot_rate()

    def q_avg(self) -> float:
        """The live contracts' audit share, weighted by their delivered tokens (their slots before any); 1 with
        none, or on RL."""
        with self._lock:
            rows = [(c.hotkey, c.operator, c.delivered_tokens or float(c.slots))
                    for c in self._contracts if c.state in LIVE_STATES]
        total = sum(w for _, _, w in rows)
        if self._kind != "order" or total <= 0:
            return 1.0
        return sum(self._lease_q(h, op) * w for h, op, w in rows) / total

    def pace_facts(self) -> dict:
        """What this order reports to its market's pace (``MarketPace.report``), as ``TokenAuction._report``:
        its remaining tokens (from its progress), its supply (tokens per second its live contracts and waitlist can
        deliver) and its median lease time. Unsigned offers are no supply: an order open to every standing offer of
        its market held audit share for miners that never contracted (2026-12-08: an eval with no miners took most of
        a 27B card's split)."""
        q = self.q_avg()
        remaining = self.progress_tokens()
        with self._lock:
            slots = (sum(c.slots for c in self._contracts if c.state in LIVE_STATES)
                     + sum(w.capacity for w in self._waitlist))
            recent = [t for times in self._deliveries.values() for t in list(times)[-32:]]
            return {"q": q, "remaining_tokens": remaining, "supply": slots * self._slot_rate(),
                    "lag_seconds": statistics.median(recent) if recent else None}

    def capacity_facts(self) -> dict:
        """What sizes this task's audit cards (``corpus.audit_capacity``): the tokens delivered on its leases (every
        contract, ended ones included) and its filled slots at its mean record (None before any progress)."""
        with self._lock:
            produced = sum(c.delivered_tokens for c in self._contracts)
            progress = self._progress
        return {"validated_tokens": None if progress is None else progress[0] * self._mean_tokens,
                "produced_tokens": float(produced)}

    def progress_tokens(self) -> float | None:
        """The order's slots left (``note_progress``) x its mean record, None before any progress."""
        with self._lock:
            if self._progress is None:
                return None
            return max(0, self._progress[1] - self._progress[0]) * self._mean_tokens

    @property
    def mean_tokens(self) -> float:
        return self._mean_tokens

    # -- state ------------------------------------------------------------------

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "phase": self._phase,
                "opened_at": self._opened_at,
                "serial": self._serial,
                "needed": self._needed,
                "exits": self._exits,
                "bids": {h: [p, c] for h, (p, c) in self._bids.items()},
                "contracts": [asdict(c) for c in self._contracts],
                "waitlist": [[w.hotkey, w.operator, w.price, w.capacity, w.standing] for w in self._waitlist],
                "debt": dict(self._debt),
                "deliveries": {h: list(d) for h, d in self._deliveries.items()},
                "paces": {h: [list(x) for x in d] for h, d in self._paces.items()},
                "mean_tokens": self._mean_tokens,
                "topup_needed": self._topup_needed,
                "claims": [asdict(c) for c in self._claims],
                "leaving": list(self._leaving),
                "lease_default": self._lease_default,
                "first_lease": dict(self._first_lease),
                "arrived": sorted(self._arrived),
                "idle": sorted(self._idle),
            }

    def restore(self, state: Mapping) -> None:
        """A restart is our outage: a window it interrupted (bidding or top-up) reopens for its full length, and
        lapses within the longest lease after it are not charged."""
        with self._lock:
            phase = state.get("phase") or BIDDING
            self._phase = phase if phase in (BIDDING, RUNNING, TOPUP, ENDED) else BIDDING
            self._opened_at = (float(self._clock()) if self._phase == BIDDING
                               else float(state.get("opened_at") or self._clock()))
            self._serial = int(state.get("serial") or 0)
            self._topup_opened_at = float(self._clock())
            self._topup_needed = int(state.get("topup_needed") or 0)
            self._paced_at = float(self._clock())
            self._needed = None if state.get("needed") is None else int(state["needed"])
            self._exits = int(state.get("exits") or 0)
            self._bids = {str(h): (float(p), int(c)) for h, (p, c) in (state.get("bids") or {}).items()}
            known = {f.name for f in fields(Contract)}
            self._contracts = [Contract(**{k: v for k, v in row.items() if k in known})
                               for row in state.get("contracts") or []]
            self._waitlist = [Candidate(str(row[0]), str(row[1]), float(row[2]), int(row[3]),
                                        bool(row[4]) if len(row) > 4 else False)
                              for row in state.get("waitlist") or []]
            self._debt = {str(h): float(v) for h, v in (state.get("debt") or {}).items() if float(v) > 0}
            self._deliveries = {str(h): collections.deque((float(s) for s in d), maxlen=DELIVERIES_KEPT)
                                for h, d in (state.get("deliveries") or {}).items()}
            self._paces = {str(h): collections.deque(((float(t), float(s)) for t, s in d),
                                                     maxlen=LEASE_FIT_DELIVERIES)
                           for h, d in (state.get("paces") or {}).items()}
            if state.get("mean_tokens") is not None:
                self._mean_tokens = float(state["mean_tokens"])
            claim_fields = {f.name for f in fields(ExitClaim)}
            self._claims = [ExitClaim(**{**{k: v for k, v in row.items() if k in claim_fields},
                                         "fills": [(int(s), float(p)) for s, p in row.get("fills") or []]})
                            for row in state.get("claims") or []]
            self._leaving = [str(cid) for cid in state.get("leaving") or []]
            self._first_lease = {str(k): float(v) for k, v in (state.get("first_lease") or {}).items()}
            # An older state did not record arrivals: its contracts that showed up are told no second time.
            self._arrived = {str(cid) for cid in state.get("arrived") or self._first_lease}
            if state.get("lease_default") is not None:
                self._lease_default = float(state["lease_default"])
            # A restart is our outage: no lapse of a lease granted before it is charged.
            self._restored_at = float(self._clock())
            # The standing may be a fresh one (kept in memory): hold the live contracts' slots again.
            self._idle = {str(cid) for cid in state.get("idle") or []}
            for contract in self._contracts:
                if contract.state in LIVE_STATES and contract.contract_id not in self._idle:
                    self._standing.reserve(contract.operator, self._market, contract.contract_id, contract.slots,
                                           hotkey=contract.hotkey)

    def _load(self) -> None:
        if self._state_path is None or not self._state_path.exists():
            return
        try:
            self.restore(json.loads(self._state_path.read_text()))
        except Exception:
            logger.exception("order contracts: state %s unreadable; starting empty", self._state_path)

    @property
    def state_path(self) -> Path | None:
        """Where this task's state is written, if anywhere: its leases are written beside it."""
        return self._state_path

    def _changed(self, *, force: bool = False) -> None:
        self._dirty = True
        self.save(force=force)

    def save(self, *, force: bool = False) -> None:
        """Write the state to ``state_path`` (at most every ``SAVE_SECONDS`` unless forced)."""
        if self._state_path is None:
            return
        with self._lock:
            now = time.monotonic()
            if not self._dirty or (not force and now - self._saved_at < SAVE_SECONDS):
                return
            try:
                self._state_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self._state_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.snapshot()))
                os.replace(tmp, self._state_path)
                self._saved_at = now
                self._dirty = False
            except OSError:
                logger.exception("order contracts: state %s not written", self._state_path)


def outstanding_debts(state: Mapping, *, job_id: str, emission: float,
                      coldkey_of: Callable[[str], str | None] | None = None) -> dict:
    """From a contracts snapshot (or its state file's content): the debts not taken from pay yet (a balance, not a
    flow), per operator: ``{operator: {alpha, job_id, hotkeys, contracts}}``, ``contracts`` the debtor hotkeys'
    contract ids on the task."""
    contracts = [row for row in state.get("contracts") or [] if isinstance(row, Mapping)]
    out: dict[str, dict] = {}
    for hotkey, share in sorted((state.get("debt") or {}).items()):
        if float(share) <= 0:
            continue
        own = [row for row in contracts if row.get("hotkey") == hotkey]
        op = str(own[-1]["operator"]) if own and own[-1].get("operator") else operator_id(hotkey, coldkey_of)
        row = out.setdefault(op, {"alpha": 0.0, "job_id": job_id, "hotkeys": [], "contracts": []})
        row["alpha"] += float(share) * float(emission)
        row["hotkeys"].append(hotkey)
        row["contracts"].extend(str(c["contract_id"]) for c in own)
    return out


def outstanding_from_file(path: str | os.PathLike | None, *, job_id: str, emission: float,
                          coldkey_of: Callable[[str], str | None] | None = None) -> tuple[dict, float] | None:
    """Read saved contract debts and the time of the state that recorded them."""
    if path is None:
        return None
    try:
        with Path(path).open() as handle:
            state = json.load(handle)
            observed_at = os.fstat(handle.fileno()).st_mtime
    except FileNotFoundError:
        return None
    if not isinstance(state, Mapping) or not isinstance(state.get("debt"), Mapping):
        return None
    return outstanding_debts(state, job_id=job_id, emission=emission, coldkey_of=coldkey_of), observed_at


def order_demand(*, job_id: str, market: str | None,
                 audit: Callable[[], tuple[float, float | None] | None] | None,
                 backlog_records: Callable[[], int | None] | None = None,
                 own_audit: Callable[[], tuple[float, float | None] | None] | None = None,
                 clock: Callable[[], float] = time.time) -> tuple[OrderDemand, Callable[[OrderContracts], None]]:
    """An order's demand on its market's audit card, and the call that binds it to its ``OrderContracts`` once
    built. Each read reports the order to the market's ``MarketPace`` (as ``TokenAuction._report``) and caps the
    order at its share there, so ``auction`` orders on the same card keep theirs. ``backlog_records``: the
    records waiting for the audit."""
    bound: list[OrderContracts] = []
    pace = la.market_pace(market, clock) if market is not None and audit is not None else None
    if pace is not None:
        pace.bind_audit(audit)

    def backlog_tokens() -> float | None:
        records = _guarded(backlog_records, what="audit backlog")
        if records is None or not bound:
            return None
        return float(records) * bound[0].mean_tokens

    def share() -> float | None:
        if pace is None or not bound:
            return None
        facts = bound[0].pace_facts()
        now = clock()
        pace.report(job_id, q=facts["q"], remaining_tokens=facts["remaining_tokens"], deadline=None,
                    supply=facts["supply"], backlog_tokens=backlog_tokens() or 0.0,
                    unmet_at=now if demand.waiting_seconds(now) > 0 else None, lag_seconds=facts["lag_seconds"])
        return pace.target(job_id)

    # ``own_audit``: the order's own cards (its cap K x a card's capacity) size its leases; it still reports to its
    # market's pace, which merit orders on the card share by, but is not capped by its share there (2026-12-08: a 27B
    # order held to ~500 slots of ~2,000 by an eval with no miners crowding the split).
    demand = OrderDemand(audit=own_audit or audit or (lambda: None), backlog_tokens=backlog_tokens,
                         q_avg=lambda: bound[0].q_avg() if bound else 1.0,
                         slot_rate=lambda: bound[0].slot_rate() if bound else None,
                         market_share=share, clock=clock, share_caps=own_audit is None)
    return demand, bound.append
