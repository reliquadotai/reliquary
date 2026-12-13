"""The base order (docs/design/2026-11-29-base-task-design.md sections 6-9): the pricing mode ``base``.

A permanent order at no price: its tokens are paid only through the fixed share of the emission. Same public calls
as ``TokenAuction``:

* **Terms.** Every lease pays 0 and carries its coldkey's audit share (``lease_q``: 1 for a new coldkey, falling
  towards ``Q_MIN`` as its clean audited tokens grow).
* **Pacing.** The leases out at once (the target) follow the audit queue (``backlog``): over ``backlog_high`` it
  shrinks, under ``backlog_low`` with the target reached it grows, at most one 10 % step per ``STEP_SECONDS``, with
  a ``DEAD_BAND`` around both marks. No audit card reachable (``backlog`` None): one lease per active coldkey.
* **Sharing.** While the target is reached (recently), each active coldkey holds at most
  ``ceil(target / active coldkeys)``; within a coldkey, first come.
* **Contracts first.** No lease to a coldkey a contract marks short (``Standing.short``), nor to a hotkey whose
  contracts' reserved slots plus base leases reach its largest standing capacity: ``contracted_elsewhere``.
* **New coldkeys.** Under ``Q_T0`` clean audited tokens (audited at q near 1), a coldkey holds at most
  ``NEW_COLDKEY_SLOTS`` base leases and reservations over all its hotkeys.
* **Nothing committed.** No debt, no lapse charge, and no write to the standing (reliability, capacity and
  reservations are for contracts): only the auditor feeds the clean tokens behind q.
"""
from __future__ import annotations

import collections
import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from reliquary.corpus.contract_demand import DEAD_BAND, STEP_FRACTION, STEP_SECONDS
from reliquary.corpus.miner_standing import NEW_COLDKEY_SLOTS, Q_T0, Standing, operator_id
from reliquary.corpus.order_contracts import lease_q
from reliquary.corpus.token_auction import (
    ACTIVE_SECONDS,
    ALLOWANCE_FULL,
    BACKLOG_HIGH_PARAM,
    BACKLOG_LOW_PARAM,
    DEFAULT_BACKLOG_HIGH,
    DEFAULT_BACKLOG_LOW,
    DEFAULT_INITIAL_LEASES,
    INITIAL_LEASES_PARAM,
    MAX_BACKLOG,
    MAX_LEASES,
    MIN_LEASES,
    PRICING_BASE,
    SAVE_SECONDS,
    TOKENS_EMA_WEIGHT,
    Terms,
    _whole,
    pricing_mode,
)

logger = logging.getLogger(__name__)

ENDED = "ended"
NOT_PRICED = "not_priced_by_auction"
CONTRACTED_ELSEWHERE = "contracted_elsewhere"   # a contract still needs this coldkey's GPUs
# A base task always samples at its leases' q (ruling R11): the registry fills these in when absent.
BASE_AUDIT_Q = 0.02                                 # Q_MIN: the floor under every lease's q
BASE_AUDIT_HOLD_SECONDS = 1800.0


@dataclass(frozen=True, slots=True)
class BaseParams:
    initial_leases: int = DEFAULT_INITIAL_LEASES
    backlog_low: int = DEFAULT_BACKLOG_LOW
    backlog_high: int = DEFAULT_BACKLOG_HIGH

    def alpha_of(self, share: float) -> float:
        """A base lease's price in alpha per million tokens: always 0."""
        return 0.0


def base_params(params: Mapping | None) -> BaseParams | None:
    """The pacing of a base job's registry params; None for any other pricing. ``ValueError`` on bad settings."""
    if pricing_mode(params) != PRICING_BASE:
        return None
    initial = _whole(params, INITIAL_LEASES_PARAM, DEFAULT_INITIAL_LEASES, MIN_LEASES, MAX_LEASES)
    low = _whole(params, BACKLOG_LOW_PARAM, DEFAULT_BACKLOG_LOW, 0, MAX_BACKLOG)
    high = _whole(params, BACKLOG_HIGH_PARAM, DEFAULT_BACKLOG_HIGH, 1, MAX_BACKLOG)
    if high <= low:
        raise ValueError(f"{BACKLOG_HIGH_PARAM} must be above {BACKLOG_LOW_PARAM}")
    return BaseParams(initial_leases=initial, backlog_low=low, backlog_high=high)


class BaseOrder:
    def __init__(self, params: BaseParams, *, standing: Standing,
                 coldkey_of: Callable[[str], str | None] | None = None, order_q: float = 1.0,
                 backlog: Callable[[], int | None] | None = None,
                 holdings: Callable[[], Mapping[str, int]] | None = None,
                 clock: Callable[[], float] = time.time, mean_tokens: float = 1000.0,
                 state_path: str | os.PathLike | None = None) -> None:
        self.params = params
        self._standing = standing
        self._coldkey_of = coldkey_of
        self._order_q = float(order_q)
        self._backlog = backlog
        self._holdings = holdings
        self._clock = clock
        self._lock = threading.RLock()
        self._target = int(params.initial_leases)
        self._moved_at = -math.inf                      # not saved: a restart steers at once
        self._last_backlog: int | None = None
        self._full_at = -math.inf                       # the last admit that found the target reached
        self._seen: dict[str, float] = {}               # hotkey -> last lease request
        self._aside: dict[str, float] = {}
        self._reserved: collections.Counter = collections.Counter()
        self._progress: tuple[int, int] | None = None
        self._mean_tokens = float(mean_tokens)
        self._ended = False
        self._state_path = Path(state_path) if state_path is not None else None
        self._saved_at = 0.0
        self._dirty = False
        self._load()

    # -- TokenAuction's calls without meaning here ------------------------------

    def bind_holdings(self, holdings: Callable[[], Mapping[str, int]]) -> None:
        with self._lock:
            self._holdings = holdings

    @property
    def merit(self) -> bool:
        return False

    @property
    def measures(self) -> bool:
        return True

    def bind_merit(self, **kw) -> None:
        pass

    def note_progress(self, filled: int, total: int) -> None:
        with self._lock:
            self._progress = (int(filled), int(total))

    def observed_market(self) -> dict:
        """The last ledger totals seen by the lease route, including reopened slots."""
        with self._lock:
            if self._progress is None:
                return {}
            filled, total = self._progress
            return {"filledSlots": filled, "totalSlots": total}

    def note_request(self, hotkey: str) -> None:
        with self._lock:
            now = self._clock()
            self._seen = {h: t for h, t in self._seen.items() if now - t <= ACTIVE_SECONDS}
            self._seen[hotkey] = now

    def swaps(self, hotkey: str) -> bool:
        return False

    def post_ask(self, hotkey: str, alpha_per_mtoken: float, capacity: int | None = None,
                 swap: bool = False) -> str | None:
        return NOT_PRICED

    def ask_of(self, hotkey: str) -> float | None:
        return None

    # -- pacing -----------------------------------------------------------------

    def _held(self) -> Mapping[str, int]:
        if self._holdings is None:
            return {}
        try:
            return self._holdings()
        except Exception:                     # a status read never stops leasing
            logger.exception("base order: lease holdings unavailable")
            return {}

    def _read_backlog(self) -> tuple[bool, int | None]:
        """``(read, backlog)``: read False when the read failed (the target is kept)."""
        if self._backlog is None:
            return True, None
        try:
            value = self._backlog()
        except Exception:                     # a status read never stops leasing
            logger.exception("base order: audit backlog unavailable")
            return False, None
        return True, None if value is None else int(value)

    def _ops(self, hotkeys) -> dict[str, str]:
        # Read outside this object's lock: the coldkey read may block.
        return {h: operator_id(h, self._coldkey_of) for h in hotkeys}

    def _active(self, now: float, held: Mapping[str, int], ops: Mapping[str, str]) -> set[str]:
        """The coldkeys holding a base lease or asking for one lately."""
        recent = {h for h, t in self._seen.items() if now - t <= ACTIVE_SECONDS}
        return {ops[h] for h in (*(h for h, n in held.items() if n > 0), *recent) if h in ops}

    def _steer(self, now: float, backlog: tuple[bool, int | None], live: int, floor: int) -> None:
        read, value = backlog
        if not read:
            return
        self._last_backlog = value
        before = self._target
        if value is None:
            # No audit card reachable: the floor at once, its records wait.
            self._target = floor
        elif now - self._moved_at >= STEP_SECONDS:
            if value > self.params.backlog_high * (1 + DEAD_BAND):
                self._target = max(floor, self._target - max(1, round(self._target * STEP_FRACTION)))
            elif (value < self.params.backlog_low * (1 - DEAD_BAND)
                  and (live >= self._target or now - self._full_at <= ACTIVE_SECONDS)):
                self._target = min(MAX_LEASES, self._target + max(1, round(self._target * STEP_FRACTION)))
        if self._target != before:
            self._moved_at = now
            self._changed()

    def tick(self) -> None:
        """Steer the target on the audit backlog (at most one step per ``STEP_SECONDS``)."""
        held = self._held()
        backlog = self._read_backlog()
        with self._lock:
            seen = list(self._seen)
        ops = self._ops({*held, *seen})
        with self._lock:
            now = self._clock()
            floor = max(1, len(self._active(now, held, ops)))
            self._steer(now, backlog, sum(held.values()), floor)

    # -- leases -----------------------------------------------------------------

    def _contract_refusal(self, hotkey: str, op: str, live: int) -> str | None:
        """Contracts first: no base lease while a contract of the coldkey runs under its rate, nor past the
        hotkey's largest standing capacity net of its contracts' reserved slots (``live``: its base leases out).
        Reads the standing: outside this object's lock."""
        if self._standing.short(op, self._clock()):
            return CONTRACTED_ELSEWHERE
        capacity = self._standing.declared_capacity(hotkey)
        if capacity is not None and self._standing.held_by_hotkey(hotkey) + live >= capacity:
            return CONTRACTED_ELSEWHERE
        return None

    def admit(self, hotkey: str) -> Terms | str:
        """Reserve one lease for ``hotkey`` within the target and its coldkey's share. Every reservation is given
        back with ``unreserve`` once its lease is granted or not."""
        # Read before this lock: the leases call this object under their own lock.
        held = self._held()
        with self._lock:
            reserved = dict(self._reserved)
            seen = list(self._seen)
        ops = self._ops({hotkey, *held, *reserved, *seen})
        op = ops[hotkey]
        refusal = self._contract_refusal(hotkey, op, held.get(hotkey, 0) + reserved.get(hotkey, 0))
        if refusal is not None:
            return refusal                                  # not active: a contract has its GPUs
        self.note_request(hotkey)
        self.tick()
        new = self._standing.clean_tokens(op) < Q_T0
        with self._lock:
            now = self._clock()
            if self._ended:
                return ENDED
            if self._aside.get(hotkey, -math.inf) > now:
                return ALLOWANCE_FULL
            out = {h: held.get(h, 0) + self._reserved.get(h, 0) for h in {*held, *self._reserved}}
            if new and sum(n for h, n in out.items() if ops.get(h) == op) >= NEW_COLDKEY_SLOTS:
                return ALLOWANCE_FULL                       # its q = 1 audits stay bounded
            if sum(out.values()) >= self._target:
                self._full_at = now
                return ALLOWANCE_FULL
            if now - self._full_at <= ACTIVE_SECONDS:
                # Scarce: an equal share per active coldkey, first come within it.
                active = self._active(now, held, ops) | {op}
                share = math.ceil(self._target / len(active))
                if sum(n for h, n in out.items() if ops.get(h) == op) >= share:
                    return ALLOWANCE_FULL
            self._reserved[hotkey] += 1
        # Read after this lock: the standing takes a file lock.
        return Terms(0.0, hotkey, offer=0.0, q=lease_q(self._standing, op, hotkey, self._order_q, None))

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
                self._reserved.pop(terms.hotkey, None)

    def lease_seconds(self, hotkey: str, default: float, held: int = 0) -> float:
        return float(default)

    def observe_delivery(self, hotkey: str, seconds: float, offer: float | None = None,
                         tokens: int | None = None) -> None:
        """Nothing is committed on a base lease: its delivery counts for no contract nor the standing."""

    def lease_ended(self, hotkey: str, price: float | None, held_fraction: float) -> None:
        """Dropping a base lease is free."""

    def end(self) -> None:
        """The order is over (its prompts exhausted, or retired): no lease from now."""
        with self._lock:
            self._ended = True
            self._changed(force=True)

    # -- submissions ------------------------------------------------------------

    def take_debit(self, hotkey: str, value: float) -> float:
        return 0.0

    def refund_debit(self, hotkey: str, amount: float) -> None:
        pass

    def observe_tokens(self, token_count: int) -> None:
        with self._lock:
            self._mean_tokens += TOKENS_EMA_WEIGHT * (float(token_count) - self._mean_tokens)
            self._dirty = True

    def debt_alpha(self, hotkey: str) -> float:
        return 0.0

    @property
    def mean_tokens(self) -> float:
        return self._mean_tokens

    # -- views ------------------------------------------------------------------

    def view(self, hotkey: str | None = None, *, own: bool = True) -> dict:
        """The public state; with ``hotkey``, its live leases and (``own``) its audit share."""
        self.tick()
        held = self._held()
        q = None
        if hotkey is not None and own:
            q = lease_q(self._standing, operator_id(hotkey, self._coldkey_of), hotkey, self._order_q, None)
        with self._lock:
            # Every slot filled (the lease route's last read): nothing more to lease, though its end waits for
            # the drain (``end``).
            exhausted = self._progress is not None and self._progress[0] >= self._progress[1] > 0
            view = {
                "pricing": PRICING_BASE,
                "live_leases": sum(held.values()),
                "target_leases": self._target,
                "backlog": self._last_backlog,
                "ended": self._ended or exhausted,
            }
            if hotkey is not None:
                view["held"] = held.get(hotkey, 0)
                if own:
                    view.update(q=q, price_alpha_per_mtoken=0.0)
            return view

    # -- state ------------------------------------------------------------------

    def snapshot(self) -> dict:
        with self._lock:
            return {"target": self._target, "mean_tokens": self._mean_tokens, "ended": self._ended}

    def restore(self, state: Mapping) -> None:
        """A restart keeps the target and steers it again at once from the backlog."""
        with self._lock:
            if state.get("target") is not None:
                self._target = max(1, min(MAX_LEASES, int(state["target"])))
            if state.get("mean_tokens") is not None:
                self._mean_tokens = float(state["mean_tokens"])
            self._ended = bool(state.get("ended"))

    def _load(self) -> None:
        if self._state_path is None or not self._state_path.exists():
            return
        try:
            self.restore(json.loads(self._state_path.read_text()))
        except Exception:
            logger.exception("base order: state %s unreadable; starting afresh", self._state_path)

    @property
    def state_path(self) -> Path | None:
        """Where this order's state is written, if anywhere: its leases are written beside it."""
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
                logger.exception("base order: state %s not written", self._state_path)
