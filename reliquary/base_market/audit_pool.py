"""How many audit cards a base market wants rented: enough to audit what is ready within minutes, no more.

* **Demand** (units/s): what becomes ready to audit per second, smoothed over ``EMA_S``, plus the backlog cleared in
  ``CLEAR_S``. A card's speed is measured (units over the time from its claim to its result): the live cards' mean,
  else the last one known, else the default.
* **Need** = ceil(demand x ``MARGIN`` / card speed), at least the floor (``AUDIT_FLOOR_WITH_ORDERS`` while an eval,
  batch or agentic order runs on the base, else 0; the base task is sized on its demand alone).
* **Up**: the need above the target for ``UP_AFTER_S`` (at once when the oldest item has been ready for ``LATE_S``), at
  most ``UP_STEP`` cards a step, ``UP_COOLDOWN_S`` between steps, never past the need. Not while the live cards are
  mostly idle: then what waits is not waiting for a card.
* **Down**: fewer cards cover the demand under ``DOWN_UTIL`` for ``DOWN_AFTER_S``: every card past the most needed in
  that time goes, the newest first, once rented ``MIN_RENTAL_S``. It gets no new lease (``draining``) and is listed for
  release once its leases are done.
* **Stalled**: work ready and no result for ``STALLED_S``, whatever the reason (no card, cards that take nothing).

The platform rents to ``target``, releases what ``release`` lists and replaces a card gone silent. The state survives
a restart (``snapshot``, ``restore``)."""
from __future__ import annotations

import logging
import math
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping

logger = logging.getLogger(__name__)

DEFAULT_CARD_UNITS_S = 40_000.0
EMA_S = 600.0
CLEAR_S = 300.0
MARGIN = 1.2
LATE_S = 300.0
UP_AFTER_S = 120.0
UP_STEP = 2
UP_COOLDOWN_S = 300.0
BUSY_EMA_S = 120.0
BUSY_MIN = 0.5
DOWN_UTIL = 0.6
# The smoothed demand of a quiet base only tends to zero: under this share of a card it counts as none, or the last
# card would stay rented for good.
IDLE_UTIL = 0.01
DOWN_AFTER_S = 900.0
MIN_RENTAL_S = 1800.0
SILENT_S = 120.0
STALLED_S = 600.0
# A saved state older than this says nothing about now.
RESTORE_MAX_AGE_S = 900.0
# The platform rents at most this many cards per base (worker/base-market-audit.ts, MARKET_MAX_CARDS).
MAX_CARDS = 8


class AuditPool:
    def __init__(self, *, clock: Callable[[], float] = time.time,
                 default_card_units_s: float = DEFAULT_CARD_UNITS_S) -> None:
        self.clock = clock
        self.default_card_units_s = float(default_card_units_s)
        self.target = 0
        self._cards: dict[str, dict] = {}        # executor -> {first, last, rate}
        self._draining: set[str] = set()
        self._speed: float | None = None         # the last measured mean
        self._done_units = 0.0
        self._backlog: float | None = None       # at the last update
        self._ema = 0.0
        self._busy = 1.0                         # the share of live cards holding a lease, smoothed
        self._last_update: float | None = None
        self._above_since: float | None = None
        self._enough: deque[tuple[float, int]] = deque()      # (time, cards enough then), over DOWN_AFTER_S
        self._last_up = -math.inf
        self._progress = clock()                 # the last result, or the last time nothing waited
        self._alerted = -math.inf
        self._cold_until: float | None = None    # started without a state: the cards seen until then are kept

    # ---- what the coordinator reports ------------------------------------------------------------------------
    def seen(self, executor: str) -> None:
        now = self.clock()
        if self._cold_until == math.inf:
            self._cold_until = now + SILENT_S
        card = self._cards.setdefault(executor, {"first": now, "last": now, "rate": None})
        card["last"] = now

    def scored(self, executor: str, units: float, busy_s: float, *, spare: float = 0.0) -> None:
        """A lease's result: ``units`` audited in ``busy_s`` seconds since its claim. ``spare`` of them were given to a
        card with nothing else to do: no demand for cards."""
        self.seen(executor)
        self._progress = self.clock()
        self._done_units += max(0.0, float(units) - float(spare))
        if busy_s > 0 and units > 0:
            card = self._cards[executor]
            sample = float(units) / float(busy_s)
            card["rate"] = sample if card["rate"] is None else 0.8 * card["rate"] + 0.2 * sample

    def draining(self, executor: str) -> bool:
        return executor in self._draining

    # ---- state -----------------------------------------------------------------------------------------------
    def snapshot(self) -> dict:
        return {"at": self.clock(), "target": self.target, "ema": self._ema, "speed": self._speed,
                "cards": {e: {"first": c["first"], "rate": c["rate"]} for e, c in self._cards.items()},
                "draining": sorted(self._draining)}

    def restore(self, state: Mapping | None) -> None:
        """The state saved before a restart; its cards have ``SILENT_S`` from the first update to claim again.
        Without one (none, or too old), the target starts at the cards that claim in the first ``SILENT_S``: from the
        floor, the platform would end the ones above it whatever they hold. ``_shrink`` then lets the surplus go."""
        now = self.clock()
        if not state or not 0 <= now - float(state.get("at", 0.0)) <= RESTORE_MAX_AGE_S:
            self._cold_until = math.inf
            return
        self.target = min(int(state["target"]), MAX_CARDS)
        self._ema, self._speed = float(state["ema"]), state.get("speed")
        self._cards = {e: {"first": float(c["first"]), "last": now, "rate": c.get("rate")}
                       for e, c in state["cards"].items()}
        self._draining = set(state["draining"]) & set(self._cards)

    # ---- the decision ----------------------------------------------------------------------------------------
    def live(self) -> list[str]:
        now = self.clock()
        return sorted(e for e, c in self._cards.items() if now - c["last"] <= SILENT_S)

    def card_units_s(self) -> float:
        rates = [self._cards[e]["rate"] for e in self.live() if self._cards[e]["rate"]]
        if rates:
            self._speed = sum(rates) / len(rates)
        return self._speed or self.default_card_units_s

    def _measure(self, now: float, backlog_units: float, busy: set[str]) -> None:
        """The arrivals and the cards' occupancy since the last update."""
        if self._last_update is None:            # restored: the market may take minutes to answer its first claim
            for c in self._cards.values():
                c["last"] = now
        for e in busy & set(self._cards):        # a card at work on a long lease does not heartbeat
            self._cards[e]["last"] = now
        for e in [e for e, c in self._cards.items() if now - c["last"] > SILENT_S]:      # released or dead
            self._cards.pop(e)
            self._draining.discard(e)
        if self._last_update is None:
            self._last_update, self._backlog = now, backlog_units
        elif now > self._last_update:
            dt = now - self._last_update
            arrived = max(0.0, self._done_units + backlog_units - self._backlog)
            self._ema += (1.0 - math.exp(-dt / EMA_S)) * (arrived / dt - self._ema)
            live = self.live()
            share = sum(e in busy for e in live) / len(live) if live else 1.0
            self._busy += (1.0 - math.exp(-dt / BUSY_EMA_S)) * (share - self._busy)
            self._done_units, self._last_update, self._backlog = 0.0, now, backlog_units
        if backlog_units <= 0:
            self._progress = now

    def update(self, *, floor: int, backlog_units: float, oldest_s: float,
               leased_by: Iterable[str] = ()) -> dict:
        now, floor, busy, backlog_units = self.clock(), int(floor), set(leased_by), float(backlog_units)
        self._measure(now, backlog_units, busy)
        speed = self.card_units_s()
        demand = (self._ema if self._ema > IDLE_UTIL * speed else 0.0) + backlog_units / CLEAR_S
        need = min(max(floor, math.ceil(demand * MARGIN / speed - 1e-9)), max(MAX_CARDS, floor))
        self.target = max(self.target, floor)
        live = len(self.live())
        # One card past a floor of 0 is the platform's (an adapter's load test).
        if self._cold_until is not None and now <= self._cold_until and live > max(floor, 1):
            self.target = max(self.target, min(live, MAX_CARDS))
        self._grow(now, need, late=oldest_s > LATE_S)
        self._shrink(now, max(floor, math.ceil(demand / (speed * DOWN_UTIL) - 1e-9)))
        stalled = max(0.0, now - self._progress)
        if stalled >= STALLED_S and now - self._alerted >= STALLED_S:
            self._alerted = now
            logger.error("ALERT base market audit: work waits and no result for %.0f min (%d live cards, target %d)",
                         stalled / 60, len(self.live()), self.target)
        return {"audit_cards_target": self.target, "audit_cards_live": len(self.live()), "audit_cards_live_ids": self.live(),
                "audit_cards_release": sorted(e for e in self._draining if e not in busy),
                "audit_card_units_s": round(speed, 1), "audit_demand_units_s": round(demand, 1),
                "audit_cards_busy": round(self._busy, 2), "audit_stalled_s": round(stalled, 1)}

    def _grow(self, now: float, need: int, *, late: bool) -> None:
        if need <= self.target or self._busy < BUSY_MIN:
            self._above_since = None
            return
        self._above_since = now if self._above_since is None else self._above_since
        if (late or now - self._above_since >= UP_AFTER_S) and now - self._last_up >= UP_COOLDOWN_S:
            self.target = min(need, self.target + UP_STEP)
            self._last_up, self._above_since = now, None

    def _shrink(self, now: float, enough: int) -> None:
        self._enough.append((now, enough))
        if now - self._enough[0][0] < DOWN_AFTER_S:
            return
        while now - self._enough[1][0] >= DOWN_AFTER_S:       # the first one kept is as old as the window
            self._enough.popleft()
        keep = max(n for _, n in self._enough)
        active = [e for e in self.live() if e not in self._draining]
        # One card past a target of 0 is the platform's (an adapter's load test): it lets it go itself.
        if self.target <= keep and len(active) <= max(keep, 1):
            return
        # A card too young stays for now: a later update takes it.
        old = sorted((e for e in active if now - self._cards[e]["first"] >= MIN_RENTAL_S),
                     key=lambda e: self._cards[e]["first"], reverse=True)
        go = old[:max(0, len(active) - keep)]
        self._draining.update(go)
        self.target = min(self.target, max(keep, len(active) - len(go)))


__all__ = ["AuditPool"]
