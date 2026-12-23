"""How many audit cards a base market wants rented: a floor, a smoothed demand, quick to add, slow to release.

* **Demand** (units/s): the units its cards audited per second, smoothed over ``EMA_S``, plus the backlog cleared in
  ``CLEAR_S``. A card's speed is measured (units over the time from its claim to its result), the default until one
  is.
* **Need** = ceil(demand x ``MARGIN`` / card speed), at least the floor (``AUDIT_FLOOR_WITH_ORDERS`` while an eval,
  batch or agentic order runs on the base, else 0; the base task is sized on its demand alone).
* **Up**: the need above the target for ``UP_AFTER_S`` (at once when the oldest item waits past ``LATE_S``), at most
  ``UP_STEP`` cards a step, ``UP_COOLDOWN_S`` between steps (a card boots in 1-5 min).
* **Down**: the cards but one cover the demand under ``DOWN_UTIL`` for ``DOWN_AFTER_S``; one card at a time, rented
  ``MIN_RENTAL_S`` or more, the newest of those. It gets no new lease (``draining``) and is listed for release once
  its leases are done.

The platform rents to ``target``, releases what ``release`` lists and replaces a card gone silent. Kept in memory:
a restart starts from the floor and the cards that claim again."""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable

DEFAULT_CARD_UNITS_S = 40_000.0
EMA_S = 600.0
CLEAR_S = 300.0
MARGIN = 1.2
LATE_S = 300.0
UP_AFTER_S = 120.0
UP_STEP = 2
UP_COOLDOWN_S = 300.0
DOWN_UTIL = 0.6
# The smoothed demand of a quiet base only tends to zero: under this share of a card it counts as none, or the last
# card would stay rented until the market restarts.
IDLE_UTIL = 0.01
DOWN_AFTER_S = 3600.0
MIN_RENTAL_S = 5400.0
SILENT_S = 120.0
# The platform rents at most this many cards per base (worker/base-market-audit.ts, MARKET_MAX_CARDS): a target past
# it is never met, and released one card per DOWN_AFTER_S it would keep every card long after the backlog.
MAX_CARDS = 8


class AuditPool:
    def __init__(self, *, clock: Callable[[], float] = time.time,
                 default_card_units_s: float = DEFAULT_CARD_UNITS_S) -> None:
        self.clock = clock
        self.default_card_units_s = float(default_card_units_s)
        self.target = 0
        self._cards: dict[str, dict] = {}        # executor -> {first, last, rate}
        self._draining: set[str] = set()
        self._done_units = 0.0
        self._ema = 0.0
        self._last_update: float | None = None
        self._above_since: float | None = None
        self._below_since: float | None = None
        self._last_up = -math.inf

    # ---- what the coordinator reports ------------------------------------------------------------------------
    def seen(self, executor: str) -> None:
        now = self.clock()
        card = self._cards.setdefault(executor, {"first": now, "last": now, "rate": None})
        card["last"] = now

    def scored(self, executor: str, units: float, busy_s: float) -> None:
        """A lease's result: ``units`` audited in ``busy_s`` seconds since its claim."""
        self.seen(executor)
        self._done_units += float(units)
        if busy_s > 0 and units > 0:
            card = self._cards[executor]
            sample = float(units) / float(busy_s)
            card["rate"] = sample if card["rate"] is None else 0.8 * card["rate"] + 0.2 * sample

    def draining(self, executor: str) -> bool:
        return executor in self._draining

    # ---- the decision ----------------------------------------------------------------------------------------
    def live(self) -> list[str]:
        now = self.clock()
        return sorted(e for e, c in self._cards.items() if now - c["last"] <= SILENT_S)

    def card_units_s(self) -> float:
        rates = [self._cards[e]["rate"] for e in self.live() if self._cards[e]["rate"]]
        return sum(rates) / len(rates) if rates else self.default_card_units_s

    def update(self, *, floor: int, backlog_units: float, oldest_s: float,
               leased_by: Iterable[str] = ()) -> dict:
        now = self.clock()
        if self._last_update is not None and now > self._last_update:
            dt = now - self._last_update
            self._ema += (1.0 - math.exp(-dt / EMA_S)) * (self._done_units / dt - self._ema)
            self._done_units = 0.0
        if self._last_update is None or now > self._last_update:
            self._last_update = now
        for e in [e for e, c in self._cards.items() if now - c["last"] > SILENT_S]:      # released or dead
            self._cards.pop(e)
            self._draining.discard(e)
        speed = self.card_units_s()
        demand = (self._ema if self._ema > IDLE_UTIL * speed else 0.0) + float(backlog_units) / CLEAR_S
        need = max(int(floor), math.ceil(demand * MARGIN / speed - 1e-9)) if demand > 0 else int(floor)
        late = oldest_s > LATE_S
        self.target = max(self.target, int(floor))
        if need > self.target or (late and backlog_units > 0):
            self._below_since = None
            self._above_since = now if self._above_since is None else self._above_since
            if (late or now - self._above_since >= UP_AFTER_S) and now - self._last_up >= UP_COOLDOWN_S:
                self.target = min(max(need, self.target + 1), self.target + UP_STEP, max(MAX_CARDS, int(floor)))
                self._last_up, self._above_since = now, None
        else:
            self._above_since = None
            covered = self.target > int(floor) and demand <= (self.target - 1) * speed * DOWN_UTIL
            if not covered:
                self._below_since = None
            else:
                self._below_since = now if self._below_since is None else self._below_since
                if now - self._below_since >= DOWN_AFTER_S:
                    old = [e for e in self.live() if e not in self._draining
                           and now - self._cards[e]["first"] >= MIN_RENTAL_S]
                    if old or len(self.live()) < self.target:          # a rented card never seen goes first
                        if old and len(self.live()) >= self.target:
                            self._draining.add(max(old, key=lambda e: self._cards[e]["first"]))
                        self.target -= 1
                        self._below_since = None
        busy = set(leased_by)
        return {"audit_cards_target": self.target, "audit_cards_live": len(self.live()), "audit_cards_live_ids": self.live(),
                "audit_cards_release": sorted(e for e in self._draining if e not in busy),
                "audit_card_units_s": round(speed, 1), "audit_demand_units_s": round(demand, 1)}
