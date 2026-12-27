"""Dollar offers and merit admission on the per-base market.

Each tick: live offers ranked by ``usd x (2 - reliability)``; the cheapest are admitted until their rate covers
demand x (1 + margin); a silent miner is left out of the ranking. A miner already admitted is cut only when the
cheaper ones cover demand x (1 + 2 margin) without it (hysteresis). An admitted miner holds up to its trust
allowance in units in flight; an allowance falls by at most ``drop_fraction`` per ``drop_step_s`` (a dead band below
that), and rises at once. Pay is each miner's own offer (pay.py); this module only decides who leases how much, and who
is served first."""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from reliquary.base_market.trust import TrustRamp

HORIZON_S = 60.0          # units in flight a new miner's trust stands for, as a rate
PROBATION_PER_COLDKEY = 16    # hotkeys of one coldkey in probation at once
PRICE_STEP_USD = 0.01         # offers are compared by steps of this, rounded up: a hair under is no lower price


SHORT_S = 60.0                # the dearest offers served first may take this much of what is missing at once


def price_step(usd: float) -> int:
    return math.ceil(round(usd / PRICE_STEP_USD, 6))


@dataclass
class Offer:
    hotkey: str
    usd_per_munits: float
    posted_at: float
    priced_at: float = 0.0


class Admission:
    def __init__(self, *, ceiling_usd: float, reliability: Callable[[str], float], trust: TrustRamp,
                 margin: float = 0.15, offer_ttl_s: float = 3600.0, reprice_s: float = 600.0,
                 drop_fraction: float = 0.10, drop_step_s: float = 300.0, dead_band: float = 0.10,
                 coldkey_of: Callable[[str], str | None] | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.ceiling_usd = ceiling_usd
        self.reliability = reliability
        self.trust = trust
        self.margin = margin
        self.offer_ttl_s = offer_ttl_s
        self.reprice_s = reprice_s
        self.drop_fraction, self.drop_step_s, self.dead_band = drop_fraction, drop_step_s, dead_band
        self.clock = clock
        self.coldkey_of = coldkey_of or (lambda hk: None)
        self.probation_open: Callable[[], bool] = lambda: True      # the market closes it while the audit is late
        self._seasoned: set[str] = set()      # hotkeys that held an allowance once; the rest are in probation
        self._offers: dict[str, Offer] = {}
        self._admitted: set[str] = set()
        self._allow: dict[str, list[float | None]] = {}   # hk -> [current, moved_at]
        self._cutoff: float | None = None
        self.first_to: float | None = None                # the dearest offer served first (``first``)
        self._short: float | None = None                  # the pace that the cheaper steps leave to ``first_to``'s
        self._short_left, self._short_at = 0.0, 0.0       # what it may still take of them now

    # ---- offers ----------------------------------------------------------------------------------------------
    def post(self, hotkey: str, usd_per_munits: float) -> str | None:
        now = self.clock()
        if not usd_per_munits > 0:
            return "bad_price"
        if usd_per_munits > self.ceiling_usd:
            return "over_ceiling"
        old = self._offers.get(hotkey)
        # A hotkey served at the ceiling before its first offer is known by its verified work.
        known = hotkey in self._seasoned or self.trust.proven(hotkey)
        if not known and (old is None or not self._live(old, now)):
            if not self.probation_open() or self._probation_count(self._coldkey(hotkey), now) >= PROBATION_PER_COLDKEY:
                return "probation_full"
        if old is not None and self._live(old, now) and old.usd_per_munits != usd_per_munits:
            if now - old.priced_at < self.reprice_s:
                return "repriced_too_soon"
            old.usd_per_munits, old.priced_at = usd_per_munits, now
        elif old is None or not self._live(old, now):
            self._offers[hotkey] = Offer(hotkey, usd_per_munits, now, now)
            return None
        self._offers[hotkey].posted_at = now
        return None

    def _coldkey(self, hotkey: str) -> str:
        return self.coldkey_of(hotkey) or hotkey

    def _probation_count(self, coldkey: str, now: float) -> int:
        return sum(1 for o in self._offers.values() if o.hotkey not in self._seasoned and self._live(o, now)
                   and self._coldkey(o.hotkey) == coldkey)

    def _live(self, o: Offer, now: float) -> bool:
        """Posted within the TTL and at or under the ceiling of now (a lowered ceiling drops it)."""
        return now - o.posted_at <= self.offer_ttl_s and o.usd_per_munits <= self.ceiling_usd

    def offer_of(self, hotkey: str) -> float | None:
        o = self._offers.get(hotkey)
        return o.usd_per_munits if o is not None and self._live(o, self.clock()) else None

    # ---- the tick --------------------------------------------------------------------------------------------
    def tick(self, demand_units_s: float, measured_units_s: Mapping[str, float],
             inflight: Mapping[str, float], silent: Callable[[str], bool] = lambda hk: False,
             first: tuple[float, Mapping[str, float]] | None = None) -> None:
        """``silent(hk)``: a miner down (no contact for a while) covers no demand; its allowance is left as is.
        ``first``: the pace that customers' work needs to be done in time, which the miners served first must deliver,
        and each miner's (none: ``demand_units_s`` and ``measured_units_s``)."""
        now = self.clock()
        live = [o for o in self._offers.values() if self._live(o, now) and not silent(o.hotkey)]
        for hk in [hk for hk, o in self._offers.items() if not self._live(o, now)]:
            if now - self._offers[hk].posted_at > self.offer_ttl_s:
                self._offers.pop(hk)
            self._allow.pop(hk, None)
        live.sort(key=lambda o: (o.usd_per_munits * (2.0 - self.reliability(o.hotkey)), o.posted_at))

        def rate(hk: str) -> float:
            m = measured_units_s.get(hk)
            return float(m) if m else self.trust.allowance(hk, inflight.get(hk, 0.0)) / HORIZON_S

        admit_to, keep_to = demand_units_s * (1 + self.margin), demand_units_s * (1 + 2 * self.margin)
        admitted, covered = [], 0.0
        for o in live:
            cheaper = covered
            if cheaper < admit_to or (o.hotkey in self._admitted and cheaper < keep_to):
                admitted.append(o)
                covered += rate(o.hotkey)
        self._admitted = {o.hotkey for o in admitted}
        self._cutoff = admitted[-1].usd_per_munits if admitted else None
        # Who is served first is read from verified work only: a newcomer's offer covers demand on paper, and the
        # miners it would push behind the others are the ones that serve it. The cheapest of them whatever the demand
        # is now: it holds until the next tick, and an order may start before.
        paces, served_first, covered = first, [], 0.0
        needed = admit_to if paces is None else paces[0] * (1 + self.margin)
        below = 0.0                                        # covered by the steps under the dearest one so far
        for o in live:
            if (covered < needed or not served_first) and self.trust.proven(o.hotkey):
                if served_first and price_step(o.usd_per_munits) > price_step(max(served_first)):
                    below = covered
                served_first.append(o.usd_per_munits)
                # What it may hold says nothing of its pace: a miner not measured yet covers nothing here.
                covered += rate(o.hotkey) if paces is None else float(paces[1].get(o.hotkey) or 0.0)
        self.short_left()                                  # at the pace until now
        self.first_to = max(served_first, default=None)
        short = max(0.0, needed - below) if below > 0 and paces is not None else None
        if short is None or self._short is None:
            self._short_left, self._short_at = 0.0 if short is None else short * SHORT_S / 2, now
        self._short = short
        for o in live:
            raw = self.trust.allowance(o.hotkey, inflight.get(o.hotkey, 0.0)) if o.hotkey in self._admitted else 0.0
            self._move(o.hotkey, raw, now)
            if raw > 0:
                self._seasoned.add(o.hotkey)

    def _move(self, hk: str, raw: float, now: float) -> None:
        cur, moved = self._allow.get(hk, [None, None])
        if cur is None or raw >= cur:
            self._allow[hk] = [raw, moved]
            return
        if cur - raw <= self.dead_band * cur or (moved is not None and now - moved < self.drop_step_s):
            return
        self._allow[hk] = [max(raw, cur * (1 - self.drop_fraction)), now]

    # ---- reads -----------------------------------------------------------------------------------------------
    def first(self, hotkey: str) -> bool:
        """Served before the others: a miner with verified work whose offer is among the cheapest of such miners that
        cover the demand, at the last tick; or everyone, when no miner with verified work has an offer."""
        usd = self.offer_of(hotkey)
        return self.first_to is None or (usd is not None and price_step(usd) <= price_step(self.first_to)
                                         and self.trust.proven(hotkey))

    def short_left(self) -> float:
        """The work that the dearest step served first may lease now: what the cheaper ones cannot deliver in time, not
        all that it has room for. No limit when no step is cheaper."""
        if self._short is None:
            return math.inf
        now = self.clock()
        self._short_left = min(self._short * SHORT_S, self._short_left + self._short * max(0.0, now - self._short_at))
        self._short_at = now
        return self._short_left

    def dearest(self, hotkey: str) -> bool:
        """At the dearest step served first, and others are cheaper."""
        return (self._short is not None and self.first_to is not None
                and self.step_of(hotkey) == price_step(self.first_to))

    def short_taken(self, effort: float) -> None:
        self._short_left -= effort

    def step_of(self, hotkey: str) -> int:
        """The price step ``hotkey`` is served at: its offer's; past the ceiling's without one or without verified
        work."""
        usd = self.offer_of(hotkey)
        return price_step(self.ceiling_usd) + 1 if usd is None or not self.trust.proven(hotkey) else price_step(usd)

    def allowance(self, hotkey: str) -> float:
        if self.offer_of(hotkey) is None:
            return 0.0
        cur = self._allow.get(hotkey, [None, None])[0]
        return float(cur or 0.0)

    def view(self) -> dict:
        now = self.clock()
        return {"cutoff_usd_per_munits": self._cutoff, "first_usd_per_munits": self.first_to,
                "ceiling_usd_per_munits": self.ceiling_usd,
                "admitted": len(self._admitted), "offers": sum(1 for o in self._offers.values() if self._live(o, now)),
                "probation_open": bool(self.probation_open())}

    def snapshot(self) -> dict:
        return {"offers": {hk: [o.usd_per_munits, o.posted_at, o.priced_at] for hk, o in self._offers.items()},
                "allow": {hk: list(v) for hk, v in self._allow.items()}, "admitted": sorted(self._admitted),
                "cutoff": self._cutoff, "first_to": self.first_to, "seasoned": sorted(self._seasoned),
                "trust": self.trust.snapshot(), "work": self.trust.work_snapshot(),
                "failed": self.trust.failed_snapshot()}

    def restore(self, d: dict) -> None:
        self._offers = {hk: Offer(hk, float(v[0]), float(v[1]), float(v[2])) for hk, v in d.get("offers", {}).items()}
        self._allow = {hk: [v[0], v[1]] for hk, v in d.get("allow", {}).items()}
        self._admitted = set(d.get("admitted", ()))
        self._cutoff = d.get("cutoff")
        self.first_to = d.get("first_to")
        self._seasoned = set(d.get("seasoned", ())) | {hk for hk, v in self._allow.items() if v[0]}
        self.trust.restore(d.get("trust", {}))
        self.trust.restore_work(d.get("work", {}))
        self.trust.restore_failed(d.get("failed", ()))
