"""How much work in flight a (hotkey, base) is trusted with: a small start, x growth per verified delivery,
capped by a multiple of what it is measured to deliver; a confirmed failure resets it, and the multiple is cut while
too large a share of its leases lapse."""
from __future__ import annotations

from collections import deque


class TrustRamp:
    def __init__(self, start_units: float = 1_500_000.0, growth: float = 1.2, max_over_measured: float = 4.0,
                 hold_s: float = 600.0, lapse_window_s: float = 1800.0, drop_fraction: float = 0.10,
                 drop_step_s: float = 300.0) -> None:
        # start: two RL batches in flight (the async loop samples one step ahead); less and a new miner is refused
        self.start_units = start_units
        self.growth = growth
        self.max_over_measured = max_over_measured
        # held = what it delivers in hold_s x the multiple: 4 x 600 s covers a full lease at LEASE_TOKENS_PER_S
        self.hold_s = hold_s
        self.lapse_window_s = lapse_window_s
        self.drop_fraction, self.drop_step_s = drop_fraction, drop_step_s
        self._level: dict[str, float] = {}
        self._lapses: dict[str, deque] = {}               # hk -> when its leases of the window lapsed
        self._landed: dict[str, deque] = {}               # hk -> when they were delivered
        self._caps: dict[str, tuple[float, float | None]] = {}      # hk -> (``steady_capacity``'s cap, its last fall)

    def allowance(self, hk: str, measured_inflight: float, now: float | None = None) -> float:
        cap = max(self.start_units, self._over(hk, now) * measured_inflight)
        return min(self._level.get(hk, self.start_units), cap)

    def capacity(self, hk: str, measured_units_s: float, now: float | None = None) -> float:
        """The allowance from the units/s the hotkey was measured to deliver, never from what it holds or declares."""
        return self.allowance(hk, max(0.0, measured_units_s) * self.hold_s, now)

    def steady_capacity(self, hk: str, measured_units_s: float, now: float) -> float:
        """``capacity`` for a lease taken without an admitted offer. What the deliveries allow rises at once and falls
        by at most ``drop_fraction`` per ``drop_step_s``, like an admitted miner's allowance: a crash or a cut of ours
        stops the deliveries for minutes, and the next work must not find the hotkey back at the start. A confirmed
        failure still counts at once."""
        cap = max(self.start_units, self._over(hk, now) * max(0.0, measured_units_s) * self.hold_s)
        cur, moved = self._caps.get(hk, (cap, None))
        if cap >= cur:
            cur = cap
        elif moved is None or now - moved >= self.drop_step_s:
            cur, moved = max(cap, cur * (1 - self.drop_fraction)), now
        self._caps[hk] = (cur, moved)
        return min(self._level.get(hk, self.start_units), cur)

    def _recent(self, book: dict[str, deque], hk: str, now: float) -> int:
        q = book.get(hk)
        while q and now - q[0] > self.lapse_window_s:
            q.popleft()
        return len(q) if q else 0

    def _over(self, hk: str, now: float | None) -> float:
        """The multiple: whole while at most 2 % of the leases that ended in the window lapsed, halved up to 10 %,
        a quarter past that; never under 1. A share, not a count: a large miner always loses one now and then."""
        lapsed = 0 if now is None else self._recent(self._lapses, hk, now)
        if not lapsed:
            return self.max_over_measured
        share = lapsed / (lapsed + self._recent(self._landed, hk, now))
        return max(1.0, self.max_over_measured / (1 if share <= 0.02 else 2 if share <= 0.10 else 4))

    def lapsed(self, hk: str, now: float) -> None:
        """A lease it let expire."""
        self._lapses.setdefault(hk, deque()).append(now)

    def landed(self, hk: str, now: float) -> None:
        """A lease it delivered."""
        self._recent(self._landed, hk, now)
        self._landed.setdefault(hk, deque()).append(now)

    def verified(self, hk: str) -> None:
        self._level[hk] = min(self._level.get(hk, self.start_units) * self.growth, 1e15)

    def failed(self, hk: str) -> None:
        self._level[hk] = self.start_units

    def snapshot(self) -> dict:
        return dict(self._level)

    def restore(self, d: dict) -> None:
        self._level = {str(k): float(v) for k, v in d.items()}
