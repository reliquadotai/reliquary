"""How much work in flight a (hotkey, base) is trusted with: a small start, x growth per verified delivery,
capped by a multiple of what it is measured to deliver; a confirmed failure resets it, a lapsed lease halves the
multiple for a while."""
from __future__ import annotations

from collections import deque


class TrustRamp:
    def __init__(self, start_units: float = 1_500_000.0, growth: float = 1.2, max_over_measured: float = 4.0,
                 hold_s: float = 600.0, lapse_window_s: float = 1800.0) -> None:
        # start: two RL batches in flight (the async loop samples one step ahead); less and a new miner is refused
        self.start_units = start_units
        self.growth = growth
        self.max_over_measured = max_over_measured
        # held = what it delivers in hold_s x the multiple: 4 x 600 s covers a full lease at LEASE_TOKENS_PER_S
        self.hold_s = hold_s
        self.lapse_window_s = lapse_window_s
        self._level: dict[str, float] = {}
        self._lapses: dict[str, deque] = {}

    def allowance(self, hk: str, measured_inflight: float, now: float | None = None) -> float:
        cap = max(self.start_units, self._over(hk, now) * measured_inflight)
        return min(self._level.get(hk, self.start_units), cap)

    def capacity(self, hk: str, measured_units_s: float, now: float | None = None) -> float:
        """The allowance from the units/s the hotkey was measured to deliver, never from what it holds or declares."""
        return self.allowance(hk, max(0.0, measured_units_s) * self.hold_s, now)

    def _over(self, hk: str, now: float | None) -> float:
        q = self._lapses.get(hk)
        if not q or now is None:
            return self.max_over_measured
        while q and now - q[0] > self.lapse_window_s:
            q.popleft()
        return max(1.0, self.max_over_measured / 2 ** len(q))

    def lapsed(self, hk: str, now: float) -> None:
        """A lease it let expire: the multiple halves (down to 1) for ``lapse_window_s``."""
        self._lapses.setdefault(hk, deque()).append(now)

    def verified(self, hk: str) -> None:
        self._level[hk] = min(self._level.get(hk, self.start_units) * self.growth, 1e15)

    def failed(self, hk: str) -> None:
        self._level[hk] = self.start_units

    def snapshot(self) -> dict:
        return dict(self._level)

    def restore(self, d: dict) -> None:
        self._level = {str(k): float(v) for k, v in d.items()}
