"""How much work in flight a (hotkey, base) is trusted with: a small start, x growth per verified delivery,
capped by a multiple of what it is measured to hold; a confirmed failure resets it."""
from __future__ import annotations


class TrustRamp:
    def __init__(self, start_units: float = 1_500_000.0, growth: float = 1.2, max_over_measured: float = 4.0) -> None:
        # start: two RL batches in flight (the async loop samples one step ahead); less and a new miner is refused
        self.start_units = start_units
        self.growth = growth
        self.max_over_measured = max_over_measured
        self._level: dict[str, float] = {}

    def allowance(self, hk: str, measured_inflight: float) -> float:
        cap = max(self.start_units, self.max_over_measured * measured_inflight)
        return min(self._level.get(hk, self.start_units), cap)

    def proven(self, hk: str) -> bool:
        """Verified work since its last failure."""
        return self._level.get(hk, self.start_units) > self.start_units

    def verified(self, hk: str) -> None:
        self._level[hk] = min(self._level.get(hk, self.start_units) * self.growth, 1e15)

    def failed(self, hk: str) -> None:
        self._level.pop(hk, None)            # back to the start, whatever start a later run is given

    def snapshot(self) -> dict:
        return dict(self._level)

    def restore(self, d: dict) -> None:
        self._level = {str(k): float(v) for k, v in d.items()}
