"""How much work in flight a (hotkey, base) is trusted with: a small start, x growth per verified delivery,
capped by a multiple of what it is measured to deliver; a confirmed failure resets it, and the multiple is halved
while too large a share of the work it leases lapses."""
from __future__ import annotations

from collections import deque

HOUR_S = 3600.0


class Window:
    """Units per hotkey over the last ``span_s``, summed by the minute."""

    def __init__(self, span_s: float) -> None:
        self.span_s = span_s
        self._minutes: dict[str, deque] = {}

    def add(self, hk: str, now: float, units: float) -> None:
        self.total(hk, now)                               # drops what is out of the window
        q = self._minutes.setdefault(hk, deque())
        if q and q[-1][0] == now // 60:
            q[-1][1] += units
        else:
            q.append([now // 60, units])

    def total(self, hk: str, now: float) -> float:
        q = self._minutes.get(hk)
        while q and q[0][0] * 60 <= now - self.span_s:
            q.popleft()
        return sum(units for _, units in q) if q else 0.0


class TrustRamp:
    def __init__(self, start_units: float = 1_500_000.0, growth: float = 1.2, max_over_measured: float = 4.0,
                 hold_s: float = 600.0, lapse_window_s: float = 4500.0) -> None:
        # start: two RL batches in flight (the async loop samples one step ahead); less and a new miner is refused
        self.start_units = start_units
        self.growth = growth
        self.max_over_measured = max_over_measured
        # held = what it delivers in hold_s x the multiple: 4 x 600 s covers a full lease of the base task (35 min)
        self.hold_s = hold_s
        self._level: dict[str, float] = {}
        self._hour = Window(HOUR_S)                       # delivered
        # of what it leased (at ``max_tokens``), over more than the longest lease (32,768 tokens: 69 min)
        self._landed, self._lapsed = Window(lapse_window_s), Window(lapse_window_s)

    def allowance(self, hk: str, measured_inflight: float, now: float | None = None) -> float:
        cap = max(self.start_units, self._over(hk, now) * measured_inflight)
        return min(self._level.get(hk, self.start_units), cap)

    def capacity(self, hk: str, measured_units_s: float, now: float | None = None) -> float:
        """The allowance from the units/s the hotkey was measured to deliver, never from what it holds or declares.
        Its mean over the last hour counts when higher: a crash, or a cut of ours, stops the deliveries for minutes."""
        hour = 0.0 if now is None else self._hour.total(hk, now) / HOUR_S
        return self.allowance(hk, max(0.0, measured_units_s, hour) * self.hold_s, now)

    def _over(self, hk: str, now: float | None) -> float:
        """The multiple, halved while more than 5 % of the work it leased lapses. A share, not a count: a large miner
        always loses a lease now and then."""
        lapsed = 0.0 if now is None else self._lapsed.total(hk, now)
        if lapsed and lapsed > 0.05 * (lapsed + self._landed.total(hk, now)):
            return self.max_over_measured / 2
        return self.max_over_measured

    def lapsed(self, hk: str, now: float, leased: float) -> None:
        """A lease of ``leased`` units it let expire."""
        self._lapsed.add(hk, now, leased)

    def landed(self, hk: str, now: float, leased: float, delivered: float) -> None:
        """A lease of ``leased`` units it delivered, for ``delivered`` units."""
        self._landed.add(hk, now, leased)
        self._hour.add(hk, now, delivered)

    def verified(self, hk: str) -> None:
        self._level[hk] = min(self._level.get(hk, self.start_units) * self.growth, 1e15)

    def failed(self, hk: str) -> None:
        self._level[hk] = self.start_units

    def snapshot(self) -> dict:
        return dict(self._level)

    def restore(self, d: dict) -> None:
        self._level = {str(k): float(v) for k, v in d.items()}
