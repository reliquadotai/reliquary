"""How much work in flight a (hotkey, base) is trusted with: a small start, x growth per verified delivery,
capped by a multiple of what it delivers; a confirmed failure resets it, and the multiple is halved while too large a
share of the work it leases lapses. Work counts as it is leased, at ``max_tokens``: held, delivered or lapsed alike."""
from __future__ import annotations

from collections import deque

RECENT_S, HOUR_S = 300.0, 3600.0


class Window:
    """Units per hotkey, summed by the minute and kept for ``span_s``."""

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

    def total(self, hk: str, now: float, span_s: float | None = None) -> float:
        """Over the last ``span_s``; by default, all that is kept."""
        q = self._minutes.get(hk)
        while q and q[0][0] * 60 <= now - self.span_s:
            q.popleft()
        since = now - (span_s or self.span_s)
        return sum(units for minute, units in q if minute * 60 > since) if q else 0.0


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
        # what it leased, delivered or let expire, over more than the longest lease (32,768 tokens: 69 min)
        self._landed, self._lapsed = Window(lapse_window_s), Window(lapse_window_s)

    def allowance(self, hk: str, measured_inflight: float, now: float | None = None) -> float:
        cap = max(self.start_units, self._over(hk, now) * measured_inflight)
        return min(self._level.get(hk, self.start_units), cap)

    def capacity(self, hk: str, now: float) -> float:
        """The allowance from what the hotkey delivers, never from what it holds or declares. Its mean over the last
        hour counts when higher: a crash, or a cut of ours, stops the deliveries for minutes."""
        rate = max(self._landed.total(hk, now, span) / span for span in (RECENT_S, HOUR_S))
        return self.allowance(hk, rate * self.hold_s, now)

    def _over(self, hk: str, now: float | None) -> float:
        """The multiple, halved while more than 5 % of the work it leased lapses. A share, not a count: a large miner
        always loses a lease now and then."""
        lapsed = 0.0 if now is None else self._lapsed.total(hk, now)
        if lapsed and lapsed > 0.05 * (lapsed + self._landed.total(hk, now)):
            return self.max_over_measured / 2
        return self.max_over_measured

    def landed(self, hk: str, now: float, units: float) -> None:
        """A lease of ``units`` it delivered, whatever the length of its answers."""
        self._landed.add(hk, now, units)

    def lapsed(self, hk: str, now: float, units: float) -> None:
        """A lease of ``units`` it let expire."""
        self._lapsed.add(hk, now, units)

    def verified(self, hk: str) -> None:
        self._level[hk] = min(self._level.get(hk, self.start_units) * self.growth, 1e15)

    def failed(self, hk: str) -> None:
        self._level[hk] = self.start_units

    def snapshot(self) -> dict:
        return dict(self._level)

    def restore(self, d: dict) -> None:
        self._level = {str(k): float(v) for k, v in d.items()}
