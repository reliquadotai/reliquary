"""How much work in flight a (hotkey, base) is trusted with: a small start, x growth per verified delivery,
capped by a multiple of what it is measured to hold; a confirmed failure resets it.

And what it did with the customers' jobs it leased (``Work``), which says how many more it can be counted on for. A job
counts as let go when its lease ended without it and another miner then delivered it: one that nobody can deliver
counts against nobody."""
from __future__ import annotations

import logging
import math
from dataclasses import astuple, dataclass

logger = logging.getLogger(__name__)

HALF_LIFE_S = 86_400.0      # what was delivered and let go counts half as much a day later
CREDIT_UNITS = 500_000.0    # a hotkey with verified work is counted on for this much before it delivers any of it
LATE_S, LATE_SHARE = 900.0, 2 / 3      # a customer's job held for this long, and this share of its lease, is late
PAUSE_S, PAUSE_MAX_S = 600.0, 86_400.0      # doubled each further time in a row


@dataclass
class Work:
    """The customers' jobs one hotkey leased, in expected units (``SampleJob.units``)."""
    delivered: float = 0.0
    let_go: float = 0.0
    at: float = 0.0           # when both were last brought down (``HALF_LIFE_S``)
    gave: float = 0.0         # its last delivery
    times: int = 0            # times in a row it let go of more than it had delivered since the one before; 0 once it
                              # has delivered as much as it let go
    since: float = 0.0        # delivered less let go since the last of these times
    last: float = 0.0         # when the leases of the last time began to end


class TrustRamp:
    def __init__(self, start_units: float = 1_500_000.0, growth: float = 1.2, max_over_measured: float = 4.0) -> None:
        # start: two RL batches in flight (the async loop samples one step ahead); less and a new miner is refused
        self.start_units = start_units
        self.growth = growth
        self.max_over_measured = max_over_measured
        self._level: dict[str, float] = {}
        self._work: dict[str, Work] = {}
        self._failed: set[str] = set()       # a confirmed failure, and no verified work since

    def allowance(self, hk: str, measured_inflight: float) -> float:
        cap = max(self.start_units, self.max_over_measured * measured_inflight)
        return min(self._level.get(hk, self.start_units), cap)

    def verified(self, hk: str) -> None:
        self._level[hk] = min(self._level.get(hk, self.start_units) * self.growth, 1e15)
        self._failed.discard(hk)

    def failed(self, hk: str) -> None:
        self._level.pop(hk, None)            # back to the start, whatever start a later run is given
        self._failed.add(hk)
        if (work := self._work.get(hk)) is not None:      # its deliveries make up for what it let go, no more
            work.delivered, work.since = min(work.delivered, work.let_go), 0.0

    def proven(self, hk: str) -> bool:
        """Verified work since its last failure."""
        return self._level.get(hk, self.start_units) > self.start_units

    # ---- customers' jobs: delivered or let go ------------------------------------------------------------------
    def _aged(self, hk: str, now: float) -> Work:
        work = self._work.setdefault(hk, Work(at=now))
        left = 0.5 ** (max(0.0, now - work.at) / HALF_LIFE_S)
        work.delivered, work.let_go, work.at = work.delivered * left, work.let_go * left, now
        return work

    def delivered(self, hk: str, units: float, now: float) -> None:
        work = self._aged(hk, now)
        work.delivered, work.since, work.gave = work.delivered + units, work.since + units, now
        if work.delivered >= work.let_go:
            work.times = 0

    def let_go(self, hk: str, units: float, leased_at: float, ended_at: float, now: float) -> None:
        """Jobs in hand at the same moment (an engine that fails) are let go once, whenever each lease ends."""
        work = self._aged(hk, now)
        work.let_go += units
        if work.times and leased_at < work.last:
            return
        work.since -= units
        if work.let_go > work.delivered and (not work.times or work.since < 0):
            work.times, work.since, work.last = work.times + 1, 0.0, ended_at
            if self.paused(hk, now):          # the leases may have ended so long ago that the pause is over
                logger.info("%s let its customers' jobs go %d times in a row: it pauses", hk, work.times)

    def paused(self, hk: str, now: float, held: float = 0.0) -> bool:
        """It let its jobs go twice in a row, or more, a while ago at most, and has not made up for it. From the third
        time on it then starts again with one job, and has ``held`` more than it delivered since. Once, whatever it
        held, pauses nobody."""
        work = self._work.get(hk)
        return work is not None and work.times > 1 and (
            now < work.last + min(PAUSE_S * 2.0 ** min(work.times - 2, 10), PAUSE_MAX_S)
            or (work.times > 2 and held > work.since))

    def makes_up(self, hk: str, held: float) -> bool:
        """It let its jobs go, has verified work, and holds no more than it delivered since: it gets one job more,
        whatever its record, or it could never make up for them."""
        work = self._work.get(hk)
        return work is not None and work.times > 0 and self.proven(hk) and held <= work.since

    def new(self, hk: str) -> bool:
        """It has delivered no customer's job yet, or none of its work is verified yet; it let none go, and has no
        confirmed failure since its last verified work."""
        work = self._work.get(hk)
        return hk not in self._failed and (
            work is None or (not self.proven(hk) and work.let_go == 0 and work.delivered > 0))

    def gave(self, hk: str) -> float:
        """When it last delivered a customer's job."""
        return work.gave if (work := self._work.get(hk)) is not None else 0.0

    def credit(self, hk: str) -> float:
        return CREDIT_UNITS if self.proven(hk) else 0.0

    def counted_on(self, hk: str, now: float, late: bool = False) -> float:
        """The units of customers' jobs that it can be counted on for: what it delivered less what it let go, and its
        ``credit``. None in a pause, or if one it has is ``late`` and it delivered none for ``LATE_S``."""
        work, credit = self._work.get(hk), self.credit(hk)
        if self.paused(hk, now) or (late and (work is None or now - work.gave > LATE_S)):
            return -math.inf
        if work is None:
            return credit
        return credit + (work.delivered - work.let_go) * 0.5 ** (max(0.0, now - work.at) / HALF_LIFE_S)

    def snapshot(self) -> dict:
        return dict(self._level)

    def restore(self, d: dict) -> None:
        self._level = {str(k): float(v) for k, v in d.items()}

    def work_snapshot(self) -> dict:
        return {hk: astuple(work) for hk, work in self._work.items()}

    def failed_snapshot(self) -> list:
        return sorted(self._failed)

    def restore_failed(self, hks) -> None:
        self._failed = {str(hk) for hk in hks}

    def restore_work(self, d: dict) -> None:
        self._work = {hk: Work(*v) for hk, v in d.items()}
