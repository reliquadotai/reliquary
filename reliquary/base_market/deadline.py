"""How fast customers' work must go to be done in time, and so how many miners it needs (``Targets``).

An evaluation or batch order aims to be done within ``DEADLINE_TIMES`` what the whole fleet would take for it, no less
than ``DEADLINE_MIN_S``, and never past its own deadline: the time of the audit included. The aim is set once, when the
real length of its answers is known: the fleet's measured pace moves with what it is given. What it has left over the
time it has left is the pace it needs. The market reserves its jobs for the cheapest miners that deliver that pace
together (``Admission.first_to``); the next one comes in only when they do not. An order with no more time than one job
and its audit take is late: its jobs are anybody's."""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from reliquary.base_market.intake import DEADLINE_MIN_S, DEADLINE_TIMES

logger = logging.getLogger(__name__)

EARLY = 0.1              # this share of its time is kept in hand: the measures are late and miners slow down
TAIL_SHARE = 0.5         # a job and its audit are never counted for more of an order's time than this


@dataclass
class Target:
    at: float            # when the order should be done
    pace: float          # the pace it needs until then
    late: bool


class Targets:
    def __init__(self, *, clock: Callable[[], float]) -> None:
        self.clock = clock
        self._begun: dict[str, float] = {}           # order -> when it was first seen here
        self._at: dict[str, float] = {}              # order -> its aim, once set
        self._now: dict[str, Target] = {}

    def update(self, orders: Mapping[str, tuple[float, float, float, float, bool]], *, fleet_pace: float) -> float:
        """``orders``: of each, its work left (``work.effort``), that of the whole order, its own
        deadline, the seconds one of its jobs and the audit take, and whether the length of its answers is known.
        Returns the pace all of them need."""
        now, targets = self.clock(), {}
        self._begun = {order: self._begun.get(order, now) for order in orders}
        self._at = {order: at for order, at in self._at.items() if order in orders}
        for order, (left, whole, deadline_at, tail_s, known) in orders.items():
            whole_s = DEADLINE_TIMES * whole / fleet_pace if fleet_pace > 0 else math.inf
            aim = self._at.get(order, self._begun[order] + max(DEADLINE_MIN_S, whole_s))
            if known and math.isfinite(aim):
                self._at.setdefault(order, aim)
            at = min(aim, deadline_at)
            if math.isinf(at):                       # nothing measured, nothing promised: no reason to wait
                at = now
            given = max(0.0, at - self._begun[order])
            time_left = at - min(EARLY * given + tail_s, TAIL_SHARE * given) - now
            late = left > 0 and time_left <= 0
            targets[order] = Target(at, 0.0 if late else left / max(time_left, 1.0), late)
            if late and not (order in self._now and self._now[order].late):
                logger.info("order %s is late (%.0f tokens left, aimed at %.0f s from now): open to every miner",
                            order, left, at - now)
        self._now = targets
        return sum(t.pace for t in targets.values())

    def late(self, order: str) -> bool:
        return order in self._now and self._now[order].late

    def view(self) -> dict:
        return {order: {"at": t.at, "pace": round(t.pace, 1), "late": t.late} for order, t in self._now.items()}

    def snapshot(self) -> dict:
        return {order: [begun, self._at.get(order)] for order, begun in self._begun.items()}

    def restore(self, d: Mapping) -> None:
        self._begun = {str(k): float(begun) for k, (begun, _) in d.items()}
        self._at = {str(k): float(at) for k, (_, at) in d.items() if at is not None}
