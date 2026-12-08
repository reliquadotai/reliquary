"""Demand for contract slots (design sections 7 and 8): how many lease slots a task needs, smoothed.

Orders read the audit card's pace and queue; RL reads the trainer's buffer budget. A ``Limiter`` keeps the
number from jittering: a dead band, and a bounded move per step.
"""
from __future__ import annotations

import math
import sqlite3
from typing import Callable, Protocol

QUEUE_MAX_CARD_SECONDS = 1800
QUEUE_TARGET_CARD_SECONDS = 600
PACE_EWMA_SECONDS = 1200
QUEUE_TAU_SECONDS = 900
STEP_FRACTION = 0.10
STEP_SECONDS = 300
DEAD_BAND = 0.10


class Demand(Protocol):
    def needed_slots(self, now: float) -> int | None: ...   # None: no signal yet
    def waiting_seconds(self, now: float) -> float: ...     # demand unmet, by the source's own measure


class Limiter:
    """First value passes; later a raw value within the dead band keeps the current one, otherwise the current
    one moves toward raw by at most max(1, round(fraction * current)) per step."""

    def __init__(self, *, fraction: float = STEP_FRACTION, step_seconds: float = STEP_SECONDS,
                 dead_band: float = DEAD_BAND):
        self.fraction, self.step_seconds, self.dead_band = fraction, step_seconds, dead_band
        self._current: int | None = None
        self._moved_at: float | None = None

    def apply(self, now: float, raw: int) -> int:
        cur = self._current
        if cur is None:
            self._current = raw
            return raw
        if abs(raw - cur) <= self.dead_band * cur:
            return cur
        if self._moved_at is not None and now - self._moved_at < self.step_seconds:
            return cur
        step = min(max(1, round(self.fraction * cur)), abs(raw - cur))
        self._current = cur + step if raw > cur else cur - step
        self._moved_at = now
        return self._current


class OrderDemand:
    def __init__(self, *, audit: Callable[[], tuple[float, float | None] | None],
                 backlog_tokens: Callable[[], float | None], q_avg: Callable[[], float],
                 slot_rate: Callable[[], float | None],
                 market_share: Callable[[], float | None] | None = None, clock: Callable[[], float],
                 share_caps: bool = True):
        """``share_caps=False``: ``market_share`` is still asked (the order reports to its market's pace) but does not
        cap the rate; the order is sized on ``audit``, its own cards."""
        self._audit, self._backlog, self._q_avg = audit, backlog_tokens, q_avg
        self._share_caps = share_caps
        self._slot_rate, self._market_share, self._clock = slot_rate, market_share, clock
        self._a_avg: float | None = None
        self._sampled_at: float | None = None
        self._limiter = Limiter()
        self._needed: int | None = None
        self._committed = 0
        self._short_since: float | None = None

    def _sample(self, now: float) -> None:
        got = self._audit()
        if got is None:
            return
        a = got[0]
        if self._a_avg is None:
            self._a_avg = a
        else:
            w = 1 - math.exp(-max(0.0, now - self._sampled_at) / PACE_EWMA_SECONDS)
            self._a_avg += w * (a - self._a_avg)
        self._sampled_at = now

    def needed_slots(self, now: float) -> int | None:
        self._sample(now)
        slot_rate = self._slot_rate()
        if self._a_avg is None or not slot_rate:
            return None
        a = self._a_avg
        target = QUEUE_TARGET_CARD_SECONDS * a
        queue = self._backlog()
        queue = target if queue is None else min(queue, QUEUE_MAX_CARD_SECONDS * a)
        rate = a / max(self._q_avg(), 1e-9) + (target - queue) / QUEUE_TAU_SECONDS
        if self._market_share is not None:
            share = self._market_share()
            if share is not None and self._share_caps:
                rate = min(rate, share)
        self._needed = self._limiter.apply(now, math.ceil(max(rate, 0.0) / slot_rate))
        self._track(now)
        return self._needed

    def note_committed(self, slots: int) -> None:
        self._committed = slots
        self._track(self._clock())

    def _track(self, now: float) -> None:
        if self._needed is not None and self._needed > self._committed:
            if self._short_since is None:
                self._short_since = now
        else:
            self._short_since = None

    def waiting_seconds(self, now: float) -> float:
        return 0.0 if self._short_since is None else max(0.0, now - self._short_since)


class RlDemand:
    def __init__(self, *, budget: Callable[[], int], trainer_waiting: Callable[[], float]):
        self._budget, self._trainer_waiting = budget, trainer_waiting
        self._limiter = Limiter()

    def needed_slots(self, now: float) -> int | None:
        return self._limiter.apply(now, int(self._budget()))

    def waiting_seconds(self, now: float) -> float:
        return self._trainer_waiting()


def rl_trainer_waiting(db_path, clock: Callable[[], float]) -> Callable[[], float]:
    """Seconds since the open ``rl_trainer_waits`` row began, 0 when none (read-only; never drains)."""
    def waiting() -> float:
        try:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                row = con.execute("SELECT MIN(start) FROM rl_trainer_waits WHERE end IS NULL").fetchone()
            finally:
                con.close()
        except sqlite3.Error:
            return 0.0
        return 0.0 if row is None or row[0] is None else max(0.0, clock() - row[0])
    return waiting
