"""How many sequences each miner really runs at once, and so how many it may hold (``BatchCap``).

A delivered job says how long its longest sequence was and how long the miner had it: ``wait + tokens / v``, ``v`` its
engine's speed per sequence. Two readings of ``v``, and the faster one counts: the quarter of its jobs that waited
least (an engine that takes the newest first), and the slope of the times on the lengths, which a wait that every job
has leaves as it is (one that takes them in order). The time its sequences took at that speed, over the time they were
delivered in, is how many ran at once: its batch. What waited in its hands is not in it: holding more does not raise it.

An operator (a coldkey) may hold ``multiple`` times what its hotkeys run, and ``FLOOR_SEQUENCES`` at least: a queue in
front of its engines, the error of the estimate, and the room to grow (each delivery of a wider engine raises it)."""
from __future__ import annotations

import logging
import math
from collections import deque
from collections.abc import Callable, Mapping

logger = logging.getLogger(__name__)

MULTIPLE = 3.0                 # times what an operator runs that it may hold
FLOOR_SEQUENCES = 192          # always allowed, a new operator's too: 48 jobs of 4 sequences (our miner holds 32)
WINDOW_S = 1800.0              # the deliveries a batch is read from
SPAN_MIN_S = 300.0             # over no less than this: a first burst is no pace
JOBS_MIN = 8                   # jobs a miner's own speed needs
SLOPE_JOBS_MIN, SLOPE_SURE = 30, 4.0      # a slope needs this many jobs, and to be this many times its error
LONG_TOKENS = 500              # a shorter job's time is mostly its prompt's and the network's
SLOWER_THAN_FLEET = 4.0        # a miner's speed counts as no less than the fleet's over this: a miner that delivers
                               # late on purpose would seem to run more
HALF_LIFE_S = 6 * 3600.0       # a batch once measured counts half as much this much later: no work is no smaller engine
TELL_EVERY_S = 600.0           # an operator at its limit is logged this often
EVERY_S = 10.0                 # a batch is measured again at most this often


class BatchCap:
    def __init__(self, *, clock: Callable[[], float], coldkey_of: Callable[[str], str | None] = lambda hk: None,
                 multiple: float = MULTIPLE, floor: int = FLOOR_SEQUENCES) -> None:
        self.clock, self.coldkey_of, self.multiple, self.floor = clock, coldkey_of, multiple, floor
        self._jobs: dict[str, deque] = {}                      # hotkey -> (at, seconds held, tokens, longest)
        self._batch: dict[str, tuple[float, float]] = {}       # hotkey -> its batch, when it was measured
        self._measured_at = -math.inf
        self._told: dict[str, float] = {}                      # operator -> its last refusal logged

    @property
    def on(self) -> bool:
        return self.multiple > 0

    def operator(self, hotkey: str) -> str:
        return self.coldkey_of(hotkey) or hotkey

    def delivered(self, hotkey: str, leased_at: float, counts: list[int]) -> None:
        """A job of ``counts`` tokens per sequence, leased at ``leased_at``, delivered now."""
        now = self.clock()
        self._jobs.setdefault(hotkey, deque()).append((now, max(1.0, now - leased_at), sum(counts), max(counts)))

    # ---- the measure -----------------------------------------------------------------------------------------
    def _measure(self) -> None:
        now = self.clock()
        if now - self._measured_at < EVERY_S:
            return
        self._measured_at = now
        for hotkey, jobs in list(self._jobs.items()):
            while jobs and now - jobs[0][0] > WINDOW_S:
                jobs.popleft()
            if not jobs:
                del self._jobs[hotkey]
        speeds = {hk: v for hk, jobs in self._jobs.items() if (v := _speed(jobs)) is not None}
        if not speeds:
            return
        fleet = sorted(speeds.values())[len(speeds) // 2]
        for hotkey, jobs in self._jobs.items():
            if hotkey not in speeds:
                continue
            speed = max(speeds[hotkey], fleet / SLOWER_THAN_FLEET)
            began = max(now - WINDOW_S, min(at - seconds for at, seconds, _, _ in jobs))
            ran = sum(tokens for _, _, tokens, _ in jobs) / speed / max(SPAN_MIN_S, now - began)
            self._batch[hotkey] = max(ran, self._aged(hotkey, now)), now
        self._batch = {hk: b for hk, b in self._batch.items() if self._aged(hk, now) >= 0.5}

    def _aged(self, hotkey: str, now: float) -> float:
        batch, at = self._batch.get(hotkey, (0.0, now))
        return batch * 0.5 ** (max(0.0, now - at) / HALF_LIFE_S)

    # ---- reads -----------------------------------------------------------------------------------------------
    def batch(self, hotkey: str) -> float:
        """The sequences ``hotkey`` runs at once (0: not measured yet)."""
        self._measure()
        return self._aged(hotkey, self.clock())

    def limit(self, hotkey: str) -> float:
        """The sequences all the hotkeys of ``hotkey``'s operator may hold together."""
        if not self.on:
            return math.inf
        self._measure()
        now, operator = self.clock(), self.operator(hotkey)
        ran = sum(self._aged(hk, now) for hk in self._batch if self.operator(hk) == operator)
        return max(float(self.floor), self.multiple * ran)

    def full(self, hotkey: str, in_hand: Mapping) -> bool:
        """Its operator holds as many sequences of customers' jobs as it may (``in_hand``: the market's ``InHand``)."""
        if not self.on:
            return False
        operator = self.operator(hotkey)
        held = sum(j.num_samples for hk, hand in in_hand.items() if self.operator(hk) == operator
                   for jobs in hand.jobs.values() for j in jobs)
        return held >= self.limit(hotkey)

    def note_refused(self, hotkey: str, held: int, limit: float) -> None:
        operator, now = self.operator(hotkey), self.clock()
        if now - self._told.get(operator, -math.inf) >= TELL_EVERY_S:
            self._told[operator] = now
            logger.info("operator %s holds %d sequences, may hold %.0f (its hotkeys run %.0f at once): no more for now",
                        operator[:12], held, limit, sum(self._aged(hk, now) for hk in self._batch
                                                        if self.operator(hk) == operator))

    # ---- state -----------------------------------------------------------------------------------------------
    def snapshot(self) -> dict:
        return {hk: list(b) for hk, b in self._batch.items()}

    def restore(self, d: Mapping) -> None:
        self._batch = {str(hk): (float(b[0]), float(b[1])) for hk, b in d.items()}


def _speed(jobs) -> float | None:
    """Tokens per second of one sequence, from the quarter of ``jobs`` that waited least; the long ones if enough."""
    long = [j for j in jobs if j[3] >= LONG_TOKENS]
    used = long if len(long) >= JOBS_MIN else jobs
    if len(used) < JOBS_MIN:
        return None
    speeds = sorted((longest / seconds for _, seconds, _, longest in used), reverse=True)
    return max(speeds[len(speeds) // 4], _slope_speed(used))


def _slope_speed(jobs) -> float:
    """``v`` from the line of the times on the lengths, 0 when it is not sure (few jobs, lengths too alike, an engine
    that returns its jobs in rounds)."""
    n = len(jobs)
    if n < SLOPE_JOBS_MIN:
        return 0.0
    x, y = [j[3] for j in jobs], [j[1] for j in jobs]
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx <= 0:
        return 0.0
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx
    error = math.sqrt(sum((b - my - slope * (a - mx)) ** 2 for a, b in zip(x, y)) / (n - 2) / sxx)
    return 1.0 / slope if slope > 0 and slope >= SLOPE_SURE * error else 0.0
