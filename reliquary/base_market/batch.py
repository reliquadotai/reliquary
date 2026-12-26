"""How many sequences each miner really runs at once, and so how many it may hold (``BatchCap``).

A delivered job says how long its longest sequence was and how long the miner had it: ``wait + tokens / v``, ``v`` its
engine's speed per sequence. ``v`` is read from the quarter of its jobs that waited least: a wait only makes it look
slower, never faster, so a miner is not measured smaller than it is, whatever the order it runs its jobs in. The time
its sequences took at that speed, over the time they were delivered in, is how many ran at once: its batch.

A miner whose jobs all wait looks slow, and so wide: its speed counts as no less than half the fleet's. That bounds a
queue run in order to twice its batch, and an engine really slower than that is still allowed what it runs, down to a
sixth of the fleet's speed (``MULTIPLE`` times two).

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
SPAN_MIN_S = 600.0             # over no less than this: a first burst is no pace
JOBS_MIN = 8                   # jobs a miner's own speed needs
LONG_TOKENS = 500              # a shorter job's time is mostly its prompt's and the network's
SLOWER_THAN_FLEET = 2.0        # a miner's speed counts as no less than the fleet's over this
HALF_LIFE_S = 6 * 3600.0       # a batch once measured counts half as much this much later: no work is no smaller engine
TELL_EVERY_S = 600.0           # an operator at its limit, and all the measures, are logged this often
EVERY_S = 10.0                 # a batch is measured again at most this often


class BatchCap:
    def __init__(self, *, clock: Callable[[], float], coldkey_of: Callable[[str], str | None] = lambda hk: None,
                 multiple: float = MULTIPLE, floor: int = FLOOR_SEQUENCES, mode: str = "enforce") -> None:
        if mode not in ("enforce", "observe"):
            raise ValueError(f"batch limit mode {mode!r}")
        self.mode = mode
        self.clock, self.coldkey_of, self.multiple, self.floor = clock, coldkey_of, multiple, floor
        self._jobs: dict[str, deque] = {}                      # hotkey -> (at, seconds held, tokens, longest)
        self._batch: dict[str, tuple[float, float]] = {}       # hotkey -> its batch, when it was measured
        self._measured_at = -math.inf
        self._since: float | None = None                       # the first delivery seen: none is known before it
        self._speeds: dict[str, float] = {}                    # hotkey -> tokens a second of one sequence, last read
        self._told_all = -math.inf
        self._restored: set[str] = set()                       # the hotkeys measured before this start
        self._told: dict[str, float] = {}                      # operator -> its last refusal logged

    @property
    def on(self) -> bool:
        return self.multiple > 0

    def operator(self, hotkey: str) -> str:
        return self.coldkey_of(hotkey) or hotkey

    def delivered(self, hotkey: str, leased_at: float, counts: list[int]) -> None:
        """A job of ``counts`` tokens per sequence, leased at ``leased_at``, delivered now."""
        now = self.clock()
        if self._since is None:
            self._since = now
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
        fleet = self._fleet(speeds)
        for hotkey, jobs in self._jobs.items():
            if hotkey not in speeds:
                continue
            speed = max(speeds[hotkey], fleet / SLOWER_THAN_FLEET)
            # Its deliveries before ``_since`` are not known: the time before it does not count either.
            began = max(now - WINDOW_S, self._since, min(at - seconds for at, seconds, _, _ in jobs))
            ran = sum(tokens for _, _, tokens, _ in jobs) / speed / max(SPAN_MIN_S, now - began)
            self._batch[hotkey] = max(ran, self._aged(hotkey, now)), now
        self._batch = {hk: b for hk, b in self._batch.items() if self._aged(hk, now) >= 0.5}

        self._speeds = speeds
        if now - self._told_all >= TELL_EVERY_S and now - self._since >= SPAN_MIN_S:
            self._told_all = now
            logger.info("batches (%s): %s", self.mode, "; ".join(
                f"{hk[:8]} of {self.operator(hk)[:8]} runs {self._aged(hk, now):.0f} "
                f"({speeds.get(hk, 0.0):.1f} tok/s each, {len(self._jobs.get(hk, ()))} jobs)" for hk in sorted(self._batch)))

    def _fleet(self, speeds: Mapping[str, float]) -> float:
        """The median operator's speed, each counted once whatever its hotkeys."""
        best: dict[str, float] = {}
        for hk, v in speeds.items():
            operator = self.operator(hk)
            best[operator] = max(v, best.get(operator, 0.0))
        return sorted(best.values())[len(best) // 2]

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
        if (self._since is None or now - self._since < SPAN_MIN_S) and not self._known(operator):
            return math.inf                 # the market just started: not measured yet is not small
        return max(float(self.floor), self.multiple * ran)

    def _known(self, operator: str) -> bool:
        """An operator measured before this start (``restore``)."""
        return any(self.operator(hk) == operator for hk in self._restored)

    def full(self, hotkey: str, in_hand: Mapping) -> bool:
        """Its operator holds as many sequences of customers' jobs as it may (``in_hand``: the market's ``InHand``).
        Never when the limit is only observed."""
        if not self.on or self.mode == "observe":
            return False
        operator = self.operator(hotkey)
        held = sum(j.num_samples for hk, hand in in_hand.items() if self.operator(hk) == operator
                   for jobs in hand.jobs.values() for j in jobs)
        return held >= self.limit(hotkey)

    def note_refused(self, hotkey: str, held: int, limit: float) -> None:
        operator, now = self.operator(hotkey), self.clock()
        if now - self._told.get(operator, -math.inf) >= TELL_EVERY_S:
            self._told[operator] = now
            logger.info("operator %s holds %d sequences, may hold %.0f (its hotkeys run %.0f at once): %s",
                        operator[:12], held, limit, sum(self._aged(hk, now) for hk in self._batch
                                                        if self.operator(hk) == operator),
                        "no more for now" if self.mode == "enforce" else "observed, not refused")

    # ---- state -----------------------------------------------------------------------------------------------
    def snapshot(self) -> dict:
        return {hk: list(b) for hk, b in self._batch.items()}

    def restore(self, d: Mapping) -> None:
        self._batch = {str(hk): (float(b[0]), float(b[1])) for hk, b in d.items()}
        self._restored = set(self._batch)


def _speed(jobs) -> float | None:
    """Tokens per second of one sequence, from the quarter of ``jobs`` that waited least; the long ones if enough."""
    long = [j for j in jobs if j[3] >= LONG_TOKENS]
    used = long if len(long) >= JOBS_MIN else jobs
    if len(used) < JOBS_MIN:
        return None
    speeds = sorted((longest / seconds for _, seconds, _, longest in used), reverse=True)
    return speeds[len(speeds) // 4]
