"""What each miner really delivers, and so how much work it may hold (``HoldCap``), and how long the jobs really are
(``Lengths``).

An operator (a coldkey, all its hotkeys together) may hold the sequences it delivers in the time a job should take: its
longest sequence at ``SLOW_TOK_S``, a wide engine's speed, and ``AHEAD_S`` of work in front. An engine that is never
short of work holds less than that, whatever the length of the answers. What a miner declares changes nothing: holding
more raises no limit, delivering more does.

The measure is what was delivered over the last ``WINDOW_S``, the same time for all, so that it adds up: one engine
counts once however many hotkeys or coldkeys it delivers under, and whichever of them it moves its work to. A highest
pace kept for hours did not add up: an engine whose work went round its hotkeys counted for each of them, and so did
one read over the time since its first job, for a new hotkey. A new operator is measured in full after ``WINDOW_S``; it
may hold ``floor`` meanwhile. After a restart, what was measured before it counts, less and less, for one ``WINDOW_S``.

``filled`` is what it holds over what it may: the lowest is served first (``share.py``)."""
from __future__ import annotations

import logging
import math
from collections import deque
from collections.abc import Callable, Iterable, Mapping

logger = logging.getLogger(__name__)

MODES = ("enforce", "observe", "off")
SLOW_TOK_S = 15.0              # tokens a second of one sequence in a wide batch
AHEAD_S = 120.0                # the work an operator may have in front of its engines, and the calls between
FLOOR_SEQUENCES = 192          # always allowed, a new operator's too: 48 jobs of 4 sequences (our miner holds 32)
WINDOW_S = 1800.0              # the deliveries a pace is read from
SIZE_MIN = 16                  # an operator is never compared as smaller than this, nor a new one as bigger
START_SEQUENCES = 1024         # an operator not measured yet may hold this many when the market has just started
SPAN_MIN_S = 600.0             # over no less than this: a first burst is no pace
TELL_EVERY_S = 600.0           # an operator at its limit, and all the measures, are logged this often
EVERY_S = 10.0                 # a pace is measured again at most this often

KNOWN_SEQUENCES = 32           # delivered before an order's mean length is used
MARGIN = 1.15                  # a job counts for this much more than the mean: too many in an engine and it starts some over
RECENT_SEQUENCES = 256         # a delivery counts half as much after this many others
ORDERS_MAX = 512


class HoldCap:
    def __init__(self, *, clock: Callable[[], float], coldkey_of: Callable[[str], str | None] = lambda hk: None,
                 floor: int = FLOOR_SEQUENCES, mode: str = "enforce") -> None:
        if mode not in MODES:
            raise ValueError(f"batch limit mode {mode!r}")
        self.mode = mode
        self.clock, self.coldkey_of, self.floor = clock, coldkey_of, floor
        self._jobs: dict[str, deque] = {}                      # hotkey -> (at, leased at, sequences, tokens, longest)
        self._may: dict[str, float] = {}                       # hotkey -> the sequences it may hold, as last measured
        self._before: dict[str, float] = {}                    # hotkey -> its measure before this start
        self._started = clock()
        self._measured_at = -math.inf
        self._since: float | None = None                       # the first delivery seen: none is known before it
        self._restored: set[str] = set()                       # the hotkeys measured before this start
        self._told_all = -math.inf
        self._told: dict[str, float] = {}                      # operator -> its last refusal logged
        self._left: dict[str, int] = {}                        # operator -> jobs others came first for, since told

    @property
    def on(self) -> bool:
        return self.mode != "off"

    @property
    def enforced(self) -> bool:
        return self.mode == "enforce"

    def operator(self, hotkey: str) -> str:
        return self.coldkey_of(hotkey) or hotkey

    def delivered(self, hotkey: str, leased_at: float, counts: list[int]) -> None:
        """A job of ``counts`` tokens per sequence, leased at ``leased_at``, delivered now."""
        now = self.clock()
        if self._since is None:
            self._since = now
        jobs = self._jobs.setdefault(hotkey, deque())
        jobs.append((now, leased_at, len(counts), sum(counts), max(counts)))
        while now - jobs[0][0] > WINDOW_S:                     # here too: nothing reads the measure when it is off
            jobs.popleft()

    # ---- the measure -----------------------------------------------------------------------------------------
    def _measure(self) -> None:
        now = self.clock()
        if now - self._measured_at < EVERY_S:
            return
        self._measured_at = now
        told, may = [], {}
        for hotkey, jobs in list(self._jobs.items()):
            while jobs and now - jobs[0][0] > WINDOW_S:
                jobs.popleft()
            if not jobs:
                del self._jobs[hotkey]
                continue
            # The same time for all: before ``_since`` nothing is known.
            span = max(SPAN_MIN_S, now - max(now - WINDOW_S, self._since))
            # Each sequence for the time it should take: a sum over the jobs, as the measure of the operator is one.
            may[hotkey] = sum(sequences * (AHEAD_S + longest / SLOW_TOK_S)
                              for _, _, sequences, _, longest in jobs) / span
            told.append(f"{hotkey[:8]} of {self.operator(hotkey)[:8]} may {self._read(hotkey, may, now):.0f} "
                        f"({sum(job[3] for job in jobs) / span:.0f} tok/s, "
                        f"{sum(job[4] for job in jobs) / len(jobs):.0f} tokens the longest, {len(jobs)} jobs)")
        self._may = may
        fade = self._fade(now)
        self._before = {hk: m for hk, m in self._before.items() if fade > 0.0}
        if told and now - self._told_all >= TELL_EVERY_S and now - self._since >= SPAN_MIN_S:
            self._told_all = now
            logger.info("holds (%s): %s", self.mode, "; ".join(sorted(told)))
            if self._left:
                logger.info("holds (%s): jobs others came first for: %s", self.mode, ", ".join(
                    f"{operator[:8]} {n}" for operator, n in sorted(self._left.items())))
                self._left = {}

    def _fade(self, now: float) -> float:
        """What counts still of the measures from before this start."""
        return max(0.0, 1.0 - (now - self._started) / WINDOW_S)

    def _read(self, hotkey: str, may: Mapping[str, float], now: float) -> float:
        return max(may.get(hotkey, 0.0), self._before.get(hotkey, 0.0) * self._fade(now))

    # ---- reads -----------------------------------------------------------------------------------------------
    def measured(self, operator: str) -> float:
        """The sequences ``operator`` may hold by what it delivers alone (0: nothing yet)."""
        self._measure()
        now = self.clock()
        return sum(self._read(hk, self._may, now) for hk in {*self._may, *self._before}
                   if self.operator(hk) == operator)

    def may_hold(self, operator: str) -> float:
        return max(float(self.floor), self.measured(operator))

    def size(self, operator: str) -> float:
        """What it holds is compared with this, not with ``floor``, or a small engine at work would look empty."""
        return max(float(min(self.floor, SIZE_MIN)), self.measured(operator))

    def limit(self, hotkey: str) -> float:
        """The sequences all the hotkeys of ``hotkey``'s operator may hold together."""
        if not self.on:
            return math.inf
        operator, now = self.operator(hotkey), self.clock()
        if (self._since is None or now - self._since < SPAN_MIN_S) and not any(
                self.operator(hk) == operator for hk in self._restored):
            return max(START_SEQUENCES, self.may_hold(operator))        # not measured yet is not small
        return self.may_hold(operator)

    def full(self, hotkey: str, in_hand: Mapping) -> bool:
        """Its operator holds as many sequences of customers' jobs as it may (``in_hand``: the market's ``InHand``)."""
        if not self.enforced:
            return False
        operator = self.operator(hotkey)
        held = sum(j.num_samples for hk, hand in in_hand.items() if self.operator(hk) == operator
                   for jobs in hand.jobs.values() for j in jobs)
        return held >= self.limit(hotkey)

    def note_refused(self, hotkey: str, held: int, limit: float) -> None:
        operator, now = self.operator(hotkey), self.clock()
        if now - self._told.get(operator, -math.inf) >= TELL_EVERY_S:
            self._told[operator] = now
            logger.info("operator %s holds %d sequences, may hold %.0f: %s", operator[:12], held, limit,
                        "no more for now" if self.enforced else "observed, not refused")

    def note_left(self, hotkey: str) -> None:
        """A job that another miner, with less in hand, comes first for."""
        operator = self.operator(hotkey)
        self._left[operator] = self._left.get(operator, 0) + 1

    # ---- state -----------------------------------------------------------------------------------------------
    def snapshot(self) -> dict:
        self._measure()
        now = self.clock()
        # hotkey -> [measure, when]: before 28 December, its highest measure; a market rolled back reads this one so.
        return {hk: [self._read(hk, self._may, now), now] for hk in {*self._may, *self._before}}

    def restore(self, d: Mapping) -> None:
        self._before = {str(hk): float(m[0]) for hk, m in d.items()}
        self._restored = set(self._before)
        self._started = self.clock()


def rise(held: Iterable[tuple[float, float, float]]) -> float:
    """How much more of an engine's space the jobs in hand will take at the most, from now on. Of each: the tokens it
    should come to, those it has written, and the seconds it still takes. All write on at once, and one that ends gives
    its space back: jobs leased together all come to their full length, those of an engine at work make room for one
    another."""
    held = sorted((job for job in held if job[2] > 0.0), key=lambda job: job[2])
    growing, given_back, most = sum((tokens - written) / left for tokens, written, left in held), 0.0, 0.0
    for tokens, written, left in held:
        most = max(most, growing * left - given_back)
        growing, given_back = growing - (tokens - written) / left, given_back + written
    return most


class Lengths:
    """The mean tokens of a delivered sequence, per order, and for the base task's orders together, and the speed each
    miner writes one at. A job may write up to its ``max_tokens``; counted for that much, an engine looked full with a
    third of its space in use."""

    def __init__(self) -> None:
        self._of: dict[str, list[float]] = {}                  # order -> tokens, sequences (both fade), sequences seen
        self._space: dict[str, float] = {}                     # hotkey -> its engine's space in tokens
        self._speed: dict[str, list[float]] = {}               # hotkey -> its mean tokens, seconds (both fade)

    @staticmethod
    def _key(job) -> str:
        return "" if job.job_class == "background" else job.order_id

    def delivered(self, job, counts: list[int], hotkey: str, seconds: float) -> None:
        """``job``, ``counts`` tokens per sequence, delivered by ``hotkey`` ``seconds`` after its lease."""
        book = self._of.pop(self._key(job), [0.0, 0.0, 0.0])
        left = 0.5 ** (len(counts) / RECENT_SEQUENCES)
        self._of[self._key(job)] = [book[0] * left + sum(counts), book[1] * left + len(counts), book[2] + len(counts)]
        tokens, took = self._speed.pop(hotkey, [0.0, 0.0])
        self._speed[hotkey] = [tokens * left + sum(counts) / len(counts), took * left + max(0.0, seconds)]
        for book in (self._of, self._speed):
            while len(book) > ORDERS_MAX:
                del book[next(iter(book))]

    def tokens(self, job) -> float:
        """What one sequence of ``job`` should write: its ``max_tokens`` until enough of its order is delivered."""
        tokens, sequences, seen = self._of.get(self._key(job), (0.0, 0.0, 0.0))
        return min(job.max_tokens, tokens / sequences) if seen >= KNOWN_SEQUENCES else job.max_tokens

    def mean(self, order_id: str) -> float:
        """The mean tokens of a sequence of a customer's order (infinite until enough of them are delivered)."""
        tokens, sequences, seen = self._of.get(order_id, (0.0, 0.0, 0.0))
        return tokens / sequences if seen >= KNOWN_SEQUENCES else math.inf

    def space(self, hotkey: str, free: float, needs: float) -> float:
        """The space of ``hotkey``'s engine: the most it ever said was ``free``. At its first call it may be at work:
        the ``needs`` of the jobs it holds are in it too."""
        self._space[hotkey] = max(free, self._space.get(hotkey, free + needs))
        return self._space[hotkey]

    def speed(self, hotkey: str) -> float | None:
        """The mean tokens of a sequence over the seconds of its job, all that ``hotkey`` delivers: its wait for the
        engine and the longest of the job are in it. None before its first delivery."""
        tokens, took = self._speed.get(hotkey, (0.0, 0.0))
        return tokens / took if tokens and took else None

    def snapshot(self) -> dict:
        return {"of": dict(self._of), "space": dict(self._space), "speed": dict(self._speed)}

    def restore(self, d: Mapping) -> None:
        self._of = {str(k): [float(x) for x in v] for k, v in (d.get("of") or {}).items()}
        self._space = {str(k): float(v) for k, v in (d.get("space") or {}).items()}
        self._speed = {str(k): [float(x) for x in v] for k, v in (d.get("speed") or {}).items()}
