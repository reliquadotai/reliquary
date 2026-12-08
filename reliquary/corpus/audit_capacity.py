"""Audit cards per task (design-audit-capacity, 2026-12-07).

A task needs the audit cards that keep up with what its miners produce, at its audit share: ``produced x q / C``
cards, ``C`` the completion tokens per second one card audits. With a target in validated tokens per minute ``D``,
it needs only what reaches ``D`` at its validation rate ``v`` (validated / produced tokens). Never more than its
cap ``K`` (the cards it paid for). A model's cards are the sum of its tasks', rounded once.
"""
from __future__ import annotations

import collections
import math
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

WINDOW_SECONDS = 3600.0
# Produced tokens below which a task's validation rate is not read yet.
MIN_PRODUCED_TOKENS = 50_000
# The lowest validation rate a target is converted at: a judge rejecting nearly everything must not ask for the fleet.
V_FLOOR = 0.05
# A model's summed need is rounded up past this slack only: 2.0000001 cards is 2.
ROUND_SLACK = 0.05
# Once a task's production is measured, the supply it is sized on is at most this many times it: room to grow (the
# fleet adds cards, the leases follow), never the whole waitlist and open offers, which need not deliver.
SUPPLY_HEADROOM = 2.0


class TaskRates:
    """A task's validated and produced tokens over a rolling window, from cumulative counts."""

    def __init__(self, *, window_seconds: float = WINDOW_SECONDS) -> None:
        self._window = float(window_seconds)
        self._samples: collections.deque[tuple[float, float | None, float]] = collections.deque()

    def observe(self, now: float, *, validated_tokens: float | None, produced_tokens: float) -> None:
        self._samples.append((float(now), None if validated_tokens is None else float(validated_tokens),
                              float(produced_tokens)))
        cutoff = now - self._window
        # Keep the newest sample at or before the cutoff: the window's base.
        while len(self._samples) >= 2 and self._samples[1][0] <= cutoff:
            self._samples.popleft()

    def _span(self, validated: bool) -> tuple[float, float, float] | None:
        """(seconds, validated delta, produced delta) between the window's base and its newest sample."""
        rows = [s for s in self._samples if s[1] is not None] if validated else list(self._samples)
        if len(rows) < 2 or rows[-1][0] <= rows[0][0]:
            return None
        first, last = rows[0], rows[-1]
        dv = None if not validated else max(0.0, last[1] - first[1])
        return last[0] - first[0], dv, max(0.0, last[2] - first[2])

    def produced_per_second(self) -> float | None:
        span = self._span(False)
        return None if span is None else span[2] / span[0]

    def validated_per_minute(self) -> float | None:
        span = self._span(True)
        return None if span is None else span[1] / span[0] * 60.0

    def validation_rate(self) -> float | None:
        span = self._span(True)
        if span is None or span[2] < MIN_PRODUCED_TOKENS:
            return None
        return min(1.0, span[1] / span[2])


def task_cards(*, card_tps: float | None, q: float, supply_tps: float | None, v: float | None,
               target_per_minute: float | None, cap: int) -> float | None:
    """The audit cards (fractional) a task needs; None while the card's speed or any need is unknown."""
    if not card_tps or card_tps <= 0:
        return None
    produce = supply_tps
    if target_per_minute is not None:
        need = target_per_minute / 60.0 / max(V_FLOOR, 1.0 if v is None else v)
        produce = need if produce is None else min(produce, need)
    if produce is None:
        return None
    return min(float(cap), max(0.0, produce) * max(0.0, q) / card_tps)


def model_cards(needs: Iterable[float | None], *, max_executors: int) -> int | None:
    """A model's cards: its tasks' needs summed and rounded once, at least 1, at most ``max_executors``; None
    when no task's need is known (the fleet keeps what it has)."""
    known = [n for n in needs if n is not None]
    if not known:
        return None
    return min(max_executors, max(1, math.ceil(sum(known) - ROUND_SLACK)))


@dataclass(frozen=True)
class TaskFacts:
    """A task's numbers at one status pass: its model (``repo@revision``), cap ``K`` (cards), target ``D``
    (validated tokens per minute, None without one), audit share ``q``, supply (tokens per second its contracts,
    waitlist and offers can produce, None unmeasured) and its cumulative validated and produced tokens."""
    job_id: str
    model: str
    cap: int
    target_per_minute: float | None
    q: float
    supply_tps: float | None
    validated_tokens: float | None
    produced_tokens: float
    # Every prompt complete: it leases nothing more and wants no card.
    complete: bool = False


class CapacityBook:
    """The control's view: each task's rates over the window, its cards, and each model's sum."""

    def __init__(self, *, clock: Callable[[], float] = time.time, window_seconds: float = WINDOW_SECONDS) -> None:
        self._clock, self._window = clock, window_seconds
        self._rates: dict[str, TaskRates] = {}

    def assess(self, tasks: Iterable[TaskFacts], card_tps: Mapping[str, float | None], *,
               max_executors: int) -> tuple[dict[str, dict], dict[str, int | None]]:
        """Per job, what it publishes (``capacity`` in the control status); per model, the cards it wants (None
        while unknown)."""
        now = self._clock()
        jobs: dict[str, dict] = {}
        needs: dict[str, list[float | None]] = {}
        seen = set()
        for t in tasks:
            seen.add(t.job_id)
            rates = self._rates.setdefault(t.job_id, TaskRates(window_seconds=self._window))
            rates.observe(now, validated_tokens=t.validated_tokens, produced_tokens=t.produced_tokens)
            v = rates.validation_rate()
            card = card_tps.get(t.model)
            produced = rates.produced_per_second()
            sizing = t.supply_tps
            if sizing is not None and produced:
                sizing = min(sizing, produced * SUPPLY_HEADROOM)
            cards = 0.0 if t.complete else task_cards(
                card_tps=card, q=t.q, supply_tps=sizing, v=v, target_per_minute=t.target_per_minute, cap=t.cap)
            needs.setdefault(t.model, []).append(cards)
            jobs[t.job_id] = {
                "target_validated_tokens_per_minute": t.target_per_minute,
                "validated_tokens_per_minute": rates.validated_per_minute(),
                "produced_tokens_per_second": produced, "sizing_tokens_per_second": sizing,
                "complete": t.complete,
                "validation_rate": v, "audit_share": t.q, "supply_tokens_per_second": t.supply_tps,
                "card_tokens_per_second": card, "cards_wanted": cards, "cards_cap": t.cap,
            }
        for job in [j for j in self._rates if j not in seen]:
            del self._rates[job]
        return jobs, {model: model_cards(n, max_executors=max_executors) for model, n in needs.items()}


__all__ = ["MIN_PRODUCED_TOKENS", "ROUND_SLACK", "SUPPLY_HEADROOM", "V_FLOOR", "WINDOW_SECONDS", "CapacityBook", "TaskFacts",
           "TaskRates", "model_cards", "task_cards"]
