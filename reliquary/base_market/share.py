"""Which miner a job just queued is for, when there are not enough of them: the one whose operator holds the least for
its size (``HoldCap``), the base task's jobs included, among those with room for it.

The jobs a miner asks for are dealt out in turn, on paper, to it and to the miners that hold less. It gets its own; the
others wait ``CLIENT_WAIT_S`` or ``BASE_WAIT_S`` for theirs to call. After that a job is anybody's: none is ever kept
back for want of a taker, and with jobs enough for all none is kept at all.

A customer's job would wait behind all that a miner near its limit (``NEARLY_FULL``) holds: it is left for a while
(``KEPT_S``, or ``KEPT_SHARE`` of its lease) to those that hold less, whose engines may be full now but soon end a job."""
from __future__ import annotations

import heapq
from collections.abc import Mapping
from dataclasses import dataclass

CLIENT_WAIT_S, BASE_WAIT_S = 5.0, 10.0      # a miner with room calls every second or two
NEARLY_FULL = 0.8


@dataclass
class Other:
    """Another miner, the room it had at its last call, and what it may still take: units of customers' jobs and of any."""
    hotkey: str
    operator: str
    jobs: int
    tokens: float
    context: float
    images: int
    client_units: float
    units: float
    first: bool = True         # served first for its offer (``BaseMarket._kept``)
    idle: bool = False         # it takes one job of any size


class Share:
    def __init__(self, operator: str, others: list[Other], held: Mapping[str, int], may: Mapping[str, float],
                 size: Mapping[str, float]) -> None:
        self.operator, self.held, self.may, self.size = operator, dict(held), may, size
        self._by = {o.hotkey: o for o in others}
        self._heap = [(self._filled(o.operator), n, o) for n, o in enumerate(others)
                      if o.operator != operator and o.jobs > 0]
        heapq.heapify(self._heap)

    def _filled(self, operator: str) -> float:
        return self.held.get(operator, 0) / self.size[operator]

    def _nearly_full(self, operator: str) -> bool:
        return self.held.get(operator, 0) >= NEARLY_FULL * self.may[operator]

    def took(self, job) -> None:
        """The miner that asks got ``job``."""
        self.held[self.operator] = self.held.get(self.operator, 0) + job.num_samples

    def kept_for(self, hotkey: str, job, need: float) -> None:
        """``job`` already waits for ``hotkey`` (``BaseMarket._awaits``)."""
        if (other := self._by.get(hotkey)) is not None:
            self._give(other, job, need)

    def behind_too_much(self, job, *, first_only: bool = False) -> bool:
        """The customer's ``job`` would wait less with another miner, room now or not."""
        return self._nearly_full(self.operator) and any(
            not self._nearly_full(o.operator) and job.units <= o.client_units and (o.first or not first_only)
            and len(job.prompt_tokens) + job.max_tokens <= o.context and len(job.images) <= o.images
            for o in self._by.values() if o.operator != self.operator)

    def for_another(self, job, need: float, *, first_only: bool = False) -> bool:
        """``job`` is dealt to a miner that holds less than the one that asks."""
        mine, passed, dealt = self._filled(self.operator), [], False
        while self._heap and not dealt:
            filled, n, other = heapq.heappop(self._heap)
            now = self._filled(other.operator)
            if other.jobs <= 0:
                continue
            if now > filled:                                    # its operator got one meanwhile
                heapq.heappush(self._heap, (now, n, other))
                continue
            if filled >= mine:
                heapq.heappush(self._heap, (filled, n, other))
                break
            dealt = self._deal(other, job, need, first_only)
            if other.jobs > 0:
                passed.append((self._filled(other.operator), n, other))
        for entry in passed:
            heapq.heappush(self._heap, entry)
        return dealt

    def _deal(self, other: Other, job, need: float, first_only: bool) -> bool:
        background, held = job.job_class == "background", self.held.get(other.operator, 0)
        if (len(job.prompt_tokens) + job.max_tokens > other.context or len(job.images) > other.images
                or (need > other.tokens and not other.idle) or (first_only and not other.first)
                or held + job.num_samples > self.may[other.operator]
                or (other.units <= 0 if background else job.units > other.client_units)):
            return False
        self._give(other, job, need)
        return True

    def _give(self, other: Other, job, need: float) -> None:
        other.jobs, other.tokens, other.idle = other.jobs - 1, max(0.0, other.tokens - need), False
        other.units -= job.units
        if job.job_class != "background":
            other.client_units -= job.units
        self.held[other.operator] = self.held.get(other.operator, 0) + job.num_samples
