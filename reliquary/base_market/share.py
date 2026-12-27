"""Which miner a job just queued is for, when there are not enough of them: the one whose operator holds the least for
its size (``HoldCap``), the base task's jobs included, among those with room for it.

From the offers' date, a customer's job goes first to the lowest price, by steps (``admission.price_step``), and only
then to the one that holds the least. A price counts only while its miner holds less than it delivers in the time a job
should take (``HoldCap.size``): past that the job would wait, whatever it costs. An agent's turn takes room there is
now; any other job also waits, no longer, for a cheaper miner that should end a job by then: with every engine full of
the base task, it would go to the first to call.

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
NO_PRICE = 1 << 30          # the step of a miner whose price does not count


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
    step: int = 0              # its price (``Admission.step_of``); the same for all before the offers' date
    soon: float = 0.0          # the jobs it should end within ``CLIENT_WAIT_S``


class Share:
    def __init__(self, operator: str, others: list[Other], held: Mapping[str, int], may: Mapping[str, float],
                 size: Mapping[str, float], *, step: int = 0) -> None:
        self.operator, self.held, self.may, self.size, self.step = operator, dict(held), may, size, step
        self._by = {o.hotkey: o for o in others}
        self.step = self._step(operator, step)
        # The base task has no price: its jobs are dealt out in another order than the customers'.
        self._heaps = {client: [(self._rank(o.operator, o.step, client), n, o) for n, o in enumerate(others)
                                if o.operator != operator and (o.jobs > 0 or client and self._sooner(o))]
                       for client in (True, False)}
        for heap in self._heaps.values():
            heapq.heapify(heap)

    def _step(self, operator: str, step: int) -> int:
        return NO_PRICE if step and self._filled(operator) >= 1 else step

    def _sooner(self, other: Other) -> bool:
        """It is cheaper than the one that asks, and should end a job in time for this one."""
        return other.soon >= 1 and self._step(other.operator, other.step) < self.step

    def _rank(self, operator: str, step: int, client: bool) -> tuple[int, float]:
        return self._step(operator, step) if client else 0, self._filled(operator)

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
            self._step(o.operator, o.step) <= self.step and not self._nearly_full(o.operator)
            and job.units <= o.client_units and (o.first or not first_only)
            and len(job.prompt_tokens) + job.max_tokens <= o.context and len(job.images) <= o.images
            for o in self._by.values() if o.operator != self.operator)

    def for_another(self, job, need: float, *, first_only: bool = False) -> bool:
        """``job`` is dealt to a miner that comes before the one that asks: cheaper, or that holds less."""
        client = job.job_class != "background"
        heap, mine, passed, dealt = self._heaps[client], self._rank(self.operator, self.step, client), [], False
        while heap and not dealt:
            rank, n, other = heapq.heappop(heap)
            now = self._rank(other.operator, other.step, client)
            if other.jobs <= 0 and not (client and self._sooner(other)):
                continue
            if now > rank:                                      # its operator got one meanwhile
                heapq.heappush(heap, (now, n, other))
                continue
            if rank >= mine:
                heapq.heappush(heap, (rank, n, other))
                break
            dealt = self._deal(other, job, need, first_only)
            passed.append((self._rank(other.operator, other.step, client), n, other))
        for entry in passed:
            heapq.heappush(heap, entry)
        return dealt

    def _deal(self, other: Other, job, need: float, first_only: bool) -> bool:
        background, held = job.job_class == "background", self.held.get(other.operator, 0)
        now = other.jobs > 0 and (need <= other.tokens or other.idle)
        soon = not background and not job.episode_id and self._sooner(other)
        if (len(job.prompt_tokens) + job.max_tokens > other.context or len(job.images) > other.images
                or not (now or soon) or (first_only and not other.first)
                or held >= self.may[other.operator]
                or (other.units <= 0 if background else job.units > other.client_units)):
            return False
        if now:
            self._give(other, job, need)
        else:
            other.soon -= 1
            self._count(other, job)
        return True

    def _give(self, other: Other, job, need: float) -> None:
        other.jobs, other.tokens, other.idle = other.jobs - 1, max(0.0, other.tokens - need), False
        self._count(other, job)

    def _count(self, other: Other, job) -> None:
        other.units -= job.units
        if job.job_class != "background":
            other.client_units -= job.units
        self.held[other.operator] = self.held.get(other.operator, 0) + job.num_samples
