"""Which miner a job just queued is for, when there are not enough of them: the one whose operator holds the least for
its size (``HoldCap``), among those with room for it. For a customer's job, what it holds of customers' jobs: the base
task fills the room nothing else takes, and a miner full of it may not lose the customers for it. Nor does a customer's
job need room: the engine puts the base task aside for it (``BaseBoard.roomless``). Each gets the share of
them that its size is of all, the same however many hotkeys or coldkeys it has: its size adds up (``batch.py``).

From the offers' date, a customer's job goes first to the lowest price, by steps (``admission.price_step``), and only
then to the one that holds the least. A price counts only while its miner holds less than it delivers in the time a job
should take (``HoldCap.size``): past that the job would wait, whatever it costs. A job also waits, no longer, for the
cheaper miners when they should end one by then: with every engine full of the base task, it would go to the first to
call. A later turn of an agent's episode takes room there is now: only the first one chooses who plays it.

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
    roomless: bool = False     # a customer's job needs no room (``BaseBoard.roomless``)


class Share:
    def __init__(self, operator: str, others: list[Other], held: Mapping[str, int], may: Mapping[str, float],
                 size: Mapping[str, float], *, step: int = 0, clients: Mapping[str, int] | None = None) -> None:
        """``held``: the sequences each operator holds; ``clients``: of customers' jobs (all of them if not given)."""
        self.operator, self.held, self.may, self.size, self.step = operator, dict(held), may, size, step
        self.clients = dict(held if clients is None else clients)
        self._by = {o.hotkey: o for o in others}
        self.step = self._step(operator, step)
        # The base task has no price: its jobs are dealt out in another order than the customers'.
        self._heaps = {client: [(self._rank(o.operator, o.step, client), n, o) for n, o in enumerate(others)
                                if o.operator != operator and o.jobs > 0]
                       for client in (True, False)}
        for heap in self._heaps.values():
            heapq.heapify(heap)

    def _step(self, operator: str, step: int) -> int:
        return NO_PRICE if step and self._filled(operator, True) >= 1 else step

    def _soon(self, job, first_only: bool) -> bool:
        """The cheaper miners that may take ``job`` should end one in time for it: together, for a small one ends few.
        It is kept for the first of them to call."""
        if job.job_class == "background" or job.episode_id and job.turn:
            return False
        cheaper = [o for o in self._by.values() if o.operator != self.operator and o.soon > 0
                   and self._step(o.operator, o.step) < self.step and self._may(o, job, first_only)]
        if sum(o.soon for o in cheaper) < 1:
            return False
        left = 1.0
        for other in cheaper:
            part = min(left, other.soon)
            other.soon, left = other.soon - part, left - part
        return True

    def _may(self, other: Other, job, first_only: bool) -> bool:
        client = job.job_class != "background"
        return (len(job.prompt_tokens) + job.max_tokens <= other.context and len(job.images) <= other.images
                and (other.first or not first_only) and self._held(other.operator, client) < self.may[other.operator]
                and (other.units > 0 if job.job_class == "background" else job.units <= other.client_units))

    def _rank(self, operator: str, step: int, client: bool) -> tuple[int, float]:
        return self._step(operator, step) if client else 0, self._filled(operator, client)

    def _held(self, operator: str, client: bool) -> int:
        return (self.clients if client else self.held).get(operator, 0)

    def _filled(self, operator: str, client: bool) -> float:
        return self._held(operator, client) / self.size[operator]

    def _nearly_full(self, operator: str) -> bool:
        """Of customers' jobs: a customer's job waits behind those, the base task makes room for it."""
        return self._held(operator, True) >= NEARLY_FULL * self.may[operator]

    def _add(self, operator: str, job) -> None:
        self.held[operator] = self.held.get(operator, 0) + job.num_samples
        if job.job_class != "background":
            self.clients[operator] = self.clients.get(operator, 0) + job.num_samples

    def took(self, job) -> None:
        """The miner that asks got ``job``."""
        self._add(self.operator, job)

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
            if other.jobs <= 0:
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
        return dealt or self._soon(job, first_only)

    def _deal(self, other: Other, job, need: float, first_only: bool) -> bool:
        roomy = need <= other.tokens or other.idle or other.roomless and job.job_class != "background"
        if other.jobs <= 0 or not roomy or not self._may(other, job, first_only):
            return False
        self._give(other, job, need)
        return True

    def _give(self, other: Other, job, need: float) -> None:
        other.jobs, other.tokens, other.idle = other.jobs - 1, max(0.0, other.tokens - need), False
        self._count(other, job)

    def _count(self, other: Other, job) -> None:
        other.units -= job.units
        if job.job_class != "background":
            other.client_units -= job.units
        self._add(other.operator, job)
