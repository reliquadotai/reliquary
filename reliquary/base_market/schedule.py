"""Which free job a miner gets next on the per-base market: class, then each order's deadline floor, then
locality, then age. Plugged into ``JobBoard(rank=...)``."""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from operator import attrgetter

from reliquary.tinker_market.jobs import reserved_for

MIN_TIME_LEFT_S = 60.0
AFFINITY_S = 60.0   # a later turn waits this long for the miner that holds its context
_CREATED = attrgetter("created")


@dataclass
class OrderPace:
    order_id: str
    remaining_units: float
    deadline_at: float
    served_units_s: float = 0.0       # EMA of the units the order received (market runtime)


def floors(orders: Mapping[str, OrderPace], now: float) -> dict[str, float]:
    """Each order's floor rate: remaining work over remaining time (at least MIN_TIME_LEFT_S)."""
    return {k: o.remaining_units / max(MIN_TIME_LEFT_S, o.deadline_at - now) for k, o in orders.items()}


class Scheduler:
    def __init__(self, orders_view: Callable[[], Mapping[str, OrderPace]], *, starve_s: float = 600.0,
                 clock: Callable[[], float] = time.time,
                 affinity_s: float = AFFINITY_S, silent: Callable[[str], bool] = lambda m: False) -> None:
        self.orders_view = orders_view
        self.starve_s = starve_s
        self.clock = clock
        self.affinity_s = affinity_s
        self.silent = silent

    def __call__(self, free: list, miner: str, held_adapters: set[str], free_tokens: float | None) -> list:
        now = self.clock()
        client, base = [], []
        for j in free:
            if j.job_class == "background":
                base.append(j)
            elif j.prev_miner is None or reserved_for(j, now, self.silent, self.affinity_s) in (None, miner):
                client.append(j)
        # The base task has no pace, no adapter and no later turns: its jobs go by age, however many are queued.
        base.sort(key=_CREATED)
        if not client:
            return base
        orders = self.orders_view()
        floor = floors(orders, now)

        def klass(j) -> int:
            if j.job_class == "pressed" or now - j.created > self.starve_s:
                return 0
            return 1

        def pace(j) -> tuple:
            o = orders.get(j.order_id)
            if o is None:
                return (1, float("inf"))
            gap = floor[j.order_id] - o.served_units_s
            if gap > 0:                                  # under its floor: the furthest under first
                return (0, -gap / max(floor[j.order_id], 1e-9))
            return (1, o.remaining_units)               # surplus: the order closest to done

        def local(j) -> int:
            warm = (j.adapter is not None and j.adapter.sha256 in held_adapters) or j.prev_miner == miner
            return 0 if warm else 1

        # Client jobs first; ``JobBoard.lease`` gives no background job in a call that has a client job to give.
        client.sort(key=lambda j: (klass(j), pace(j), local(j), j.created))
        return client + base
