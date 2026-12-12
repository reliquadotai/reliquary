"""What a Tinker order paid its miners: the hosted order's spend summary (``validator.rl_spend``), same schema and
same key (``rl/<task>/spend.json`` in the public bucket), so the admin's spend route, its ``final`` rule and the RL
supervisor read it unchanged.

From the corpus settler (``CorpusPeriodSettler``): each settled period's pay (``period_paid``, pool share) and
verified tokens (``period_tokens``), and the open periods' verified tokens (``open_periods``). Before the cap a
period accrues its verified tokens at the order's price ceiling; after it, what its archive paid. One bucket per
period, ``tinker``, at the ceiling. Amounts convert to alpha at the miner emission the ceiling was declared with.
``pending``: jobs still queued or leased, verdict documents not yet in the record store.
"""
from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable, Mapping

from reliquary.validator.rl_spend import SPEND_CACHE, SPEND_EVERY_S, SPEND_SCHEMA, spend_key

BUCKET = "tinker"


def _pending(pending: Mapping[str, int], final_saves: str) -> dict:
    """While the final saves are not settled the bill is not final: a stop near a period's end could otherwise
    settle it inside the window, and the supervisor would end the market (and the pod) mid-save."""
    out = dict(pending)
    if final_saves in ("running", "pending"):
        out["final_saves"] = 1
    return out


def tinker_spend_summary(*, task_id: str, max_price: float, emission: float, state: Mapping,
                         open_periods: Mapping | None, stopped_at: float | None, settled_through: int | None,
                         settle_margin_s: float, pending: Mapping[str, int], now: float,
                         final_saves: str = "none") -> dict:
    paid = {int(p): float(v) for p, v in (state.get("period_paid") or {}).items()}
    tokens = {int(p): int(v) for p, v in (state.get("period_tokens") or {}).items()}
    open_tokens = {int(p): int(row.get("verified_tokens", 0)) for p, row in (open_periods or {}).items()}
    periods = []
    for period in sorted(set(paid) | set(open_tokens)):
        settled = period in paid
        n = tokens.get(period, 0) if settled else open_tokens.get(period, 0)
        periods.append({"period": period, "settled": settled, "accrued_alpha": n * max_price * emission,
                        "paid_alpha": paid[period] * emission if settled else None,
                        "buckets": {BUCKET: [[max_price * emission, float(n)]]} if n else {}})
    return {"schema": SPEND_SCHEMA, "task_id": task_id, "run": task_id, "periods": periods, "starved": [],
            "dead": [], "stopped": stopped_at is not None, "stopped_at": stopped_at, "latest_checkpoint": None,
            "pending": _pending(pending, final_saves), "final_saves": final_saves, "settled_through": settled_through, "settle_margin_s": float(settle_margin_s),
            "miner_alpha_per_period": emission, "written_at": float(now)}


class TinkerSpendPublisher:
    """Writes the summary after each settle, and at most every ``SPEND_EVERY_S`` otherwise (``put``: the public
    bucket's, ``rl_observations.bucket_io``)."""

    def __init__(self, summary: Callable[[float], Awaitable[dict]], put: Callable[..., Awaitable[None]], *,
                 task_id: str, clock: Callable[[], float] = time.time, every_s: float = SPEND_EVERY_S) -> None:
        self.summary, self.put, self.task_id, self.clock, self.every_s = summary, put, task_id, clock, every_s
        self._written_at: float | None = None

    async def write(self, *, settled: bool) -> bool:
        now = float(self.clock())
        if not settled and self._written_at is not None and now - self._written_at < self.every_s:
            return False
        body = json.dumps(await self.summary(now), sort_keys=True).encode()
        await self.put(spend_key(self.task_id), body, "application/json", SPEND_CACHE)
        self._written_at = now
        return True
