"""Which Tinker markets a miner serves (``reliquary mine-tinker``): every open one of its engine's base model.

The validator's RL front lists its tasks (``GET /rl/tasks``); a Tinker market's view says ``kind: tinker``, its base
model, whether it admits miners and its price ceiling (``Pay.view``). One engine on a base model serves every market
of that model at once (each job names its customer's adapter), so the miner leases from all of them, the best paid
first, and reads the list again every ``REFRESH_S``. A market of another base model or revision is not this engine's.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

logger = logging.getLogger(__name__)

REFRESH_S = 60.0


def tinker_markets(listing: Iterable[Mapping[str, Any]], *, model_id: str, revision: str | None = None,
                   pinned: str | None = None) -> list[dict]:
    """The open Tinker markets of ``model_id`` (and ``revision`` when given) in a ``GET /rl/tasks`` answer, best
    price first (ties to the lowest task id): ``{"task_id", "revision", "price"}``. ``pinned``: that task only."""
    found, bases = [], {}
    for row in listing:
        view = row.get("auction") if isinstance(row, Mapping) else None
        if not isinstance(view, Mapping) or view.get("kind") != "tinker" or not view.get("open"):
            continue
        task_id = str(row.get("task_id") or view.get("task_id") or "")
        model = view.get("model") if isinstance(view.get("model"), Mapping) else row.get("model") or {}
        if not task_id or model.get("id") != model_id or (pinned and task_id != pinned):
            continue
        if revision is not None and model.get("revision") != revision:
            continue
        price = view.get("price_alpha_per_mtoken")
        entry = {"task_id": task_id, "revision": model.get("revision"),
                 "price": float(price) if isinstance(price, (int, float)) else 0.0}
        base = view.get("base")
        if base:                     # one market process per base: one URL, an open order's (it outlives a retired one)
            seen = bases.get(base)
            if seen is not None:
                if view.get("order_open") and not seen[1]:
                    found[found.index(seen[0])] = entry
                    bases[base] = (entry, True)
                continue
            bases[base] = (entry, bool(view.get("order_open")))
        found.append(entry)
    return sorted(found, key=lambda m: (-m["price"], m["task_id"]))


class TinkerFollower:
    """Keeps ``miner``'s markets current from the validator's task list (``fetch``: ``GET /rl/tasks``)."""

    def __init__(self, miner, *, validator_url: str, fetch: Callable[[], list], model_id: str, revision: str,
                 pinned: str | None = None, clock: Callable[[], float] = time.monotonic,
                 refresh_s: float = REFRESH_S) -> None:
        self.miner, self.url, self.fetch = miner, validator_url.rstrip("/"), fetch
        self.model_id, self.revision, self.pinned = model_id, revision, pinned
        self.clock, self.refresh_s = clock, refresh_s
        self._read_at: float | None = None

    def refresh(self) -> list[str]:
        try:
            listing = self.fetch()
        except Exception as exc:  # noqa: BLE001 - keep the markets held until the list reads again
            logger.warning("rl tasks not listed (%s); keeping %d market(s)", exc, len(self.miner.markets))
            return self.miner.markets
        markets = tinker_markets(listing, model_id=self.model_id, revision=self.revision, pinned=self.pinned)
        urls = [f"{self.url}/rl/{m['task_id']}" for m in markets]
        if urls != self.miner.markets:
            logger.info("tinker markets of %s@%s: %s", self.model_id, self.revision[:12],
                        ", ".join(f"{m['task_id']} ({m['price']:.3g} a/M)" for m in markets) or "none open")
        self.miner.set_markets(urls)
        return urls

    def step(self) -> None:
        """Before each lease round (``TinkerMiner.run``'s ``before_lease``): the list read again when due."""
        now = self.clock()
        if self._read_at is None or now - self._read_at >= self.refresh_s:
            self._read_at = now
            self.refresh()


def first_revision(listing: Iterable[Mapping[str, Any]], *, model_id: str, pinned: str | None = None) -> str | None:
    """The revision the engine loads: the best open market's of ``model_id``, None while there is none."""
    markets = tinker_markets(listing, model_id=model_id, pinned=pinned)
    return markets[0]["revision"] if markets else None
