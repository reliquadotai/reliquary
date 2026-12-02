"""The base order's supply: a plan of stock shards, the next one's order created when none is active.

The plan (``reliquary/base/plan.json`` in the subnet bucket, compare-and-swap) holds the order every shard is
created with (model, revision, sampling, budget) and the shards in the order they run. The admin's supply loop
(``base_supply_once``) creates the first shard no registry entry names yet whenever no base order is active, so a
shard that ends is followed by the next one without a person. A shard not published yet stops the walk there
(shards run in the plan's order); an exhausted plan, or ``paused``, creates nothing.
"""
from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

PLAN_KEY = "reliquary/base/plan.json"
PLAN_SCHEMA = "reliquary/base-plan/v1"
# Every pass of the admin's supply loop.
SUPPLY_SECONDS = 300.0
MAX_SHARDS = 10_000
# A shard id becomes a job id (``order-gen-<set id>``, at most 128 characters).
ShardId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9._-]{0,99}$")]


class BaseSampling(BaseModel):
    model_config = ConfigDict(extra="forbid")
    temperature: float = Field(gt=0.0, le=4.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    min_p: float = Field(default=0.0, ge=0.0, lt=1.0)


class BasePlan(BaseModel):
    """What every base order of the plan repeats, and its shards in the order they run."""

    model_config = ConfigDict(extra="forbid")
    model: str = Field(min_length=1, max_length=256)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    sampling: BaseSampling
    max_new_tokens: int = Field(gt=0)
    thinking: bool = True
    draw: Literal["gumbel_max"] = "gumbel_max"
    audit_q: float | None = Field(default=None, gt=0.0, lt=1.0)
    shards: list[ShardId] = Field(min_length=1, max_length=MAX_SHARDS)
    paused: bool = False

    def order_body(self, job_id: str, set_id: str, card: dict) -> dict:
        """The admin's ``CreateJob`` of one shard: all its prompts, at the card's ``n`` samples each."""
        body = {"job_id": job_id, "model": self.model, "revision": self.revision, "env": "base",
                "eval_set_id": set_id, "prompt_start": 0, "prompt_count": int(card["count"]),
                "samples_per_prompt": int(card["n"]), "max_new_tokens": self.max_new_tokens,
                "thinking": self.thinking, "sampling": self.sampling.model_dump(), "draw": self.draw,
                "pricing": "base"}
        return body if self.audit_q is None else {**body, "audit_q": self.audit_q}


def job_id_for(set_id: str, gen_prefix: str) -> str:
    """A shard's base order: the generation prefix and the shard's set id (``order-gen-base-s7-open-0003``)."""
    return f"{gen_prefix}{set_id}"


async def read_plan(**client_kwargs) -> tuple[BasePlan | None, str | None]:
    from reliquary.infrastructure.corpus_job_store import _get

    body, etag = await _get(PLAN_KEY, **dict(client_kwargs))
    if body is None:
        return None, None
    document = json.loads(body)
    document.pop("schema", None)
    return BasePlan(**document), etag


async def write_plan(plan: BasePlan, etag: str | None, **client_kwargs) -> str | None:
    """Create (``etag`` None) or replace; ``CorpusStoreConflict`` on a race."""
    from reliquary.infrastructure.corpus_job_store import _put

    body = json.dumps({"schema": PLAN_SCHEMA, **plan.model_dump()}, sort_keys=True,
                      separators=(",", ":")).encode()
    return await _put(PLAN_KEY, body, etag, **dict(client_kwargs))


async def read_card(eval_store, set_id: str) -> dict | None:
    """A published shard's card from the subnet bucket; None while it is not published."""
    from reliquary.eval.storage import subnet_key

    body = await eval_store.get_bytes(subnet_key(set_id, "set.json"))
    return None if body is None else json.loads(body)


def pending_shards(plan: BasePlan, named_jobs, gen_prefix: str) -> list[str]:
    """The plan's shards no registry entry names yet (an order created, running or ended), in order."""
    return [s for s in plan.shards if job_id_for(s, gen_prefix) not in named_jobs]


def next_shard(plan: BasePlan, named_jobs, gen_prefix: str) -> str | None:
    """The first shard of the plan no registry entry names yet."""
    pending = pending_shards(plan, named_jobs, gen_prefix)
    return pending[0] if pending else None


async def read_plan_etag(**client_kwargs) -> str | None:
    """The stored plan's etag, whatever its content (a plan that no longer parses can still be replaced)."""
    from reliquary.infrastructure.corpus_job_store import _get

    _, etag = await _get(PLAN_KEY, **dict(client_kwargs))
    return etag


__all__ = ["BasePlan", "BaseSampling", "PLAN_KEY", "SUPPLY_SECONDS", "job_id_for", "next_shard", "pending_shards",
           "read_card", "read_plan", "read_plan_etag", "write_plan"]
