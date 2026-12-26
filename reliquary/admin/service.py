"""`reliquary admin serve`: the subnet's write authority, for the platform.

Every route needs a fresh HMAC signature (``auth``). The registry is written
under its compare-and-swap with two extra limits re-checked on every retry: the
active caps stay within the one pool, and the corpus caps within
``RELIQUARY_ADMIN_POOL_MAX``.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import math
import os
import re
import time
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace
from typing import Any, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from reliquary.admin.training import CreateLora, CreateTraining, LoraCheck  # route body models: FastAPI resolves them from globals
from reliquary.admin.auth import (
    NONCE_HEADER,
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    HmacVerifier,
)
from reliquary.corpus.job import JOB_ID_RE, MAX_DRAWN_SEQUENCE_TOKENS, MAX_JOB_PROMPT_TOKENS

from reliquary.sandbox.evaluation_engagements import EvaluationSessionRequest

logger = logging.getLogger(__name__)

_SUM_TOLERANCE = 1e-9
# The only task and job ids the platform may create or touch: never an
# operator-declared prod job.
DEFAULT_TASK_PREFIX = "order-"
# ``auction``: order jobs with a token ceiling are priced by auction (``corpus.token_auction``).
ORDER_PRICING_ENV = "RELIQUARY_ORDER_PRICING"
REVIEW_KEPT_S = 3600.0          # a reviewed market order's deadline, kept for its create
# "1": the deployment confirms that every validator with a permit runs a weight setter that gives
# collector-rail tasks no weight (``shared.task_registry.require_fleet_knows_payout_rail``, the CLI's
# ``--fleet-skips-collector-rail``). Without it no order is declared on the collector rail: a weight
# setter that predates the rail would pay the order through the weights, and the collector again.
COLLECTOR_RAIL_ENV = "RELIQUARY_ADMIN_FLEET_SKIPS_COLLECTOR_RAIL"
# ``collector``: every new eval or generation order that names a price ceiling goes on the collector rail
# unless it says otherwise, where ``COLLECTOR_RAIL_ENV`` declares the rail. Contract pricing needs that rail.
DEFAULT_RAIL_ENV = "RELIQUARY_ADMIN_DEFAULT_PAYOUT_RAIL"
# "0" turns the base supply loop off (``base_supply``); on, it does nothing until a base plan is written.
BASE_SUPPLY_ENV = "RELIQUARY_BASE_SUPPLY"
# No admin request is larger; the bound is checked before the body is read.
MAX_BODY_BYTES = 1024 * 1024
DEFAULT_EVAL_CAP = 0.02
# How long a job's counts are awaited before its last ones answer (``job_counts``).
COUNTS_WAIT_SECONDS = 20.0
# A generation order on any model: the cap share it defaults to, and its audit:
# every submission unless the order asks for a sampled share (`audit_q`), then
# a hotkey's first 20 audited passes (counted across orders) before sampling starts.
# Held 10 min before an unaudited pass is paid: an order generates in 15-40 min and its
# last passes wait out the hold before delivery, while miners have nothing to do. The hold
# only has to outlast a drawn record's audit (1-2 min), not a corpus period; at ~2 records
# a minute a hotkey's stake still holds far more than 1/q records inside it.
DEFAULT_GEN_CAP = 0.02
# A base market's order on the collector rail: its miners are paid as bid (ceiling x tokens) by the payer at J+2,
# the weights give it nothing, so its cap bounds no pay (``CorpusPeriodSettler.pays_as_bid``); only above 0 keeps
# it open to pay. Declared at this nominal share and never resized: the emission pool's caps (within 1.0, as every
# validator checks) stay for the work the weights pay.
COLLECTOR_MARKET_CAP = 0.0001
GEN_AUDIT_PARAMS = {"audit_q": 1.0, "audit_probation_submissions": 20,
                    "audit_hold_seconds": 600, "audit_suspect_seconds": 86400,
                    "audit_ban_after_failures": 3, "audit_ban_window_seconds": 604800,
                    "audit_ban_seconds": 604800}
# A generation order's audit share when it names none: the platform's (worker/dataset-any.ts, DATASET_AUDIT_Q), so an
# order created on the admin directly is sampled as a customer's is (2026-12-08: admin-direct orders audited every
# record and the per-miner share never applied). RELIQUARY_ADMIN_DEFAULT_ORDER_AUDIT_Q sets it; evaluations stay at 1.
DEFAULT_ORDER_AUDIT_Q = 0.2
DEFAULT_ORDER_AUDIT_Q_ENV = "RELIQUARY_ADMIN_DEFAULT_ORDER_AUDIT_Q"


def default_order_audit_q(env=None) -> float:
    """The audit share of a generation order that names none; ValueError on a value outside (0, 1]."""
    raw = (os.environ if env is None else env).get(DEFAULT_ORDER_AUDIT_Q_ENV)
    if raw is None or raw == "":
        return DEFAULT_ORDER_AUDIT_Q
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{DEFAULT_ORDER_AUDIT_Q_ENV}={raw!r} is not a number") from None
    if not 0 < value <= 1:
        raise ValueError(f"{DEFAULT_ORDER_AUDIT_Q_ENV}={raw!r} is not in (0, 1]")
    return value


# The compute dtype stamped on a forced-draw order that names none (``corpus.job.DTYPES``): bfloat16 until ops flips
# it at the float16 cutover.
ORDER_DEFAULT_DTYPE_ENV = "RELIQUARY_ORDER_DEFAULT_DTYPE"


def default_order_dtype(env=None) -> str:
    """The dtype of a new forced-draw order that names none; ValueError on an unknown one."""
    from reliquary.corpus.job import DEFAULT_DTYPE, DTYPES

    raw = (os.environ if env is None else env).get(ORDER_DEFAULT_DTYPE_ENV) or DEFAULT_DTYPE
    if raw not in DTYPES:
        raise ValueError(f"{ORDER_DEFAULT_DTYPE_ENV}={raw!r} is not one of {list(DTYPES)}")
    return raw


# Renderer of a catalog source's rows: the model's own chat template.
THINKING_RENDERERS = {False: "chat-template-v1", True: "chat-template-thinking-v1"}
# An order's token ceiling is given in USD and converted at job creation with
# the subnet's alpha price in TAO and TAO's USD price: this variable when set,
# else CoinGecko's, cached a few minutes.
TAO_USD_ENV = "RELIQUARY_TAO_USD"
COINGECKO_TAO_USD_URL = "https://api.coingecko.com/api/v3/simple/price?ids=bittensor&vs_currencies=usd"
TAO_USD_CACHE_SECONDS = 300.0


async def _read_subnet_pool() -> dict:
    """The subnet's alpha price in TAO and its miners' alpha per block (``chain.subnet_pool``)."""
    from reliquary.infrastructure.chain import close_subtensor, get_subtensor, subnet_pool

    subtensor = await get_subtensor()
    try:
        return await subnet_pool(subtensor)
    finally:
        await close_subtensor(subtensor)


async def _fetch_tao_usd() -> float:
    import httpx

    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(COINGECKO_TAO_USD_URL)
        response.raise_for_status()
        return float(response.json()["bittensor"]["usd"])


def tao_usd_reader(*, fetch: Callable | None = None, clock: Callable[[], float] = time.monotonic,
                   ttl: float = TAO_USD_CACHE_SECONDS):
    """TAO's USD price: ``RELIQUARY_TAO_USD`` when set, else fetched and kept ``ttl`` seconds."""
    cached: dict[str, float] = {}

    def checked(value) -> float:
        value = float(value)
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"TAO/USD must be a positive number, got {value!r}")
        return value

    async def read() -> float:
        given = os.environ.get(TAO_USD_ENV)
        if given:
            return checked(given)
        now = clock()
        if cached and 0 <= now - cached["at"] < ttl:
            return cached["value"]
        value = checked(await (fetch or _fetch_tao_usd)())
        cached.update(value=value, at=now)
        return value

    return read


class QualifiedModel(BaseModel):
    """A model the platform may order from, as the admin host's catalog pins it."""

    model_config = ConfigDict(extra="forbid")
    revision: str = Field(min_length=1)
    architecture: str = Field(min_length=1)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    eos_token_id: int = Field(ge=0)


class TokenCeiling(BaseModel):
    """An order's price ceiling, in USD per million tokens: prompt (input) and
    generated (output) tokens. Miners are never paid past it; the rest burns."""

    model_config = ConfigDict(extra="forbid")
    input: float = Field(ge=0.0, allow_inf_nan=False)
    output: float = Field(gt=0.0, allow_inf_nan=False)


def audit_executors_of(body) -> dict:
    """The order record's ``audit_executors``, only when the order asks for more than one."""
    n = getattr(body, "audit_executors", None)
    return {"audit_executors": int(n)} if n is not None and n > 1 else {}


class CreateJob(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: str = Field(min_length=1, max_length=128)
    task_id: str | None = Field(default=None, min_length=1, max_length=128)
    model: str = Field(min_length=1)
    env: str = Field(min_length=1)
    prompt_start: int = Field(default=0, ge=0)
    prompt_count: int = Field(gt=0)
    samples_per_prompt: int = Field(gt=0)
    max_new_tokens: int | None = Field(default=None, gt=0)
    thinking: bool = False
    # A fixed share of the pool, as every corpus job; required, except that an
    # eval job defaults to 0.02.
    cap: float | None = Field(default=None, ge=0.0, le=1.0)
    # An evaluation job: its prompts are the eval set's first prompt_count
    # problems, its model and thresholds come from the qualification record,
    # whose conditions (set, count, sampling, budget, thinking) it must repeat.
    eval_set_id: str | None = Field(default=None, min_length=1, max_length=128)
    qualification_id: str | None = Field(default=None, min_length=1, max_length=63)
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    audit_q: float | None = Field(default=None, gt=0.0, le=1.0)
    # The most audit executors the order control may use for this order's model (none: one), at the order's
    # chosen speed; the control's own maximum still applies.
    audit_executors: int | None = Field(default=None, ge=1, le=8)
    reuse_auditors_only: bool = False
    sampling: "OrderSampling | None" = None
    # Eval and generation orders: every sample follows the job's public forced draw (``corpus.eval_draw``),
    # checked by the audit in place of a proof; ``judge`` sets some of its thresholds (``corpus.job.DrawJudge``).
    draw: Literal["gumbel_max"] | None = None
    judge: dict[str, float | int] | None = Field(default=None, max_length=8)
    # A long-context order: its longest prompt in tokens (miners size their engine to it).
    max_prompt_tokens: int | None = Field(default=None, gt=0, le=MAX_DRAWN_SEQUENCE_TOKENS)
    # The compute dtype of its miners and audit; absent, a forced-draw order takes the admin's default
    # (``default_order_dtype``), any other job bfloat16.
    dtype: Literal["bfloat16", "float16"] | None = None
    # A forced-draw order without a qualification pins its model here (``orders.models``): the full revision.
    revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    # A reviewed contract can be pinned before the first durable write.
    manifest_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    profile_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    # Eval and generation orders: the ceiling, converted to alpha when the task
    # is first declared (a replay keeps the first conversion).
    max_price_usd_per_mtoken: TokenCeiling | None = None
    # A forced-draw eval order on a SWE or bridged (TMax) set: the manifest's signed-sandbox
    # `episode` that plays its references (as `jobs create --episode-file`).
    episode: dict[str, Any] | None = None
    # The base order (``corpus.base_order``): a pinned forced-draw generation order on a base stock shard, created
    # priced base (cap 0, no ceiling, audited at its leases' q). Only it may draw from such a shard.
    pricing: Literal["base"] | None = None
    # How the order's miners are paid, chosen here and never changed after (``shared.task_registry``). Absent:
    # by the weights. ``collector``: the weights give the order none, and the payer pays its settled
    # obligations at J+2 from the collector's stake, at the rate frozen with the price ceiling, which such an
    # order therefore names. Declared only where ``RELIQUARY_ADMIN_FLEET_SKIPS_COLLECTOR_RAIL`` is 1.
    payout_rail: Literal["collector"] | None = None
    # An order on a base market (``RELIQUARY_BASE_MARKETS``): the customer's account, and optionally one of its
    # ready adapters (the sha256 of its registered tar) that the miners serve on the base.
    account: str | None = Field(default=None, min_length=1, max_length=128)
    adapter: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    # What intake worked out for a market order: its adapter entry and delivery deadline.
    _market: dict | None = PrivateAttr(default=None)


def market_plays_episode(episode: Mapping | None) -> bool:
    """Whether a base market plays an order with this episode: a single-turn order, or a signed-sandbox episode
    (its orchestrator). A replayed (suite) episode stays on the order control."""
    from reliquary.corpus.job import EXECUTION_SIGNED_SANDBOX

    return episode is None or (isinstance(episode, Mapping) and episode.get("execution") == EXECUTION_SIGNED_SANDBOX)


def is_base_order(body: "CreateJob") -> bool:
    return body.pricing == "base"


class OrderSampling(BaseModel):
    """The order's sampling: what miners are told and qualification measured."""

    model_config = ConfigDict(extra="forbid")
    temperature: float = Field(gt=0.0, le=4.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    # Draw orders only (free-sampling miners do not apply it).
    min_p: float = Field(default=0.0, ge=0.0, lt=1.0)

    def conditions(self) -> dict:
        """What a qualification records and an order repeats: min_p only when set, so the conditions of every
        order without it read as before it existed."""
        return self.model_dump(exclude=None if self.min_p else {"min_p"})


class RequestQualification(BaseModel):
    model_config = ConfigDict(extra="forbid")
    qualification_id: str = Field(min_length=1, max_length=63)
    model: str = Field(min_length=1, max_length=256)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    # An evaluation names its set; a generation order its catalog env and the
    # first row of its range. Exactly one of set_id and env.
    set_id: str | None = Field(default=None, min_length=1, max_length=128)
    env: str | None = Field(default=None, min_length=1, max_length=128)
    prompt_start: int | None = Field(default=None, ge=0)
    # The order's problem count: the job will be its set's (or its range's)
    # first `problems` prompts; `completions` are decoded over the first of them.
    problems: int = Field(gt=0, le=100_000_000)
    completions: int = Field(default=32, gt=0, le=64)
    sampling: OrderSampling
    max_new_tokens: int = Field(gt=0, le=131072)
    thinking: bool = False

    @model_validator(mode="after")
    def _one_source(self):
        if (self.set_id is None) == (self.env is None):
            raise ValueError("a qualification names exactly one of set_id and env")
        if self.set_id is not None and (self.prompt_start is not None
                                        or self.problems > 1_000_000):
            raise ValueError("an eval qualification has no prompt_start and at most "
                             "1,000,000 problems")
        return self


CreateJob.model_rebuild()


class IngestUpload(BaseModel):
    """A batch file the platform holds, read as the order's prompts (``orders.uploads``)."""

    model_config = ConfigDict(extra="forbid")
    object_key: str = Field(min_length=1, max_length=512, pattern=r"^batch-inputs/[A-Za-z0-9._/-]+$")
    # None: the platform could not hash it (a large upload in parts); the admin hashes it and answers the hash.
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    model: str = Field(min_length=1, max_length=256)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    purpose: Literal["batch", "eval"] = "batch"
    # An eval upload's grading environment (its references are graded by it).
    grader: str | None = Field(default=None, min_length=1, max_length=128)
    max_prompt_tokens: int | None = Field(default=None, gt=0, le=131072)

    @model_validator(mode="after")
    def _grader_for_eval(self):
        if (self.purpose == "eval") != (self.grader is not None):
            raise ValueError("an eval upload names its grader, and only an eval upload does")
        if ".." in self.object_key:
            raise ValueError("object_key must not climb out of batch-inputs/")
        return self


_SHA64 = re.compile(r"^[0-9a-f]{64}$")


class RegisterAdapter(BaseModel):
    """An adapter tar the platform holds, to validate against its base."""

    model_config = ConfigDict(extra="forbid")
    object_key: str = Field(min_length=1, max_length=512, pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model: str = Field(min_length=1, max_length=256)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    account: str = Field(min_length=1, max_length=128)
    visibility: Literal["private", "public"] = "private"

    @model_validator(mode="after")
    def _no_climb(self):
        if ".." in self.object_key:
            raise ValueError("object_key must not climb out of its folder")
        return self


class AdapterLoadTest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ok: bool
    detail: str | None = Field(default=None, max_length=500)


class SetCap(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cap: float = Field(ge=0.0, le=1.0)


class Retire(BaseModel):
    model_config = ConfigDict(extra="forbid")
    retired_at: int | None = Field(default=None, ge=0)
    # Retire only if the job's ledger still has this ETag (``ledger_etag`` of the job's status): nothing was
    # admitted and no slot reopened since the caller's counts. Otherwise 409 ``ledger_moved``.
    if_ledger_etag: str | None = Field(default=None, min_length=1, max_length=256)


class SetAdmission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    admission: Literal["open", "paused"]


class RegisterSandboxMachine(BaseModel):
    """A rented sandbox gateway the platform registers once its box made its machine key."""
    model_config = ConfigDict(extra="forbid")
    machine_id: str = Field(min_length=1, max_length=64)
    address: str = Field(min_length=1, max_length=300)
    provider: str = Field(min_length=1, max_length=64)
    capacity: int = Field(gt=0, le=1024)
    key_id: str = Field(min_length=1, max_length=64)
    public_key_b64: str = Field(min_length=1, max_length=64)
    valid_from: int = Field(gt=0)


class SandboxMachineStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["active", "draining", "revoked"]
    reason: str | None = Field(default=None, max_length=200)


class RegisterExecutor(BaseModel):
    model_config = ConfigDict(extra="forbid")
    executor_id: str
    token_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_id: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    expires_at: float
    # Where it runs: the eval control pairs executors on distinct ones.
    provider_id: str | None = Field(default=None, min_length=1, max_length=256)
    host: str | None = Field(default=None, min_length=1, max_length=256)
    # "eval" executors serve the eval control only (provider_id and host required);
    # "grade" executors (provider_id required) grade and replay for the corpus control, bound to an env
    # pin (model_id = env package, model_revision = env commit).
    # "trainer" executors are a training order's pod, bound to its task (task_id required).
    scope: Literal["corpus", "eval", "grade", "trainer"] = "corpus"
    task_id: str | None = Field(default=None, min_length=1, max_length=128)


class CreateDelivery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    delivery_id: str | None = None
    apply_filter: bool = True
    # Keep the finished completions the filter rejects (annotated) in the
    # instruction shards: an SFT without the correctness filter.
    keep_rejected: bool = False
    # Deliver a completion once within the job and never one already in a
    # passing submission of these jobs (a v2 on the prompts of its v1).
    dedupe: bool = False
    dedupe_against: list[str] = Field(default_factory=list, max_length=16)
    # Delivery v3 (``corpus.delivery._export_v3``): the one delivery of every order. 2 (the default) is the
    # export the live platform reads; the fields below apply to 3 only, which ignores apply_filter.
    schema_version: Literal[2, 3] = 2
    # A length-cut completion is a sample at that budget: kept unless false.
    include_truncated: bool | None = None
    # "annotate" grades every row with the job's filter (accepted, score), "drop" leaves the rejected out.
    filter: Literal["none", "annotate", "drop"] | None = None
    format: Literal["parquet", "openai_jsonl"] | None = None

    @model_validator(mode="after")
    def _v3_fields(self):
        if self.schema_version == 2:
            if any(v is not None for v in (self.include_truncated, self.filter, self.format)):
                raise ValueError("include_truncated, filter and format are delivery v3 options "
                                 "(schema_version 3)")
        elif self.keep_rejected:
            raise ValueError("a v3 delivery keeps the rejected rows with filter 'annotate'")
        return self


class Provenance(BaseModel):
    """What the report names as having produced the completions. The core keys
    are required; the platform may add more, recorded as given."""

    model_config = ConfigDict(extra="allow")
    model: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    model_sha: str = Field(min_length=1)
    sampling: dict[str, Any]
    thinking: bool
    max_new_tokens: int = Field(gt=0)
    # The pod's, required when the completions are its uploads.
    vllm_version: str | None = Field(default=None, min_length=1)
    gpu: str | None = Field(default=None, min_length=1)
    pod_provider_id: str | None = Field(default=None, min_length=1)


class CombineEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # The gradings of an evaluation order's sets (one job each), in report order.
    parts: list[str] = Field(min_length=1, max_length=64)
    # A chain order (``orders.chains``): the parts are its positions from the first, and the report adds its rates.
    chain: str | None = Field(default=None, min_length=1, max_length=64)


class ChainNext(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chain: str = Field(min_length=1, max_length=64)


class GradeEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # "uploads": the v1 pod's completion files; "job": an eval job's passing records.
    source: Literal["uploads", "job"] = "uploads"
    job_id: str | None = Field(default=None, min_length=1, max_length=63)
    set_ids: list[str] = Field(min_length=1, max_length=64)
    completion_keys: list[str] = Field(default_factory=list, max_length=10_000)
    problems_per_set: dict[str, int]
    # Samples ordered per problem, indexed 0..samples-1.
    samples_per_set: dict[str, int]
    # Required for an uploads grading; a job grading takes its facts from the
    # job and its qualification, and only checks a provenance given against them.
    provenance: Provenance | None = None
    # Job mode: grade a job not every prompt of which holds its samples (the
    # platform, after its deadline); the report says complete=false.
    allow_incomplete: bool = False
    service_contract: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _source_fields(self):
        if self.service_contract is not None:
            from reliquary.protocol.service_contract import ServiceContract
            ServiceContract.from_dict(self.service_contract)
        if self.source == "uploads":
            if self.service_contract is not None:
                raise ValueError("uploaded completions cannot be verified against a service contract: "
                                 "their checkpoint and generation contract come from the same caller")
            if self.job_id is not None or not self.completion_keys:
                raise ValueError("an uploads grading names completion_keys and no job_id")
            if self.provenance is None:
                raise ValueError("an uploads grading needs its provenance")
            missing = [k for k in ("vllm_version", "gpu", "pod_provider_id")
                       if getattr(self.provenance, k) is None]
            if missing:
                raise ValueError(f"an uploads grading's provenance needs {missing}")
        elif self.job_id is None or self.completion_keys:
            raise ValueError("a job grading names job_id and no completion_keys")
        return self


def cap_limits(pool_max: float, *, drained_tasks=frozenset()) -> Callable[[Mapping, Mapping], None]:
    """The registry guard: paying caps within 1.0, paying corpus caps within
    ``pool_max``. Paying means active, or a retired corpus task whose job is
    not in ``drained_tasks`` (it still settles). A write that lowers a total
    is never refused by it."""
    from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION, RegistryError

    def paying(e) -> bool:
        return e.status == "active" or (e.mechanism == MECHANISM_CORPUS_GENERATION
                                        and e.task_id not in drained_tasks)

    def totals(entries: Mapping) -> tuple[float, float]:
        active = [e for e in entries.values() if paying(e)]
        return (sum(float(e.params["cap"]) for e in active),
                sum(float(e.params["cap"]) for e in active
                    if e.mechanism == MECHANISM_CORPUS_GENERATION))

    def guard(before: Mapping, after: Mapping) -> None:
        (all_before, corpus_before), (all_after, corpus_after) = totals(before), totals(after)
        if all_after > 1.0 + _SUM_TOLERANCE and all_after > all_before:
            raise RegistryError(f"active caps would total {all_after:.4f}, above 1.0")
        if corpus_after > pool_max + _SUM_TOLERANCE and corpus_after > corpus_before:
            raise RegistryError(
                f"corpus caps would total {corpus_after:.4f}, above the admin pool "
                f"of {pool_max:.4f}"
            )

    return guard


def cap_room(entries: Mapping, task_id: str, pool_max: float, *,
             drained_tasks=frozenset()) -> tuple[float, str]:
    """The largest cap the active corpus task ``task_id`` can hold, every other entry as it is, and the bound
    that sets it: ``declared`` (declared caps within 1.0, retired ones included, as ``validate_registry``
    counts them) or ``pool`` (``cap_limits``'s paying corpus caps within ``pool_max``). ``cap_limits``'s
    paying total within 1.0 never binds first: paying caps are a part of the declared ones."""
    from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION

    others = [e for key, e in entries.items() if key != task_id]
    declared = 1.0 - sum(float(e.params.get("cap") or 0.0) for e in others)
    pool = float(pool_max) - sum(
        float(e.params.get("cap") or 0.0) for e in others
        if e.mechanism == MECHANISM_CORPUS_GENERATION
        and (e.status == "active" or e.task_id not in drained_tasks))
    return (max(0.0, declared), "declared") if declared <= pool else (max(0.0, pool), "pool")


def _public_executor(document: Mapping) -> dict:
    return {k: v for k, v in document.items() if k != "token_sha256"}


def _current_round() -> int:
    """The drand round now, from the chain's published genesis and period."""
    from reliquary.infrastructure import drand
    from reliquary.validator.corpus_validator import make_round_at

    chain = drand.get_current_chain()
    if chain.get("genesis_time") is None or chain.get("period") is None:
        raise RuntimeError("drand chain parameters unknown")
    return make_round_at(chain["genesis_time"], chain["period"])(time.time()) - 1


def _round_time(round_number: int) -> float:
    """When drand round ``round_number`` was published (``_current_round``'s inverse)."""
    from reliquary.infrastructure import drand

    chain = drand.get_current_chain()
    if chain.get("genesis_time") is None or chain.get("period") is None:
        raise RuntimeError("drand chain parameters unknown")
    return float(chain["genesis_time"]) + (int(round_number) - 1) * float(chain["period"])


def create_admin_app(*, secret: bytes, pool_max: float,
                     models: Mapping[str, QualifiedModel | Mapping], deliveries=None,
                     records=None, clock: Callable[[], float] = time.time,
                     current_round: Callable[[], int] = _current_round,
                     prepare=None, work_dir=None,
                     task_prefix: str = DEFAULT_TASK_PREFIX, eval_store=None,
                     open_environment=None, grade_scorer=None,
                     require_sandbox=None, qualifications=None, eval_jobs=None,
                     model_facts=None, evaluation_sessions=None, pin_model=None,
                     upload_tokenizer=None, subnet_pool=None, tao_usd=None,
                     sandbox_machine_prefix: str | None = None, sandbox_machines=None,
                     order_sessions=None, training_runtime_store=None, rl_spend_reader=None,
                     pod_checkpoint_store=None, customer_envs=None,
                     training_outputs_store=None, lora_runner_status=None,
                     adapter_registry=None, base_shapes=None, market_signals=None) -> FastAPI:
    """The admin app. ``deliveries`` is the platform bucket's sink (None turns
    the export and grade routes off); ``records`` the subnet's record store;
    ``eval_store`` the subnet bucket holding the eval sets' grading files; ``order_sessions``
    the order control's sandbox session store (``list_recent``), read for an agentic order's
    redone slots (default: the bucket's order-session prefix).
    ``subnet_pool`` (async, ``chain.subnet_pool``'s answer) and ``tao_usd``
    (async, USD per TAO) convert an order's USD token ceiling. ``sandbox_machine_prefix``
    turns on the sandbox machine routes for the machines named with it (the platform's rented
    gateways) and only those; ``sandbox_machines`` is the machine directory (``sandbox_store``).
    ``training_runtime_store`` or the private ``RELIQUARY_TRAINING_RUNTIME_ROOT`` supplies verified local
    runtime observations and immutable final usage/checkpoint reads. Paid admission stays closed.
    ``rl_spend_reader(run)`` returns a training task's spend summary or None (default: ``rl_spend.read_spend``).
    ``pod_checkpoint_store`` holds the final models of orders run on rented pods (default: the private bucket).
    ``customer_envs`` (the env hub's index; default: its ``from_environment``, ``customer_env.hub``) serves the
    customer env routes; unconfigured, they answer 503. Without the hub installed there is no such route.
    ``lora_runner_status()`` (async) returns the managed loop runner's status or None (default: its document in
    the public bucket, ``lora_rl.status.read_runner_status``).
    ``adapter_registry`` (``adapters.registry``; default: the private bucket's) and ``base_shapes(repo, revision)``
    (default: the base's safetensors headers) serve the adapter routes. ``market_signals(model, revision)`` (async)
    returns a base market's queue and fleet signals (default: the RL front's, when ``RELIQUARY_RL_FRONT_URL`` is
    set) that size a market order's delivery deadline."""
    from reliquary.infrastructure import corpus_executor_store as executors
    from reliquary.infrastructure import corpus_job_store as job_store
    from reliquary.infrastructure import task_registry_store as registry_store
    from reliquary.shared.task_registry import RegistryError

    if not (isinstance(pool_max, (int, float)) and math.isfinite(pool_max)
            and 0.0 <= pool_max <= 1.0):
        raise ValueError(f"the admin pool must be in [0, 1], got {pool_max!r}")
    if not task_prefix:
        raise ValueError("the admin task prefix is empty: it would reach every task")
    default_order_dtype()                 # a misspelt default refuses to start, not each order
    catalog = {name: spec if isinstance(spec, QualifiedModel) else QualifiedModel(**spec)
               for name, spec in models.items()}
    verifier = HmacVerifier(secret, clock=clock)
    # Retired corpus tasks whose job is drained: their caps no longer pay.
    drained_tasks: set[str] = set()
    if records is None:
        from reliquary.infrastructure.corpus_record_store import BucketRecordStore

        records = BucketRecordStore()
    if prepare is None:
        from reliquary.cli.main import prepare_corpus_job as prepare
    # delivery id -> (job id, the export, what it was asked for)
    exports: dict[str, tuple[str, asyncio.Task, dict]] = {}
    delivery_locks: dict[str, asyncio.Lock] = {}
    # eval id -> (request digest, the running grading)
    gradings: dict[str, tuple[str, asyncio.Task]] = {}
    # One decision at a time per eval id, so two first calls start one grading.
    grade_locks: dict[str, asyncio.Lock] = {}
    if eval_store is None:
        from reliquary.eval.storage import SubnetEvalStore

        eval_store = SubnetEvalStore()
    if open_environment is None:
        from reliquary.eval.sets import open_source as open_environment
    if qualifications is None:
        from reliquary.eval.qualification import QualificationStore

        qualifications = QualificationStore()
    if eval_jobs is None:
        from reliquary.eval.qualification import EvalJobStore

        eval_jobs = EvalJobStore()
    if model_facts is None:
        async def model_facts(repo: str, revision: str) -> dict:
            from reliquary.validator.eval_control import model_facts as read_facts

            # The model's own config and tokenizer files, on CPU (no weights).
            return await asyncio.to_thread(read_facts, repo, revision)
    if pin_model is None:
        def pin_model(repo: str, revision: str):
            from reliquary.orders import models

            return models.pin_model(repo, revision)
    if evaluation_sessions is None:
        from reliquary.sandbox.evaluation_engagements import from_environment

        evaluation_sessions = from_environment(subnet=eval_store, clock=clock)
    if subnet_pool is None:
        async def subnet_pool() -> dict:
            return await _read_subnet_pool()
    if tao_usd is None:
        tao_usd = tao_usd_reader()
    # Rows of each order source, counted once (building one reads its package).
    source_rows: dict[str, int] = {}

    async def signed(request: Request) -> None:
        if request.url.query:
            raise HTTPException(status_code=400, detail="query_not_signed")
        body = await request.body()
        headers = (request.headers.get(TIMESTAMP_HEADER), request.headers.get(NONCE_HEADER),
                   request.headers.get(SIGNATURE_HEADER))
        # The platform signs the path as sent (an id's ":" and "@" percent-encoded), other clients the
        # decoded path: either one is the signed request. A bad signature records no nonce.
        raw = request.scope.get("raw_path", b"").decode("latin-1")
        refusal = verifier.refusal(request.method, raw or request.url.path, *headers, body)
        if refusal == "bad_signature" and raw and raw != request.url.path:
            refusal = verifier.refusal(request.method, request.url.path, *headers, body)
        if refusal is not None:
            logger.warning("admin request %s %s refused: %s", request.method,
                           request.url.path, refusal)
            raise HTTPException(status_code=401, detail=refusal)

    router = APIRouter(prefix="/admin/v1", dependencies=[Depends(signed)])
    from reliquary.customer_env.hub import hub as customer_env_hub

    customer_env_admin = customer_env_hub()  # reliquary-envhub, on our admin host; else no customer env route
    customer_envs_served = customer_envs if customer_envs is not None else (
        customer_env_admin.from_environment() if customer_env_admin is not None else None)

    def in_scope(name: str) -> None:
        if not name.startswith(task_prefix):
            raise HTTPException(status_code=409, detail="outside_admin_scope")

    async def entries_naming(job_id: str) -> list:
        entries, _ = await registry_store.read_registry(strict=False)
        return [e for _, e in sorted(entries.items()) if e.job_id == job_id]

    # Verdict outcomes by job, read once each (verdicts are create-only), until the job is final;
    # then only that it is: final never reverts (no prompt open, every verdict written), so its
    # verdicts are not read again by the delivery and grading that follow.
    verdict_outcomes: dict[str, dict[str, bool]] = {}
    final_jobs: set[str] = set()
    # Listing a large job takes longer than a caller waits (the platform: 30 s). One count runs at a time per
    # job, outlives the request that started it, and a caller gets the last counts after COUNTS_WAIT_SECONDS;
    # a drained job's counts never change.
    last_counts: dict[str, dict] = {}
    counting: dict[str, asyncio.Future] = {}

    async def read_counts(job_id: str) -> dict:
        from reliquary.validator.corpus_job_status import stored_job_counts

        known = job_id in final_jobs
        # When this count began: it holds everything stored before then. A caller that is served the last
        # counts (job_counts, past COUNTS_WAIT_SECONDS) reads from it how old they are, against ``asked_at``
        # (the status route): both are this process's clock, never the caller's.
        counted_at = time.time()
        # Read before the listing: a job retired by then admits nothing the listing could miss.
        entries = await entries_naming(job_id)
        retired = bool(entries) and all(e.status == "retired" for e in entries)
        counts = await stored_job_counts(records, job_id, with_final=not known,
                                         verdict_passed=verdict_outcomes.setdefault(job_id, {}))
        counts["retired"] = retired
        counts["counted_at"] = counted_at
        # Kept for good only once its tasks are retired: a job still admitting is only quiet for now (2026-11-12:
        # a 12 h network cut left an open order with every record settled; its 544-record counts were kept as
        # drained and final while it went on to 7,543, and its delivery waited on them).
        if known or (counts["final"] and retired):
            counts["final"] = True
            final_jobs.add(job_id)
            verdict_outcomes.pop(job_id, None)
        last_counts[job_id] = counts
        return counts

    async def job_miner_pay(job_id: str, entries) -> dict | None:
        """What the job's miners were paid per settled period (``corpus_job_status.miner_pay``); None when the
        settlement is unreadable."""
        from reliquary.validator import corpus_periods as cp
        from reliquary.validator.corpus_job_status import miner_pay

        try:
            state, _ = await records.read_settlement(job_id)
        except Exception:
            logger.warning("admin: the settlement of %s is unreadable", job_id, exc_info=True)
            return None
        emission = next((e.params.get(cp.MAX_PRICE_EMISSION_PARAM) for e in entries
                         if e.params.get(cp.MAX_PRICE_EMISSION_PARAM) is not None), None)
        return miner_pay(state, emission)

    async def job_counts(job_id: str) -> dict:
        """The stored counts; ``final`` gates grading and delivery, ``drained`` only pay."""
        last = last_counts.get(job_id)
        if last is not None and last["drained"] and last.get("retired"):
            return dict(last)
        running = counting.get(job_id)
        if running is None:
            running = counting[job_id] = asyncio.ensure_future(read_counts(job_id))
            running.add_done_callback(lambda done, j=job_id: (
                counting.pop(j, None), done.cancelled() or done.exception()))
        try:
            return dict(await asyncio.wait_for(asyncio.shield(running), COUNTS_WAIT_SECONDS))
        except asyncio.TimeoutError:
            if last is not None:
                return dict(last)
            return dict(await asyncio.shield(running))

    async def draining_limits(new_cap: float):
        """The cap guard, counting retired corpus tasks whose job has not drained."""
        if new_cap == 0.0:
            # Adding no share or lowering one cannot increase either total;
            # historical job listings are unnecessary for this cap decision.
            return cap_limits(float(pool_max), drained_tasks=set(drained_tasks))
        from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION
        from reliquary.validator.corpus_job_status import stored_job_counts

        entries, _ = await registry_store.read_registry(strict=False)
        for entry in entries.values():
            # A retired task at cap 0 adds nothing to the totals, drained or not:
            # listing its job (minutes for a large one) cannot change the decision.
            if (entry.status != "retired" or entry.task_id in drained_tasks
                    or float(entry.params.get("cap") or 0.0) <= 0.0):
                continue
            if "training_order" in entry.params:
                # Paid by its period archives only: free once its bill is final (every period settled).
                if await training_bill_final(entry):
                    drained_tasks.add(entry.task_id)
                    await release_drained(entry)
                continue
            if entry.mechanism == MECHANISM_CORPUS_GENERATION and entry.job_id:
                if (await stored_job_counts(records, entry.job_id))["drained"]:
                    # Drained is for good: never listed again.
                    drained_tasks.add(entry.task_id)
                    await release_drained(entry)
        return cap_limits(float(pool_max), drained_tasks=set(drained_tasks))

    async def training_bill_final(entry) -> bool:
        """The spend route's ``final`` for a retired training order; unreadable: False (kept)."""
        from reliquary.admin.training import training_spend
        from reliquary.validator import rl_spend

        if entry.retired_at is None:
            return False
        try:
            summary = await asyncio.to_thread(rl_spend_reader or rl_spend.read_spend, entry.task_id)
            if summary is None or summary.get("task_id") != entry.task_id:
                return False
            retired_time = await asyncio.to_thread(_round_time, int(entry.retired_at))
            return bool(training_spend(entry, summary, retired_time=retired_time)["final"])
        except Exception:  # noqa: BLE001 - kept until it reads final
            logger.warning("admin: the bill of %s is unreadable; its cap is kept", entry.task_id, exc_info=True)
            return False

    async def release_drained(entry) -> None:
        """Every period of a drained job is settled: its cap goes to 0 (its earned tail still paid), or the
        registry's pool, which counts retired caps, would stay full of finished orders."""
        from reliquary.shared.task_registry import SETTLEMENT_PERIOD_EMA

        if entry.params.get("settlement") != SETTLEMENT_PERIOD_EMA:
            return
        try:
            await registry_store.release_task_cap(entry.task_id)
            logger.info("admin: released the cap of drained task %s", entry.task_id)
        except Exception:  # noqa: BLE001 - drained for good, never listed again: not retried before a restart
            logger.warning("admin: could not release the cap of drained task %s", entry.task_id, exc_info=True)

    def price_of(entry) -> dict | None:
        from reliquary.validator.corpus_periods import price_view

        return price_view(entry.params)

    def declares_collector_rail() -> bool:
        """Whether this deployment confirms that every validator with a permit skips the collector rail."""
        return os.environ.get(COLLECTOR_RAIL_ENV, "").strip() == "1"

    def default_payout_rail(body: CreateJob) -> Literal["collector"] | None:
        """The rail a new order goes on: the one it names, else the collector's where the deployment makes it the
        default and the order is a priced, non-base eval or generation order."""
        from reliquary.eval.prompt_source import eval_job_prefix, gen_job_prefix

        if body.payout_rail is not None:
            return body.payout_rail
        if (os.environ.get(DEFAULT_RAIL_ENV, "").strip() == "collector" and declares_collector_rail()
                and not is_base_order(body) and body.max_price_usd_per_mtoken is not None
                and body.job_id.startswith((eval_job_prefix(task_prefix), gen_job_prefix(task_prefix)))
                and not operator_generation_job(body)):
            return "collector"
        return None

    async def resolve_rail(body: CreateJob) -> Literal["collector"] | None:
        """The rail a job is asked on. A job already declared, asked with no rail, answers with its stored task's,
        whatever the environment says now: a replay never moves. Looked up only where the collector rail is
        declared: elsewhere no order is on it, and the registry is not read."""
        from reliquary.shared.task_registry import PAYOUT_RAIL_COLLECTOR, payout_rail

        if body.payout_rail is None and declares_collector_rail():
            for entry in await entries_naming(body.job_id):
                if entry.task_id == (body.task_id or body.job_id):
                    return "collector" if payout_rail(entry.params) == PAYOUT_RAIL_COLLECTOR else None
        return default_payout_rail(body)

    def rail_of(entry) -> dict:
        """``payout_rail`` and the first work period it pays, for a task on the collector rail; else nothing."""
        from reliquary.shared.task_registry import PAYOUT_RAIL_COLLECTOR, payout_rail, payout_rail_from

        if payout_rail(entry.params) != PAYOUT_RAIL_COLLECTOR:
            return {}
        return {"payout_rail": PAYOUT_RAIL_COLLECTOR, "payout_rail_from": payout_rail_from(entry.params)}

    def idempotent(answer: dict, entry) -> dict:
        answer = {**answer, "created": False, "status": entry.status,
                  "cap": float(entry.params["cap"]), **rail_of(entry)}
        price = price_of(entry)
        return answer if price is None else {**answer, "max_price": price}

    async def refuse_unservable_model(model: str, revision: str) -> None:
        """422 ``architecture_unsupported`` / ``model_files_unreadable`` from the
        model's own files; 503 ``model_files_unavailable`` when the hub cannot
        be read now."""
        from reliquary.constants import SUPPORTED_ARCHITECTURES

        try:
            facts = await model_facts(model, revision)
        except ValueError as exc:
            raise HTTPException(status_code=422,
                                detail=f"model_files_unreadable: {exc}"[:500]) from exc
        except Exception as exc:
            logger.warning("model files of %s@%s unavailable", model, revision, exc_info=True)
            raise HTTPException(status_code=503, detail="model_files_unavailable") from exc
        if facts["architecture"] not in SUPPORTED_ARCHITECTURES:
            raise HTTPException(status_code=422, detail=(
                f"architecture_unsupported: {facts['architecture']!r}; supported: "
                f"{sorted(SUPPORTED_ARCHITECTURES)}"))

    async def refuse_past_the_source(env: str, start: int, count: int) -> None:
        """The whole range inside the source, as job creation will check it."""
        from reliquary.validator import corpus_service

        if env not in source_rows:
            try:
                source_rows[env] = await asyncio.to_thread(
                    lambda: len(corpus_service.ENVIRONMENT_SPECS[env].create()))
            except Exception as exc:
                logger.warning("source %s could not be built", env, exc_info=True)
                raise HTTPException(status_code=503, detail="source_unavailable") from exc
        if start + count > source_rows[env]:
            raise HTTPException(status_code=422, detail=(
                f"rows [{start}, {start + count}) run past {env!r}, which has "
                f"{source_rows[env]} rows"))

    async def require_prompt_budget(body: CreateJob, card: dict, revision: str) -> None:
        from reliquary.eval.episode_jobs import prompt_budget_refusal

        refusal = prompt_budget_refusal(card, model=body.model, revision=revision,
                                       renderer_id=THINKING_RENDERERS[body.thinking], count=body.prompt_count,
                                       max_prompt_tokens=body.max_prompt_tokens)
        if refusal:
            if not JOB_ID_RE.fullmatch(body.job_id):
                raise HTTPException(status_code=422, detail=f"unusable job id {body.job_id!r}")
            existing, _ = await job_store.read_job(body.job_id)
            task_id = body.task_id or body.job_id
            if existing is None or not any(task.task_id == task_id for task in await entries_naming(body.job_id)):
                raise HTTPException(status_code=422, detail=refusal)

    def refuse_unsupported(result: dict) -> None:
        from reliquary.constants import SUPPORTED_ARCHITECTURES

        # A record qualified before the table changed is not trusted for it.
        if result.get("architecture") not in SUPPORTED_ARCHITECTURES:
            raise HTTPException(status_code=409, detail=(
                f"architecture_unsupported: {result.get('architecture')!r}"))

    async def eval_job_arguments(body: CreateJob, *, record_order: bool) -> dict:
        """What an evaluation job is declared from: its set's first
        prompt_count prompts, the qualification's model and thresholds."""
        from reliquary.eval import qualification as qual
        from reliquary.eval.prompt_source import eval_source_for, register_eval_prompts
        from reliquary.eval.sets import validated_set_id
        from reliquary.eval.storage import subnet_key
        from reliquary.protocol.external_eval import contract_environment_for

        if body.qualification_id is None:
            raise HTTPException(status_code=422, detail="qualification_id_required")
        in_scope(body.qualification_id)
        if body.sampling is None or body.max_new_tokens is None:
            raise HTTPException(status_code=422, detail="an eval job names its sampling and max_new_tokens")
        if body.prompt_start != 0:
            raise HTTPException(status_code=422, detail="an eval job starts at the set's first problem")
        if body.audit_q not in (None, 1.0):
            raise HTTPException(status_code=422, detail="an eval job audits every submission (audit_q 1.0)")
        try:
            set_id = validated_set_id(body.eval_set_id)
            record, _ = await qualifications.read(body.qualification_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if record is None:
            raise HTTPException(status_code=404, detail="qualification_unknown")
        if record.get("kind") == qual.GENERATION:
            raise HTTPException(status_code=409, detail="qualification_is_for_another_kind")
        if record.get("status") != qual.QUALIFIED:
            raise HTTPException(status_code=409, detail=f"model_not_qualified: {record.get('status')}")
        if record["model"] != body.model:
            raise HTTPException(status_code=409, detail="qualification_is_for_another_model")
        result = record["result"]
        refuse_unsupported(result)
        card_body = await eval_store.get_bytes(subnet_key(set_id, "set.json"))
        prompts_body = await eval_store.get_bytes(subnet_key(set_id, "prompts.jsonl"))
        if card_body is None or prompts_body is None:
            raise HTTPException(status_code=404, detail="set_unknown")
        card = json.loads(card_body)
        from reliquary.base_task.stock import BASE_STOCK_ONLY, is_base_stock_set

        if is_base_stock_set(card):
            raise HTTPException(status_code=422, detail=BASE_STOCK_ONLY)
        await require_set_grader(card, body=body)
        if body.env not in (card["env"], card["source"]):
            raise HTTPException(status_code=422, detail=f"set {set_id} is a {card['env']} set")
        if body.prompt_count > int(card["count"]):
            raise HTTPException(status_code=422, detail=f"set {set_id} holds {card['count']} problems")
        await require_prompt_budget(body, card, record["revision"])
        # Thresholds hold only for the conditions they were measured under.
        wanted = {"set_id": set_id, "problems": body.prompt_count,
                  "sampling": body.sampling.conditions(), "max_new_tokens": body.max_new_tokens,
                  "thinking": body.thinking}
        differs = sorted(k for k, v in wanted.items() if record.get(k) != v)
        if differs:
            raise HTTPException(status_code=409,
                                detail=f"qualification_conditions_differ: {differs}")
        source = eval_source_for(set_id, prompts_body, body.prompt_count)
        register_eval_prompts(source, prompts_body)
        seed = body.seed if body.seed is not None else job_seed(body.job_id)
        try:
            if record_order:
                await eval_jobs.create({
                    "schema": qual.EVAL_JOB_SCHEMA, "job_id": body.job_id,
                    "qualification_id": body.qualification_id, "set_id": set_id,
                    "problems": body.prompt_count, "samples": body.samples_per_prompt,
                    "sampling": body.sampling.conditions(), "max_new_tokens": body.max_new_tokens,
                    "thinking": body.thinking, **audit_executors_of(body)})
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return dict(
            model_revision=record["revision"], model_architecture=result["architecture"],
            checkpoint_sha256=result["checkpoint_sha256"], eos_token_id=int(result["eos_token_id"]),
            prompt_source=source.name, contract_environment=contract_environment_for(card),
            seed=seed,
            toploc_thresholds=result["thresholds"], audit_params={"audit_q": 1.0},
            temperature=body.sampling.temperature, top_p=body.sampling.top_p,
            top_k=body.sampling.top_k, **draw_arguments(body),
        )

    def job_seed(job_id: str) -> int:
        return int(hashlib.sha256(job_id.encode()).hexdigest()[:15], 16)

    def draw_arguments(body: CreateJob) -> dict:
        """The order's forced draw, its judge and min_p (``prepare_corpus_job``); refused without a draw."""
        if body.draw is None:
            if body.judge is not None or (body.sampling is not None and body.sampling.min_p):
                raise HTTPException(status_code=422, detail="judge and min_p set a forced draw: name draw")
            return {}
        return {"draw": body.draw, "judge": body.judge, "min_p": body.sampling.min_p}

    async def gen_job_arguments(body: CreateJob, *, record_order: bool) -> dict:
        """What a generation order on any model is declared from: its catalog
        env's range, the qualification's model and thresholds, whose
        conditions (env, range, package, sampling, budget, thinking) it repeats."""
        from reliquary.eval import qualification as qual
        from reliquary.protocol.environment_catalog import ENVIRONMENT_CATALOG

        if body.qualification_id is None:
            raise HTTPException(status_code=422, detail="qualification_id_required")
        in_scope(body.qualification_id)
        if body.sampling is None or body.max_new_tokens is None:
            raise HTTPException(status_code=422,
                                detail="a generation order names its sampling and max_new_tokens")
        refusal = qual.order_environment_refusal(body.env)
        if refusal is not None:
            raise HTTPException(status_code=422, detail=refusal)
        try:
            record, _ = await qualifications.read(body.qualification_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if record is None:
            raise HTTPException(status_code=404, detail="qualification_unknown")
        if record.get("kind") != qual.GENERATION:
            raise HTTPException(status_code=409, detail="qualification_is_for_another_kind")
        if record.get("status") != qual.QUALIFIED:
            raise HTTPException(status_code=409, detail=f"model_not_qualified: {record.get('status')}")
        if record["model"] != body.model:
            raise HTTPException(status_code=409, detail="qualification_is_for_another_model")
        result = record["result"]
        refuse_unsupported(result)
        profile = ENVIRONMENT_CATALOG.get(body.env)
        wanted = {"env": body.env, "prompt_start": body.prompt_start,
                  "problems": body.prompt_count, "sampling": body.sampling.conditions(),
                  "max_new_tokens": body.max_new_tokens, "thinking": body.thinking,
                  # The package the rows render through, as it is here now.
                  "environment_manifest_sha256": getattr(
                      profile, "environment_manifest_sha256", None)}
        differs = sorted(k for k, v in wanted.items() if record.get(k) != v)
        if differs:
            raise HTTPException(status_code=409,
                                detail=f"qualification_conditions_differ: {differs}")
        try:
            # What the order control checks the job against before serving it.
            if record_order:
                await eval_jobs.create({
                    "schema": qual.ORDER_JOB_SCHEMA, "job_id": body.job_id, "kind": qual.GENERATION,
                    "qualification_id": body.qualification_id, "env": body.env,
                    "prompt_start": body.prompt_start, "problems": body.prompt_count,
                    "samples": body.samples_per_prompt, "sampling": body.sampling.conditions(),
                    "max_new_tokens": body.max_new_tokens, "thinking": body.thinking,
                    **audit_executors_of(body)})
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return dict(
            model_revision=record["revision"], model_architecture=result["architecture"],
            checkpoint_sha256=result["checkpoint_sha256"], eos_token_id=int(result["eos_token_id"]),
            prompt_source=body.env, toploc_thresholds=result["thresholds"],
            # Its miners submit on its own route (the order control has no legacy one).
            submit="scoped",
            audit_params={**GEN_AUDIT_PARAMS,
                          "audit_q": body.audit_q if body.audit_q is not None else default_order_audit_q()},
            temperature=body.sampling.temperature, top_p=body.sampling.top_p,
            top_k=body.sampling.top_k, **draw_arguments(body),
            # A draw order's stream is keyed on its seed: the client's, else one derived from the job id.
            **({"seed": body.seed if body.seed is not None else job_seed(body.job_id)} if body.draw else {}),
        )

    async def read_set(set_id: str) -> tuple[dict, bytes]:
        from reliquary.eval.sets import validated_set_id
        from reliquary.eval.storage import subnet_key

        try:
            set_id = validated_set_id(set_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        card_body = await eval_store.get_bytes(subnet_key(set_id, "set.json"))
        prompts_body = await eval_store.get_bytes(subnet_key(set_id, "prompts.jsonl"))
        if card_body is None or prompts_body is None:
            raise HTTPException(status_code=404, detail="set_unknown")
        return json.loads(card_body), prompts_body

    def validate_local_grader(card: dict) -> None:
        from importlib.metadata import PackageNotFoundError, version
        from reliquary.eval.protocol import validate_set
        from reliquary.eval.verifiers_source import installed_artifacts, taskset_id

        sealed = validate_set(card, current_grader=True)
        if (deliveries is None or not getattr(deliveries, "evaluation_supported", True)
                or not sealed or card.get("source_kind") != "verifiers"
                or card.get("interaction", "single_turn") != "single_turn"):
            return
        # These single-turn rewards run on the admin. Read installed metadata and files without loading a task.
        taskset = card["taskset"]
        package = taskset["package"]
        if taskset_id(card["source"]) != taskset["id"]:
            raise ValueError("set protocol taskset source drift")
        expected = (taskset["package_version"], taskset["verifiers_version"], taskset["artifact_sha256"])
        try:
            installed = (version(package), version("verifiers"), installed_artifacts(package))
        except (PackageNotFoundError, OSError, ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(status_code=503, detail="taskset grader unavailable") from exc
        if installed != expected:
            raise ValueError("set protocol taskset grader drift")

    async def require_set_grader(card: dict, *, body: CreateJob | None = None) -> None:
        if body is not None:
            from reliquary.corpus.job import JOB_ID_RE

            if not JOB_ID_RE.fullmatch(body.job_id):
                raise HTTPException(status_code=422, detail=f"unusable job id {body.job_id!r}")
            existing, _ = await job_store.read_job(body.job_id)
            task_id = body.task_id or body.job_id
            if existing is not None and any(entry.task_id == task_id for entry in await entries_naming(body.job_id)):
                # A manifest left by a failed registry write can still open new work on retry.
                return
        try:
            await asyncio.to_thread(validate_local_grader, card)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (KeyError, TypeError, AttributeError) as exc:
            raise HTTPException(status_code=422, detail="set protocol malformed") from exc

    def upload_sampling_differs(sampling: Mapping, body: CreateJob) -> list[str]:
        """An order on an upload's group runs the sampling its lines asked for (``orders.uploads``)."""
        given = {**body.sampling.model_dump(), "max_tokens": body.max_new_tokens, "seed": body.seed,
                 "n": body.samples_per_prompt}
        return sorted(k for k, v in sampling.items()
                      if k in given and v is not None and given[k] != v)

    async def market_intake(body: CreateJob) -> None:
        """A market order (its model has a base market): checked and its adapter resolved into ``body._market``.
        Any other order is untouched, and may not name an adapter."""
        from reliquary.base_market import intake
        from reliquary.models import registry as model_registry

        if body.model not in intake.market_bases(os.environ) or not market_plays_episode(body.episode):
            if body.adapter is not None:
                raise HTTPException(status_code=400, detail="adapters need a base market")
            return
        family = model_registry.family_for_repo(body.model)
        if family is None or not (family.lora and family.lora.allowed_targets):
            raise HTTPException(status_code=400, detail="family not served")
        if (body.draw is None or body.qualification_id is not None or body.eval_set_id is None
                or body.revision is None):
            raise HTTPException(status_code=400, detail=(
                "a market order is a forced-draw order on a prompt set, pinned to a revision"))
        if body.sampling is None or body.sampling.top_k == 1 or body.sampling.temperature <= 0:
            raise HTTPException(status_code=400, detail="a market order needs a forced draw, greedy refused")
        market: dict = {"adapter": None}
        if body.adapter is not None:
            from reliquary.adapters.validate import AdapterRefused

            if body.account is None:
                raise HTTPException(status_code=400, detail="an adapter order names its account")
            try:
                entry = await asyncio.to_thread(adapters_registry().usable, body.adapter, account=body.account,
                                                family_id=family.id, revision=body.revision)
            except AdapterRefused as exc:
                raise HTTPException(status_code=400, detail=exc.reason) from exc
            market["adapter"] = {"sha256": entry.sha256, "rank": entry.rank}
        try:
            stored = await eval_jobs.read(body.job_id)
        except Exception:
            stored = None
        if stored is not None and stored.get("deadline_at") is not None:
            market["deadline_at"] = float(stored["deadline_at"])        # a replay keeps its first deadline
        elif body.manifest_sha256 is not None and body.manifest_sha256 in reviewed_deadlines:
            market["deadline_at"] = reviewed_deadlines[body.manifest_sha256][0]   # the deadline it was reviewed at
        body._market = market

    # A validated market order's deadline by its manifest sha256, so the create of that reviewed manifest builds it
    # again (the deadline is quoted from live signals). In memory, kept REVIEW_KEPT_S.
    reviewed_deadlines: dict[str, tuple[float, float]] = {}

    def remember_review(manifest: Mapping) -> None:
        from reliquary.protocol.release_contract import canonical_sha256

        market = manifest.get("market")
        if not market:
            return
        now = float(clock())
        for sha in [k for k, (_, at) in reviewed_deadlines.items() if now - at > REVIEW_KEPT_S]:
            del reviewed_deadlines[sha]
        reviewed_deadlines[canonical_sha256(manifest)] = (float(market["deadline_at"]), now)

    async def market_deadline(body: CreateJob, rows: list[dict], max_new_tokens: int | None = None) -> None:
        """The deadline of a market order, once: from the market's signals and the order's expected work
        (``max_new_tokens``: an episode's total, in place of the order's)."""
        from reliquary.base_market import intake

        market = body._market
        if market is None or "deadline_at" in market:
            return
        lengths = [len(r["prompt_token_ids"]) for r in rows if "prompt_token_ids" in r]
        units = intake.expected_units(body.prompt_count, body.samples_per_prompt,
                                      max_new_tokens or body.max_new_tokens or 0,
                                      sum(lengths) / len(lengths) if lengths else 0.0)
        if market_signals is not None:
            signals = await market_signals(body.model, body.revision)
        else:
            signals = await asyncio.to_thread(intake.fetch_signals, os.environ, body.model, body.revision)
        market["deadline_at"] = intake.deadline_for(units, signals, now=float(clock()))

    async def market_prompts(body: CreateJob, source) -> None:
        """A market order's prompts as token ids, published beside the set (``<set>/market-ids/<sha256>.jsonl``,
        one ``{prompt_index, prompt_token_ids}`` line each): ``messages`` rows are rendered with the model's chat
        template, id rows copied. The job still draws from the set itself."""
        from reliquary.base_market import intake
        from reliquary.eval.prompt_source import load_eval_rows
        from reliquary.eval.storage import subnet_key

        rows = list(load_eval_rows(source))
        if any("messages" in r for r in rows):
            load = upload_tokenizer
            if load is None:
                from reliquary.validator.eval_control import load_cpu_tokenizer as load
            tokenizer, _ = await asyncio.to_thread(load, body.model, body.revision)
            # Off the loop: a base stock shard holds tens of thousands of prompts.
            rows = await asyncio.to_thread(intake.render_rows, rows, tokenizer=tokenizer, thinking=body.thinking)
        artifact = b"".join(
            json.dumps({"prompt_index": i, "prompt_token_ids": r["prompt_token_ids"]}, sort_keys=True).encode()
            + b"\n" for i, r in enumerate(rows))
        sha = hashlib.sha256(artifact).hexdigest()
        key = subnet_key(source.set_id, f"market-ids/{sha}.jsonl")
        create = getattr(eval_store, "create_bytes", None) or eval_store.put_bytes
        await create(key, artifact)
        body._market["prompt_ids"] = {"key": key, "sha256": sha}
        await market_deadline(body, rows)

    async def pinned_order_arguments(body: CreateJob, *, evaluation: bool, record_order: bool) -> dict:
        """A forced-draw order (eval or generation) on any source: no qualification. Its model is pinned from
        its own files (``orders.models``), its thresholds are its judge, and its declared conditions are the
        order record the order control checks the job against."""
        from reliquary.eval import qualification as qual
        from reliquary.eval.episode_jobs import set_contract_environment
        from reliquary.eval.prompt_source import eval_source_for, register_eval_prompts
        from reliquary.protocol.environment_catalog import ENVIRONMENT_CATALOG

        if body.revision is None:
            raise HTTPException(status_code=422, detail="a forced-draw order pins its model revision")
        if body.sampling is None or body.max_new_tokens is None:
            raise HTTPException(status_code=422, detail="an order names its sampling and max_new_tokens")
        try:
            pin = await asyncio.to_thread(pin_model, body.model, body.revision)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)[:500]) from exc
        except Exception as exc:
            logger.warning("model files of %s@%s unavailable", body.model, body.revision, exc_info=True)
            raise HTTPException(status_code=503, detail="model_files_unavailable") from exc
        if evaluation:
            if body.eval_set_id is None:
                raise HTTPException(status_code=422, detail="an evaluation order names its eval_set_id")
            if body.audit_q not in (None, 1.0):
                raise HTTPException(status_code=422, detail="an eval job audits every submission (audit_q 1.0)")
        if body.eval_set_id is not None:
            if body.prompt_start != 0:
                raise HTTPException(status_code=422, detail="an order on a set starts at its first problem")
            card, prompts_body = await read_set(body.eval_set_id)
            if evaluation:
                await require_set_grader(card, body=body)
            from reliquary.base_task.stock import BASE_STOCK_ONLY, is_base_stock_set

            base_set = is_base_stock_set(card)
            if base_set != is_base_order(body):
                raise HTTPException(status_code=422, detail=(
                    "a base order draws from a base stock shard" if is_base_order(body) else BASE_STOCK_ONLY))
            if base_set and body.samples_per_prompt != int(card.get("n") or 0):
                raise HTTPException(status_code=422, detail=(
                    f"a base order's samples_per_prompt must be the shard's n ({card.get('n')})"))
            if not evaluation and not base_set and card.get("source_kind") != "upload":
                # Our sets are held out: their completions are never deliverable training data.
                raise HTTPException(status_code=422, detail="a generation order draws from an upload, not an eval set")
            if card.get("source_kind") == "upload":
                if (body.max_prompt_tokens or 0) > MAX_JOB_PROMPT_TOKENS:
                    raise HTTPException(status_code=422, detail=(
                        f"max_prompt_tokens must be at most {MAX_JOB_PROMPT_TOKENS} for a token-ID upload"))
                if (card.get("model"), card.get("revision")) != (body.model, body.revision):
                    raise HTTPException(status_code=422, detail="the upload was rendered for another model")
                if evaluation and not card.get("graded"):
                    raise HTTPException(status_code=422, detail="an evaluation needs a set with references")
                differs = upload_sampling_differs(card.get("sampling") or {}, body)
                if differs:
                    raise HTTPException(status_code=422, detail=f"upload_sampling_differs: {differs}")
                from reliquary.miner.corpus_miner import PROMPT_ALLOWANCE_TOKENS

                # Miners size their engine to the job's longest prompt: the upload's must fit.
                longest_prompt = int(card.get("prompt_tokens_max") or 0)
                if longest_prompt > (body.max_prompt_tokens or PROMPT_ALLOWANCE_TOKENS):
                    raise HTTPException(status_code=422, detail=(
                        f"max_prompt_tokens_too_small: the upload's longest prompt is {longest_prompt} tokens"))
            elif body.env not in (card.get("env"), card.get("source")):
                raise HTTPException(status_code=422, detail=f"set {body.eval_set_id} is a {card.get('env')} set")
            if body.prompt_count > int(card["count"]):
                raise HTTPException(status_code=422, detail=f"set {body.eval_set_id} holds {card['count']} problems")
            if evaluation:
                await require_prompt_budget(body, card, pin.revision)
            episode = order_episode(body, card, pin, evaluation=evaluation)
            source = eval_source_for(body.eval_set_id, prompts_body, body.prompt_count)
            register_eval_prompts(source, prompts_body)
            if body._market is not None and episode is None:
                await market_prompts(body, source)
            elif body._market is not None:
                # An agentic order: record 0 carries each task, no prompt ids artifact.
                from reliquary.base_market import intake

                refusal = intake.episode_cap_refusal(episode, os.environ)
                if refusal is not None:
                    raise HTTPException(status_code=422, detail=refusal)
                await market_deadline(body, [], max_new_tokens=int(episode["max_total_tokens"]))
            if base_set:
                from reliquary.protocol.external_eval import EXTERNAL_EVAL_ENVIRONMENT

                # A frozen prompt set of ours, like an upload: no catalog env behind it.
                prompt_source, contract_environment = source.name, EXTERNAL_EVAL_ENVIRONMENT
            else:
                prompt_source, contract_environment = source.name, set_contract_environment(card)
            declared_source = {"set_id": source.set_id, "problems": body.prompt_count}
        else:
            if body.episode is not None:
                raise HTTPException(status_code=422, detail="an episode order plays a SWE, TMax or suite eval set")
            episode = None
            refusal = qual.order_environment_refusal(body.env)
            if refusal is not None:
                raise HTTPException(status_code=422, detail=refusal)
            await refuse_past_the_source(body.env, body.prompt_start, body.prompt_count)
            try:
                from reliquary.eval.sets import refuse_order_overlap

                refuse_order_overlap(body.env, body.prompt_start, body.prompt_count)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            prompt_source, contract_environment = body.env, None
            declared_source = {"env": body.env, "prompt_start": body.prompt_start, "problems": body.prompt_count,
                               "environment_manifest_sha256": getattr(
                                   ENVIRONMENT_CATALOG.get(body.env), "environment_manifest_sha256", None)}
        from reliquary.miner.corpus_miner import PROMPT_ALLOWANCE_TOKENS

        longest = max(PROMPT_ALLOWANCE_TOKENS, body.max_prompt_tokens or 0) + body.max_new_tokens
        if (body.max_prompt_tokens or 0) > MAX_JOB_PROMPT_TOKENS and pin.max_position_embeddings is None:
            raise HTTPException(status_code=422, detail="context_unknown: long prompt needs the model's context limit")
        if episode is not None:
            longest = max(longest, int(episode["max_total_tokens"]))
        if pin.max_position_embeddings is not None and longest > pin.max_position_embeddings:
            raise HTTPException(status_code=422, detail=(
                f"context_too_long: {longest} tokens, the model holds {pin.max_position_embeddings}"))
        seed = body.seed if body.seed is not None else job_seed(body.job_id)
        if record_order:
            from reliquary.corpus.job import draw_judge_from

            dtype = await order_dtype(body, order=True)
            try:
                judge = draw_judge_from(body.judge or {}).to_contract()
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            try:
                await eval_jobs.create({
                    "schema": qual.ORDER_JOB_SCHEMA_V2, "job_id": body.job_id,
                    "kind": qual.EVALUATION if evaluation else qual.GENERATION, "pin": pin.to_dict(),
                    "source": declared_source, "contract_environment": contract_environment,
                    "samples": body.samples_per_prompt, "n": 1, "min_new_tokens": 2,
                    "sampling": body.sampling.conditions(), "max_new_tokens": body.max_new_tokens,
                    "max_prompt_tokens": body.max_prompt_tokens,
                    # An episode renders through its own renderer: no thinking toggle.
                    "thinking": None if episode is not None else body.thinking, "episode": episode,
                    "draw": body.draw, "judge": judge, "seed": seed,
                    "audit_q": 1.0 if evaluation else order_audit(body)["audit_q"],
                    # Written only when not bfloat16: a record without it reads bfloat16.
                    **({"dtype": dtype} if dtype not in (None, "bfloat16") else {}),
                    **({"reuse_auditors_only": True} if body.reuse_auditors_only else {}),
                    **audit_executors_of(body),
                    **({"adapter": body._market["adapter"], "base_market": True,
                        "deadline_at": body._market["deadline_at"],
                        **({"account": body.account} if body.account else {})}
                       if body._market is not None else {})})
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        audit = {"audit_q": 1.0} if evaluation else order_audit(body)
        return dict(
            model_revision=pin.revision, model_architecture=pin.architecture,
            checkpoint_sha256=pin.checkpoint_sha256, eos_token_id=pin.eos_token_id,
            prompt_source=prompt_source, contract_environment=contract_environment, seed=seed,
            audit_params=audit, temperature=body.sampling.temperature, top_p=body.sampling.top_p,
            top_k=body.sampling.top_k, **draw_arguments(body),
            # Its miners submit on its own route (the order control has no legacy one).
            **({} if evaluation else {"submit": "scoped"}),
            **({"episode": episode, "renderer_id": episode["renderer"]} if episode is not None else {}),
        )

    def order_audit(body: CreateJob) -> dict:
        """A generation order's audit params: the order defaults, or the base order's (R11: q 0.02, a 1800 s
        hold), with the asked ``audit_q``."""
        from reliquary.corpus.base_order import BASE_AUDIT_HOLD_SECONDS, BASE_AUDIT_Q

        audit = {**GEN_AUDIT_PARAMS, "audit_q": default_order_audit_q()}
        if is_base_order(body):
            audit.update(audit_q=BASE_AUDIT_Q, audit_hold_seconds=BASE_AUDIT_HOLD_SECONDS)
        if body.audit_q is not None:
            audit["audit_q"] = body.audit_q
        return audit

    def order_episode(body: CreateJob, card: Mapping, pin, *, evaluation: bool) -> dict | None:
        """The order's episode as its manifest carries it, None on a single-turn set: on a SWE or bridged (TMax)
        set a signed-sandbox episode, on a suite set (``episode``: a replayed tool world) a suite one, that agrees
        with the set (``eval.episode_jobs``), on a model that has its renderer."""
        from reliquary.corpus.job import episode_contract
        from reliquary.eval.episode_jobs import episode_renderer_refusal, refuse_episode_disagreeing_with_set

        interaction = card.get("interaction", "single_turn")
        if interaction == "single_turn":
            if body.episode is not None:
                raise HTTPException(status_code=422, detail=f"set {body.eval_set_id} holds single-turn problems: "
                                    "an order on it has no episode")
            return None
        if not evaluation or interaction not in ("swe", "signed_bridged", "episode"):
            raise HTTPException(status_code=422, detail=(
                f"set {body.eval_set_id} holds {interaction} tasks: an order plays only SWE or TMax sets "
                "(in the signed sandbox) or suite episode sets (replayed), as an evaluation"))
        if body.thinking:
            raise HTTPException(status_code=422, detail="an episode renders through its own renderer: thinking is false")
        try:
            refuse_episode_disagreeing_with_set(card, body.eval_set_id, body.episode,
                                                (body.episode or {}).get("renderer"))
            episode = episode_contract(body.episode, eval_job=True)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)[:500]) from exc
        refusal = episode_renderer_refusal(pin.architecture, episode["renderer"],
                                           suite=episode.get("harness") == "suite")
        if refusal is None and episode.get("harness") != "suite":
            from reliquary.agentic.renderers import episode_pin_refusal

            refusal = episode_pin_refusal(episode["renderer"], episode.get("harness_spec"))
        if refusal is not None:
            raise HTTPException(status_code=422, detail=refusal)
        return episode

    def operator_generation_job(body: CreateJob) -> bool:
        from reliquary.eval.prompt_source import gen_job_prefix

        prefix = gen_job_prefix(task_prefix) + "ops-"
        if not (body.job_id.startswith(prefix) or (body.task_id or "").startswith(prefix)):
            return False
        if (body.task_id != body.job_id or not re.fullmatch(
                r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}",
                body.job_id.removeprefix(prefix))):
            raise HTTPException(status_code=422, detail="operator_generation_ids_must_match_uuid4")
        return True

    def refuse_dtype_without_draw(body: CreateJob) -> None:
        if body.dtype not in (None, "bfloat16") and body.draw is None:
            raise HTTPException(status_code=422, detail=(
                f"dtype {body.dtype} is for forced-draw orders: a proof's thresholds are bfloat16's"))

    async def order_dtype(body: CreateJob, *, order: bool) -> str | None:
        """The dtype the job's manifest names (None: bfloat16, never written). Explicit wins; a forced-draw order
        naming none keeps its stored job's on a replay, else takes the admin's default."""
        from reliquary.corpus.job import job_dtype

        if body.dtype is not None:
            refuse_dtype_without_draw(body)
            return body.dtype
        if not order or body.draw is None:
            return None
        try:
            existing, _ = await job_store.read_job(body.job_id)
        except Exception:                         # unreadable: the manifest compare below names it
            existing = None
        if existing is not None:
            # A replay across the cutover keeps the dtype the order was declared with.
            return job_dtype(existing)
        return default_order_dtype()

    async def prepare_job(body: CreateJob, rail: Literal["collector"] | None):
        from reliquary.eval.prompt_source import eval_job_prefix, gen_job_prefix, is_tinker_job_id

        refuse_dtype_without_draw(body)
        eval_prefix = eval_job_prefix(task_prefix)
        gen_prefix = gen_job_prefix(task_prefix)
        if is_tinker_job_id(body.job_id, task_prefix) or is_tinker_job_id(body.task_id or "", task_prefix):
            # A Tinker market's job is served by its market alone: a corpus manifest under it would hold cap unserved.
            raise HTTPException(status_code=422, detail="tinker_ids_belong_to_the_tinker_market")
        if not (body.job_id.startswith(task_prefix)
                and (body.task_id or body.job_id).startswith(task_prefix)):
            raise HTTPException(status_code=422, detail="task_id_outside_admin_scope")
        task_id = body.task_id or body.job_id
        for order_prefix in (eval_prefix, gen_prefix):
            if task_id.startswith(order_prefix) and not body.job_id.startswith(order_prefix):
                raise HTTPException(status_code=422, detail=(
                    f"an {order_prefix!r} task id names an {order_prefix!r} job id"))
        evaluation = body.job_id.startswith(eval_prefix)
        if evaluation and not (body.task_id or body.job_id).startswith(eval_prefix):
            raise HTTPException(status_code=422, detail=(
                f"an eval job's ids start with {eval_prefix!r}, and only an eval job's"))
        # Pinned operator work has its own exact namespace and catalog path.
        # Other generation orders are qualified, or forced-draw orders pinned without one.
        operator_generation = operator_generation_job(body)
        generation = body.job_id.startswith(gen_prefix) and not operator_generation
        if generation and not (body.task_id or body.job_id).startswith(gen_prefix):
            raise HTTPException(status_code=422, detail=(
                f"a generation order's ids both start with {gen_prefix!r}"))
        # A forced-draw order needs no qualification: one path for eval and generation, on a set or an env.
        pinned = (evaluation or generation) and body.draw is not None and body.qualification_id is None
        if (body.max_prompt_tokens or 0) > MAX_JOB_PROMPT_TOKENS and not pinned:
            raise HTTPException(status_code=422, detail="max_prompt_tokens above 131072 requires a pinned draw order")
        if body.eval_set_id is not None and not (evaluation or (generation and pinned)):
            raise HTTPException(status_code=422, detail=(
                f"an eval job's ids start with {eval_prefix!r}, and only an eval job's"))
        if body.reuse_auditors_only and not (pinned and body.eval_set_id is not None and body.episode is None):
            raise HTTPException(status_code=422, detail="auditor reuse requires a pinned draw prompt set")
        if body.revision is not None and not pinned:
            raise HTTPException(status_code=422, detail="revision pins a forced-draw order without a qualification")
        if generation and body.seed is not None and body.draw is None:
            raise HTTPException(status_code=422, detail="eval fields on a generation order: a seed keys a forced draw")
        if not evaluation and not generation and any(
                v is not None for v in (body.qualification_id, body.seed, body.audit_q, body.draw, body.judge,
                                        body.audit_executors)):
            raise HTTPException(status_code=422, detail="eval fields on a non-eval job")
        if body.max_price_usd_per_mtoken is not None and not (evaluation or generation):
            raise HTTPException(status_code=422, detail=(
                "max_price_usd_per_mtoken applies to eval and generation orders"))
        if rail is not None:
            if is_base_order(body):
                raise HTTPException(status_code=422, detail=(
                    "the base order pays nothing: it cannot be on the collector rail"))
            if body.max_price_usd_per_mtoken is None:
                raise HTTPException(status_code=422, detail=(
                    "an order on the collector rail names its price ceiling (max_price_usd_per_mtoken): "
                    "the payer pays at the rate frozen with it"))
        cap = body.cap
        if is_base_order(body):
            if not (generation and pinned and body.eval_set_id is not None):
                raise HTTPException(status_code=422, detail=(
                    "the base order is a pinned forced-draw generation order on a base stock shard"))
            if body.max_price_usd_per_mtoken is not None or cap not in (None, 0.0):
                raise HTTPException(status_code=422, detail="the base order has no price: cap 0, no ceiling")
            if body.audit_q is not None and body.audit_q >= 1.0:
                raise HTTPException(status_code=422, detail="the base order samples its audit (audit_q < 1)")
            cap = 0.0
        if body.episode is not None and not (pinned and evaluation):
            raise HTTPException(status_code=422, detail="an episode order is a forced-draw evaluation (draw, no "
                                "qualification)")
        if pinned:
            arguments = await pinned_order_arguments(body, evaluation=evaluation, record_order=False)
            cap = (DEFAULT_EVAL_CAP if evaluation else DEFAULT_GEN_CAP) if cap is None else cap
        elif evaluation:
            arguments = await eval_job_arguments(body, record_order=False)
            cap = DEFAULT_EVAL_CAP if cap is None else cap
        elif generation:
            arguments = await gen_job_arguments(body, record_order=False)
            cap = DEFAULT_GEN_CAP if cap is None else cap
        else:
            if cap is None:
                raise HTTPException(status_code=422, detail="cap_required")
            if body.sampling is not None:
                raise HTTPException(status_code=422, detail="eval fields on a non-eval job")
            spec = catalog.get(body.model)
            if spec is None:
                raise HTTPException(status_code=422, detail=f"model {body.model!r} is not qualified")
            from reliquary.environment.registry import ENVIRONMENT_SPECS

            env = ENVIRONMENT_SPECS.get(body.env)
            if env is None or getattr(env, "interaction_mode", None) != "single_turn":
                raise HTTPException(status_code=422,
                                    detail=f"env {body.env!r} is not a single-turn catalog source")
            arguments = dict(model_revision=spec.revision, model_architecture=spec.architecture,
                             checkpoint_sha256=spec.checkpoint_sha256,
                             eos_token_id=spec.eos_token_id, prompt_source=body.env,
                             audit_params={})
            if operator_generation:
                arguments["submit"] = "scoped"
        dtype = await order_dtype(body, order=evaluation or generation)
        # An episode order's renderer is its episode's.
        renderer_id = arguments.pop("renderer_id", THINKING_RENDERERS[body.thinking])
        if market_on_collector(body, rail):
            cap = COLLECTOR_MARKET_CAP
        try:
            manifest, entry = await asyncio.to_thread(
                prepare, job_id=body.job_id, task_id=body.task_id, model=body.model,
                from_profile=None, prompt_encoding=None, prompt_count=body.prompt_count,
                prompt_start=body.prompt_start, renderer_id=renderer_id,
                slots_per_prompt=body.samples_per_prompt,
                max_new_tokens=body.max_new_tokens, cap=cap, min_incentive_share=0.0,
                **({"max_prompt_tokens": body.max_prompt_tokens} if body.max_prompt_tokens is not None else {}),
                **({"dtype": dtype} if dtype is not None else {}),
                **arguments,
            )
        except (RegistryError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if body._market is not None:
            manifest = {**manifest, "market": {k: body._market[k] for k in ("adapter", "deadline_at", "prompt_ids")
                                               if k in body._market}}
        from reliquary.corpus.job import parse_job

        # A job pins its checkpoint at a commit sha, never a branch that can move under it.
        if not re.fullmatch(r"[0-9a-f]{40}", str(parse_job(manifest).checkpoint_revision or "")):
            raise HTTPException(status_code=422, detail="a job pins its checkpoint at a 40-hex commit sha")
        if is_base_order(body):
            from dataclasses import replace

            from reliquary.corpus.token_auction import PRICING_BASE, PRICING_PARAM

            entry = replace(entry, params={**entry.params, PRICING_PARAM: PRICING_BASE})
        if rail is not None:
            from dataclasses import replace

            from reliquary.shared.task_registry import PAYOUT_RAIL_FROM_PARAM, PAYOUT_RAIL_PARAM
            from reliquary.validator import corpus_periods as cp

            # The rail starts with the task: every period it will ever work in is the collector's to pay.
            # A replay answers the stored task, so its first period is the one of the first declaration.
            entry = replace(entry, params={**entry.params, PAYOUT_RAIL_PARAM: rail,
                                           PAYOUT_RAIL_FROM_PARAM: cp.period_of(float(clock()))})
        from reliquary.protocol.release_contract import canonical_sha256

        if ((body.manifest_sha256 is not None and body.manifest_sha256 != canonical_sha256(manifest))
                or (body.profile_sha256 is not None and body.profile_sha256 != entry.profile_sha256)):
            raise HTTPException(status_code=409, detail="reviewed_contract_changed")
        if body._market is not None:
            from dataclasses import replace

            adapter = body._market["adapter"]
            entry = replace(entry, params={**entry.params, "base_market": True,
                                           "deadline_at": body._market["deadline_at"],
                                           **({"adapter_sha256": adapter["sha256"]} if adapter else {})})
        return manifest, entry

    def market_on_collector(body: CreateJob, rail) -> bool:
        """A base market's order on the collector rail: declared at ``COLLECTOR_MARKET_CAP``, never sized."""
        return rail == "collector" and body._market is not None

    async def token_price(ceiling: TokenCeiling) -> dict:
        """The registry params of an order's USD ceiling at today's rates: alpha
        per million tokens = USD / (alpha price in TAO x TAO/USD), then a pool
        share per token at the miners' emission per period (as ``tasks set-cap``)."""
        from reliquary.validator import corpus_periods as cp

        try:
            pool = await subnet_pool()
            tao = float(await tao_usd())
            alpha_usd = float(pool["alpha_price_tao"]) * tao
            emission = float(pool["miner_alpha_per_block"]) * cp.PERIOD_SECONDS / 12.0
            return cp.usd_price_params(
                usd_per_mtoken_input=ceiling.input, usd_per_mtoken_output=ceiling.output,
                alpha_usd=alpha_usd, tao_usd=tao, miner_alpha_per_period=emission,
                set_at=float(clock()))
        except Exception as exc:
            logger.warning("admin: the token ceiling could not be converted: %r", exc)
            raise HTTPException(status_code=503, detail="token_price_unavailable") from exc

    async def sized_entry(entry, job, audit_executors: int | None):
        """With ``RELIQUARY_ORDER_CAP_SIZING`` on, the entry's cap sized to what its audit lets it pay
        (``admin.cap_sizing``), the asked cap kept as ``cap_max``; else the entry as it is."""
        from dataclasses import replace

        from reliquary.admin import cap_sizing as sizing
        from reliquary.validator.eval_control import read_control_status

        if not sizing.sizing_enabled():
            return entry
        try:
            status = await read_control_status()
        except Exception:
            logger.warning("admin: the control status is unreadable; sizing on default rates", exc_info=True)
            status = None
        completion, prompt = sizing.model_rates(status, f"{job.checkpoint_repo}@{job.checkpoint_revision}")
        estimate = sizing.spend_estimate(entry.params, completion_tps=completion, prompt_tps=prompt,
                                         cards=audit_executors or 1)
        if estimate is None:
            return entry
        asked = float(entry.params["cap"])
        # A start no larger than what the whole order can pay (an episode's tokens, when it plays one).
        episode = getattr(job, "episode", None)
        per_sample = max(job.sampling.max_new_tokens, int(getattr(episode, "max_total_tokens", 0) or 0))
        value = sizing.order_value(entry.params, job.prompt_count * job.sampling.n * per_sample)
        start = sizing.START_CAP if value is None else min(sizing.START_CAP, value * sizing.HEADROOM)
        cap = sizing.sized_cap(asked, estimate=estimate, start=start)
        return replace(entry, params={**entry.params, "cap": cap, "floor": cap, sizing.CAP_MAX_PARAM: asked})

    def open_order(entry) -> bool:
        """An order a raise may lift: active, admitting work, and not at cap 0 (being closed)."""
        return (entry is not None and entry.status == "active" and entry.admission == "open"
                and float(entry.params["cap"]) > 0.0)

    def unchanged_guard(task_id: str, read_cap: float, cap: float, limits, check=None):
        """The registry guard of a resize written from a read: the task still as read (else a resize would undo
        a concurrent write: an operator's PATCH, a close, a pause), ``check`` on the registry written, then
        ``limits``. A replay of the same write after a lost response is let through."""
        from reliquary.shared.task_registry import RegistryError

        def guard(before: Mapping, after: Mapping) -> None:
            found = before.get(task_id)
            if found is None or found.status != "active":
                raise RegistryError(f"{task_id} is no longer active")
            now = float(found.params["cap"])
            if now == cap:
                return
            if now != read_cap:
                raise RegistryError(f"the cap of {task_id} changed under the resize")
            if check is not None:
                check(before, found)
            limits(before, after)

        return guard

    async def bounded_raise(task_id: str, sized: float) -> float | None:
        """Raise ``task_id`` toward ``sized`` as far as the free room allows, ``cap_sizing.NEW_ORDER_RESERVE``
        kept free for a new order (``cap_sizing.raise_room``): the cap written, or None when that would not
        raise it by ``RESIZE_MIN_CHANGE``, the order is not open, or the registry moved under it."""
        from reliquary.admin import cap_sizing as sizing
        from reliquary.shared.task_registry import RegistryError

        entries, _ = await registry_store.read_registry(strict=False)
        if not open_order(entries.get(task_id)):
            return None
        # Then listed, as every resize always did: a drained retired task released here gives its room back,
        # to this raise and to the next, even when this one is then held.
        limits = await draining_limits(float(sized))
        entries, _ = await registry_store.read_registry(strict=False)
        entry = entries.get(task_id)
        if not open_order(entry):
            return None
        current = float(entry.params["cap"])
        room, bound = cap_room(entries, task_id, float(pool_max), drained_tasks=set(drained_tasks))
        allowed = sizing.raise_room(room)
        # Rounded down to the micro-share, never up into the reserve.
        cap = math.floor(min(float(sized), allowed) * 1e6 + 1e-6) / 1e6
        if cap <= current or cap - current < sizing.RESIZE_MIN_CHANGE * current:
            logger.info("admin: cap of %s stays %s (sized %s): %.6f %s room, %s kept for a new order, %.6f allowed",
                        task_id, current, sized, room, bound, sizing.NEW_ORDER_RESERVE, max(0.0, allowed))
            return None

        def still_room(before: Mapping, found) -> None:
            if not open_order(found):
                raise RegistryError(f"{task_id} is paused or being closed")
            still = sizing.raise_room(cap_room(before, task_id, float(pool_max),
                                               drained_tasks=set(drained_tasks))[0])
            if cap > still + _SUM_TOLERANCE:
                raise RegistryError("no room left with a new order's start kept free")

        try:
            await registry_store.set_task_cap(task_id, cap, guard=unchanged_guard(
                task_id, current, cap, limits, check=still_room))
        except (RegistryError, registry_store.RegistryConflict) as exc:
            logger.warning("admin: cap of %s stays %s (raise to %s refused): %s", task_id, current, cap, exc)
            return None
        held = f", held to the {bound} room" if allowed < float(sized) else ""
        logger.info("admin: cap of %s %s -> %s (sized %s%s)", task_id, current, cap, sized, held)
        return cap

    async def resize_order_caps() -> int:
        """Resize every active order task with a ``cap_max`` from the control's status; the count changed.
        A raise goes as far as the free room allows, a new order's start kept free (``bounded_raise``); a
        resize never undoes a concurrent write (``unchanged_guard``)."""
        from reliquary.admin import cap_sizing as sizing
        from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION, RegistryError
        from reliquary.validator.eval_control import read_control_status

        status = await read_control_status()
        if not status or clock() - float(status.get("at") or 0.0) > sizing.STATUS_MAX_AGE_SECONDS:
            return 0
        jobs = status.get("jobs") or {}
        entries, _ = await registry_store.read_registry(strict=False)
        changed = 0
        for entry in list(entries.values()):
            if (entry.status != "active" or entry.mechanism != MECHANISM_CORPUS_GENERATION
                    or sizing.CAP_MAX_PARAM not in entry.params):
                continue
            facts = (jobs.get(entry.job_id) or {}).get("sizing")
            cap = None if not facts else sizing.resized(entry.params, facts, status, clock())
            if cap is None:
                continue
            read_cap = float(entry.params["cap"])
            if cap < read_cap and read_cap <= sizing.START_CAP and not facts.get("recent_paid"):
                # A new order keeps its start until a period of it settles: sized down on its first minutes,
                # the reserve could keep it from climbing back.
                continue
            if cap > read_cap:
                # Until 2026-11-25 a raise the registry refused kept the cap: an order asking 0.25 every
                # 5 minutes stayed at 0.0323 for hours when it could have held 0.152 (0.1197 free).
                if await bounded_raise(entry.task_id, cap) is not None:
                    changed += 1
                continue
            try:
                await registry_store.set_task_cap(entry.task_id, cap, guard=unchanged_guard(
                    entry.task_id, read_cap, cap, await draining_limits(cap)))
            except (RegistryError, registry_store.RegistryConflict) as exc:
                logger.warning("admin: cap of %s stays %s (sized %s): %s", entry.task_id, read_cap, cap, exc)
                continue
            logger.info("admin: cap of %s %s -> %s", entry.task_id, read_cap, cap)
            changed += 1
        return changed

    async def resize_forever() -> None:
        from reliquary.admin.cap_sizing import RESIZE_SECONDS

        while True:
            try:
                await resize_order_caps()
            except Exception:
                logger.exception("admin: order cap resize failed; retrying")
            await asyncio.sleep(RESIZE_SECONDS)

    def order_pricing(on_collector: bool, job_id: str) -> dict:
        """An order job with a ceiling is priced by auction (``corpus.token_auction``) when
        ``RELIQUARY_ORDER_PRICING`` says ``auction`` or ``contract``; else first come at the ceiling. ``contract``
        holds only on the collector rail, whose J+2 pay the debts are taken from; any other order is an auction.
        Never ``base``: a base order has no ceiling."""
        from reliquary.corpus.token_auction import PRICING_AUCTION, PRICING_CONTRACT, PRICING_PARAM

        chosen = os.environ.get(ORDER_PRICING_ENV, "").strip()
        if chosen not in ("", PRICING_AUCTION, PRICING_CONTRACT):
            raise HTTPException(status_code=503, detail="order_pricing_misconfigured")
        if chosen == PRICING_CONTRACT and not on_collector:
            logger.info("admin: order %s priced by auction: contract needs the collector rail", job_id)
            chosen = PRICING_AUCTION
        return {PRICING_PARAM: chosen} if chosen else {}

    def training_pricing(on_collector: bool, task_id: str) -> str:
        """A training order's pricing: by contract where ``RELIQUARY_ORDER_PRICING`` says ``contract`` and the order
        is on the collector rail (whose J+2 pay its debts are taken from), else by auction, as RL always was."""
        from reliquary.corpus.token_auction import PRICING_AUCTION, PRICING_CONTRACT

        chosen = os.environ.get(ORDER_PRICING_ENV, "").strip()
        if chosen not in ("", PRICING_AUCTION, PRICING_CONTRACT):
            raise HTTPException(status_code=503, detail="order_pricing_misconfigured")
        if chosen == PRICING_CONTRACT and on_collector:
            return PRICING_CONTRACT
        if chosen == PRICING_CONTRACT:
            logger.info("admin: training %s priced by auction: contract needs the collector rail", task_id)
        return PRICING_AUCTION

    def task_document(entry) -> dict:
        from reliquary.shared.task_registry import render_registry

        return {"task_id": entry.task_id, "admission": entry.admission,
                **json.loads(render_registry({entry.task_id: entry}))["tasks"][entry.task_id]}

    def job_contract(manifest, entry) -> dict:
        from reliquary.corpus.job import parse_job
        from reliquary.protocol.release_contract import canonical_sha256

        wanted = parse_job(manifest).to_contract()
        return {"schema": "subnet-task-contract/v1", "manifest": wanted,
                "manifest_sha256": canonical_sha256(wanted),
                "profile_sha256": entry.profile_sha256, "task": task_document(entry)}

    def refuse_changed_task(existing, expected) -> None:
        from reliquary.admin.cap_sizing import CAP_MAX_PARAM
        from reliquary.shared.task_registry import payout_rail

        # A sized cap (``admin.cap_sizing``) moves; the cap the order asked for is kept beside it.
        asked = existing.params.get(CAP_MAX_PARAM, existing.params["cap"])
        if (existing.profile_sha256 != expected.profile_sha256
                or float(asked) != float(expected.params["cap"])):
            raise HTTPException(status_code=409, detail="task_exists_with_another_contract")
        # The rail is chosen once: a replay with no rail answers the stored one, so only an order naming the
        # other rail explicitly reaches this.
        if payout_rail(existing.params) != payout_rail(expected.params):
            raise HTTPException(status_code=409, detail="task_exists_on_another_payout_rail")

    def require_fleet_skips_collector_rail(entry) -> None:
        """409 for a new task on the collector rail unless this deployment confirms the fleet skips it."""
        from reliquary.shared.task_registry import require_fleet_knows_payout_rail

        try:
            require_fleet_knows_payout_rail(entry, acknowledged=declares_collector_rail())
        except RegistryError as exc:
            raise HTTPException(status_code=409, detail=(
                f"{exc} This admin declares it once {COLLECTOR_RAIL_ENV}=1.")) from exc

    @router.get("/task-catalog")
    async def task_catalog() -> dict:
        from reliquary.environment.agentic.external import verify_external_artifact
        from reliquary.environment.registry import ENVIRONMENT_SPECS
        from reliquary.eval.qualification import order_environment_refusal
        from reliquary.protocol.environment_catalog import (
            ENVIRONMENT_CATALOG, environment_body_contract,
        )
        from reliquary.protocol.release_contract import canonical_sha256
        from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION

        environments = []
        for name in sorted(set(ENVIRONMENT_CATALOG) & set(ENVIRONMENT_SPECS)):
            spec = ENVIRONMENT_SPECS[name]
            supported = spec.interaction_mode == "single_turn"
            if supported and spec.external_distribution is not None:
                try:
                    await asyncio.to_thread(verify_external_artifact, spec)
                except (OSError, TypeError, ValueError):
                    supported = False
            contract = environment_body_contract(name)
            environments.append({
                "environment": name, "interaction_mode": spec.interaction_mode,
                "contract": contract, "contract_sha256": canonical_sha256(contract),
                "legacy_generation_supported": supported,
                "qualified_generation_supported": supported and order_environment_refusal(name) is None,
            })
        return {"schema": "subnet-task-catalog/v1", "task_prefix": task_prefix,
                "pool_max": float(pool_max), "zero_cap_supported": True,
                "admission_controls_supported": True,
                "requires_matching_corpus_control": True,
                "mechanisms": [MECHANISM_CORPUS_GENERATION],
                "models": [{"model": name, **spec.model_dump()}
                           for name, spec in sorted(catalog.items())],
                "environments": environments,
                "limits": {"max_prompts": 10000, "max_samples": 16,
                           "max_new_tokens": 32768},
                "renderers": dict(THINKING_RENDERERS),
                # A create accepts max_price_usd_per_mtoken on eval and generation orders, and
                # payout_rail "collector" where this deployment declares that rail.
                "orders": {"token_ceilings": True, "collector_rail": declares_collector_rail()}}

    @router.get("/tasks")
    async def list_tasks() -> dict:
        entries, _ = await registry_store.read_registry(strict=False)
        return {"schema": "subnet-task-list/v1", "tasks": [task_document(e)
                for name, e in sorted(entries.items()) if name.startswith(task_prefix)]}

    @router.get("/tasks/{task_id}")
    async def read_task(task_id: str) -> dict:
        in_scope(task_id)
        entries, _ = await registry_store.read_registry(strict=False)
        entry = entries.get(task_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="task_unknown")
        return {"schema": "subnet-task/v1", "task": task_document(entry)}

    @router.post("/jobs/validate")
    async def validate_job(body: CreateJob) -> dict:
        rail = await resolve_rail(body)
        await market_intake(body)
        manifest, entry = await prepare_job(body, rail)
        entries, _ = await registry_store.read_registry(strict=False)
        named = [e for e in entries.values() if e.job_id == body.job_id]
        existing, _ = await job_store.read_job(body.job_id)
        if existing is not None and existing.to_contract() != job_contract(manifest, entry)["manifest"]:
            raise HTTPException(status_code=409, detail="job_exists_with_another_manifest")
        if named and any(e.task_id != entry.task_id for e in named):
            raise HTTPException(status_code=409, detail="job_already_declared")
        for existing_task in named:
            refuse_changed_task(existing_task, entry)
        if not named:
            require_fleet_skips_collector_rail(entry)
            try:
                from reliquary.shared.task_registry import add_task, require_default_declared_first

                require_default_declared_first(entries, entry)
                updated = add_task(entries, entry)
                (await draining_limits(float(entry.params["cap"])))(entries, updated)
            except RegistryError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        remember_review(manifest)
        return job_contract(manifest, entry)

    def one_base_order(job_id: str):
        """The registry guard of a base order's creation: no other base order is active (one shard at a time; an
        ended one is retired)."""
        from reliquary.validator.corpus_autoclose import open_base_order

        def guard(before, updated=None) -> None:
            other = open_base_order(before, job_id=job_id)
            if other is not None:
                raise HTTPException(status_code=409, detail=(
                    f"base order {other.job_id!r} (task {other.task_id!r}) is still open: one at a time"))

        return guard

    @router.post("/jobs")
    async def create_job(body: CreateJob, response: Response) -> dict:
        from reliquary.corpus.job import parse_job
        from reliquary.eval.prompt_source import gen_job_prefix

        if is_base_order(body):
            # Before anything is written; checked again in the registry write.
            entries, _ = await registry_store.read_registry(strict=False)
            one_base_order(body.job_id)(entries)
        rail = await resolve_rail(body)
        await market_intake(body)
        manifest, entry = await prepare_job(body, rail)
        cap = float(entry.params["cap"])
        if rail is not None and not any(
                other.task_id == entry.task_id for other in await entries_naming(body.job_id)):
            # Before anything durable is written for a new order on the collector rail: its order
            # record, its manifest, its task. One already declared answers its stored task below.
            require_fleet_skips_collector_rail(entry)
        from reliquary.eval.prompt_source import eval_job_prefix

        evaluation = body.job_id.startswith(eval_job_prefix(task_prefix))
        if ((evaluation or body.job_id.startswith(gen_job_prefix(task_prefix)))
                and body.draw is not None and body.qualification_id is None
                and not operator_generation_job(body)):
            await pinned_order_arguments(body, evaluation=evaluation, record_order=True)
        elif evaluation:
            await eval_job_arguments(body, record_order=True)
        elif (body.job_id.startswith(gen_job_prefix(task_prefix))
              and not operator_generation_job(body)):
            await gen_job_arguments(body, record_order=True)
        answer = {"job_id": body.job_id, "task_id": entry.task_id}
        wanted = parse_job(manifest).to_contract()

        async def same_manifest_stored() -> bool:
            existing, _ = await job_store.read_job(body.job_id)
            if existing is None:
                return False
            if existing.to_contract() != wanted:
                raise HTTPException(status_code=409, detail="job_exists_with_another_manifest")
            return True

        if not await same_manifest_stored():
            try:
                # Create-only, and never deleted: a racing call's task may name it.
                await job_store.write_job(manifest, None)
            except job_store.CorpusStoreConflict:
                if not await same_manifest_stored():
                    raise HTTPException(status_code=503, detail="job_manifest_raced") from None
        named = await entries_naming(body.job_id)
        for other in named:
            if other.task_id == entry.task_id:
                refuse_changed_task(other, entry)
                response.status_code = 200
                return idempotent(answer, other)
        if named:
            raise HTTPException(status_code=409, detail=(
                f"job {body.job_id!r} is already declared by task {named[0].task_id!r}"))
        if body.max_price_usd_per_mtoken is not None:
            # Converted once, here: a replay answers the stored task above, whatever the rate is by then.
            from dataclasses import replace

            entry = replace(entry, params={**entry.params,
                                           **await token_price(body.max_price_usd_per_mtoken),
                                           **order_pricing(rail == "collector", body.job_id)})
            if not market_on_collector(body, rail):
                entry = await sized_entry(entry, parse_job(manifest), body.audit_executors)
        guard = await draining_limits(cap)
        if is_base_order(body):
            caps, single = guard, one_base_order(body.job_id)

            def guard(before, updated) -> None:
                single(before, updated)
                if caps is not None:
                    caps(before, updated)
        try:
            # As written: a collector rail starts with the period of the write, which may be later
            # than the one this request was prepared in.
            entry = await registry_store.create_task(entry, guard=guard)
        except (RegistryError, registry_store.RegistryConflict) as exc:
            # Lost to an identical concurrent call: its task is this answer.
            for other in await entries_naming(body.job_id):
                if other.task_id == entry.task_id:
                    refuse_changed_task(other, entry)
                    response.status_code = 200
                    return idempotent(answer, other)
            status = 409 if isinstance(exc, RegistryError) else 503
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        logger.info("admin: declared job %s as task %s, cap %s", body.job_id, entry.task_id,
                    cap)
        response.status_code = 201
        created = {**answer, "created": True, "status": "active", "cap": float(cap), **rail_of(entry)}
        price = price_of(entry)
        return created if price is None else {**created, "max_price": price}

    async def active_base(entries=None, *, on_market: bool = False) -> dict | None:
        """The active base order (one at a time) with its pinned model. ``on_market`` False: only one the order
        control serves (the platform rents its audit card); True: only one a base market serves (audited by the
        market's own pool)."""
        from reliquary.validator.corpus_autoclose import open_base_order

        if entries is None:
            entries, _ = await registry_store.read_registry(strict=False)
        entry = open_base_order(entries)
        if entry is None or ((entry.params or {}).get("base_market") is True) != on_market:
            return None
        job, _ = await job_store.read_job(entry.job_id)
        return {"job_id": entry.job_id, "task_id": entry.task_id,
                "model": None if job is None else job.checkpoint_repo,
                "revision": None if job is None else job.checkpoint_revision}

    async def base_supply_once() -> str | None:
        """Create the next shard's base order when the plan has one and no base order is active; its job id."""
        from pydantic import ValidationError

        from reliquary.admin import base_supply as supply
        from reliquary.eval.prompt_source import gen_job_prefix
        from reliquary.validator.corpus_autoclose import open_base_order

        plan, _ = await supply.read_plan()
        if plan is None or plan.paused:
            return None
        entries, _ = await registry_store.read_registry(strict=False)
        if open_base_order(entries) is not None:
            return None
        prefix = gen_job_prefix(task_prefix)
        pending = supply.pending_shards(plan, {e.job_id for e in entries.values()}, prefix)
        if not pending:
            logger.warning("admin: the base plan is exhausted: no base order runs until shards are added")
            return None
        for set_id in pending:
            card = await supply.read_card(eval_store, set_id)
            if card is None:
                logger.warning("admin: base shard %s is not published: the base supply waits for it", set_id)
                return None
            job_id = supply.job_id_for(set_id, prefix)
            try:
                await create_job(CreateJob(**plan.order_body(job_id, set_id, card)), Response())
            except HTTPException as exc:
                if exc.status_code == 409:
                    # A job or order record left by an earlier attempt under other terms (a changed plan, a
                    # lost race): this shard cannot be created as the plan says. The next one runs instead.
                    logger.error("admin: base shard %s skipped: %s (restore its order or drop it from the plan)",
                                 set_id, exc.detail)
                    continue
                logger.warning("admin: base order %s refused (%s): %s", job_id, exc.status_code, exc.detail)
                return None
            except (ValidationError, ValueError) as exc:
                logger.error("admin: base shard %s cannot make an order: %s", set_id, exc)
                continue
            logger.info("admin: base supply created %s on shard %s", job_id, set_id)
            return job_id
        return None

    async def base_supply_forever() -> None:
        from reliquary.admin.base_supply import SUPPLY_SECONDS

        while True:
            try:
                await base_supply_once()
            except Exception:
                logger.exception("admin: base supply failed; retrying")
            await asyncio.sleep(SUPPLY_SECONDS)

    @router.get("/base")
    async def base_status() -> dict:
        """The active base order and the plan's progress. ``active``: the order control's (the platform rents the
        base model's audit card for it); ``market``: one its base market serves (its audit pool audits it).
        ``served_by``: who serves the plan's next shard (``market`` when its model is in RELIQUARY_BASE_MARKETS)."""
        from reliquary.admin import base_supply as supply
        from reliquary.base_market import intake
        from reliquary.eval.prompt_source import gen_job_prefix

        plan, _ = await supply.read_plan()
        entries, _ = await registry_store.read_registry(strict=False)
        named = {e.job_id for e in entries.values()}
        prefix = gen_job_prefix(task_prefix)
        return {"active": await active_base(entries), "market": await active_base(entries, on_market=True),
                "plan": None if plan is None else {
                    "model": plan.model, "revision": plan.revision, "paused": plan.paused,
                    "served_by": "market" if plan.model in intake.market_bases(os.environ) else "order_control",
                    "shards": len(plan.shards),
                    "started": sum(supply.job_id_for(s, prefix) in named for s in plan.shards),
                    "next": supply.next_shard(plan, named, prefix)}}

    @router.put("/base/plan")
    async def put_base_plan(body: dict) -> dict:
        """Replace the base plan (compare-and-swap on the stored one); the supply loop follows it."""
        from pydantic import ValidationError

        from reliquary.admin import base_supply as supply

        try:
            plan = supply.BasePlan(**{k: v for k, v in body.items() if k != "schema"})
        except (ValidationError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if len(set(plan.shards)) != len(plan.shards):
            raise HTTPException(status_code=422, detail="a shard appears twice in the plan")
        etag = await supply.read_plan_etag()
        try:
            await supply.write_plan(plan, etag)
        except job_store.CorpusStoreConflict as exc:
            raise HTTPException(status_code=409, detail="base_plan_raced") from exc
        return {"shards": len(plan.shards), "paused": plan.paused}

    async def corpus_entry(task_id: str):
        """The task, refused unless it is a corpus task (never ``default``, never RL)."""
        from reliquary.shared.task_id import DEFAULT_TASK_ID
        from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION

        in_scope(task_id)
        entries, _ = await registry_store.read_registry(strict=False)
        entry = entries.get(task_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="task_unknown")
        if task_id == DEFAULT_TASK_ID or entry.mechanism != MECHANISM_CORPUS_GENERATION:
            raise HTTPException(status_code=409, detail="not_a_corpus_task")
        return entry

    @router.post("/tasks/{task_id}/cap")
    async def set_cap(task_id: str, body: SetCap) -> dict:
        await corpus_entry(task_id)
        try:
            await registry_store.set_task_cap(task_id, body.cap, guard=await draining_limits(body.cap))
        except RegistryError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except registry_store.RegistryConflict as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"task_id": task_id, "cap": body.cap}

    @router.post("/tasks/{task_id}/admission")
    async def set_admission(task_id: str, body: SetAdmission) -> dict:
        await corpus_entry(task_id)
        try:
            await registry_store.set_task_admission(task_id, body.admission)
        except RegistryError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except registry_store.RegistryConflict as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"task_id": task_id, "admission": body.admission, "status": "active"}

    @router.post("/tasks/{task_id}/retire")
    async def retire(task_id: str, body: Retire) -> dict:
        entry = await corpus_entry(task_id)
        if entry.status == "retired":
            return {"task_id": task_id, "status": "retired", "retired_at": entry.retired_at}
        if body.if_ledger_etag is not None:
            # Read last, right before the registry write. A ledger that cannot be read retires nothing.
            try:
                _, etag = await records.read_ledgers(entry.job_id)
            except Exception as exc:
                raise HTTPException(status_code=503, detail="ledger_unreadable") from exc
            if etag != body.if_ledger_etag:
                raise HTTPException(status_code=409, detail="ledger_moved")
        try:
            stamp = body.retired_at if body.retired_at is not None else current_round()
            await registry_store.retire_task_entry(task_id, stamp)
        except (RegistryError, registry_store.RegistryConflict) as exc:
            # A concurrent retire landed first: its stamp is the answer.
            entry = await corpus_entry(task_id)
            if entry.status == "retired":
                return {"task_id": task_id, "status": "retired", "retired_at": entry.retired_at}
            status = 409 if isinstance(exc, RegistryError) else 503
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"task_id": task_id, "status": "retired", "retired_at": stamp}

    from reliquary.admin.training import training_enabled

    if training_enabled():
        from reliquary.admin.training import (
            RL_COLLECTOR_RAIL_ENV, TRAINING_PARAM, is_managed_order, native_names, tokens_accrued, order_digest, rl_collector_rail_acknowledged, training_capabilities, training_entry,
            read_version_sources, training_refusal, training_spend, training_task_id, training_view,
        )
        from reliquary.rl_orders.finalize import TrainingRuntimeStore

        runtime_root = os.environ.get("RELIQUARY_TRAINING_RUNTIME_ROOT", "").strip()
        if training_runtime_store is None and runtime_root:
            training_runtime_store = TrainingRuntimeStore(runtime_root)

        async def managed_progress(entry, *, strict: bool):
            """A managed order's ``LoopStatus`` (None: never written) and tokens accrued. ``strict``: an
            unreadable status raises 503 (the bill must not skip an outage); else it reads as absent."""
            from reliquary.lora_rl import status
            from reliquary.validator import rl_spend

            try:
                loop = await status.read_loop_status(status.public_bucket_get(), entry.task_id)
            except Exception as exc:
                logger.warning("admin: the loop status of %s is unreadable: %r", entry.task_id, exc)
                if strict:
                    raise HTTPException(status_code=503, detail="loop_status_unreadable") from exc
                loop = None
            tokens = None
            if not strict:
                try:
                    tokens = tokens_accrued(await asyncio.to_thread(rl_spend_reader or rl_spend.read_spend, entry.task_id))
                except Exception as exc:
                    logger.warning("admin: the spend of %s is unreadable: %r", entry.task_id, exc)
            return loop, tokens

        async def training_answer(entry):
            loop = tokens = None
            if is_managed_order(entry):
                loop, tokens = await managed_progress(entry, strict=False)
            answer = {**training_view(entry, loop, tokens), **rail_of(entry), "final_usage": None}
            if training_runtime_store is not None:
                try:
                    answer.update(await asyncio.to_thread(training_runtime_store.view, entry))
                except (OSError, ValueError, RuntimeError) as exc:
                    raise HTTPException(status_code=503, detail="training_runtime_unavailable") from exc
            return answer

        async def training_task(task_id: str):
            in_scope(task_id)
            entries, _ = await registry_store.read_registry(strict=False)
            entry = entries.get(task_id)
            if entry is None or "training_order" not in entry.params:
                raise HTTPException(status_code=404, detail="training_unknown")
            return entry

        @router.post("/training")
        async def create_training(body: CreateTraining, response: Response) -> dict:
            """An async RL task from a training order (``reliquary.admin.training``), priced by the RL auction.
            A replay of the same order answers its task (200); another order under a used id is refused (409).
            A native version is named by its catalog env first: the same order as under that name."""
            native = getattr(customer_env_admin, "native_resolver", None)
            try:
                body = native_names(body, native(customer_envs_served) if native is not None else None)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)[:500]) from exc
            task_id = training_task_id(body, task_prefix)
            in_scope(task_id)

            async def replayed() -> dict | None:
                entries, _ = await registry_store.read_registry(strict=False)
                existing = entries.get(task_id)
                if existing is None:
                    return None
                from reliquary.shared.task_registry import PAYOUT_RAIL_NATIVE, payout_rail

                stored = (existing.params.get("training_order") or {}).get("order_sha256")
                rail = payout_rail(existing.params)
                held = None if rail == PAYOUT_RAIL_NATIVE else rail
                # The rail is chosen once: the same order asked on the other one is refused as such; any
                # other order under the id reused it. An order that names no rail is asked on its task's,
                # whatever the default is now: it may have been declared on the default's.
                asked = held if body.payout_rail is None else body.payout_rail
                if asked != held:
                    raise HTTPException(status_code=409, detail="task_exists_on_another_payout_rail"
                                        if order_digest(body.model_copy(update={"payout_rail": held})) == stored
                                        else "training_id_reused")
                if order_digest(body.model_copy(update={"payout_rail": asked})) != stored:
                    raise HTTPException(status_code=409, detail="training_id_reused")
                response.status_code = 200
                return {**(await training_answer(existing)), "created": False}

            if (answer := await replayed()) is not None:
                return answer
            # A replay needs no acknowledgement: it declares nothing. An order that names no rail goes on the
            # collector's where the deployment makes it the default and the fleet knows RL orders there.
            if (body.payout_rail is None and os.environ.get(DEFAULT_RAIL_ENV, "").strip() == "collector"
                    and rl_collector_rail_acknowledged()):
                body = body.model_copy(update={"payout_rail": "collector"})
            if body.payout_rail is not None and not rl_collector_rail_acknowledged():
                raise HTTPException(status_code=409, detail=(
                    f"refusing to declare {task_id!r} on the collector rail: a registry reader that predates RL "
                    f"orders on the rail refuses the whole registry, and its weight setter abstains. This admin "
                    f"declares it once every permit validator and registry reader is upgraded and both "
                    f"{RL_COLLECTOR_RAIL_ENV}=1 and {COLLECTOR_RAIL_ENV}=1."))
            customer_env = (customer_env_admin.order_resolver(customer_envs_served)
                            if customer_env_admin is not None else None)
            refusal = training_refusal(body, customer_env=customer_env)
            if refusal is not None:
                raise HTTPException(status_code=422, detail=refusal)
            architecture = None
            if any(e.name.startswith("customer:") for e in body.environments):
                from reliquary.protocol.profiles import PROFILES

                template = PROFILES[body.profile_id]
                try:
                    architecture = (await model_facts(template.model_id, template.model_revision))["architecture"]
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=f"model_files_unreadable: {exc}") from exc
            try:
                # An env server version's tasks, awaited here: the entry is built synchronously.
                sources = await read_version_sources(body, customer_env=customer_env, store=eval_store)
                entry = training_entry(body, task_prefix=task_prefix,
                                       price_params=await token_price(
                                           TokenCeiling(input=0.0, output=body.max_price_usd_per_mtoken)),
                                       created_at=clock(), customer_env=customer_env,
                                       model_architecture=architecture, customer_source=sources.__getitem__,
                                       pricing=training_pricing(body.payout_rail == "collector", task_id))
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            try:
                # As written: the store may move the collector rail's first period to the one of the write.
                entry = await registry_store.create_task(entry,
                                                         guard=await draining_limits(float(entry.params["cap"])))
            except (RegistryError, registry_store.RegistryConflict) as exc:
                if (answer := await replayed()) is not None:      # a concurrent replay created it first
                    return answer
                status = 409 if isinstance(exc, RegistryError) else 503
                raise HTTPException(status_code=status, detail=str(exc)) from exc
            logger.info("admin: declared training %s as task %s", body.training_id, task_id)
            response.status_code = 201
            return {**(await training_answer(entry)), "created": True}

        def lora_refused(refusal) -> JSONResponse:
            """A refused managed mix (``LoraMixRefused``): its code as ``detail`` and as ``code``."""
            status = 503 if refusal.code in ("loop_runner_unavailable", "customer_env_tasks_unavailable",
                                             "registry_unavailable") else 422
            return JSONResponse(status_code=status, content={"detail": refusal.code, "code": refusal.code,
                                                             "message": refusal.message})

        async def runner_status() -> dict | None:
            try:
                if lora_runner_status is not None:
                    return await lora_runner_status()
                from reliquary.lora_rl import status

                return await status.read_runner_status(status.public_bucket_get())
            except Exception:
                logger.warning("admin: the LoRA loop runner's status is unreadable", exc_info=True)
                return None

        async def managed_lora_entries() -> list:
            from reliquary.admin.training import is_managed_lora

            entries, _ = await registry_store.read_registry(strict=False)
            return [e for _, e in sorted(entries.items()) if e.task_id.startswith(task_prefix) and is_managed_lora(e)]

        def native_lora_names(environments):
            """A native version named by the catalog env it stands for (the served registry's, else the env hub's);
            the mix check then pins each catalog env's native version in its row. The registry is mandatory:
            ``LoraMixRefused`` (``registry_unavailable``) when it is unreadable."""
            from reliquary.admin.training import LoraMixRefused
            from reliquary.customer_env import is_customer_env
            from reliquary.environment.native_versions import RegistryUnavailable, native_name, served_document

            native = getattr(customer_env_admin, "native_resolver", None)
            resolve = native(customer_envs_served) if native is not None else None

            try:
                document = served_document()
            except RegistryUnavailable as exc:
                raise LoraMixRefused("registry_unavailable", str(exc)) from exc

            def name(env):
                if not is_customer_env(env):
                    return env
                return native_name(env, document) or (resolve(env) if resolve is not None else None) or env

            return [e.model_copy(update={"name": name(e.name)}) for e in environments]

        async def check_lora_mix(model, environments, training, account):
            from types import SimpleNamespace

            from reliquary.admin.training import LoraMixRefused, lora_loop_limit, lora_mix_check

            customer_env = (customer_env_admin.order_resolver(customer_envs_served)
                            if customer_env_admin is not None else None)
            try:
                # An agentic env server version's tasks, read here: the check is synchronous.
                sources = await read_version_sources(SimpleNamespace(environments=environments, account=account),
                                                     customer_env=customer_env, store=eval_store, model=model)
            except ValueError as exc:
                raise LoraMixRefused("environment_not_trainable", str(exc)[:500]) from exc
            except Exception as exc:  # noqa: BLE001 - the bucket unreachable: retryable, never a 500
                logger.warning("admin: version tasks unreadable for a managed check: %r", exc)
                raise LoraMixRefused("customer_env_tasks_unavailable", type(exc).__name__) from exc
            return lora_mix_check(model, environments, training, account=account, customer_env=customer_env,
                                  runner=await runner_status(), running=len(await managed_lora_entries()),
                                  limit=lora_loop_limit(), now=clock(), customer_source=sources.__getitem__)

        @router.post("/training/lora/check")
        async def check_lora(body: LoraCheck):
            """Would a managed order on this mix run now: its resolved mix (200), a refused mix (422 with its
            ``code``) or no loop runner (503 ``loop_runner_unavailable``)."""
            from reliquary.admin.training import LoraMixRefused

            try:
                environments = native_lora_names(body.environments)
            except LoraMixRefused as refusal:
                return lora_refused(refusal)
            except ValueError as exc:
                return lora_refused(LoraMixRefused("environment_not_trainable", str(exc)[:500]))
            try:
                return await check_lora_mix(body.model, environments, body.training, body.account)
            except LoraMixRefused as refusal:
                return lora_refused(refusal)

        @router.get("/training/lora")
        async def list_lora() -> dict:
            """The active managed orders: what the loop runner trains."""
            from reliquary.admin.training import lora_loop_row

            return {"orders": [lora_loop_row(e) for e in await managed_lora_entries()]}

        async def managed_lora_task(task_id: str):
            """The entry of a managed loop order (retired or not): 404 for any other task."""
            entry = await training_task(task_id)
            if not isinstance((entry.params["training_order"] or {}).get("lora"), Mapping):
                raise HTTPException(status_code=404, detail="lora_unknown")
            return entry

        @router.get("/training/lora/{task_id}/loop-poll")
        async def lora_loop_poll(task_id: str):
            """What the loop reads between steps: tokens the market accrued, a stop requested, a market stop."""
            from reliquary.admin.training import loop_poll
            from reliquary.validator import rl_spend

            entry = await managed_lora_task(task_id)
            try:
                spend = await asyncio.to_thread(rl_spend_reader or rl_spend.read_spend, task_id)
            except Exception as exc:
                logger.warning("admin: the spend of %s is unreadable: %r", task_id, exc)
                return JSONResponse(status_code=503, content={"detail": "spend_unreadable", "code": "spend_unreadable"})
            return loop_poll(entry, spend, now=clock())

        @router.post("/training/lora")
        async def create_lora(body: CreateLora, response: Response):
            """A LoRA RL order (``admin.training.CreateLora``): declared as a training order is (replay, price
            ceiling from USD, rail, cap guard), on a model of the admin's catalog; its task is its market's. A
            managed one waits for a loop: 409 ``lora_loop_capacity`` while the runner's limit is reached."""
            from reliquary.admin.training import (
                LoraMixRefused, lora_entry, lora_loop_limit, lora_order_digest, lora_task_id,
            )

            if body.managed:
                try:
                    body = body.model_copy(update={"environments": native_lora_names(body.environments)})
                except LoraMixRefused as refusal:
                    return lora_refused(refusal)
                except ValueError as exc:
                    return lora_refused(LoraMixRefused("environment_not_trainable", str(exc)[:500]))
            task_id = lora_task_id(body, task_prefix)
            in_scope(task_id)

            async def replayed() -> dict | None:
                entries, _ = await registry_store.read_registry(strict=False)
                existing = entries.get(task_id)
                if existing is None:
                    return None
                stored = (existing.params.get(TRAINING_PARAM) or {}).get("order_sha256")
                if stored != lora_order_digest(body):
                    raise HTTPException(status_code=409, detail="training_id_reused")
                response.status_code = 200
                return {**(await training_answer(existing)), "created": False}

            # The default rail first: the order is stored (and replayed) as declared, on its rail.
            if (body.payout_rail is None and os.environ.get(DEFAULT_RAIL_ENV, "").strip() == "collector"
                    and rl_collector_rail_acknowledged()):
                body = body.model_copy(update={"payout_rail": "collector"})
            if body.payout_rail == "collector":
                # Its market pays it as bid on the collector rail: a nominal cap (``COLLECTOR_MARKET_CAP``).
                body = body.model_copy(update={"cap": COLLECTOR_MARKET_CAP})
            if (answer := await replayed()) is not None:
                return answer
            # After the replay: an order already created answers as such, whatever the load now.
            if body.managed and len(await managed_lora_entries()) >= lora_loop_limit():
                return JSONResponse(status_code=409, content={"detail": "lora_loop_capacity",
                                                              "code": "lora_loop_capacity"})
            if body.payout_rail is not None and not rl_collector_rail_acknowledged():
                raise HTTPException(status_code=409, detail=(
                    f"refusing to declare {task_id!r} on the collector rail before the fleet knows RL orders "
                    f"there ({RL_COLLECTOR_RAIL_ENV}=1 and {COLLECTOR_RAIL_ENV}=1)"))
            from reliquary.tinker_market import task as tinker

            if body.model not in tinker.TINKER_BASE_MODELS:
                raise HTTPException(status_code=422, detail="model_not_served_by_lora")
            mix = None
            if body.managed:
                try:
                    mix = await check_lora_mix(body.model, body.environments, body.training, body.account)
                except LoraMixRefused as refusal:
                    return lora_refused(refusal)
            try:
                facts = await model_facts(body.model, body.model_revision)    # as an order's model: its own files
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=f"model_files_unreadable: {exc}"[:500]) from exc
            except Exception as exc:
                logger.warning("model files of %s@%s unavailable", body.model, body.model_revision, exc_info=True)
                raise HTTPException(status_code=503, detail="model_files_unavailable") from exc
            try:
                entry = lora_entry(body, task_prefix=task_prefix, created_at=clock(),
                                   price_params=await token_price(
                                       TokenCeiling(input=0.0, output=body.max_price_usd_per_mtoken)),
                                   eos_token_id=int(facts["eos_token_id"]), mix=mix)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            try:
                entry = await registry_store.create_task(entry,
                                                         guard=await draining_limits(float(entry.params["cap"])))
            except (RegistryError, registry_store.RegistryConflict) as exc:
                if (answer := await replayed()) is not None:
                    return answer
                status = 409 if isinstance(exc, RegistryError) else 503
                raise HTTPException(status_code=status, detail=str(exc)) from exc
            logger.info("admin: declared LoRA RL order %s as task %s (managed: %s)", body.training_id, task_id,
                        body.managed)
            response.status_code = 201
            return {**(await training_answer(entry)), "created": True}

        @router.get("/training/capabilities")
        async def training_service_capabilities() -> dict:
            return training_capabilities()

        @router.get("/training/profiles")
        async def training_profiles() -> dict:
            from reliquary.admin.training import training_profiles as profiles

            return profiles(task_prefix=task_prefix)

        def outputs_store():
            from reliquary.shared.training_outputs import TrainingOutputsStore

            return training_outputs_store or TrainingOutputsStore()

        @router.get("/training/{task_id}/outputs")
        async def training_outputs(task_id: str) -> dict:
            await training_task(task_id)
            try:
                return await asyncio.to_thread(outputs_store().outputs, task_id)
            except Exception as exc:
                logger.warning("admin: training outputs unreadable for %s: %s", task_id, type(exc).__name__)
                raise HTTPException(status_code=503, detail="training_outputs_unreadable") from exc

        @router.get("/training/{task_id}/checkpoints/{version}/files/{filename}")
        async def training_checkpoint_version_file(task_id: str, version: int, filename: str) -> dict:
            await training_task(task_id)
            if version < 0:
                raise HTTPException(status_code=422, detail="invalid_checkpoint")
            try:
                return await asyncio.to_thread(outputs_store().download, task_id, version, filename, now=clock())
            except KeyError as exc:
                raise HTTPException(status_code=404, detail="checkpoint_file_unknown") from exc
            except Exception as exc:
                raise HTTPException(status_code=503, detail="training_outputs_unreadable") from exc

        @router.get("/training/{task_id}")
        async def training_status(task_id: str) -> dict:
            return await training_answer(await training_task(task_id))

        async def final_training(entry):
            if training_runtime_store is None:
                raise HTTPException(status_code=503, detail="training_checkpoint_unavailable")
            try:
                final = await asyncio.to_thread(training_runtime_store.final, entry)
            except (OSError, ValueError, RuntimeError) as exc:
                raise HTTPException(status_code=503, detail="training_checkpoint_unavailable") from exc
            if final is None:
                raise HTTPException(status_code=404, detail="training_checkpoint_unknown")
            return final

        def pod_store():
            nonlocal pod_checkpoint_store
            if pod_checkpoint_store is None:
                from reliquary.rl_orders.pod_delivery import PodCheckpointStore

                pod_checkpoint_store = PodCheckpointStore.from_env()
            return pod_checkpoint_store

        def on_pods(entry) -> bool:
            from reliquary.rl_orders.runtime import requires_owned_training_runtime

            return not requires_owned_training_runtime(entry.params["training_order"])

        def expire(manifest) -> None:
            from reliquary.rl_orders.pod_delivery import manifest_expired

            if manifest_expired(manifest, clock()):
                raise HTTPException(status_code=410, detail="training_checkpoint_expired")

        @router.get("/training/{task_id}/checkpoint")
        async def training_checkpoint(task_id: str):
            entry = await training_task(task_id)
            if on_pods(entry):
                try:
                    manifest = await asyncio.to_thread(pod_store().load_manifest, task_id)
                except (OSError, ValueError, RuntimeError) as exc:
                    raise HTTPException(status_code=503, detail="training_checkpoint_unavailable") from exc
                if manifest is None:
                    try:
                        none = await asyncio.to_thread(pod_store().load_none, task_id)
                    except (OSError, ValueError, RuntimeError) as exc:
                        raise HTTPException(status_code=503, detail="training_checkpoint_unavailable") from exc
                    if none is None:
                        raise HTTPException(status_code=404, detail="training_checkpoint_unknown")
                    expire(none)
                    raise HTTPException(status_code=404, detail="training_checkpoint_none")
                expire(manifest)
                return manifest
            final = await final_training(entry)
            return final["checkpoint"]

        @router.get("/training/{task_id}/checkpoint/files/{artifact_id}")
        async def training_checkpoint_file(task_id: str, artifact_id: str, request: Request):
            from reliquary.rl_orders.checkpoint_delivery import CheckpointRangeError

            entry = await training_task(task_id)
            pods = on_pods(entry)
            if not pods:
                await final_training(entry)
            if re.fullmatch(r"[0-9a-f]{64}", artifact_id) is None:
                raise HTTPException(status_code=404, detail="training_checkpoint_file_unknown")
            if pods:
                try:
                    manifest = await asyncio.to_thread(pod_store().load_manifest, task_id)
                except (OSError, ValueError, RuntimeError) as exc:
                    raise HTTPException(status_code=503, detail="training_checkpoint_file_unavailable") from exc
                if manifest is not None:
                    expire(manifest)
            try:
                store = pod_store() if pods else training_runtime_store.checkpoints
                item = await asyncio.to_thread(store.open_range, task_id, artifact_id, request.headers.get("range"))
            except CheckpointRangeError as exc:
                raise HTTPException(status_code=416, detail="training_checkpoint_range_invalid") from exc
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail="training_checkpoint_file_unknown") from exc
            except (OSError, ValueError, RuntimeError) as exc:
                raise HTTPException(status_code=503, detail="training_checkpoint_file_unavailable") from exc
            headers = {"Cache-Control": "private, no-store", "Accept-Ranges": "bytes",
                       "Content-Length": str(len(item.data)), "X-Content-SHA256": item.sha256,
                       "Content-Disposition": f'attachment; filename="{artifact_id}.bin"'}
            if item.partial:
                headers["Content-Range"] = f"bytes {item.start}-{item.end}/{item.total}"
            return Response(content=item.data, status_code=206 if item.partial else 200,
                            media_type=item.artifact["content_type"], headers=headers)

        @router.get("/training/{task_id}/spend")
        async def training_spend_route(task_id: str) -> dict:
            """What the task paid its miners (``rl_spend``, written by its controller), the order's frozen
            alpha/USD rate and whether the bill is final."""
            entry = await training_task(task_id)
            from reliquary.validator import rl_spend

            read = rl_spend_reader or rl_spend.read_spend
            try:
                summary = await asyncio.to_thread(read, task_id)      # a training task's run is its task id
            except Exception as exc:
                logger.warning("admin: the spend of %s is unreadable: %r", task_id, exc)
                raise HTTPException(status_code=503, detail="spend_unreadable") from exc
            if summary is None:
                raise HTTPException(status_code=404, detail="spend_not_published")
            if summary.get("task_id") != task_id:
                raise HTTPException(status_code=503, detail="spend_of_another_task")
            retired_time = None
            if entry.retired_at is not None:
                try:
                    retired_time = await asyncio.to_thread(_round_time, int(entry.retired_at))
                except Exception as exc:
                    raise HTTPException(status_code=503, detail="drand_unavailable") from exc
            loop = None
            if is_managed_order(entry):
                loop, _ = await managed_progress(entry, strict=True)
            return training_spend(entry, summary, retired_time=retired_time, loop=loop)

        @router.post("/training/{task_id}/loop-stop")
        async def lora_loop_stop(task_id: str) -> dict:
            """The order's stop request for its loop (kept at its first time; the loop reads it by polling)."""
            await managed_lora_task(task_id)
            try:
                await registry_store.request_loop_stop(task_id, clock())
            except (RegistryError, registry_store.RegistryConflict) as exc:
                raise HTTPException(status_code=409 if isinstance(exc, RegistryError) else 503,
                                    detail=str(exc)) from exc
            entry = await managed_lora_task(task_id)
            return {"task_id": task_id, "loop_stop_requested_at": entry.params["training_order"]["loop_stop_requested_at"]}

        @router.post("/training/{task_id}/retire")
        async def retire_training(task_id: str, body: Retire) -> dict:
            entry = await training_task(task_id)
            if entry.status != "retired":
                try:
                    stamp = body.retired_at if body.retired_at is not None else current_round()
                    await registry_store.retire_task_entry(task_id, stamp)
                except (RegistryError, registry_store.RegistryConflict) as exc:
                    entry = await training_task(task_id)
                    if entry.status != "retired":
                        raise HTTPException(status_code=409 if isinstance(exc, RegistryError) else 503,
                                            detail=str(exc)) from exc
                except RuntimeError as exc:
                    raise HTTPException(status_code=503, detail=str(exc)) from exc
            from reliquary.rl_orders.lora_delivery import is_lora_order

            try:
                # A Tinker gateway keeps its token for its final save (only auto/final lands after the stop);
                # the platform revokes it when it ends the pod.
                if not is_lora_order(entry):
                    await revoke_trainer_pods(task_id)
            except Exception as exc:
                logger.warning("admin: the trainer pods of %s were not all revoked: %r", task_id, exc)
                raise HTTPException(status_code=503, detail="trainer_pods_not_revoked") from exc
            return await training_answer(await training_task(task_id))

        async def revoke_trainer_pods(task_id: str) -> None:
            """A retired order's pods lose the trainer link (each retire call retries what is left)."""
            for document in await executors.list_executors():
                if (executors.scope_of(document) == "trainer" and document.get("task_id") == task_id
                        and document.get("status") == "active"):
                    await executors.set_executor_status(document["executor_id"], "revoked",
                                                        reason="training order retired", scope="trainer")

    @router.get("/jobs/{job_id}/status")
    async def job_status(job_id: str) -> dict:
        from reliquary.protocol.release_contract import canonical_sha256

        # Before anything is read: counts with ``counted_at >= asked_at`` began after this request arrived.
        asked_at = time.time()
        in_scope(job_id)
        try:
            job, _ = await job_store.read_job(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="job_unknown") from exc
        if job is None:
            raise HTTPException(status_code=404, detail="job_unknown")
        counts = await job_counts(job_id)
        entries = await entries_naming(job_id)
        pay = await job_miner_pay(job_id, entries)
        tasks = [{"task_id": e.task_id, "status": e.status, "cap": float(e.params["cap"]), **rail_of(e),
                  **({"max_price": price_of(e)} if price_of(e) is not None else {})}
                 for e in entries]
        manifest = job.to_contract()
        return {"job_id": job_id, **counts, "asked_at": asked_at, "miner_pay": pay, "manifest": manifest,
                "tasks": tasks,
                "manifest_sha256": canonical_sha256(manifest),
                "profile_sha256": entries[0].profile_sha256 if len(entries) == 1 else None,
                "task_contracts": [task_document(e) for e in entries]}

    if sandbox_machine_prefix is not None:
        from reliquary.infrastructure import sandbox_store

        machines = sandbox_machines or sandbox_store
        machine_prefix = sandbox_store.validated_machine_prefix(sandbox_machine_prefix)

        def own_machine(machine_id: str) -> str:
            try:
                sandbox_store.validated_machine_id(machine_id)
            except ValueError as exc:
                raise HTTPException(status_code=404, detail="sandbox_machine_unknown") from exc
            if not machine_id.startswith(machine_prefix):
                raise HTTPException(status_code=409, detail="outside_admin_scope")
            return machine_id

        @router.post("/sandbox-machines")
        async def register_sandbox_machine(body: RegisterSandboxMachine, response: Response) -> dict:
            own_machine(body.machine_id)
            try:
                document, created = await machines.register_machine(
                    machine_id=body.machine_id, address=body.address, provider=body.provider,
                    capacity=body.capacity, key_id=body.key_id, public_key_b64=body.public_key_b64,
                    valid_from=body.valid_from, now=clock())
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            except machines.MachineConflict as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            response.status_code = 201 if created else 200
            return document

        @router.post("/sandbox-machines/{machine_id}/status")
        async def sandbox_machine_status(machine_id: str, body: SandboxMachineStatus) -> dict:
            document = await machines.set_machine_status(own_machine(machine_id), body.status,
                                                         reason=body.reason)
            if document is None:
                raise HTTPException(status_code=404, detail="sandbox_machine_unknown")
            return document

        @router.get("/sandbox-machines/{machine_id}")
        async def read_sandbox_machine(machine_id: str) -> dict:
            # last_heartbeat: when a control last accepted the machine's signed report.
            document = await machines.read_machine(own_machine(machine_id))
            if document is None:
                raise HTTPException(status_code=404, detail="sandbox_machine_unknown")
            return document

    @router.post("/executors")
    async def register_executor(body: RegisterExecutor, response: Response) -> dict:
        if body.scope == "trainer":
            from reliquary.rl_orders.runtime import requires_owned_training_runtime

            if body.task_id is None:
                raise HTTPException(status_code=422, detail="a trainer executor needs its task_id")
            entries, _ = await registry_store.read_registry(strict=False)
            entry = entries.get(body.task_id)
            if entry is None or "training_order" not in entry.params:
                raise HTTPException(status_code=422, detail="training_unknown")
            if requires_owned_training_runtime(entry.params["training_order"]):
                raise HTTPException(status_code=409, detail="training_requires_owned_runtime")
            if entry.status != "active":           # a late registration would hold the order's model delivery
                raise HTTPException(status_code=409, detail="training_not_active")
        try:
            document, created = await executors.register_executor(
                executor_id=body.executor_id, token_sha256=body.token_sha256,
                model_id=body.model_id, model_revision=body.model_revision,
                expires_at=body.expires_at, now=clock(), provider_id=body.provider_id,
                host=body.host, scope=body.scope, task_id=body.task_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except executors.ExecutorConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        response.status_code = 201 if created else 200
        return _public_executor(document)

    @router.delete("/executors/{executor_id}")
    async def revoke_executor(executor_id: str) -> dict:
        try:
            document = await executors.set_executor_status(executor_id, "revoked",
                                                           reason="revoked by the platform")
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="executor_unknown") from exc
        if document is None:
            raise HTTPException(status_code=404, detail="executor_unknown")
        return _public_executor(document)

    @router.get("/executors/{executor_id}")
    async def read_executor(executor_id: str) -> dict:
        try:
            document = await executors.read_executor(executor_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="executor_unknown") from exc
        if document is None:
            raise HTTPException(status_code=404, detail="executor_unknown")
        return _public_executor(document)

    async def v3_delivery(job, delivery_id: str, body: CreateDelivery, grade) -> dict:
        """A v3 delivery, with the job's ledger (the prompts that used every attempt) and its frozen set's rows
        (custom ids); ``grade`` is the job's grader when a filter is asked for."""
        from reliquary.corpus.delivery import export_delivery, set_rows_for_job
        from reliquary.validator.corpus_service import rebuild_ledgers

        mode = body.filter or "none"
        snapshot, _ = await job_store.read_ledgers(job.job_id)
        slots = rebuild_ledgers(job, snapshot).slots
        set_rows = await asyncio.to_thread(set_rows_for_job, job)
        return await export_delivery(
            job=job, records=records, sink=deliveries, delivery_id=delivery_id, grade=grade,
            work_dir=work_dir, clock=clock, dedupe=body.dedupe, dedupe_against=body.dedupe_against,
            schema_version=3, include_truncated=body.include_truncated is not False, filter_mode=mode,
            output_format=body.format or "parquet", slots=slots, set_rows=set_rows)

    @router.post("/jobs/{job_id}/deliveries")
    async def create_delivery(job_id: str, body: CreateDelivery, response: Response) -> dict:
        from reliquary.corpus.delivery import (
            export_delivery, instruction_source_for_job, validate_cached_delivery,
            validated_delivery_id,
        )
        from reliquary.corpus.export import job_grader

        in_scope(job_id)
        if deliveries is None:
            raise HTTPException(status_code=503, detail="deliveries_not_configured")
        try:
            delivery_id = validated_delivery_id(body.delivery_id or job_id)
            job, _ = await job_store.read_job(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if job is None:
            raise HTTPException(status_code=404, detail="job_unknown")
        for other in body.dedupe_against:
            in_scope(other)
            if other == job_id:
                raise HTTPException(status_code=422, detail="dedupe_against_itself")
            try:
                known, _ = await job_store.read_job(other)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            if known is None:
                raise HTTPException(status_code=422, detail=f"dedupe_against_unknown: {other}")
        accepts = getattr(deliveries, "accepts_delivery_id", None)
        if accepts is not None and not accepts(delivery_id):
            raise HTTPException(status_code=503, detail="delivery_namespace_not_configured")
        if job.episode is not None:
            raise HTTPException(status_code=422, detail="an episode job is delivered with "
                                "`reliquary jobs export JOB --sft` on a host with its renderer")

        from reliquary.corpus.delivery import DELIVERY_SCHEMA, DELIVERY_SCHEMA_V3

        # What this request asks for: a delivery under its id answers it only if it was asked the same.
        asked = {"schema": DELIVERY_SCHEMA_V3 if body.schema_version == 3 else DELIVERY_SCHEMA}
        if body.schema_version == 3:
            asked["options"] = {"format": body.format or "parquet",
                                "include_truncated": True if body.include_truncated is None else body.include_truncated,
                                "filter": body.filter or "none", "dedupe_against": sorted(set(body.dedupe_against))}

        def same_request(manifest) -> bool:
            # A v2 request takes any delivery written before v3 existed, as it always did.
            if (manifest.get("schema") == DELIVERY_SCHEMA_V3) != (asked["schema"] == DELIVERY_SCHEMA_V3):
                return False
            options = manifest.get("options") or {}
            return "options" not in asked or all(
                (sorted(options.get(k) or ()) if k == "dedupe_against" else options.get(k)) == v
                for k, v in asked["options"].items())

        def delivery_result(manifest):
            if not same_request(manifest):
                raise HTTPException(status_code=409, detail="delivery_exists_with_another_request")
            try:
                validate_cached_delivery(manifest, job=job, sink=deliveries)
            except ValueError as exc:
                detail = ("delivery_belongs_to_another_job" if manifest.get("job_id") != job_id
                          else "delivery_belongs_to_another_contract")
                raise HTTPException(status_code=409, detail=detail) from exc
            return {"state": "done", "delivery_id": delivery_id, "keys": manifest["keys"],
                    "rows": manifest["rows"]}

        lock = delivery_locks.setdefault(delivery_id, asyncio.Lock())
        async with lock:
            running_export = exports.get(delivery_id)
            if running_export is not None and running_export[0] != job_id:
                raise HTTPException(status_code=409, detail="delivery_belongs_to_another_job")
            if running_export is not None and running_export[2] != asked:
                raise HTTPException(status_code=409, detail="delivery_exists_with_another_request")
            running = running_export[1] if running_export is not None else None
            if running is not None and running.done():
                exports.pop(delivery_id)
                if running.exception() is not None:
                    # Kept in the log: the caller's next request starts the export again, and the
                    # reason of this one is then held nowhere.
                    logger.error("delivery %s of job %s failed", delivery_id, job_id,
                                 exc_info=running.exception())
                    raise HTTPException(status_code=500,
                                        detail=f"delivery failed: {running.exception()}")
                manifest = running.result()
                return delivery_result(manifest)
            if running is None:
                stored = await deliveries.get_json(f"deliveries/{delivery_id}/manifest.json")
                if stored is not None:
                    return delivery_result(stored)
                # A delivery is final once written: never from a job still moving.
                if not (await job_counts(job_id))["final"]:
                    raise HTTPException(status_code=409, detail="job_not_drained")
                if body.schema_version == 3:
                    grade = None
                    if (body.filter or "none") != "none":
                        if job.filter is None:
                            raise HTTPException(status_code=422, detail=(
                                f"filter {body.filter!r} needs the job's declared filter: the job declares none"))
                        try:
                            grade = await asyncio.to_thread(job_grader, job)
                        except ValueError as exc:
                            raise HTTPException(status_code=422, detail=f"filter_unavailable: {exc}") from exc
                    exports[delivery_id] = (job_id, asyncio.ensure_future(
                        v3_delivery(job, delivery_id, body, grade)), asked)
                    response.status_code = 202
                    return {"state": "running", "delivery_id": delivery_id}
                grade, note = None, None
                if body.apply_filter and job.filter is not None:
                    try:
                        grade = await asyncio.to_thread(job_grader, job)
                    except ValueError as exc:
                        note = str(exc)
                if body.keep_rejected and grade is None:
                    raise HTTPException(status_code=422, detail="keep_rejected needs the job's "
                                        "filter applied: " + (note or "apply_filter is off or the "
                                                              "job declares no filter"))
                instruction_source, instruction_note = await asyncio.to_thread(
                    instruction_source_for_job, job)
                # Long: run beside the request; the caller polls with the same id.
                exports[delivery_id] = (job_id, asyncio.ensure_future(export_delivery(
                    job=job, records=records, sink=deliveries, delivery_id=delivery_id,
                    grade=grade, filter_note=note, work_dir=work_dir, clock=clock,
                    instruction_source=instruction_source, instruction_note=instruction_note,
                    keep_rejected=body.keep_rejected, dedupe=body.dedupe,
                    dedupe_against=body.dedupe_against)), asked)
            response.status_code = 202
            return {"state": "running", "delivery_id": delivery_id}

    # upload id -> its compilation in progress: requests for the same upload wait for one, and
    # it runs to its stored result when the caller stops waiting (``orders.uploads.ingest``).
    upload_readings: dict[str, asyncio.Future] = {}

    @router.post("/uploads")
    async def ingest_upload(body: IngestUpload) -> dict:
        """A customer's batch file (OpenAI Batch JSONL in the platform bucket) as frozen
        prompt sets, one per sampling (``orders.uploads``); idempotent on the request."""
        from reliquary.eval.storage import SetConflict
        from reliquary.orders import uploads

        if deliveries is None:
            raise HTTPException(status_code=503, detail="platform_bucket_unavailable")
        if body.grader is not None:
            from reliquary.orders.graders import REFERENCE_GRADERS, is_known_grader

            if not is_known_grader(body.grader):
                raise HTTPException(status_code=422, detail=(
                    f"grader_unknown: {body.grader!r}; graders: {sorted(REFERENCE_GRADERS)}"))
        if upload_tokenizer is None:
            from reliquary.validator.eval_control import load_cpu_tokenizer as load_tokenizer
        else:
            load_tokenizer = upload_tokenizer
        try:
            writer = getattr(deliveries, "put_upload_errors", None)
            errors_sink = (SimpleNamespace(put_bytes=partial(writer, object_key=body.object_key))
                           if callable(writer) else deliveries)
            return await uploads.ingest(
                object_key=body.object_key, sha256=body.sha256, model=body.model,
                revision=body.revision, purpose=body.purpose,
                max_prompt_tokens=body.max_prompt_tokens, grader=body.grader,
                read_object=deliveries.get_bytes, load_tokenizer=load_tokenizer,
                eval_store=eval_store, errors_sink=errors_sink, readings=upload_readings)
        except uploads.UploadRefused as exc:
            raise HTTPException(status_code=422, detail=str(exc)[:500]) from exc
        except SetConflict as exc:
            raise HTTPException(status_code=409, detail=f"set_conflict: {exc}"[:500]) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"model_files_unreadable: {exc}"[:500]) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("upload %s could not be ingested", body.object_key, exc_info=True)
            raise HTTPException(status_code=503, detail="upload_unavailable") from exc

    adapter_registries: list = [adapter_registry]

    def adapters_registry():
        if adapter_registries[0] is None:
            from reliquary.adapters.registry import AdapterRegistry, R2Blobs

            adapter_registries[0] = AdapterRegistry(R2Blobs(), clock=clock)
        return adapter_registries[0]

    @router.post("/adapters")
    async def register_adapter(body: RegisterAdapter) -> dict:
        """A customer's adapter upload (a tar in the platform bucket), validated and registered ``validating``."""
        from reliquary.adapters.registry import ingest_upload
        from reliquary.adapters.validate import AdapterRefused
        from reliquary.models import registry as model_registry

        if deliveries is None:
            raise HTTPException(status_code=503, detail="platform_bucket_unavailable")
        family = model_registry.family_for_repo(body.model)
        if family is None or not (family.lora and family.lora.allowed_targets):
            raise HTTPException(status_code=422, detail="family_not_served")
        data = await deliveries.get_bytes(body.object_key)
        if data is None:
            raise HTTPException(status_code=404, detail="object_unknown")
        if hashlib.sha256(data).hexdigest() != body.sha256:
            raise HTTPException(status_code=422, detail="sha256_mismatch")
        if base_shapes is None:
            from reliquary.adapters.base_shapes import hub_base_shapes as shapes_of
        else:
            shapes_of = base_shapes
        try:
            shapes = await asyncio.to_thread(shapes_of, body.model, body.revision)
            entry = await asyncio.to_thread(
                ingest_upload, adapters_registry(), tar_or_dir_bytes=data, account=body.account, family=family,
                base_shapes=shapes, base_repo=body.model, base_revision=body.revision, visibility=body.visibility)
        except AdapterRefused as exc:
            raise HTTPException(status_code=409, detail=exc.reason) from exc
        except Exception as exc:
            logger.warning("adapter %s could not be registered", body.object_key, exc_info=True)
            raise HTTPException(status_code=503, detail="adapter_unavailable") from exc
        return entry.to_dict()

    @router.get("/adapters/{sha}")
    async def read_adapter(sha: str) -> dict:
        entry = await asyncio.to_thread(adapters_registry().get, sha) if _SHA64.fullmatch(sha) else None
        if entry is None:
            raise HTTPException(status_code=404, detail="adapter_unknown")
        return entry.to_dict()

    # Called by an audit executor, which holds no admin key: its own token authorises it.
    executor_router = APIRouter(prefix="/admin/v1")

    @executor_router.post("/adapters/{sha}/load-test")
    async def adapter_load_test(sha: str, body: AdapterLoadTest, request: Request) -> dict:
        header = request.headers.get("authorization", "")
        token = header[7:] if header.lower().startswith("bearer ") else ""
        document = None
        if token:
            digest = token_sha256(token)
            # market cards share one token: any live card holding it may answer
            document = next((c for c in await executors.list_executors()
                             if hmac.compare_digest(str(c.get("token_sha256", "")), digest)
                             and c.get("status") == "active" and executors.scope_of(c) in ("corpus", "eval")
                             and float(c.get("expires_at") or 0) > clock()), None)
        if document is None:
            raise HTTPException(status_code=401, detail="executor_unauthorized")
        registry = adapters_registry()
        entry = _SHA64.fullmatch(sha) and await asyncio.to_thread(registry.get, sha)
        if not entry:
            raise HTTPException(status_code=404, detail="adapter_unknown")
        if entry.status != "validating":
            return entry.to_dict()
        marked = await asyncio.to_thread(
            registry.mark, sha, "ready" if body.ok else "refused", None if body.ok else (body.detail or "load test failed"))
        return marked.to_dict()

    if customer_env_admin is not None:
        customer_env_admin.add_routes(router, customer_envs_served, deliveries=deliveries, eval_store=eval_store,
                                      load_tokenizer=upload_tokenizer)

    @router.get("/models")
    async def models() -> dict:
        """The model registry: families, bases, task support, RL fit."""
        from reliquary.agentic.renderers import with_episode_entries
        from reliquary.models import registry

        # Each family's ``episode``: the renderer and harness pin an agentic order on it plays (family_episode)
        return with_episode_entries(registry.to_document())

    @router.get("/architectures")
    async def architectures() -> dict:
        """The model architectures orders on any model may use, with the
        evidence each entry rests on (``SUPPORTED_ARCHITECTURES``)."""
        from reliquary.constants import SUPPORTED_ARCHITECTURES

        from reliquary.orders.graders import REFERENCE_GRADERS
        from reliquary.orders.models import MAX_CHECKPOINT_BYTES

        return {"schema": "reliquary/architectures/v1",
                "architectures": sorted(SUPPORTED_ARCHITECTURES),
                "evidence": {k: list(v) for k, v in SUPPORTED_ARCHITECTURES.items()},
                # What a forced-draw order may name (``orders``): its model's weights and its set's graders.
                # token_ceilings: a create accepts max_price_usd_per_mtoken. collector_rail: it accepts
                # payout_rail "collector".
                "orders": {"max_checkpoint_bytes": MAX_CHECKPOINT_BYTES, "token_ceilings": True,
                           "collector_rail": declares_collector_rail(),
                           "reference_graders": {name: g.description
                                                 for name, g in sorted(REFERENCE_GRADERS.items())}}}

    @router.get("/eval-control/status")
    async def eval_control_status() -> dict:
        """The eval control's last status: per model ``executors_needed`` (the
        executors to rent, on distinct providers and hosts) and the jobs that
        need attention."""
        from reliquary.validator.eval_control import read_control_status

        document = await read_control_status()
        if document is None:
            raise HTTPException(status_code=404, detail="eval_control_status_unknown")
        return document

    @router.post("/qualifications")
    async def request_qualification(body: RequestQualification, response: Response) -> dict:
        """Queue a model's qualification for the eval control; idempotent on the id."""
        from reliquary.eval import qualification as qual
        from reliquary.eval.sets import validated_set_id
        from reliquary.eval.storage import subnet_key
        from reliquary.infrastructure.corpus_job_store import CorpusStoreConflict

        in_scope(body.qualification_id)
        try:
            qual.validated_qualification_id(body.qualification_id)
            if body.set_id is not None:
                validated_set_id(body.set_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if body.set_id is not None and await eval_store.get_bytes(
                subnet_key(body.set_id, "prompts.jsonl")) is None:
            raise HTTPException(status_code=404, detail="set_unknown")
        try:
            if body.env is not None:
                wanted = qual.new_generation_request(
                    qualification_id=body.qualification_id, model=body.model,
                    revision=body.revision, env=body.env,
                    prompt_start=body.prompt_start or 0, problems=body.problems,
                    completions=body.completions, sampling=body.sampling.conditions(),
                    max_new_tokens=body.max_new_tokens, thinking=body.thinking, clock=clock)
            else:
                wanted = qual.new_request(
                    qualification_id=body.qualification_id, model=body.model,
                    revision=body.revision, set_id=body.set_id, problems=body.problems,
                    completions=body.completions, sampling=body.sampling.conditions(),
                    max_new_tokens=body.max_new_tokens, thinking=body.thinking, clock=clock)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if body.env is not None:
            await refuse_past_the_source(body.env, wanted["prompt_start"], body.problems)
        existing, _ = await qualifications.read(body.qualification_id)
        if existing is None:
            if body.set_id is not None:
                card_body = await eval_store.get_bytes(subnet_key(body.set_id, "set.json"))
                if card_body is None:
                    raise HTTPException(status_code=404, detail="set_unknown")
                from reliquary.base_task.stock import BASE_STOCK_ONLY, is_base_stock_set

                if is_base_stock_set(json.loads(card_body)):
                    raise HTTPException(status_code=422, detail=BASE_STOCK_ONLY)
                await require_set_grader(json.loads(card_body))
            # Before any executor is rented: a model that can never be served.
            await refuse_unservable_model(body.model, body.revision)

        def same(existing: dict) -> dict:
            if any(existing.get(k) != wanted.get(k) for k in qual.request_fields(wanted)) \
                    or qual.request_fields(existing) != qual.request_fields(wanted):
                raise HTTPException(status_code=409,
                                    detail="qualification_exists_with_another_request")
            response.status_code = 200
            return existing

        if existing is not None:
            return same(existing)
        try:
            await qualifications.write(wanted, None)
        except CorpusStoreConflict:
            existing, _ = await qualifications.read(body.qualification_id)
            return same(existing)
        response.status_code = 201
        return wanted

    @router.get("/qualifications/{qualification_id}")
    async def read_qualification(qualification_id: str) -> dict:
        in_scope(qualification_id)
        try:
            record, _ = await qualifications.read(qualification_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="qualification_unknown") from exc
        if record is None:
            raise HTTPException(status_code=404, detail="qualification_unknown")
        return record

    async def order_redone_slots(job, source) -> dict | None:
        """``grading.redone_slots`` from the order control's session store (its last days);
        None when the store cannot be read (the report says nothing rather than zero)."""
        from reliquary.eval.grading import redone_slots

        store = order_sessions
        if store is None:
            from reliquary.infrastructure.sandbox_store import ORDER_SESSION_PREFIX, R2SessionStore

            store = R2SessionStore(prefix=ORDER_SESSION_PREFIX)
        try:
            documents = await store.list_recent(int(clock()))
        except Exception:
            logger.warning("order %s: sandbox sessions unreadable, no redo count", job.job_id, exc_info=True)
            return None
        return redone_slots(documents, job.job_id, lambda index: _problem_id(source, index))

    def _problem_id(source, index: int) -> str:
        from reliquary.eval.prompt_source import load_eval_rows

        return load_eval_rows(source)[index]["problem_id"]

    async def job_grading_source(body: GradeEvaluation):
        """An eval job's passing records as the completions, once it is drained
        and complete (or ``allow_incomplete``); the request must name exactly
        the job's set, problems and samples. The provenance is the job's and its
        qualification's; the request's is only checked against it."""
        from reliquary.eval import qualification as qual
        from reliquary.eval.grading import (
            EpisodeJobRows, JobRows, collect_job_records, exhausted_prompts, job_complete,
        )
        from reliquary.eval.prompt_source import parse_eval_source
        from reliquary.validator.corpus_service import CHAT_TEMPLATE_RENDERERS

        try:
            job, _ = await job_store.read_job(body.job_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="job_unknown") from exc
        if job is None:
            raise HTTPException(status_code=404, detail="job_unknown")
        source = parse_eval_source(job.prompt_source)
        samples = job.slots_per_prompt * job.sampling.n
        expected = {"set_ids": [source.set_id], "problems_per_set": {source.set_id: source.count},
                    "samples_per_set": {source.set_id: samples}}
        given = {"set_ids": body.set_ids, "problems_per_set": body.problems_per_set,
                 "samples_per_set": body.samples_per_set}
        if given != expected:
            raise HTTPException(status_code=422, detail=f"job {job.job_id} grades as {expected}")
        declared = await eval_jobs.read(job.job_id)
        # A forced-draw order has no qualification: its record is its own.
        pinned = declared is not None and declared.get("schema") == qual.ORDER_JOB_SCHEMA_V2
        record, _ = (await qualifications.read(declared["qualification_id"])
                     if declared and not pinned else (None, None))
        if declared is None or (record is None and not pinned):
            raise HTTPException(status_code=409, detail="eval_job_record_missing")
        sampling = {"temperature": job.sampling.temperature, "top_p": job.sampling.top_p,
                    "top_k": job.sampling.top_k}
        facts = {"model": job.checkpoint_repo, "revision": job.checkpoint_revision,
                 "model_sha": job.checkpoint_revision, "sampling": sampling,
                 "thinking": CHAT_TEMPLATE_RENDERERS.get(job.renderer_id, False),
                 "max_new_tokens": job.sampling.max_new_tokens}
        claimed = facts if body.provenance is None else body.provenance.model_dump()
        differs = sorted(k for k, v in facts.items()
                         if (claimed[k] if k != "sampling" else
                             {**{"top_p": 1.0, "top_k": 0}, **claimed[k]}) != v)
        if differs:
            raise HTTPException(status_code=422, detail=f"provenance_mismatch: {differs}")
        if not (await job_counts(job.job_id))["final"]:
            raise HTTPException(status_code=409, detail="job_not_drained")
        if job.episode is not None:
            from reliquary.eval.job_grading import JobNotGradable
            from reliquary.infrastructure.corpus_record_store import without_turn_pay

            # Graded already by the order control's grader, from its signed transcripts: its grade documents.
            try:
                job_rows = await EpisodeJobRows.collect(job, without_turn_pay(records),
                                                        allow_incomplete=body.allow_incomplete)
            except JobNotGradable as exc:
                raise HTTPException(status_code=409, detail=f"job_not_graded: {exc}"[:500]) from exc
            collected = {"samples_by_prompt": job_rows.samples_by_prompt}
        else:
            collected = await collect_job_records(job, records, **({"include_generation_status": True} if body.service_contract is not None else {}))
            job_rows = JobRows(job=job, collected=collected)
        from reliquary.validator.corpus_service import rebuild_ledgers

        snapshot, _ = await job_store.read_ledgers(job.job_id)
        slots = rebuild_ledgers(job, snapshot).slots
        complete = job_complete(job, collected, samples, slots)
        exhausted = exhausted_prompts(job, collected, samples, slots)
        if not complete and not body.allow_incomplete:
            raise HTTPException(status_code=409, detail="job_not_complete")
        if pinned:
            from reliquary.corpus.eval_draw import draw_randomness

            # Every sample follows its slot's public draw, judged under the order's thresholds.
            verification = {"scheme": job.sampling.draw, "source": "order", "sampling_verified": True,
                            "judge": job.judge.to_contract(), "randomness": draw_randomness(job),
                            "pin": declared.get("pin"),
                            # An episode's score is its signed sandbox's final reward.
                            **({"grade": "signed-sandbox"} if job.episode is not None else {})}
            for entry in await entries_naming(job.job_id):
                if body.service_contract is not None:
                    facts["generation_contract_sha256"] = entry.profile_sha256
                verification["task_id"] = entry.task_id
        else:
            verification = {"scheme": "toploc-v1", "source": "qualification",
                            "qualification_id": declared["qualification_id"],
                            "sampling_verified": False}
            for entry in await entries_naming(job.job_id):
                if body.service_contract is not None:
                    facts["generation_contract_sha256"] = entry.profile_sha256
                proofs = (entry.contract or {}).get("proofs") or ()
                toploc = [p for p in proofs if p.get("scheme") == "toploc-v1"]
                if toploc:
                    verification["thresholds"] = {k: toploc[0][k] for k in (
                        "exp_mismatch_threshold", "mant_mean_threshold", "mant_median_threshold")}
                    verification["task_id"] = entry.task_id
            result = record.get("result") or {}
            verification["qualification"] = {
                "band": result.get("band"), "clamped": result.get("clamped"),
                "qualifiers": {eid: {"provider_id": m.get("provider_id"), "host": m.get("host"),
                                     "gpu": m.get("gpu")}
                               for eid, m in (result.get("measurements") or {}).items()},
                "status": record.get("status")}
        from reliquary.eval.job_grading import episode_protocol

        redone = await order_redone_slots(job, source) if job.episode is not None else None
        provenance = {**facts, "checkpoint_sha256": job.checkpoint_sha256, "seed": job.seed,
                      # Slots played again after an infra end (no row): count and reason, per problem.
                      **({"redone_slots": redone} if job.episode is not None else {}),
                      # The harness, profile and bounds an agentic score depends on.
                      **({"episode": episode_protocol(job.episode)} if job.episode is not None else {}),
                      "eos_token_id": job.eos_token_id, "verification": verification,
                      "job_complete": complete,
                      # Every attempt used: their missing samples are failures.
                      "prompts_exhausted": len(exhausted),
                      "exhausted_problem_ids": [_problem_id(source, i) for i in exhausted],
                      **({"allow_incomplete": True} if body.allow_incomplete else {})}
        return job_rows, provenance

    @router.post("/evaluations/{eval_id}/sandbox-session")
    async def evaluation_sandbox_session(eval_id: str, body: EvaluationSessionRequest,
                                         response: Response) -> dict:
        from reliquary.eval.prompt_source import eval_job_prefix

        in_scope(eval_id)
        if eval_id != eval_job_prefix(task_prefix) + body.task_id:
            raise HTTPException(status_code=409, detail="evaluation_identity_changed")
        response.headers["Cache-Control"] = "no-store"
        if eval_id != body.eval_id:
            raise HTTPException(status_code=409, detail="evaluation_identity_changed")
        if evaluation_sessions is None:
            raise HTTPException(status_code=503, detail="evaluation_sandboxes_not_configured")
        try:
            result = await asyncio.wait_for(evaluation_sessions.open(body), 60)
        except ValueError as exc:
            logger.warning("evaluation sandbox refused (%s)", type(exc).__name__)
            raise HTTPException(status_code=409, detail="evaluation_contract_refused") from exc
        except Exception as exc:
            logger.warning("evaluation sandbox unavailable (%s)", type(exc).__name__)
            raise HTTPException(status_code=503, detail="evaluation_sandbox_unavailable") from exc
        if "refusal" in result:
            from reliquary.sandbox.routes import REFUSAL_STATUS

            refusal = result["refusal"]
            response.status_code = REFUSAL_STATUS.get(refusal["reason"], 409)
            if response.status_code in (429, 503):
                response.headers["Retry-After"] = str(max(1, math.ceil(refusal["retry_after"] or 5)))
        return result

    @router.post("/evaluations/{eval_id}/combine")
    async def combine_evaluation(eval_id: str, body: CombineEvaluation) -> dict:
        """One report for an evaluation order on several sets: each set's grading, side by side, the macro over
        all of them (``orders.reports``)."""
        from reliquary.corpus.delivery import validated_delivery_id
        from reliquary.orders import reports

        for name in (eval_id, *body.parts):
            in_scope(name)
            try:
                validated_delivery_id(name)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        if eval_id in body.parts:
            raise HTTPException(status_code=422, detail="a combined evaluation is not one of its parts")
        if deliveries is None or not getattr(deliveries, "evaluation_supported", True):
            raise HTTPException(status_code=503, detail="deliveries_not_configured")
        running = gradings.get(eval_id)
        if running is not None:
            raise HTTPException(status_code=409, detail="a grading runs under this id")
        from reliquary.orders import chains

        def chain_report():
            return chains.chain_report(chain_id=body.chain, part_ids=body.parts, platform=deliveries,
                                       subnet=eval_store)

        try:
            # One writer per evaluation id: a grading and a combination never share files.
            async with grade_locks.setdefault(eval_id, asyncio.Lock()):
                manifest = await reports.combine(deliveries, eval_id, body.parts, clock=clock,
                                                 chain_id=body.chain, chain_report=chain_report)
        except (reports.PartNotGraded, chains.PartNotGraded) as exc:
            raise HTTPException(status_code=409, detail=f"part_not_graded: {exc}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)[:500]) from exc
        return {"state": "done", "eval_id": eval_id, "keys": manifest["keys"], "complete": manifest["complete"]}

    @router.post("/evaluations/{eval_id}/chain-next")
    async def chain_next(eval_id: str, body: ChainNext) -> dict:
        """The set of the chain position after ``eval_id``'s (graded), built from its answers and published to the
        subnet bucket (``orders.chains``); asked again, the same set."""
        from reliquary.corpus.delivery import validated_delivery_id
        from reliquary.eval.storage import SetConflict
        from reliquary.orders import chains

        in_scope(eval_id)
        try:
            validated_delivery_id(eval_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if deliveries is None or not getattr(deliveries, "evaluation_supported", True):
            raise HTTPException(status_code=503, detail="deliveries_not_configured")
        if body.chain not in chains.CHAINS:
            raise HTTPException(status_code=422, detail=f"chain_unknown: {body.chain!r}")
        if upload_tokenizer is None:
            from reliquary.validator.eval_control import load_cpu_tokenizer as load_tokenizer
        else:
            load_tokenizer = upload_tokenizer
        try:
            async with grade_locks.setdefault(eval_id, asyncio.Lock()):
                return await chains.next_set(chain_id=body.chain, eval_id=eval_id, platform=deliveries,
                                             subnet=eval_store, load_tokenizer=load_tokenizer, clock=clock,
                                             work_dir=work_dir)
        except chains.PartNotGraded as exc:
            raise HTTPException(status_code=409, detail=f"part_not_graded: {exc}") from exc
        except (chains.ChainRefused, SetConflict) as exc:
            raise HTTPException(status_code=409, detail=str(exc)[:500]) from exc
        except Exception as exc:
            logger.warning("chain step after %s could not be built", eval_id, exc_info=True)
            raise HTTPException(status_code=503, detail="chain_step_unavailable") from exc

    @router.post("/evaluations/{eval_id}/grade")
    async def grade_evaluation(eval_id: str, body: GradeEvaluation, response: Response) -> dict:
        from reliquary.corpus.delivery import validated_delivery_id
        from reliquary.eval import grading
        from reliquary.eval.prompt_source import REFERENCE_INTERACTIONS

        in_scope(eval_id)
        if deliveries is None or not getattr(deliveries, "evaluation_supported", True):
            raise HTTPException(status_code=503, detail="deliveries_not_configured")
        try:
            validated_delivery_id(eval_id)
            keys = (grading.validated_completion_keys(body.completion_keys)
                    if body.source == "uploads" else [])
            from reliquary.protocol.service_contract import ServiceContract
            service_contract = (None if body.service_contract is None else
                                ServiceContract.from_dict(body.service_contract))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if body.source == "job":
            from reliquary.eval.prompt_source import eval_job_prefix

            in_scope(body.job_id)
            if not body.job_id.startswith(eval_job_prefix(task_prefix)):
                raise HTTPException(status_code=422, detail="not_an_eval_job")
        digest = grading.request_digest(body.set_ids, keys, body.problems_per_set,
                                        body.samples_per_set, job_id=body.job_id,
                                        service_contract_sha256=None if service_contract is None else service_contract.sha256)

        def done(manifest: dict) -> dict:
            if manifest.get("request_sha256") != digest:
                raise HTTPException(status_code=409, detail="grade_exists_with_another_request")
            return {"state": "done", "eval_id": eval_id, "keys": manifest["keys"],
                    "rows": manifest["rows"], "complete": manifest["complete"]}

        lock = grade_locks.setdefault(eval_id, asyncio.Lock())
        async with lock:
            running = gradings.get(eval_id)
            if running is not None and running[0] != digest:
                raise HTTPException(status_code=409,
                                    detail="grade_exists_with_another_request")
            if running is not None and running[1].done():
                gradings.pop(eval_id)
                failure = running[1].exception()
                if failure is not None:
                    raise HTTPException(status_code=500, detail=f"grading failed: {failure}")
                return done(running[1].result())
            if running is None:
                stored = await deliveries.get_json(
                    f"{grading.evaluation_prefix(eval_id)}/manifest.json")
                if stored is not None:
                    return done(stored)
                try:
                    # Refusals the caller can act on are answered now, not polled for.
                    sets = await grading.load_sets(body.set_ids, body.problems_per_set,
                                                   body.samples_per_set, subnet=eval_store)
                    # A job on reference sets (SWE, TMax) is graded by its grader: its grades, never re-run here.
                    grading.require_gradable(sets, pregraded=body.source == "job" and any(
                        card.get("interaction") in REFERENCE_INTERACTIONS for card, _ in sets.values()))
                    grading.require_sandboxes(sets, require_sandbox)
                except grading.SetUnknown as exc:
                    raise HTTPException(status_code=404, detail="set_unknown") from exc
                except grading.GradeRequestError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
                except grading.SandboxUnavailable as exc:
                    raise HTTPException(status_code=503,
                                        detail="code_sandbox_unavailable") from exc
                provenance = ({} if body.provenance is None
                              else body.provenance.model_dump(exclude_none=True))
                job_rows = None
                if body.source == "job":
                    job_rows, provenance = await job_grading_source(body)
                    from reliquary.customer_env.prefetch import prefetched

                    job_rows = prefetched(job_rows, sets, thinking=bool(provenance.get("thinking")))
                if service_contract is not None:
                    from reliquary.services.mapping import validate_grading_context
                    try:
                        validate_grading_context(service_contract, sets, provenance)
                    except ValueError as exc:
                        raise HTTPException(status_code=422, detail=str(exc)) from exc
                extra = {} if grade_scorer is None else {"scorer_for": grade_scorer}
                if evaluation_sessions is not None:
                    extra["verify_signed"] = evaluation_sessions.verify_result
                gradings[eval_id] = (digest, asyncio.ensure_future(grading.grade_evaluation(
                    eval_id=eval_id, set_ids=body.set_ids, completion_keys=keys,
                    problems_per_set=body.problems_per_set,
                    samples_per_set=body.samples_per_set, job_rows=job_rows,
                    provenance=provenance, platform=deliveries,
                    subnet=eval_store, open_environment=open_environment,
                    require_sandbox=require_sandbox, work_dir=work_dir, clock=clock,
                    **({"service_contract": service_contract} if service_contract is not None else {}),
                    **extra)))
        response.status_code = 202
        return {"state": "running", "eval_id": eval_id}

    GRADED_FILES = ("report.json", "manifest.json", "graded.parquet", "mapping.jsonl", "mapping-manifest.json")

    @router.get("/evaluations/{eval_id}/files/{name}")
    async def evaluation_file(eval_id: str, name: str) -> Response:
        """A graded evaluation's file, as the grading wrote it to the deliveries bucket."""
        import tempfile
        from pathlib import Path

        from reliquary.corpus.delivery import validated_delivery_id
        from reliquary.eval.grading import evaluation_prefix

        in_scope(eval_id)
        try:
            validated_delivery_id(eval_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if name not in GRADED_FILES:
            raise HTTPException(status_code=422, detail=f"a graded evaluation's files are "
                                                        f"{list(GRADED_FILES)}")
        if deliveries is None or not getattr(deliveries, "evaluation_supported", True):
            raise HTTPException(status_code=503, detail="deliveries_not_configured")
        with tempfile.TemporaryDirectory() as scratch:
            local = Path(scratch) / name
            if not await deliveries.get_file(f"{evaluation_prefix(eval_id)}/{name}", local):
                raise HTTPException(status_code=404, detail="evaluation_file_unknown")
            content = local.read_bytes()
        media = "application/json" if name.endswith(".json") else "application/octet-stream"
        return Response(content=content, media_type=media)

    @asynccontextmanager
    async def lifespan(app):
        from reliquary.admin.cap_sizing import sizing_enabled

        if evaluation_sessions is not None:
            await evaluation_sessions.start()
        resizing = asyncio.create_task(resize_forever()) if sizing_enabled() else None
        # Inert until a base plan is written (PUT /admin/v1/base/plan).
        supplying = (asyncio.create_task(base_supply_forever())
                     if os.environ.get(BASE_SUPPLY_ENV, "1") != "0" else None)
        try:
            yield
        finally:
            if resizing is not None:
                resizing.cancel()
            if supplying is not None:
                supplying.cancel()
            if evaluation_sessions is not None:
                await evaluation_sessions.stop()

    app = FastAPI(lifespan=lifespan)
    app.include_router(router)
    app.include_router(executor_router)
    app.state.exports = exports
    app.state.gradings = gradings
    app.state.task_prefix = task_prefix
    app.state.resize_order_caps = resize_order_caps
    app.state.base_supply_once = base_supply_once
    app.add_middleware(BodyLimit, limit=MAX_BODY_BYTES)
    return app


class BodyLimit:
    """Refuse a body over ``limit`` before any of it is read or parsed (pure
    ASGI: FastAPI parses JSON bodies before the signature dependency runs)."""

    def __init__(self, app, limit: int) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            length = headers.get(b"content-length")
            refusal = None
            if length is None and headers.get(b"transfer-encoding"):
                refusal = (411, b'{"detail":"length_required"}')
            elif length is not None and (not length.isdigit() or int(length) > self.limit):
                refusal = (413, b'{"detail":"body_too_large"}')
            if refusal is not None:
                await send({"type": "http.response.start", "status": refusal[0],
                            "headers": [(b"content-type", b"application/json")]})
                await send({"type": "http.response.body", "body": refusal[1]})
                return
        await self.app(scope, receive, send)


from reliquary.validator.corpus_audit_remote import token_sha256  # noqa: E402


__all__ = [
    "CreateJob",
    "GradeEvaluation",
    "RequestQualification",
    "Provenance",
    "QualifiedModel",
    "THINKING_RENDERERS",
    "cap_limits",
    "create_admin_app",
    "token_sha256",
]
