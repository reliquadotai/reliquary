"""Training orders: an async RL task created from the admin API (docs/design/2026-11-16-env-catalog.md, phase 3).

A training order names a generation profile (the base model, its sampling and its envs), the envs it trains on and
their shares, the trainer's batch, its limits and a price ceiling. The admin service turns it into an async RL task
priced by the RL auction (docs/design/2026-11-16-rl-auction.md): one market per env, leases kept ``lag_target``
checkpoints ahead of the trainer.

Off unless ``RELIQUARY_TRAINING_ORDERS=on``: the routes are not served, and a request answers 404. An optional
operator-run local supervisor starts and drains a controller/trainer pair on explicitly allocated resources.
The signed capabilities route still refuses paid admission pending real runtime qualification; a declaration
or registry retirement proves neither runtime execution nor final usage nor a delivered checkpoint.

The task is an ``rl-discovered-price`` async task, not a ``service-rl`` one: the async controller reads its
``env_split`` and ``rl_*`` params, and nothing async consumes a service contract yet.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TRAINING_ORDERS_ENV = "RELIQUARY_TRAINING_ORDERS"
# The task ids a training order may create, after the admin task prefix (``order-train-...``).
TRAINING_ID_INFIX = "train-"
# An RL task's cap is at least its incentive floor (``min_incentive_share``, 0.05 by default).
DEFAULT_TRAINING_CAP = 0.05
DEFAULT_BATCH_GROUPS = 64
MAX_BATCH_GROUPS = 4096
MAX_ENVIRONMENTS = 16
# What an order's period plan assumes before the trainer reports its speed (``rl_async_params``).
DEFAULT_PLANNED_TOKENS_PER_PERIOD = 2e8
# The limits the order carries: the RL auction leases nothing once one is reached (``rl_auction.RlAuctions.stopped``).
TRAINING_PARAM = "training_order"
BILLING_BASIS = "matched_token_ceiling_and_trainer_time_v1"
# "1": the deployment confirms every permit validator and registry reader runs a registry that accepts an RL
# auction on the collector rail (``task_registry._validate_payout_rail``). Without it no training order is
# declared on the rail: an older reader refuses the whole registry, and its weight setter abstains.
RL_COLLECTOR_RAIL_ENV = "RELIQUARY_ADMIN_FLEET_KNOWS_RL_COLLECTOR_RAIL"
# JSON {catalog env: RL episode block}: what a managed order on a native agentic env plays (an operator-reviewed
# ``bridged_episode describe`` block; the order sets its turns and per-turn cap). Unset: none is offered.
EPISODE_TEMPLATES_ENV = "RELIQUARY_LORA_EPISODE_TEMPLATES"
# The trainer backend this deployment's training orders run on (pods: Miles). Miles trains no image rollout yet
# (``trainer.miles_datums``), so an image env is refused on it at the order.
RL_ORDER_TRAINER_BACKEND_ENV = "RELIQUARY_RL_ORDER_TRAINER_BACKEND"
DEFAULT_RL_ORDER_TRAINER_BACKEND = "miles"
# An env server version's frozen tasks, read at the order (its images decide its harness and backend): at most a
# catalog version's episode files (envhub ``MAX_EPISODE_FILES_BYTES``), within a bounded wait.
MAX_VERSION_TASKS_BYTES = 128 * 1024 * 1024
VERSION_TASKS_TIMEOUT_S = 120.0


def rl_collector_rail_acknowledged(env: Mapping[str, str] | None = None) -> bool:
    """Both acknowledgements: the corpus rail's (every weight setter skips the rail, ``admin.service``) and RL's
    (every registry reader accepts an RL auction on it). The RL one adds to the corpus one, never replaces it."""
    from reliquary.admin.service import COLLECTOR_RAIL_ENV

    env = os.environ if env is None else env
    return all(env.get(name, "").strip() == "1" for name in (COLLECTOR_RAIL_ENV, RL_COLLECTOR_RAIL_ENV))


def training_capabilities(env: Mapping[str, str] | None = None) -> dict:
    """Declaration is available; it does not establish a managed, billable training service. ``collector_rail``:
    an order may ask ``payout_rail: collector``."""
    return {"schema": "reliquary/training-capabilities/v1", "task_declaration": True,
            "runtime_orchestration": False, "final_usage": False, "checkpoint_delivery": False,
            "paid_admission": False, "collector_rail": rl_collector_rail_acknowledged(env)}


def training_enabled(env: Mapping[str, str] | None = None) -> bool:
    """``RELIQUARY_TRAINING_ORDERS``: ``on`` serves the training routes, empty leaves them out; anything else
    is a configuration error."""
    chosen = (os.environ if env is None else env).get(TRAINING_ORDERS_ENV, "").strip()
    if chosen not in ("", "on"):
        raise ValueError(f"{TRAINING_ORDERS_ENV} must be 'on' or empty, got {chosen!r}")
    return chosen == "on"


class TrainingEnvironment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=300)
    share_bps: int = Field(ge=1, le=10000)
    # A customer env's settings, carried in the task's contract (a profile env keeps the profile's).
    max_new_tokens: int | None = Field(default=None, ge=16, le=131072)
    thinking: bool | None = None
    # An agentic version's episodes: the turns one may take (its max_new_tokens is then the per-turn cap).
    max_turns: int | None = Field(default=None, ge=1, le=512)


class TrainingLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_steps: int = Field(ge=1, le=100_000)
    deadline_seconds: int = Field(ge=600, le=60 * 86400)
    max_tokens: int | None = Field(default=None, ge=1)


class CreateTraining(BaseModel):
    model_config = ConfigDict(extra="forbid")
    training_id: str = Field(min_length=1, max_length=96, pattern=r"^[a-z0-9][a-z0-9-]*$")
    profile_id: str = Field(min_length=1, max_length=128)
    environments: list[TrainingEnvironment] = Field(min_length=1, max_length=MAX_ENVIRONMENTS)
    limits: TrainingLimits
    max_price_usd_per_mtoken: float = Field(gt=0, le=1000)
    batch_groups: int = Field(default=DEFAULT_BATCH_GROUPS, ge=1, le=MAX_BATCH_GROUPS)
    lag_target: int = Field(default=2, ge=1, le=16)
    cap: float | None = Field(default=None, gt=0, le=1)
    quote_id: str | None = Field(default=None, min_length=1, max_length=80, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9-]*$")
    quote_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    billing_basis: Literal["matched_token_ceiling_and_trainer_time_v1"] | None = None
    # The platform account ordering it: required to name its own customer envs.
    account: str | None = Field(default=None, min_length=1, max_length=128)
    # Optional private telemetry identity; the platform supplies both together.
    order_id: str | None = Field(default=None, min_length=1, max_length=128)
    wandb: dict[str, str] | None = None
    # Paid by the collector at J+2 instead of the weights (``task_registry.PAYOUT_RAIL_PARAM``); absent: the weights.
    payout_rail: Literal["collector"] | None = None

    @model_validator(mode="after")
    def _shares(self) -> CreateTraining:
        names = [e.name for e in self.environments]
        if len(set(names)) != len(names):
            raise ValueError("an environment is named twice")
        if sum(e.share_bps for e in self.environments) != 10000:
            raise ValueError("environment shares must sum to 10000 bps")
        bound = (self.quote_id, self.quote_sha256, self.billing_basis)
        if any(value is not None for value in bound) and any(value is None for value in bound):
            raise ValueError("quote_id, quote_sha256 and billing_basis must be supplied together")
        if (self.order_id is None) != (self.wandb is None):
            raise ValueError("private training telemetry requires both order_id and wandb")
        return self


def native_names(body: CreateTraining, native=None) -> CreateTraining:
    """The order with each native version (``customer:reliquary/...``, the env hub's reference to a catalog env)
    named by its catalog env name: ``native(name)`` gives it, None for any other env. The task is then the one the
    env's own name declares (contract, profile, order digest). ValueError when a native version cannot train."""
    from reliquary.customer_env import is_customer_env

    if native is None:
        return body
    names = [(native(e.name) if is_customer_env(e.name) else None) or e.name for e in body.environments]
    if names == [e.name for e in body.environments]:
        return body
    document = body.model_dump()
    for env, name in zip(document["environments"], names):
        env["name"] = name
    return CreateTraining(**document)


def training_refusal(body: CreateTraining, *, customer_env=None) -> str | None:
    """Why the order cannot train (None: it can): a profile that is not an async RL one, an env outside it, or
    an env without live RL rows in the catalog. A customer env (``customer:...``) is outside every profile: it
    trains when ``customer_env(name, account)`` finds it qualified for RL and the order's own or public, and
    the order gives its ``max_new_tokens``."""
    from reliquary.customer_env import is_customer_env
    from reliquary.env_catalog import entry as catalog_entry
    from reliquary.protocol.profiles import DRAW_GUMBEL_MAX, PROFILES

    profile = PROFILES.get(body.profile_id)
    if profile is None:
        return f"unknown profile {body.profile_id!r}"
    if profile.sampling.draw != DRAW_GUMBEL_MAX:
        return f"profile {body.profile_id!r} is not drawn by Gumbel-max: async RL cannot audit it"
    for env in body.environments:
        if is_customer_env(env.name):
            if body.account is None:
                return f"environment {env.name!r} is a customer env: the order names its account"
            if env.max_new_tokens is None:
                return f"customer env {env.name!r} needs max_new_tokens"
            if customer_env is None:
                return "customer envs are unavailable on this admin"
            try:
                customer_env(env.name, body.account)
            except ValueError as exc:
                return f"customer env {env.name!r}: {exc}"
            continue
        if env.max_new_tokens is not None or env.thinking is not None:
            return f"environment {env.name!r} keeps its profile's settings: only a customer env sets them"
        if env.name not in profile.environments:
            return f"environment {env.name!r} is not in profile {body.profile_id!r}"
        catalog = catalog_entry(env.name)
        if catalog is None or not any(r.live for r in catalog.rows_of("rl")):
            return f"environment {env.name!r} has no live RL rows in the catalog"
    return None


def trainable_environments() -> tuple[str, ...]:
    """Every env some training order may name (``training_refusal`` lets it through): an env of a Gumbel-max
    profile with live RL rows in the catalog. A controller loads each env its order gives a share, so the host
    running the controllers carries every one of them (its image's build checks it:
    ``python -m reliquary.validator.order_control_check``)."""
    from reliquary.env_catalog import entry as catalog_entry
    from reliquary.protocol.profiles import DRAW_GUMBEL_MAX, PROFILES

    names = {name for profile in PROFILES.values() if profile.sampling.draw == DRAW_GUMBEL_MAX
             for name in profile.environments}
    return tuple(sorted(name for name in names
                        if (env := catalog_entry(name)) is not None and any(r.live for r in env.rows_of("rl"))))


def order_digest(body: CreateTraining) -> str:
    """The order as the platform sent it: a replay under the same id must carry the same order."""
    from reliquary.protocol.release_contract import canonical_sha256

    document = body.model_dump(mode="json")
    for key in ("quote_id", "quote_sha256", "billing_basis", "account", "order_id", "wandb", "payout_rail"):
        if document[key] is None:
            document.pop(key)  # Existing declarations retain their original replay digest.
    for env in document["environments"]:
        for key in ("max_new_tokens", "thinking", "max_turns"):
            if env[key] is None:
                env.pop(key)
    return canonical_sha256(document)


def training_task_id(body: CreateTraining, task_prefix: str) -> str:
    return f"{task_prefix}{TRAINING_ID_INFIX}{body.training_id}"


def customer_contract_entry(body: CreateTraining, *, task_id: str, cap: float, split: Mapping[str, float],
                            model_architecture: str | None):
    """The entry of a training naming customer envs: it CARRIES its contract, the profile's with each customer
    env's settings added, so its controller and trainer run the customer envs as profile envs (every per-env read
    of the validator side follows), and its leases carry them to the miners. The contract keeps the template's
    profile id: every check that compares profile ids holds; its digest is what differs."""
    from dataclasses import replace

    from reliquary.cli.main import build_contract_task_entry
    from reliquary.environment.abi import canonical_sha256
    from reliquary.protocol.profiles import PROFILES

    if not model_architecture:
        raise ValueError("a training with customer envs needs its model's architecture")
    profile = PROFILES[body.profile_id]
    entry = build_contract_task_entry(task_id=task_id, from_profile=body.profile_id, model_id=profile.model_id,
                                      model_revision=profile.model_revision, model_architecture=model_architecture,
                                      environments=None, cap=cap, overrides={})
    contract = dict(entry.contract)
    contract["profile_id"] = profile.profile_id
    environments = dict(contract["environments"])
    for env in body.environments:
        if env.name in profile.environments:
            continue
        environments[env.name] = {"max_new_tokens": int(env.max_new_tokens), "answer_format": None, "bft": None,
                                  "thinking": bool(env.thinking) if env.thinking is not None else True}
    contract["environments"] = environments
    return replace(entry, profile_id=profile.profile_id, contract=contract,
                   profile_sha256=canonical_sha256(contract), env_split=dict(split))


# "1": the managed loop's gateways run a Miles build that trains on images (``--tinker-vision``) and the miners'
# engines read them. Unset: a managed order on an image env is refused.
LORA_IMAGE_ORDERS_ENV = "RELIQUARY_LORA_IMAGE_ORDERS"


def managed_image_refusal(model: str, env: Mapping[str, str] | None = None) -> str | None:
    """Why a managed LoRA order on ``model`` cannot train on an image env, or None: its harness family reads images,
    its LoRA spec names a vision provider, and the deployment turned image orders on."""
    from reliquary.models.registry import family_for_repo
    from reliquary_harness.families import family_for_model

    harness = family_for_model(model)
    if harness is None or not harness.vision:
        return f"image_env_needs_vision_model: this env shows images and {model} does not read them"
    family = family_for_repo(model)
    if family is None or family.lora is None or family.lora.vision_provider is None:
        return f"image_env_unsupported: the managed loop trains no images on {model}"
    if str((os.environ if env is None else env).get(LORA_IMAGE_ORDERS_ENV, "")).strip() != "1":
        return "image_env_unsupported: the managed loop does not train on images on this deployment"
    return None


def image_env_refusal(model: str, *, backend: str) -> str | None:
    """Why an RL order on ``model`` (its base model) cannot train on an image env, or None."""
    from reliquary_harness.families import family_for_model

    family = family_for_model(model)
    if family is None or not family.vision:
        return f"image_env_needs_vision_model: this env shows images and {model} does not read them"
    if backend == "miles":
        return "image_rl_needs_miles_vision: the Miles trainer does not train on images yet"
    return None


async def read_version_source(env_id: str, store):
    """A version's frozen tasks from the subnet bucket (``store``: ``get_bytes_capped`` or ``get_bytes``), checked
    against its id and parsed off the event loop. ValueError, a refusal, on any failure: missing, unreachable, slow,
    over ``MAX_VERSION_TASKS_BYTES`` or malformed."""
    import asyncio

    from reliquary.customer_env import parse_env_id
    from reliquary.customer_env.frozen import FrozenTaskSource
    from reliquary.customer_env.registry import subnet_key

    key = subnet_key(parse_env_id(env_id), "tasks.jsonl")
    capped = getattr(store, "get_bytes_capped", None)
    read = capped(key, MAX_VERSION_TASKS_BYTES + 1) if capped is not None else store.get_bytes(key)
    try:
        body = await asyncio.wait_for(read, VERSION_TASKS_TIMEOUT_S)
    except asyncio.TimeoutError:
        raise ValueError(f"customer_env_tasks_unavailable: {env_id}: the subnet bucket did not answer in "
                         f"{VERSION_TASKS_TIMEOUT_S:g}s") from None
    except Exception as exc:  # noqa: BLE001 - any read failure is a refusal, never a 500
        raise ValueError(f"customer_env_tasks_unavailable: {env_id}: the subnet bucket read failed "
                         f"({type(exc).__name__})") from exc
    if body is None:
        raise ValueError(f"customer_env_tasks_unavailable: {env_id}: its frozen tasks are not in the subnet bucket")
    if len(body) > MAX_VERSION_TASKS_BYTES:
        raise ValueError(f"customer_env_tasks_too_large: {env_id}: its frozen tasks exceed "
                         f"{MAX_VERSION_TASKS_BYTES} bytes")

    def parse():
        source = FrozenTaskSource(env_id, body)
        source.shows_images()  # every sampled prompt parses now, not in the entry
        source.native_unbuildable()  # every task's env spec builds here, off the event loop; the entry reuses it
        return source

    try:
        return await asyncio.to_thread(parse)
    except Exception as exc:  # noqa: BLE001 - malformed tasks are a refusal
        raise ValueError(f"customer_env_tasks_unreadable: {env_id}: {exc}") from exc


async def read_version_sources(body: CreateTraining, *, customer_env, store, model: str | None = None) -> dict[str, Any]:
    """The frozen tasks of each agentic version the order plays under native@1 on ``model`` (default: its
    profile's), read before its entry is built (the route awaits this; ``training_entry`` is sync):
    ``{env name: source}``. ValueError, a refusal, when one cannot be read."""
    from reliquary.customer_env import is_customer_env
    from reliquary.customer_env.frozen import NATIVE_FORMATS, native_enabled, native_family
    from reliquary.customer_env.rl_episodes import is_agentic

    sources: dict[str, Any] = {}
    if customer_env is None or body.account is None or not native_enabled():
        return sources                     # the legacy choice reads no task
    if model is None and getattr(body, "profile_id", None) is not None:
        from reliquary.protocol.profiles import PROFILES

        model = PROFILES[body.profile_id].model_id
    for env in body.environments:
        if not is_customer_env(env.name):
            continue
        record = customer_env(env.name, body.account)
        fmt = _format(record)
        if is_agentic(record) and (fmt in NATIVE_FORMATS or native_family(fmt, model) is not None):
            sources[env.name] = await read_version_source(env.name, store)
    return sources


def _format(record: Any) -> str:
    view = record if isinstance(record, Mapping) else record.view()
    return view.get("format") or "verifiers"


def _gateway_identity() -> str:
    """The identity the gateways' customer entry writes into record 0 (the env hub pins it on the admin)."""
    from reliquary.customer_env.hub import require

    return require().gateway_env_package()


def agentic_episode_block(name: str, record: Any, *, model: str, max_turns: int, max_tokens_per_turn: int,
                          customer_source=None, customer_identity=None,
                          image_refusal: Callable[[], str | None] | None = None) -> dict:
    """An agentic version's episode block (``rl_episodes.episode_block``) for an order on ``model``: native when
    the gateway builds an env spec for every task (``customer_source(name)``, read before); a version showing
    images refused by ``image_refusal()``. ValueError, a refusal, otherwise."""
    from reliquary.customer_env.frozen import (
        NATIVE_FORMATS, legacy_refusal, native_enabled, native_family, native_unbuildable,
    )
    from reliquary.customer_env.rl_episodes import episode_block

    native, fmt = False, _format(record)
    if (fmt in NATIVE_FORMATS and native_enabled()) or native_family(fmt, model) is not None:
        if customer_source is None:
            raise ValueError(f"customer_env_tasks_unavailable: {name}: its frozen tasks were not read for this order")
        try:
            source = customer_source(name)
            # Native only when the gateway builds an env spec for every task (the env hub's rule).
            why = native_unbuildable(source)
            native = why is None
            images = native and source.shows_images()
        except Exception as exc:  # noqa: BLE001 - unreadable tasks are a refusal
            raise ValueError(f"customer_env_tasks_unreadable: {name}: {exc}") from exc
        if not native and (refusal := legacy_refusal(model)) is not None:
            raise ValueError(f"{refusal}: {name}: {why}")
        if images and image_refusal is not None and (refusal := image_refusal()) is not None:
            raise ValueError(refusal)
    return episode_block(record, identity=(customer_identity or _gateway_identity)(), model=model,
                         max_turns=max_turns, max_tokens_per_turn=max_tokens_per_turn, native=native)


def training_entry(body: CreateTraining, *, task_prefix: str, price_params: Mapping[str, Any],
                   created_at: float, customer_env=None, model_architecture: str | None = None,
                   customer_identity=None, pricing: str | None = None, customer_source=None,
                   trainer_backend: str | None = None):
    """The registry entry of a training order (``price_params``: the ceiling in the task's alpha, as an order's,
    with the USD rate it was converted at; ``pricing``: ``auction`` when None, or ``contract``, which only the
    collector rail takes). An agentic version plays in the family of the order's base model, the profile's pinned
    model (a training order starts from it, never from a fine-tune); an env server's version whose prompts hold
    screenshots (``customer_source(env_id).shows_images()``, read by ``read_version_sources``) needs a vision family and a backend that trains on
    images (``trainer_backend``, default ``RELIQUARY_RL_ORDER_TRAINER_BACKEND``, else Miles). ValueError on an
    order the registry would refuse, before anything is declared."""
    from dataclasses import replace

    from reliquary.cli.main import build_task_entry, with_rl_async_params
    from reliquary.corpus.token_auction import PRICING_AUCTION, PRICING_CONTRACT, PRICING_PARAM
    from reliquary.validator.rl_async_service import BATCH_GROUPS_PARAM
    from reliquary.validator.rl_auction import LAG_TARGET_PARAM

    refusal = training_refusal(body, customer_env=customer_env)
    if refusal is not None:
        raise ValueError(refusal)
    pricing = PRICING_AUCTION if pricing is None else pricing
    if pricing not in (PRICING_AUCTION, PRICING_CONTRACT):
        raise ValueError(f"a training order is priced by {PRICING_AUCTION} or {PRICING_CONTRACT}, not {pricing!r}")
    if pricing == PRICING_CONTRACT and body.payout_rail is None:
        raise ValueError("a training order priced by contract goes on the collector rail: its debts are taken from "
                         "its J+2 pay")
    from reliquary.customer_env.rl_episodes import is_agentic, version_alias
    from reliquary.protocol.profiles import PROFILES

    shares = {e.name: e.share_bps / 10000 for e in body.environments}
    profile = PROFILES[body.profile_id]
    customer = [e for e in body.environments if e.name not in profile.environments]
    # An agentic version trains as an episode env of the task (its frozen tasks on the gateways), under an alias;
    # a single-turn one as a profile env its contract carries.
    agentic, episode_envs = {}, {}
    model = profile.model_id
    backend = trainer_backend or (os.environ.get(RL_ORDER_TRAINER_BACKEND_ENV, "").strip()
                                  or DEFAULT_RL_ORDER_TRAINER_BACKEND)
    for env in customer:
        record = customer_env(env.name, body.account)
        if is_agentic(record):
            if env.max_turns is None:
                raise ValueError(f"customer env {env.name!r} is agentic: the order gives its max_turns")
            alias = version_alias(env.name)
            agentic[env.name] = alias
            episode_envs[alias] = agentic_episode_block(
                env.name, record, model=model, max_turns=env.max_turns, max_tokens_per_turn=env.max_new_tokens,
                customer_source=customer_source, customer_identity=customer_identity,
                image_refusal=lambda: image_env_refusal(model, backend=backend))
    single = [e for e in customer if e.name not in agentic]
    split = {name: shares.get(name, 0.0) for name in (*profile.environments, *(e.name for e in single))}
    split.update({alias: shares[name] for name, alias in agentic.items()})
    cap = DEFAULT_TRAINING_CAP if body.cap is None else float(body.cap)
    if single:
        trimmed = body.model_copy(update={"environments": [e for e in body.environments if e.name not in agentic]})
        entry = customer_contract_entry(trimmed, task_id=training_task_id(body, task_prefix), cap=cap, split=split,
                                        model_architecture=model_architecture)
    else:
        entry = build_task_entry(task_id=training_task_id(body, task_prefix), profile_id=body.profile_id, cap=cap,
                                 overrides={}, env_split=split, episode_envs=tuple(episode_envs))
    entry = with_rl_async_params(entry, planned_tokens_per_period=DEFAULT_PLANNED_TOKENS_PER_PERIOD,
                                 episode_envs=episode_envs or None)
    from reliquary.validator.corpus_periods import MAX_PRICE_ALPHA_USD_PARAM

    if price_params.get(MAX_PRICE_ALPHA_USD_PARAM) is None:
        raise ValueError("the order's price was not converted from USD")
    # The alpha/USD rate its ceiling was converted at: the bill converts the miners' alpha back at it.
    order = {"training_id": body.training_id, "order_sha256": order_digest(body), "max_steps": body.limits.max_steps,
             "deadline_at": float(created_at) + body.limits.deadline_seconds,
             "max_price_usd_per_mtoken": float(body.max_price_usd_per_mtoken),
             "usd_per_alpha": float(price_params[MAX_PRICE_ALPHA_USD_PARAM])}
    if body.limits.max_tokens is not None:
        order["max_tokens"] = body.limits.max_tokens
    if body.quote_id is not None:
        order.update(quote_id=body.quote_id, quote_sha256=body.quote_sha256, billing_basis=body.billing_basis)
    if body.order_id is not None:
        from reliquary.shared.private_training_wandb import validate_private_wandb_binding

        binding = validate_private_wandb_binding(body.order_id, entry.task_id, body.wandb)
        order.update(order_id=body.order_id, wandb=binding)
    rail = {}
    if body.payout_rail is not None:
        from reliquary.shared.task_registry import PAYOUT_RAIL_FROM_PARAM, PAYOUT_RAIL_PARAM
        from reliquary.validator.corpus_periods import period_of

        # The store moves the first period to the one of its write (``task_registry_store._create``).
        rail = {PAYOUT_RAIL_PARAM: body.payout_rail, PAYOUT_RAIL_FROM_PARAM: period_of(float(created_at))}
    return replace(entry, params={**entry.params, **price_params, PRICING_PARAM: pricing,
                                  LAG_TARGET_PARAM: body.lag_target, BATCH_GROUPS_PARAM: body.batch_groups,
                                  TRAINING_PARAM: order, **rail})


LORA_LOOP_LIMIT_ENV = "RELIQUARY_LORA_LOOP_LIMIT"
DEFAULT_LORA_LOOP_LIMIT = 4
# A runner status older than this: the loop runner is taken as down.
LORA_RUNNER_STALE_S = 120.0


def lora_loop_limit(env: Mapping[str, str] | None = None) -> int:
    """``RELIQUARY_LORA_LOOP_LIMIT``: how many managed orders may run at once (default 4)."""
    raw = (os.environ if env is None else env).get(LORA_LOOP_LIMIT_ENV, "").strip()
    return DEFAULT_LORA_LOOP_LIMIT if not raw else int(raw)


class LoraTraining(BaseModel):
    """A managed order's training config: every field required, the platform resolves the defaults."""
    model_config = ConfigDict(extra="forbid")
    group_size: int = Field(ge=2, le=64)
    groups_per_batch: int = Field(ge=1, le=256)
    learning_rate: float = Field(ge=1e-7, le=1e-3)
    lora_rank: int = Field(ge=1, le=256)          # and at most the family's max_lora_rank (``lora_mix_check``)
    max_completion_tokens: int = Field(ge=16, le=131072)
    temperature: float = Field(ge=0.1, le=2.0)


def _check_mix(environments: list[TrainingEnvironment]) -> None:
    names = [e.name for e in environments]
    if len(set(names)) != len(names):
        raise ValueError("an environment is named twice")
    if sum(e.share_bps for e in environments) != 10000:
        raise ValueError("environment shares must sum to 10000 bps")


class CreateLora(BaseModel):
    """A LoRA RL order: Tinker API access to a LoRA gateway on ``model``@``model_revision`` (a base the gateway
    serves, ``tinker_market.task.TINKER_BASE_MODELS``), its samples drawn by the miners of the order's market, paid
    as a training order's (price ceiling, rail). With ``environments``, ``training`` and ``gateway_url`` it is a
    managed order: our loop trains on that mix through the gateway; without them the customer brings the loop."""
    model_config = ConfigDict(extra="forbid")
    training_id: str = Field(min_length=1, max_length=96, pattern=r"^[a-z0-9][a-z0-9-]*$")
    model: str = Field(min_length=1, max_length=256)
    model_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    deadline_seconds: int = Field(ge=600, le=60 * 86400)
    max_tokens: int | None = Field(default=None, ge=1)
    max_price_usd_per_mtoken: float = Field(gt=0, le=1000)
    max_lora_rank: int = Field(default=32, ge=1, le=256)
    cap: float | None = Field(default=None, gt=0, le=1)
    account: str | None = Field(default=None, min_length=1, max_length=128)
    order_id: str | None = Field(default=None, min_length=1, max_length=128)
    payout_rail: Literal["collector"] | None = None
    environments: list[TrainingEnvironment] | None = Field(default=None, min_length=1, max_length=MAX_ENVIRONMENTS)
    training: LoraTraining | None = None
    gateway_url: str | None = Field(default=None, max_length=512, pattern=r"^https://[^\s]+$")

    @model_validator(mode="after")
    def _managed(self) -> CreateLora:
        managed = (self.environments, self.training, self.gateway_url)
        if all(value is None for value in managed):
            return self
        if any(value is None for value in managed):
            raise ValueError("environments, training and gateway_url must be supplied together")
        _check_mix(self.environments)
        if self.training.lora_rank != self.max_lora_rank:
            raise ValueError("training.lora_rank must equal max_lora_rank")
        return self

    @property
    def managed(self) -> bool:
        return self.environments is not None


class LoraCheck(BaseModel):
    """``POST /training/lora/check``: would a managed order on this mix run now."""
    model_config = ConfigDict(extra="forbid")
    model: str = Field(min_length=1, max_length=256)
    environments: list[TrainingEnvironment] = Field(min_length=1, max_length=MAX_ENVIRONMENTS)
    training: LoraTraining | None = None
    account: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def _mix(self) -> LoraCheck:
        _check_mix(self.environments)
        return self


class LoraMixRefused(ValueError):
    """Why a managed mix cannot run: ``code`` is what the platform passes on (``loop_runner_unavailable`` is a
    503, every other code a 422)."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(f"{code}: {message}" if message else code)
        self.code, self.message = code, message


def _native_settings(name: str) -> tuple[int, bool] | None:
    """A native env's ``max_new_tokens`` and thinking: the last Gumbel-max profile (by id) listing it."""
    from reliquary.protocol.profiles import DRAW_GUMBEL_MAX, PROFILES

    listing = [pid for pid in sorted(PROFILES)
               if PROFILES[pid].sampling.draw == DRAW_GUMBEL_MAX and name in PROFILES[pid].environments]
    if not listing:
        return None
    env = PROFILES[listing[-1]].environments[name]
    return int(env.max_new_tokens), env.thinking is not False


def native_episode_template(name: str) -> dict | None:
    """Catalog env ``name``'s RL episode block from the operator's file (``EPISODE_TEMPLATES_ENV``), or None."""
    import json

    path = os.environ.get(EPISODE_TEMPLATES_ENV)
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        templates = json.load(f)
    template = templates.get(name) if isinstance(templates, dict) else None
    return template if isinstance(template, dict) else None


def native_agentic_block(name: str, template: Mapping[str, Any], *, max_turns: int, max_tokens_per_turn: int) -> dict:
    """A native agentic env's block for an order: the template with the order's turns and per-turn cap, checked
    with the RL path's rules (catalog RL rows only). ValueError otherwise."""
    import copy

    from reliquary.agentic.blocks import episode_env_alias, validate_episode_block

    block = copy.deepcopy(dict(template))
    episode = block.get("episode")
    if not isinstance(episode, dict):
        raise ValueError(f"{name}: its episode template has no episode")
    episode.update(max_turns=int(max_turns), max_tokens_per_turn=int(max_tokens_per_turn))
    return validate_episode_block(episode_env_alias(name), block)


def episode_token_limit(family, episode: Mapping[str, Any], environ: Mapping[str, str] | None = None) -> int:
    """The tokens one episode of a managed loop can hold, prompt, turns and tool outputs together: the block's
    ``max_episode_tokens`` bounded by the loop's context (``agentic_rl.loop_context``: the base's and the family's
    LoRA gateway's), as the loop itself bounds it. A turn longer than this ends on context length."""
    import os

    from reliquary.lora_rl.agentic_rl import loop_context

    context = loop_context(family, os.environ if environ is None else environ)
    limit = int(episode["max_episode_tokens"])
    return limit if context is None else min(limit, int(context))


def lora_mix_check(model: str, environments, training: LoraTraining | None, *, account: str | None,
                   customer_env, runner: Mapping[str, Any] | None, running: int, limit: int,
                   now: float | None = None, customer_source=None, customer_identity=None,
                   registry: Mapping[str, Any] | None = None,
                   episode_template: Callable[[str], Mapping[str, Any] | None] | None = None) -> dict:
    """The mix a managed order on ``model`` trains: each env's share, completion length (a native env's profile
    length, a customer env's own; both at most ``training.max_completion_tokens``) and thinking (absent: on), the
    one renderer they agree on, and the loop queue. ``runner``: the loop runner's status
    (``lora_rl.status.read_runner_status``). An agentic customer version (its ``max_turns`` given; its length is
    then the per-turn cap) also carries ``max_turns`` and its ``episode`` block (``agentic_episode_block``;
    ``customer_source(name)``: its frozen tasks, read before). The env registry is mandatory: ``registry`` (default
    the served catalog, ``native_versions.served_document``) unreadable is ``registry_unavailable``, a catalog env it
    does not serve ``environment_not_in_registry``; a served one trains as its native version (the row's
    ``version``). A native agentic one (SWE, TMax) plays ``episode_template(name)`` (default
    ``native_episode_template``) with the order's turns. LoraMixRefused when the mix cannot run."""
    import time

    from reliquary.customer_env import is_customer_env
    from reliquary.customer_env.rl_episodes import is_agentic
    from reliquary.environment import native_versions
    from reliquary.environment.registry import find_environment_spec
    from reliquary.models.registry import family_for_repo

    family = family_for_repo(model)
    if family is None or family.lora is None or family.tasks["rl_lora"] == "closed":
        raise LoraMixRefused("model_not_served_by_lora", f"{model!r} is not open for LoRA RL")
    if training is not None and training.lora_rank > family.lora.max_lora_rank:
        raise LoraMixRefused("lora_rank_out_of_bounds",
                             f"lora_rank {training.lora_rank} > {family.lora.max_lora_rank} for {model!r}")
    now = time.time() if now is None else float(now)
    if runner is None or now - float(runner.get("written_at", 0.0)) > LORA_RUNNER_STALE_S:
        raise LoraMixRefused("loop_runner_unavailable", "the loop runner has not reported recently")
    if runner.get("available") is False:
        raise LoraMixRefused("loop_runner_unavailable", f"the loop runner cannot run loops: {runner.get('reason')}")
    if registry is None:
        try:
            registry = native_versions.served_document()
        except native_versions.RegistryUnavailable as exc:
            raise LoraMixRefused("registry_unavailable", str(exc)) from exc
    cap = None if training is None else training.max_completion_tokens
    episode_template = native_episode_template if episode_template is None else episode_template
    trainable = set(trainable_environments())
    resolved = []
    for env in environments:
        episode = served = None
        images = False
        if not is_customer_env(env.name):
            served = native_versions.registry_entry(env.name, registry)
            if served is None:
                raise LoraMixRefused("environment_not_in_registry",
                                     f"the env registry serves no version of {env.name!r}")
        if is_customer_env(env.name):
            if account is None or customer_env is None or env.max_new_tokens is None:
                raise LoraMixRefused("environment_not_trainable",
                                     f"customer env {env.name!r} needs the order's account and its max_new_tokens")
            try:
                record = customer_env(env.name, account)
            except ValueError as exc:
                raise LoraMixRefused("environment_not_trainable", f"customer env {env.name!r}: {exc}") from exc
            length, thinking = int(env.max_new_tokens), env.thinking is not False
            if is_agentic(record):
                if env.max_turns is None:
                    raise LoraMixRefused("environment_not_trainable",
                                         f"customer env {env.name!r} is agentic: the order gives its max_turns")
                if not family.renderer:
                    raise LoraMixRefused("model_no_turn_renderer",
                                         f"{model!r} has no turn renderer: agentic envs cannot play on it")
                if runner.get("sandbox") is not True:
                    raise LoraMixRefused("environment_sandbox_unavailable",
                                         f"customer env {env.name!r} plays in sandboxes the loop host cannot open")
                shown: list[bool] = []

                def image_refusal() -> str | None:
                    shown.append(True)
                    return managed_image_refusal(model)

                try:
                    episode = agentic_episode_block(
                        env.name, record, model=model, max_turns=env.max_turns,
                        max_tokens_per_turn=length if cap is None else min(length, cap),
                        customer_source=customer_source, customer_identity=customer_identity,
                        image_refusal=image_refusal)
                except ValueError as exc:
                    raise LoraMixRefused("environment_not_trainable", str(exc)[:500]) from exc
                images = bool(shown)
            elif env.max_turns is not None:
                raise LoraMixRefused("environment_not_single_turn",
                                     f"customer env {env.name!r} is single-turn: it takes no max_turns")
        elif served.get("kind") == "episode":
            if env.max_turns is None:
                raise LoraMixRefused("environment_not_single_turn",
                                     f"environment {env.name!r} is agentic: the order gives its max_turns")
            try:
                template = episode_template(env.name)
            except (OSError, ValueError) as exc:     # the operator's file unreadable: refused, never a 500
                raise LoraMixRefused("environment_not_trainable", f"{env.name!r}: no readable RL episode template "
                                     f"({type(exc).__name__})") from exc
            if template is None:
                raise LoraMixRefused("environment_not_trainable", f"environment {env.name!r} has no RL episode "
                                     "template on this admin")
            if not family.renderer:
                raise LoraMixRefused("model_no_turn_renderer",
                                     f"{model!r} has no turn renderer: agentic envs cannot play on it")
            if runner.get("sandbox") is not True:
                raise LoraMixRefused("environment_sandbox_unavailable",
                                     f"environment {env.name!r} plays in sandboxes the loop host cannot open")
            thinking = env.thinking is not False
            try:
                length = int(env.max_new_tokens or template["episode"]["max_tokens_per_turn"])
                episode = native_agentic_block(env.name, template, max_turns=env.max_turns,
                                               max_tokens_per_turn=length if cap is None else min(length, cap))
            except (ValueError, KeyError, TypeError) as exc:
                raise LoraMixRefused("environment_not_trainable", f"{env.name!r}: {exc}"[:500]) from exc
            from reliquary.agentic.renderers import turn_renderer_refusal

            # The template's harness renders the base's turns (a bash one: Qwen3.8's template), or it is refused.
            if (refusal := turn_renderer_refusal(model, episode["episode"].get("harness"))) is not None:
                raise LoraMixRefused("model_no_turn_renderer", f"environment {env.name!r}: {refusal}"[:500])
        elif env.max_turns is not None:
            if served.get("kind") == "suite":
                raise LoraMixRefused("environment_not_trainable",
                                     f"environment {env.name!r} is a suite: suites do not play on the managed loop")
            raise LoraMixRefused("environment_not_single_turn", f"{env.name!r}: a managed order takes no max_turns")
        else:
            if env.max_new_tokens is not None or env.thinking is not None:
                raise LoraMixRefused("environment_not_trainable",
                                     f"environment {env.name!r} keeps its profile's settings")
            if served.get("kind") != "single_turn":
                raise LoraMixRefused("environment_not_single_turn",
                                     f"environment {env.name!r} is {served.get('kind')}")
            settings = _native_settings(env.name)
            if env.name not in trainable or settings is None:
                raise LoraMixRefused("environment_not_trainable", f"environment {env.name!r} cannot train")
            spec = find_environment_spec(env.name)
            if (spec is not None and spec.admission_resource_class == "sandbox"
                    and runner.get("grader_socket") is not True):
                raise LoraMixRefused("environment_grader_unavailable",
                                     f"environment {env.name!r} needs the grader socket on the loop host")
            length, thinking = settings
        row = {"name": env.name, "share_bps": env.share_bps,
               "max_new_tokens": length if cap is None else min(length, cap), "thinking": thinking}
        if episode is not None:
            row.update(max_turns=int(env.max_turns), episode=episode,
                       max_episode_tokens=episode_token_limit(family, episode["episode"]))
        if images:
            row["images"] = True
        if served is not None:
            row["version"] = str(served["version"])
        resolved.append(row)
    modes = {e["thinking"] for e in resolved}
    if len(modes) > 1:
        raise LoraMixRefused("environment_mix_conflict", "the environments disagree on thinking")
    thinking = modes.pop()
    return {"environments": resolved, "thinking": thinking,
            "renderer": family.lora.renderer_thinking if thinking else family.lora.renderer_no_thinking,
            "queue": {"running": int(running), "limit": int(limit)}}


def is_managed_lora(entry) -> bool:
    """An active registry entry of a managed LoRA RL order (one loop runs it)."""
    return entry.status == "active" and isinstance((entry.params.get(TRAINING_PARAM) or {}).get("lora"), Mapping)


def is_managed_order(entry) -> bool:
    """A managed LoRA RL order of any status: the retired one's final bill still counts its loop's outages."""
    return isinstance((entry.params.get(TRAINING_PARAM) or {}).get("lora"), Mapping)


def lora_loop_row(entry) -> dict:
    """``GET /training/lora``: what the loop runner reads of a managed order."""
    from reliquary.tinker_market.task import tinker_task

    order = entry.params[TRAINING_PARAM]
    task = tinker_task(entry)
    return {"task_id": entry.task_id, "model": task.model_id, "model_revision": task.model_revision,
            "account": order.get("account"), "deadline_at": order.get("deadline_at"),
            "max_tokens": order.get("max_tokens"), "lora": order["lora"],
            "loop_stop_requested_at": order.get("loop_stop_requested_at")}


def tokens_accrued(spend: Mapping[str, Any] | None) -> int:
    """What the market has accrued at the tinker lease prices, in tokens."""
    periods = (spend or {}).get("periods") or []
    return int(sum(float(row[1]) for period in periods for row in (period.get("buckets") or {}).get("tinker", ())))


def loop_poll(entry, spend: Mapping[str, Any] | None, *, now: float) -> dict:
    """``GET /training/lora/{task_id}/loop-poll``: what a managed loop reads between steps. ``tokens_used`` is
    what the market has accrued at the tinker lease prices; the loop stops itself on either stop."""
    order = entry.params[TRAINING_PARAM]
    tokens = tokens_accrued(spend)
    deadline = order.get("deadline_at")
    return {"tokens_used": tokens,
            "stop_requested": order.get("loop_stop_requested_at") is not None,
            "market_stopped": bool(entry.status != "active" or (spend or {}).get("stopped")
                                   or (deadline is not None and now >= float(deadline)))}


def lora_task_id(body: CreateLora, task_prefix: str) -> str:
    """``<prefix>tinker-<id>``: the job id the corpus and order controls leave to the order's market."""
    from reliquary.eval.prompt_source import tinker_job_prefix

    return f"{tinker_job_prefix(task_prefix)}{body.training_id}"


def lora_order_digest(body: CreateLora) -> str:
    from reliquary.protocol.release_contract import canonical_sha256

    document = {k: v for k, v in body.model_dump(mode="json").items() if v is not None}
    for env in document.get("environments", ()):
        for key in [k for k, v in env.items() if v is None]:
            env.pop(key)
    return canonical_sha256(document)


def lora_entry(body: CreateLora, *, task_prefix: str, price_params: Mapping[str, Any], created_at: float,
               eos_token_id: int, mix: Mapping[str, Any] | None = None):
    """The registry entry of a LoRA RL order: its market's task (``tinker_market.task``) carrying the order as a
    training order's (``training_order``, ``mode: lora``), priced and railed as one, so the training routes,
    the trainer-pod executors and the RL supervisor serve it as they serve a hosted order. A managed order also
    carries its account and its ``lora`` block: ``mix`` (``lora_mix_check``'s answer), its training config, its
    renderer and its gateway."""
    from dataclasses import replace

    from reliquary.corpus.token_auction import PRICING_AUCTION, PRICING_PARAM
    from reliquary.tinker_market.task import build_tinker_task_entry
    from reliquary.validator.corpus_periods import MAX_PRICE_ALPHA_USD_PARAM

    if price_params.get(MAX_PRICE_ALPHA_USD_PARAM) is None:
        raise ValueError("the order's price was not converted from USD")
    task_id = lora_task_id(body, task_prefix)
    entry = build_tinker_task_entry(task_id=task_id, job_id=task_id, model_id=body.model, model_revision=body.model_revision,
                                    eos_token_id=eos_token_id, max_lora_rank=body.max_lora_rank,
                                    cap=DEFAULT_TRAINING_CAP if body.cap is None else float(body.cap))
    order = {"mode": "lora", "training_id": body.training_id, "order_sha256": lora_order_digest(body),
             "deadline_at": float(created_at) + body.deadline_seconds,
             "max_price_usd_per_mtoken": float(body.max_price_usd_per_mtoken),
             "usd_per_alpha": float(price_params[MAX_PRICE_ALPHA_USD_PARAM])}
    if body.max_tokens is not None:
        order["max_tokens"] = body.max_tokens
    if body.order_id is not None:
        order["order_id"] = body.order_id
    if body.managed:
        if mix is None:
            raise ValueError("a managed order needs its checked mix")
        order["account"] = body.account
        order["lora"] = {"environments": [dict(e) for e in mix["environments"]],
                         "training": body.training.model_dump(mode="json"), "renderer": mix["renderer"],
                         "gateway_url": body.gateway_url}
        if any(e.get("images") for e in mix["environments"]):
            order["lora"]["vision"] = True          # its gateway boots the family's vision provider
    rail = {}
    if body.payout_rail is not None:
        from reliquary.shared.task_registry import PAYOUT_RAIL_FROM_PARAM, PAYOUT_RAIL_PARAM
        from reliquary.validator.corpus_periods import period_of

        rail = {PAYOUT_RAIL_PARAM: body.payout_rail, PAYOUT_RAIL_FROM_PARAM: period_of(float(created_at))}
    # Priced by auction, as a training order on either rail: a ceiling the settler pays min(cap, price x tokens) at.
    return replace(entry, params={**entry.params, **price_params, PRICING_PARAM: PRICING_AUCTION,
                                  TRAINING_PARAM: order, **rail})


def training_spend(entry, summary: Mapping[str, Any], *, retired_time: float | None, loop=None) -> dict:
    """The spend route's answer: the controller's summary, the order's frozen rate, and ``final``: the task is
    retired and its controller has stopped the order, nothing pending can still pay, every period is settled, and
    the summary was written after the period holding the later of the retire (``retired_time``) and the order's
    stop had closed and settled (``settle_margin_s`` past its end, and the ledger's settle had closed it:
    ``settled_through``), so no later accrual or fill can appear.

    A managed order's ``loop`` (its ``LoopStatus``) adds the outages its supervisor recorded to ``dead`` and
    its replay credit to ``unbilled_tokens``; any other order's summary is untouched and ``unbilled_tokens`` 0."""
    from reliquary.validator import corpus_periods as cp

    order = entry.params.get(TRAINING_PARAM) or {}
    final = False
    stopped_at, settled_through = summary.get("stopped_at"), summary.get("settled_through")
    if (entry.status == "retired" and retired_time is not None and summary.get("stopped")
            and stopped_at is not None and settled_through is not None):
        ended = max(float(retired_time), float(stopped_at))
        closed = cp.period_end(cp.period_of(ended)) + float(summary.get("settle_margin_s", 0.0))
        pending = summary.get("pending")
        final = (isinstance(pending, Mapping) and not any(int(v) for v in pending.values())
                 and all(p.get("settled") is True for p in summary.get("periods", []))
                 and int(settled_through) >= cp.period_of(ended)
                 and float(summary.get("written_at", 0.0)) > closed)
    answer = {**summary, "usd_per_alpha": order.get("usd_per_alpha"), "final": final, "unbilled_tokens": 0}
    if loop is not None and is_managed_order(entry):
        answer["dead"] = sorted([*(list(span) for span in summary.get("dead") or ()),
                                 *([float(start), float(end)] for start, end in loop.outages)])
        answer["unbilled_tokens"] = int(loop.replayed_tokens)
    return answer


def _retired_time(entry) -> float | None:
    """When the task was retired, in epoch seconds (``retired_at`` is a drand round); None if unknown."""
    if entry.retired_at is None:
        return None
    from reliquary.admin.service import _round_time

    try:
        return _round_time(int(entry.retired_at))
    except Exception:  # noqa: BLE001 - drand parameters unreachable: the round alone is still shown
        return None


def training_view(entry, loop=None, tokens_used: int | None = None) -> dict:
    """What the platform reads of a training task. A managed order adds its ``loop`` block (``loop``: its
    ``LoopStatus``, None before the supervisor wrote one; ``tokens_used``: ``tokens_accrued``)."""
    params = entry.params
    view = {"task_id": entry.task_id, "status": entry.status, "profile_id": entry.profile_id,
            "cap": float(params.get("cap", 0.0)), "retired_at": entry.retired_at,
            "retired_time": _retired_time(entry),
            "environments": {k: v for k, v in (entry.env_split or {}).items() if v > 0},
            "batch_groups": params.get("rl_batch_groups"), "lag_target": params.get("rl_auction_lag_target"),
            "order": params.get(TRAINING_PARAM), "runtime": {"state": "unknown", "managed": False}}
    if is_managed_order(entry):
        view["loop"] = {"state": "starting" if loop is None else loop.state, "step": 0 if loop is None else loop.step,
                        "tokens_used": int(tokens_used or 0),
                        "last_checkpoint_at": None if loop is None else loop.last_checkpoint_at,
                        "restarts": 0 if loop is None else len(loop.restarts),
                        "failures": 0 if loop is None else len(loop.failures),
                        "reason": None if loop is None else loop.reason}
    return view


__all__ = ["CreateLora", "CreateTraining", "LORA_LOOP_LIMIT_ENV", "LoraCheck", "LoraMixRefused", "LoraTraining",
           "RL_ORDER_TRAINER_BACKEND_ENV", "image_env_refusal", "read_version_source", "read_version_sources",
           "is_managed_lora", "is_managed_order", "loop_poll", "lora_entry", "lora_loop_limit", "lora_loop_row", "lora_mix_check", "lora_order_digest",
           "lora_task_id", "RL_COLLECTOR_RAIL_ENV", "TRAINING_ORDERS_ENV", "native_names", "order_digest",
           "rl_collector_rail_acknowledged", "training_enabled", "training_entry", "training_refusal",
           "tokens_accrued", "training_capabilities", "trainable_environments", "training_profiles", "training_spend", "training_task_id",
           "training_view"]


def training_profiles(*, task_prefix: str | None = None) -> dict:
    """Exact pinned async RL profiles and their currently live training environments."""
    from reliquary.env_catalog import entry as catalog_entry
    from reliquary.protocol.profiles import DRAW_GUMBEL_MAX, PROFILES
    from reliquary.shared.private_training_wandb import PRIVATE_TRAINING_WANDB_SCHEMA

    profiles = []
    for profile_id, profile in PROFILES.items():
        if profile.sampling.draw != DRAW_GUMBEL_MAX:
            continue
        environments = [name for name in profile.environments
                        if (entry := catalog_entry(name)) is not None and any(r.live for r in entry.rows_of("rl"))]
        if environments:
            profiles.append({"id": profile_id, "model": profile.model_id, "revision": profile.model_revision,
                             "environments": environments})
    return {"schema": "reliquary/training-profiles/v1", "profiles": profiles,
            "capabilities": {"private_training_wandb": PRIVATE_TRAINING_WANDB_SCHEMA,
                             "collector_rail": rl_collector_rail_acknowledged()},
            **({"training_task_prefix": task_prefix + TRAINING_ID_INFIX} if task_prefix is not None else {})}
