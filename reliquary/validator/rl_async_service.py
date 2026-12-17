"""The async RL validator service (rl-async-design.md §3; implementation map §9), behind one switch:
``RELIQUARY_RL_MODE=async`` (default ``window``: the window service runs, unchanged).

One process on the controller, like the corpus validator: no window, batcher or proof plane.

* **Components** (``build_rl_async``), all in one SQLite file under the state dir (``rl-async.sqlite3``): the
  ``LeaseBook`` with its ``QuotaController`` and ``LeaseCollector``, ``RlSubmissions`` (grading, audits, events)
  with its ``TrainingBuffer``, the ``AsyncPriceController`` and the ``RlPayLedger``; plus the ``RlCheckpointBoard``
  over the trainer's index in the ``reliquary-public`` bucket.
* **Routes** (``mount_rl_async``, through ``ValidatorServer.mount_rl_lease_router``): ``/rl/lease``, ``/rl/quota``,
  ``/rl/lease/mine``, ``/rl/lease/commitments``, ``/rl/prompts/state``, ``/rl/submit``, ``/rl/pay`` (replaces the
  window board's), ``/rl/checkpoint`` and ``/rl/observations`` (the scan log's signed head + presigned URLs).
* **Trainer link** (``/rl/trainer/*``, bearer ``RELIQUARY_RL_TRAINER_TOKEN``) on its own listener,
  ``RELIQUARY_RL_TRAINER_BIND`` (``host:port``, default ``127.0.0.1:8889``). Executor pods reach their task's
  controller via the public front with a per-pod token. Owned runtime controls use the private listener. The link is
  plain HTTP and its token can mint pay: a non-loopback bind is refused unless
  ``RELIQUARY_RL_TRAINER_INSECURE_BIND=1`` says the address is on a private network (WireGuard, a private VLAN);
  otherwise reach it over an SSH tunnel: the detached async trainer (``reliquary train-async``, its own GPU box
  as today) takes groups from the buffer, reports them, adopts the checkpoints it publishes and reports its speed.
* **Episodes** (``rl_async_episodes``): the task's ``params.rl_episode_envs`` (the order's episode block and
  catalogue, per env) make those envs signed-episode envs: the sandbox side (``wire_episode_sandbox``: token key,
  machine directory and fleet, session issuer over ``RlLeaseEngagements``, ``/rl/sandbox/sessions`` routes) and one
  ``LeaseEpisodeChecker`` per env in the grader; ``GET /rl/episodes`` serves the blocks to miners; an episode env's
  lease lifetime includes the session's wall budget; ``/rl/submit`` takes gzipped bodies up to 64 MiB inflated
  for episode groups (8 MiB for single-turn ones).
* **Discovery:** with ``--external-ip`` the validator serves its axon at start, as the window validator does, so
  ``mine-async`` finds it on the metagraph (``--validator-url`` stays an override).
* **Loops** (``rl_async_loops``): the scan log's publication (``rl_observations``, a segment per 60 s into
  ``rl/<run>/observations/``); the lease expiry sweep; the out-of-zone audits (``run_rl_audits``) against the
  verify model held at the latest checkpoint (``audit_source``: the remote proof worker's when
  ``RELIQUARY_PROOF_EXECUTOR_MODE=remote``, ``remote_rl_audit``; else a local ``RELIQUARY_RL_AUDIT_DEVICE``; without
  either every audit concludes inconclusive: unpaid, unsanctioned), with ``RlSubmissions.run_audits``' retry cap;
  the ledger (ingest, settle, publish the period archives through ``R2PeriodArchives``, as the corpus periods); the price tick (``rl_price``:
  each env's queued tokens against its target share of the trainer's speed, which the trainer reports per step).
* **Settlement:** the task must be declared with ``params.settlement = "period-ema-v1"`` (``reliquary tasks create
  --rl-async``): the unchanged weight setter pays its period archives. Per-env target shares are the entry's
  ``env_split``; the async parameters are the ``rl_*`` params below.
* **Signing:** the checkpoint index and the scan log's head and pages are signed by the remote signer's narrow
  operations (``/v1/rl/index/sign``, ``/v1/rl/observations/sign``) when ``RELIQUARY_SIGNER_URL`` is set (signer-01
  needs ``RELIQUARY_SIGNER_RL_RUN`` = the run), else by the local wallet.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import logging
import os
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from reliquary.shared.ckpt_index import checkpoint_key_version, index_key, run_prefix
from reliquary.shared.task_registry import RL_START_POOL_PARAM

logger = logging.getLogger(__name__)

RL_MODE_ENV = "RELIQUARY_RL_MODE"
WINDOW, ASYNC = "window", "async"
TRAINER_TOKEN_ENV = "RELIQUARY_RL_TRAINER_TOKEN"
TRAINER_BIND_ENV = "RELIQUARY_RL_TRAINER_BIND"
DEFAULT_TRAINER_BIND = "127.0.0.1:8889"
TRAINER_INSECURE_BIND_ENV = "RELIQUARY_RL_TRAINER_INSECURE_BIND"   # "1": a non-loopback bind on a private network
AUDIT_DEVICE_ENV = "RELIQUARY_RL_AUDIT_DEVICE"
AUDIT_SOURCE_ENV = "RELIQUARY_RL_AUDIT_SOURCE"    # trainer (default) | none; a device or a remote worker wins
RUN_ENV = "RELIQUARY_RL_RUN"
DB_NAME = "rl-async.sqlite3"

# Registry params of an async task (``rl_async_params``), beside the price fields every entry carries.
PLANNED_TOKENS_PARAM = "rl_planned_tokens_per_period"   # matched tokens the trainer consumes per 72-min period
START_POOL_PARAM = RL_START_POOL_PARAM                  # what the starting prices pay a period (absent: the cap)
LEASE_SPEED_PARAM = "rl_lease_reference_tokens_per_s"   # a slow reference card's decode speed, per sequence
LEASE_MARGIN_PARAM = "rl_lease_expiry_margin"
PRICE_TICK_PARAM = "rl_price_tick_s"
ENV_PAY_K_PARAM = "rl_env_pay_k"                # an env's period pay <= k x its share x cap (absent: off)
PENDING_PARAM = "rl_max_pending_groups"         # global cap: buffered groups (queued or taken)
# Two batches of 512 groups (decision N, 2026-10-20: ~8k rollouts per optimizer step, one step per checkpoint).
# queue_sim 10-17 at 64 per batch: trainer wait 7 % at 2 batches, 1 % at 3, <1 % at 4.
DEFAULT_MAX_PENDING_GROUPS = 1024
LANE_RESERVE_PARAM = "rl_lane_reserve"          # share of the global cap kept per env, split by the target mix
# Operator overrides read at start (a controller restart applies them; no registry change).
MAX_PENDING_ENV = "RELIQUARY_RL_MAX_PENDING_GROUPS"
LANE_RESERVE_ENV = "RELIQUARY_RL_LANE_RESERVE"
LEASE_MARGIN_ENV = "RELIQUARY_RL_LEASE_EXPIRY_MARGIN"   # the operator's lease margin, over the registry's
# The operator's pricing and queue switches (2026-10-24 burn fix; registry params of the same meaning, env wins):
PRICE_MODE_PARAM, PRICE_MODE_ENV = "rl_price_mode", "RELIQUARY_RL_PRICE_MODE"                 # per_env | level
CARRY_PARAM, CARRY_ENV = "rl_pay_carry_periods", "RELIQUARY_RL_PAY_CARRY_PERIODS"             # 0: excess burns
CARRY_CAPS_PARAM, CARRY_CAPS_ENV = "rl_pay_carry_max_caps", "RELIQUARY_RL_PAY_CARRY_MAX_CAPS"  # most carried, caps
LANE_MAX_PARAM, LANE_MAX_ENV = "rl_lane_max_batches", "RELIQUARY_RL_LANE_MAX_BATCHES"         # per-env queue max
# Trainer outages paid at the recent mean (rl_ledger, 2026-10-27): on/off, the heartbeat grace, the longest filled.
OUTAGE_FILL_PARAM, OUTAGE_FILL_ENV = "rl_pay_outage_fill", "RELIQUARY_RL_PAY_OUTAGE_FILL"
OUTAGE_GRACE_PARAM, OUTAGE_GRACE_ENV = "rl_pay_outage_grace_s", "RELIQUARY_RL_PAY_OUTAGE_GRACE_S"
OUTAGE_MAX_PARAM, OUTAGE_MAX_ENV = "rl_pay_outage_max_s", "RELIQUARY_RL_PAY_OUTAGE_MAX_S"
# Share of a probation hotkey's repeat out-of-zone scans audited (its first scans always are; rl_submit).
PROBATION_REPEAT_PARAM, PROBATION_REPEAT_ENV = ("rl_probation_repeat_audit_rate",
                                                "RELIQUARY_RL_PROBATION_REPEAT_AUDIT_RATE")
BATCH_FACTOR_PARAM, BATCH_FACTOR_ENV = "rl_batch_env_factor", "RELIQUARY_RL_BATCH_ENV_FACTOR"  # per-env batch cap
BATCH_GROUPS_PARAM, BATCH_GROUPS_ENV = "rl_batch_groups", "RELIQUARY_RL_BATCH_GROUPS"         # the trainer's batch
# Level-mode tuning: AsyncPriceParams field f is read from RELIQUARY_RL_PRICE_<F> (env) or rl_price_<f> (registry).
PRICE_TUNING_FIELDS = (
    "pay_target", "level_rise_h", "level_decay_h", "level_band", "oversupply_rise_h", "oversupply_decay_h",
    "oversupply_share", "weight_rise_h", "weight_decay_h", "weight_low", "weight_high", "supply_halflife_s",
    "mix_halflife_s")
DEFAULT_LEASE_TOKENS_PER_S = 20.0      # placeholder: the design's "3090 at max length", measured at qualification
DEFAULT_LEASE_MARGIN = 2.0

EXPIRE_EVERY_S = 5.0
AUDIT_EVERY_S = 2.0
AUDIT_LIMIT = 8
MAX_TRAINER_KEYS = 512            # object keys one presigned-upload, read or delete call may ask for
MAX_TRAINER_KEY_BYTES = 1024
MAX_TRAINER_AUDITS = 256          # audit jobs one trainer-link take may ask for
LEDGER_EVERY_S = 30.0
REGISTRY_EVERY_S = 60.0          # a training order's controller rereads its task's status this often
PRICE_EVERY_S = 30.0
CHECKPOINT_FOLLOW_EVERY_S = 10.0


def rl_mode(env: Mapping[str, str] = os.environ) -> str:
    value = str(env.get(RL_MODE_ENV, WINDOW)).strip().lower() or WINDOW
    if value not in (WINDOW, ASYNC):
        raise ValueError(f"{RL_MODE_ENV} must be {WINDOW!r} or {ASYNC!r}, got {value!r}")
    return value


def rl_async_params(*, planned_tokens_per_period: float, start_pool: float | None = None,
                    lease_tokens_per_s: float = DEFAULT_LEASE_TOKENS_PER_S,
                    lease_margin: float = DEFAULT_LEASE_MARGIN, tick_s: float | None = None,
                    max_pending_groups: int | None = None, episode_envs: Mapping[str, Any] | None = None,
                    lease_expiry_s: Mapping[str, float] | None = None, env_pay_k: float | None = None) -> dict:
    """The params an async task adds to its registry entry (pay by period: ``settlement = period-ema-v1``).
    ``start_pool``: the budget the starting prices pay a period at the target mix (None: the cap; at most the cap,
    checked by the registry). ``episode_envs``: the signed-episode envs' blocks (``rl_async_episodes``: episode,
    catalogue?, version?); ``lease_expiry_s``: per-env lease lifetimes overriding the computed ones."""
    from reliquary.shared.task_registry import SETTLEMENT_PERIOD_EMA
    from reliquary.validator.rl_async_episodes import (
        EPISODE_ENVS_PARAM, LEASE_EXPIRY_PARAM, episode_blocks, expiry_overrides,
    )

    if not (planned_tokens_per_period > 0 and lease_tokens_per_s > 0 and lease_margin >= 1):
        raise ValueError("planned tokens and lease speed must be positive, the margin at least 1")
    params: dict[str, Any] = {"settlement": SETTLEMENT_PERIOD_EMA,
                              PLANNED_TOKENS_PARAM: float(planned_tokens_per_period),
                              LEASE_SPEED_PARAM: float(lease_tokens_per_s), LEASE_MARGIN_PARAM: float(lease_margin)}
    if start_pool is not None:
        if not start_pool > 0:
            raise ValueError("start_pool must be positive")
        params[START_POOL_PARAM] = float(start_pool)
    if tick_s is not None:
        params[PRICE_TICK_PARAM] = float(tick_s)
    if max_pending_groups is not None:
        if max_pending_groups < 1:
            raise ValueError("max_pending_groups must be positive")
        params[PENDING_PARAM] = int(max_pending_groups)
    if env_pay_k is not None:
        if not env_pay_k > 0:
            raise ValueError("env_pay_k must be positive")
        params[ENV_PAY_K_PARAM] = float(env_pay_k)
    if episode_envs:
        params[EPISODE_ENVS_PARAM] = episode_blocks({EPISODE_ENVS_PARAM: episode_envs})
    if lease_expiry_s:
        params[LEASE_EXPIRY_PARAM] = expiry_overrides({LEASE_EXPIRY_PARAM: lease_expiry_s})
    return params


@dataclass(frozen=True)
class RlAsyncSettings:
    task_id: str
    cap: float
    run: str                                    # the checkpoint index's run (``rl/<run>/index.json``)
    targets: Mapping[str, float]                # env -> target share of the trainer's speed (priced, not enforced)
    planned_tokens_per_period: float
    lease_expiry_s: Mapping[str, float]
    start_pool: float | None = None             # what the starting prices pay a period (None: the cap)
    price: Any = None                           # AsyncPriceParams (None: the defaults)
    max_pending_groups: int = DEFAULT_MAX_PENDING_GROUPS
    episodes: Mapping[str, Any] = field(default_factory=dict)   # env -> its validated episode block (§4.10)
    cooldown_k: Mapping[str, int] = field(default_factory=dict)  # env -> operator's fixed cooldown (rl_cooldown)
    env_pay_k: float | None = None              # the ledger's per-env settlement guard (None: off)
    lane_reserve: float = 0.0                   # share of the global cap kept per env (0: the global cap alone)
    pay_carry_periods: int = 0                  # a period's pay over the cap is carried this many periods (0: burns)
    pay_carry_max_caps: float = 2.0             # the most carried at once, in caps (over it the oldest burns)
    lane_max_batches: float | None = None       # an env holds at most this many batches of its group share (None: off)
    batch_env_factor: float | None = None       # one take gives an env this x its group share, then spills (None: off)
    batch_groups: int = 512                     # the trainer's batch, in groups (the limits' unit)
    pay_outage_fill: bool = False               # pay the recent mean while the trainer is down (rl_ledger)
    pay_outage_grace_s: float = 600.0           # a heartbeat silence longer than this is an outage
    pay_outage_max_s: float = 86_400.0          # an outage is filled for at most this long
    probation_repeat_audit_rate: float = 1.0    # repeat out-of-zone scans audited in probation (first scans: all)
    # The registry's auction params (``rl_auction``: pricing, the ceiling, the lag target), None: the per-env price
    # multiplier and the per-hotkey quota.
    auction: Mapping[str, Any] | None = None
    order_id: str | None = None                 # private platform identity, trainer-authenticated config only
    wandb: Mapping[str, str] | None = None       # fixed private telemetry target, never credentials
    payout_rail_from: int | None = None         # the registry's first collector-paid period (None: native)

    def lane_reserves(self) -> dict[str, int]:
        """env -> buffered groups kept for it: ``lane_reserve`` x the cap, split by the target shares."""
        return lane_reserves(self.targets, self.max_pending_groups, self.lane_reserve)

    def episode_policies(self) -> dict:
        from reliquary.validator.rl_async_episodes import episode_policies

        return episode_policies(self.episodes)


def lane_reserves(targets: Mapping[str, float], cap: int, fraction: float) -> dict[str, int]:
    """Each env's reserve in groups: ``fraction`` of ``cap`` split by the target shares (rounded down, so the sum
    stays within the cap). Empty when ``fraction`` is 0."""
    if not 0.0 <= fraction < 1.0:
        raise ValueError("the lane reserve must be in [0, 1)")
    total = sum(float(v) for v in targets.values())
    if fraction == 0.0 or total <= 0:
        return {}
    return {str(env): int(fraction * cap * float(share) / total) for env, share in targets.items()}


def _operator_overrides(params: Mapping[str, Any], environ: Mapping[str, str]) -> tuple[int, float]:
    """(global cap, lane reserve) from the registry params, overridden by the operator's env vars."""
    cap = int(params.get(PENDING_PARAM, DEFAULT_MAX_PENDING_GROUPS))
    reserve = float(params.get(LANE_RESERVE_PARAM, 0.0))
    if str(environ.get(MAX_PENDING_ENV, "")).strip():
        cap = int(environ[MAX_PENDING_ENV])
    if str(environ.get(LANE_RESERVE_ENV, "")).strip():
        reserve = float(environ[LANE_RESERVE_ENV])
    if cap < 1:
        raise ValueError("max_pending_groups must be positive")
    if not 0.0 <= reserve < 1.0:
        raise ValueError("the lane reserve must be in [0, 1)")
    return cap, reserve


def _switch(params: Mapping[str, Any], environ: Mapping[str, str], param: str, env: str, default: Any = None):
    """The operator's env var, else the registry param, else ``default`` (an empty env var counts as unset)."""
    raw = str(environ.get(env, "")).strip()
    if raw:
        return raw
    value = params.get(param)
    return default if value is None else value


def rl_async_settings(entry, cap: float, *, run: str | None = None,
                      max_tokens: Callable[[str], int] | None = None,
                      environ: Mapping[str, str] | None = None) -> RlAsyncSettings:
    """An async task's settings from its registry entry. ValueError when the entry was not declared for it."""
    from reliquary.validator import corpus_periods as cp
    from reliquary.validator.rl_price import AsyncPriceParams
    from reliquary.validator.rl_async_episodes import (
        episode_blocks, episode_lease_expiry_s, episode_policies, expiry_overrides,
    )
    from reliquary.validator.rl_leases import lease_expiry_s

    params = dict(entry.params)
    if not cp.is_period_task(entry):
        raise ValueError(f"task {entry.task_id!r} is not settled by period: declare it with "
                         "`reliquary tasks create --rl-async` (params.settlement = period-ema-v1)")
    if PLANNED_TOKENS_PARAM not in params:
        raise ValueError(f"task {entry.task_id!r} declares no {PLANNED_TOKENS_PARAM}")
    if not entry.env_split:
        raise ValueError(f"task {entry.task_id!r} declares no env_split: the async trainer's target mix")
    if max_tokens is None:
        from reliquary.constants import max_new_tokens_for_environment as max_tokens
    targets = {str(env): float(share) for env, share in entry.env_split.items() if float(share) > 0}
    speed = float(params.get(LEASE_SPEED_PARAM, DEFAULT_LEASE_TOKENS_PER_S))
    margin = float(params.get(LEASE_MARGIN_PARAM, DEFAULT_LEASE_MARGIN))
    operator_env = os.environ if environ is None else environ
    if str(operator_env.get(LEASE_MARGIN_ENV, "")).strip():
        margin = float(operator_env[LEASE_MARGIN_ENV])
    blocks = episode_blocks(params, targets)
    policies = episode_policies(blocks)
    expiry = {env: (episode_lease_expiry_s(policies[env], reference_tokens_per_s=speed, margin=margin)
                    if env in policies else
                    lease_expiry_s(max_tokens=int(max_tokens(env)), reference_tokens_per_s=speed, margin=margin))
              for env in targets}
    overrides = expiry_overrides(params)
    unknown = sorted(set(overrides) - set(targets))
    if unknown:
        raise ValueError(f"lease expiry overrides for envs outside the env_split: {unknown}")
    expiry.update(overrides)
    from reliquary.validator.rl_cooldown import cooldown_overrides

    cooldowns = cooldown_overrides(params)
    unknown = sorted(set(cooldowns) - set(targets))
    if unknown:
        raise ValueError(f"cooldown overrides for envs outside the env_split: {unknown}")
    max_pending, lane_reserve = _operator_overrides(params, os.environ if environ is None else environ)
    operator_env = os.environ if environ is None else environ
    tuning = {f: float(v) for f in PRICE_TUNING_FIELDS
              if (v := _switch(params, operator_env, f"rl_price_{f}", f"RELIQUARY_RL_PRICE_{f.upper()}")) is not None}
    price = AsyncPriceParams(**{key: cast(params[name]) for key, name, cast in (
        ("tick_s", PRICE_TICK_PARAM, float),) if name in params},
        mode=str(_switch(params, operator_env, PRICE_MODE_PARAM, PRICE_MODE_ENV, "per_env")), **tuning)
    lane_max = _switch(params, operator_env, LANE_MAX_PARAM, LANE_MAX_ENV)
    batch_factor = _switch(params, operator_env, BATCH_FACTOR_PARAM, BATCH_FACTOR_ENV)
    from reliquary.shared.task_registry import payout_rail_from

    rail_from = payout_rail_from(params)
    switches = dict(
        pay_carry_periods=int(_switch(params, operator_env, CARRY_PARAM, CARRY_ENV, 0)),
        pay_carry_max_caps=float(_switch(params, operator_env, CARRY_CAPS_PARAM, CARRY_CAPS_ENV, 2.0)),
        lane_max_batches=None if lane_max is None else float(lane_max),
        batch_env_factor=None if batch_factor is None else float(batch_factor),
        batch_groups=int(_switch(params, operator_env, BATCH_GROUPS_PARAM, BATCH_GROUPS_ENV, 512)),
        # Off by default on the collector rail (below).
        pay_outage_fill=str(_switch(params, operator_env, OUTAGE_FILL_PARAM, OUTAGE_FILL_ENV,
                                    "1" if rail_from is None else "0")).strip().lower()
        not in ("0", "false", "off", "no"),
        pay_outage_grace_s=float(_switch(params, operator_env, OUTAGE_GRACE_PARAM, OUTAGE_GRACE_ENV, 600.0)),
        pay_outage_max_s=float(_switch(params, operator_env, OUTAGE_MAX_PARAM, OUTAGE_MAX_ENV, 86_400.0)),
        probation_repeat_audit_rate=float(_switch(params, operator_env, PROBATION_REPEAT_PARAM,
                                                  PROBATION_REPEAT_ENV, 0.25)))
    if switches["pay_carry_periods"] < 0 or switches["pay_carry_max_caps"] < 0 or switches["batch_groups"] < 1:
        raise ValueError("pay carry periods >= 0, carry max caps >= 0, batch groups >= 1")
    if switches["pay_outage_grace_s"] <= 0 or switches["pay_outage_max_s"] < 0 \
            or not 0.0 <= switches["probation_repeat_audit_rate"] <= 1.0:
        raise ValueError("outage grace > 0, outage max >= 0, probation repeat audit rate in [0, 1]")
    if rail_from is not None and switches["pay_outage_fill"]:
        # The fill lands in rewards_by_hotkey and the collector's payer pays it at the ceiling rate: real alpha
        # for rollouts nobody trained on. Refused rather than ignored, so the operator sees the switch is dead.
        raise ValueError(f"task {entry.task_id!r} is paid by the collector: trainer-outage fill would be paid as "
                         f"work; turn it off ({OUTAGE_FILL_ENV}=0 / {OUTAGE_FILL_PARAM}: false)")
    from reliquary.validator.rl_auction import auction_settings

    auction = auction_settings(params, targets, batch_groups=switches["batch_groups"])
    if "training_order" in params and switches["pay_carry_periods"] > 0:
        raise ValueError("a training order pays each period's own work: no pay carry (its bill reads the periods)")
    if auction is not None and params.get(ENV_PAY_K_PARAM) is not None:
        raise ValueError(f"{ENV_PAY_K_PARAM} has no use on a task priced by auction: each env's offers are capped "
                         "by the ceiling")
    private_order = params.get("training_order") or {}
    order_id, wandb = private_order.get("order_id"), private_order.get("wandb")
    if order_id is not None or wandb is not None:
        from reliquary.shared.private_training_wandb import validate_private_wandb_binding

        wandb = validate_private_wandb_binding(order_id, str(entry.task_id), wandb)
    return RlAsyncSettings(auction=auction, order_id=order_id, wandb=wandb, payout_rail_from=rail_from,
                           task_id=str(entry.task_id), cap=float(cap),
                           run=run or os.environ.get(RUN_ENV) or str(entry.task_id), targets=targets,
                           planned_tokens_per_period=float(params[PLANNED_TOKENS_PARAM]), lease_expiry_s=expiry,
                           start_pool=(min(float(params[START_POOL_PARAM]), float(cap))
                                       if START_POOL_PARAM in params else None),
                           price=price, episodes=blocks, cooldown_k=cooldowns,
                           env_pay_k=(float(params[ENV_PAY_K_PARAM])
                                      if params.get(ENV_PAY_K_PARAM) is not None else None),
                           max_pending_groups=max_pending, lane_reserve=lane_reserve, **switches)


@dataclass
class RlAsync:
    settings: RlAsyncSettings
    book: Any
    collector: Any
    submissions: Any
    buffer: Any
    ledger: Any
    prices: Any
    board: Any = None
    observations: Any = None                    # rl_observations.ObservationBoard (None: /rl/observations 503s)
    sandbox: Any = None                         # rl_async_episodes.RlLeaseSandbox (episode envs only)
    benchmarks: Any = None                      # run_id -> the run's benchmark feed bytes or None (/rl/benchmarks)
    runtime: Any = None                         # Private supervised lifecycle; absent for legacy workers.
    # The checkpoint bucket for a trainer pod that holds no bucket key (``/uploads``, ``/reads``, ``/deletes``):
    # key -> presigned PUT / GET URL, key -> None. None: those routes answer 404.
    presign_put: Any = None
    presign_get: Any = None
    delete_object: Any = None
    public_put: Any = None                      # the public bucket's writer (``rl_observations.bucket_io``)

    def close(self) -> None:
        self.book.close()


def build_rl_async(settings: RlAsyncSettings, *, path: str | os.PathLike[str], grader, board=None,
                   prompt_range: Mapping[str, Any] | None = None, submit_config=None,
                   collector_interval_s: float | None = None, clock: Callable[[], float] = time.time,
                   coldkey_of: Callable[[str], str | None] | None = None) -> RlAsync:
    """Every async component on one SQLite file at ``path`` (restart-safe: open leases, buffer, ledger, prices).
    ``coldkey_of``: a hotkey's registration coldkey (a task priced by contract keeps its standing per coldkey)."""
    from reliquary.validator.rl_lease_quota import QuotaController
    from reliquary.validator.rl_leases import LeaseBook, LeaseBookConfig, LeaseCollector
    from reliquary.validator.rl_ledger import LedgerConfig, RlPayLedger
    from reliquary.validator.rl_price import AsyncPriceController, AsyncPriceParams
    from reliquary.validator.rl_cooldown import AdaptiveCooldown
    from reliquary.validator.rl_submit import RlSubmissions

    from reliquary.validator.rl_env_shares import EnvGroupCaps

    if getattr(settings, "payout_rail_from", None) is not None and getattr(settings, "auction", None) is None:
        # Its archives would carry no price: the payer could not value them, and plan_check refuses every order.
        raise ValueError(f"task {settings.task_id!r} is paid by the collector but has no RL auction: the payer "
                         "values only an archive priced under its ceiling")
    cooldown = AdaptiveCooldown(prompt_range=prompt_range, overrides=settings.cooldown_k)
    limits: list = []                       # the per-env limits read the book's own file: bound once it is open
    lane_max = (lambda: limits[0].lane_max() if limits else {}) if settings.lane_max_batches is not None else None
    auctions = None
    if getattr(settings, "auction", None) is not None:
        from reliquary.validator.rl_auction import RlAuctions

        # The auction's budget is the trainer's batch: the global cap, lanes and per-env maxima stay off.
        from reliquary.corpus.contract_demand import rl_trainer_waiting

        auctions = RlAuctions.from_params(settings.auction, settings.targets, batch_groups=settings.batch_groups,
                                          task_id=settings.task_id, clock=clock, coldkey_of=coldkey_of,
                                          trainer_waiting=rl_trainer_waiting(path, clock))
        lane_max = None
    book = LeaseBook(path, LeaseBookConfig(expiry_s=dict(settings.lease_expiry_s),
                                           prompt_range=None if prompt_range is None else dict(prompt_range),
                                           max_pending_groups=None if auctions is not None
                                           else settings.max_pending_groups,
                                           lane_reserve=None if auctions is not None
                                           else settings.lane_reserves() or None, cooldown_of=cooldown,
                                           lane_max=lane_max),
                     quota=None if auctions is not None else QuotaController(), clock=clock, auctions=auctions)
    limits.append(EnvGroupCaps(book, dict(settings.targets), batch_groups=settings.batch_groups,
                               lane_batches=settings.lane_max_batches, batch_factor=settings.batch_env_factor))
    cooldown.attach(book)
    book.revise_cooldowns()                 # the cooldowns recorded before this start follow the current ones
    try:
        collector = (LeaseCollector(book) if collector_interval_s is None
                     else LeaseCollector(book, interval_s=collector_interval_s))
        if submit_config is None:
            from reliquary.validator.rl_submit import SubmitConfig

            submit_config = SubmitConfig(
                probation_repeat_audit_rate=getattr(settings, "probation_repeat_audit_rate", 1.0))
        submissions = RlSubmissions(book, grader, config=submit_config, clock=clock)
        if settings.batch_env_factor is not None:
            submissions.buffer.batch_caps = limits[0].batch_caps
        prices = AsyncPriceController(book, dict(settings.targets), settings.cap, settings.planned_tokens_per_period,
                                      start_pool=settings.start_pool, params=settings.price or AsyncPriceParams(),
                                      clock=clock)
        ledger = RlPayLedger(book, submissions, prices,
                             LedgerConfig(task_id=settings.task_id, cap=settings.cap, env_pay_k=settings.env_pay_k,
                                          carry_periods=settings.pay_carry_periods,
                                          carry_max_caps=getattr(settings, "pay_carry_max_caps", 2.0),
                                          outage_fill=getattr(settings, "pay_outage_fill", False),
                                          outage_grace_s=getattr(settings, "pay_outage_grace_s", 600.0),
                                          outage_max_s=getattr(settings, "pay_outage_max_s", 86_400.0),
                                          collector_from=getattr(settings, "payout_rail_from", None)),
                             clock=clock)
    except BaseException:
        book.close()
        raise
    return RlAsync(settings, book, collector, submissions, submissions.buffer, ledger, prices, board)


# --- the trainer link -----------------------------------------------------------------------------------------
def _pack(group) -> str:
    return base64.b64encode(group.pack()).decode("ascii")


TrainerAuth = Callable[[str], Awaitable[bool]]   # a bearer token -> does it open the link
TRAINER_AUTH_TTL_S = 30.0


TRAINER_BEAT_EVERY_S = 60.0


def executor_trainer_auth(task_id: str, *, store=None, clock: Callable[[], float] = time.time,
                          detail: Callable[[], dict | None] | None = None) -> TrainerAuth:
    """Accepts the bearer of an active, unexpired ``trainer`` executor registered for ``task_id``. The registry is
    re-read at most every ``TRAINER_AUTH_TTL_S``, so a revocation lands within that. Each accepted request also
    records the executor's heartbeat (what the platform reads as "the pod is up"), at most once per
    ``TRAINER_BEAT_EVERY_S`` per executor, in a background task whose failure never reaches the request."""
    import hashlib

    if store is None:
        from reliquary.infrastructure import corpus_executor_store as store
    cache: dict[str, Any] = {"at": None, "tokens": {}}
    lock = asyncio.Lock()
    last_beat: dict[str, float] = {}
    pending: set = set()

    async def beat(executor_id: str, at: float) -> None:
        try:
            await store.record_heartbeat(executor_id, at=at, detail=detail() if detail is not None else None)
        except Exception:
            logger.exception("trainer executor heartbeat failed")

    def maybe_beat(executor_id: str) -> None:
        now = clock()
        last = last_beat.get(executor_id)
        if last is not None and now - last < TRAINER_BEAT_EVERY_S:
            return
        last_beat[executor_id] = now
        task = asyncio.ensure_future(beat(executor_id, now))
        pending.add(task)
        task.add_done_callback(pending.discard)

    async def fresh() -> dict[str, tuple[float, str]]:
        async with lock:
            now = clock()
            if cache["at"] is None or now - cache["at"] >= TRAINER_AUTH_TTL_S:
                documents = await store.list_executors()
                cache["tokens"] = {d["token_sha256"]: (float(d["expires_at"]), d.get("executor_id", ""))
                                   for d in documents
                                   if store.scope_of(d) == "trainer" and d.get("task_id") == task_id
                                   and d.get("status") == "active"}
                cache["at"] = now
            return cache["tokens"]

    async def auth(token: str) -> bool:
        try:
            tokens = await fresh()
        except Exception:
            logger.exception("trainer executors unreadable")
            return False
        found = tokens.get(hashlib.sha256(token.encode()).hexdigest())
        if found is None or clock() >= found[0]:
            return False
        if found[1]:
            maybe_beat(found[1])
        return True

    return auth


def trainer_task_profile() -> dict:
    """What a trainer needs to run this controller's profile (``/rl/trainer/config``'s ``profile``): its id, and
    the carried contract when the task runs one (``RELIQUARY_TASK_CONTRACT``), else None. A rented trainer pod is
    started without any profile variable and adopts this one (``async_cli.adopt_task_profile``)."""
    import json

    from reliquary.protocol.profiles import ACTIVE_PROTOCOL_PROFILE, TASK_CONTRACT_ENV_VAR

    path = os.environ.get(TASK_CONTRACT_ENV_VAR)
    contract = json.loads(Path(path).read_text()) if path else None
    return {"profile_id": ACTIVE_PROTOCOL_PROFILE.profile_id, "contract": contract}


def build_rl_trainer_router(rl: RlAsync, *, token: str | None = None, auth: TrainerAuth | None = None,
                            prefix: str = "/rl/trainer") -> APIRouter:
    """The detached async trainer's view of the buffer, the submissions' report, the lease book's checkpoints and
    the prices (``trainer/rl_link.TrainerLink``). Every route needs ``Authorization: Bearer <token>``: the static
    ``token`` and/or a per-pod ``auth`` (one of the two is required)."""
    if token is None and auth is None:
        raise ValueError("the trainer link needs a token or an auth")
    if token is not None and len(token) < 16:
        raise ValueError(f"{TRAINER_TOKEN_ENV} must be at least 16 characters")
    expected = None if token is None else f"Bearer {token}".encode()
    router = APIRouter()

    def refused(status: int, reason: str, detail: str = "") -> JSONResponse:
        return JSONResponse(status_code=status, content={"reason": reason, "detail": detail},
                            headers={"Cache-Control": "no-store"})

    async def authorized(request: Request) -> bool:
        header = request.headers.get("authorization", "")
        if expected is not None and hmac.compare_digest(header.encode(), expected):
            return True
        return auth is not None and header.startswith("Bearer ") and await auth(header[7:])

    def beat_then(op: Callable[[dict], Any], body: dict) -> Any:
        """Any trainer call proves it alive (the outage pay); a failed beat never fails the call."""
        try:
            if getattr(rl, "runtime", None) is None or not rl.runtime.sealed():
                rl.ledger.trainer_beat()
        except Exception:
            logger.exception("trainer beat failed")
        return op(body)

    def route(method: str, path: str, op: Callable[[dict], Any]) -> None:
        async def handler(request: Request) -> JSONResponse:
            if not await authorized(request):
                return refused(401, "unauthorized")
            runtime = getattr(rl, "runtime", None)
            if runtime is not None and method == "POST" and runtime.sealed() and path not in (
                    "runtime/quiesced", "heartbeat"):
                return refused(409, "runtime_quiesced")
            try:
                body = await request.json() if method == "POST" else dict(request.query_params)
                if not isinstance(body, dict):
                    raise ValueError("the body is not an object")
                def invoke():
                    if runtime is None:
                        return False, beat_then(op, body)
                    with rl.book.lock:
                        if method == "POST" and runtime.sealed() and path not in ("runtime/quiesced", "heartbeat"):
                            return True, None
                        if path in ("take", "take_older", "take_exhausted", "audits") and runtime.drain_requested():
                            return False, {"groups": []}
                        return False, beat_then(op, body)

                fenced, result = await asyncio.to_thread(invoke)
                if fenced:
                    return refused(409, "runtime_quiesced")
            except LookupError as exc:
                return refused(404, "unknown", str(exc))
            except (ValueError, TypeError, KeyError) as exc:
                return refused(422, "malformed_request", str(exc))
            except Exception as exc:
                logger.exception("trainer link %s failed", path)
                return refused(500, "internal_error", type(exc).__name__)
            return JSONResponse(content=result, headers={"Cache-Control": "no-store"})

        router.add_api_route(f"{prefix}/{path}", handler, methods=[method])

    def report(b: dict) -> dict:
        matched, subs = b.get("matched_tokens"), b.get("substitutions")
        rl.submissions.report_training(str(b["lease_id"]), rollout_match=[float(m) for m in b["rollout_match"]],
                                       accepted=bool(b["accepted"]), failure_class=b.get("failure_class"),
                                       matched_tokens=None if matched is None else [int(n) for n in matched],
                                       substitutions=None if subs is None else [[(int(p), int(t)) for p, t in s]
                                                                                for s in subs], judged=b.get("judged"))
        return {"ok": True}

    def adopt(b: dict) -> dict:
        rl.book.adopt_checkpoint(int(b["k"]))
        return {"latest": rl.book.latest_checkpoint}

    def take_audits(b: dict) -> dict:
        limit = int(b["limit"])
        if not 0 < limit <= MAX_TRAINER_AUDITS:
            raise ValueError(f"limit must be in [1, {MAX_TRAINER_AUDITS}]")
        return {"groups": [_pack(g) for g in rl.submissions.take_audits(limit)]}

    def report_audit(b: dict) -> dict:
        from reliquary.validator.rl_submit import AuditResult

        passed = b.get("passed")
        if passed is not None and not isinstance(passed, bool):
            raise ValueError("passed is true, false or null")
        failure = b.get("failure_class")
        rl.submissions.report_audit(str(b["lease_id"]), AuditResult(
            passed, None if failure is None else str(failure),
            tuple(float(m) for m in b.get("rollout_match") or ()), bool(b.get("suspect", False))))
        return {"ok": True}

    profile = trainer_task_profile()

    def trainer_config(b: dict) -> dict:
        config = {"task_id": rl.settings.task_id, "run": rl.settings.run,
                  "targets": dict(rl.settings.targets), "latest": rl.book.latest_checkpoint,
                  "profile": profile}
        maximum = getattr(getattr(rl.book, "auctions", None), "limits", {}).get("max_steps")
        if isinstance(maximum, int) and not isinstance(maximum, bool) and maximum > 0:
            config["max_steps"] = maximum
        if rl.settings.order_id is not None:
            config.update(order_id=rl.settings.order_id, wandb=dict(rl.settings.wandb))
        return config

    route("GET", "config", trainer_config)
    route("GET", "latest", lambda b: {"latest": rl.book.latest_checkpoint})
    route("POST", "adopt", adopt)
    def take(b: dict) -> dict:
        rl.trainer_took_batch = True            # the heartbeat detail's phase: "training" from the first take
        return {"groups": [_pack(g) for g in rl.buffer.take(int(b["limit"]))]}

    route("POST", "take", take)
    route("POST", "take_older", lambda b: {"groups": [_pack(g) for g in rl.buffer.take_older(int(b["below_k"]),
                                                                                             int(b["limit"]))]})
    route("POST", "take_exhausted", lambda b: {"groups": [_pack(g) for g in rl.buffer.take_exhausted(
        int(b["max_attempts"]), int(b["limit"]))]})
    route("POST", "release", lambda b: rl.buffer.release([str(i) for i in b["lease_ids"]]) or {"ok": True})
    route("POST", "requeue", lambda b: {"requeued": rl.buffer.requeue()})
    route("GET", "depth", lambda b: {"depth": rl.buffer.depth()})
    route("POST", "report", report)
    route("POST", "audits", take_audits)
    route("POST", "audit", report_audit)
    route("POST", "heartbeat", lambda b: {"ok": True})        # the beat is in every call
    if getattr(rl, "runtime", None) is not None:
        route("GET", "runtime", lambda b: rl.runtime.snapshot())
        route("POST", "drain", rl.runtime.drain)
        route("POST", "runtime/ready", rl.runtime.ready)
        route("POST", "runtime/quiesced", rl.runtime.quiesce)

    def run_keys(b: dict, what: Any, *, use: str) -> list[str]:
        """The trainer writes only its checkpoints: anchor files and deltas of versions after the latest adopted,
        and the index; it deletes only anchor files and deltas."""
        if what is None:
            raise LookupError("no checkpoint bucket on this controller")
        keys = b["keys"]
        if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
            raise ValueError("keys is a list of strings")
        if len(keys) > MAX_TRAINER_KEYS:
            raise ValueError(f"at most {MAX_TRAINER_KEYS} keys per call")
        run = rl.settings.run
        prefix_ = run_prefix(run) + "/"
        if any(len(k.encode()) > MAX_TRAINER_KEY_BYTES for k in keys):
            raise ValueError(f"a key is over {MAX_TRAINER_KEY_BYTES} bytes")
        if any(not k.startswith(prefix_) or ".." in k.split("/") for k in keys):
            raise ValueError(f"keys must be under {prefix_}")
        index = index_key(run)
        latest = rl.book.latest_checkpoint if use == "upload" else None
        from reliquary.shared.training_outputs import metrics_key

        for key in keys:
            if key == metrics_key(run) and use in {"upload", "read"}:
                continue
            version = checkpoint_key_version(run, key)
            if version is None and not (key == index and use != "delete"):
                raise ValueError(f"{key} is not a checkpoint file")
            final_anchor = (version is not None and version == latest and "/anchors/" in key
                            and rl.board is not None and rl.board.allows_final_anchor(version))
            if version is not None and latest is not None and version <= latest and not final_anchor:
                raise ValueError(f"{key}: checkpoint {version} is already adopted (latest {latest})")
        return keys

    def delete_keys(b: dict) -> dict:
        for key in run_keys(b, rl.delete_object, use="delete"):
            rl.delete_object(key)
        return {"ok": True}

    if getattr(rl, "runtime", None) is None:
        # Local supervised trainers publish directly. A presigned write could outlive their drain proof.
        route("POST", "uploads", lambda b: {"urls": {k: rl.presign_put(k)
                                                     for k in run_keys(b, rl.presign_put, use="upload")}})
        route("POST", "reads", lambda b: {"urls": {k: rl.presign_get(k)
                                                   for k in run_keys(b, rl.presign_get, use="read")}})
        route("POST", "deletes", delete_keys)

    async def checkpoint(request: Request) -> JSONResponse:
        """``/rl/checkpoint``'s answer for the trainer's resume (it reaches this listener only)."""
        if not await authorized(request):
            return refused(401, "unauthorized")
        answer = None if rl.board is None else await rl.board.answer()
        if answer is None:
            return refused(503, "unavailable")
        return JSONResponse(content=answer, headers={"Cache-Control": "no-store"})

    router.add_api_route(f"{prefix}/checkpoint", checkpoint, methods=["GET"])
    return router


def trainer_bind(env: Mapping[str, str] = os.environ) -> tuple[str, int]:
    """``RELIQUARY_RL_TRAINER_BIND`` as (host, port): the trainer link's own listener. ValueError for a host that
    is not loopback unless ``RELIQUARY_RL_TRAINER_INSECURE_BIND=1`` (plain HTTP: a private network only)."""
    import ipaddress

    value = str(env.get(TRAINER_BIND_ENV, "")).strip() or DEFAULT_TRAINER_BIND
    host, sep, port = value.rpartition(":")
    if not sep or not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError(f"{TRAINER_BIND_ENV} must be host:port, got {value!r}")
    host = host.strip("[]")
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback and str(env.get(TRAINER_INSECURE_BIND_ENV, "")).strip() != "1":
        raise ValueError(f"{TRAINER_BIND_ENV}={value!r} is not loopback: the trainer link is plain HTTP and its "
                         f"token mints pay; bind it on a private network and set {TRAINER_INSECURE_BIND_ENV}=1, "
                         "or keep it on loopback behind an SSH tunnel")
    return host, int(port)


def build_rl_trainer_app(rl: RlAsync, *, token: str | None = None, auth: TrainerAuth | None = None):
    """The trainer link as its own app, served on ``trainer_bind()`` beside the public one."""
    from fastapi import FastAPI

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(build_rl_trainer_router(rl, token=token, auth=auth))
    return app


# --- routes -----------------------------------------------------------------------------------------------------
def mount_rl_async(server, rl: RlAsync, *, validator_hotkey: str, registration=None,
                   clock: Callable[[], float] = time.time) -> None:
    """Serve the public async routes on ``server`` (a ``ValidatorServer``); each replaces an app route at the same
    path. The trainer link is not among them (``build_rl_trainer_app``, its own listener)."""
    from reliquary.validator.rl_checkpoint import rl_checkpoint_response
    from reliquary.validator.rl_observations import rl_observations_response
    from reliquary.validator.rl_lease_routes import build_rl_lease_router

    router = build_rl_lease_router(book=rl.book, collector=rl.collector, validator_hotkey=validator_hotkey,
                                   registration=registration, clock=clock, submissions=rl.submissions,
                                   pay=rl.ledger, max_episode_body_bytes=episode_body_cap(rl.settings),
                                   admit=lambda env, idx: _lease_admission(rl, env, idx),
                                   task_id=rl.settings.task_id,
                                   prompt_of=lambda env, idx: lease_prompt(rl, env, idx),
                                   prompt_rows=lambda: served_prompt_rows(rl))

    @router.get("/rl/checkpoint")
    async def rl_checkpoint():
        return await rl_checkpoint_response(rl.board)

    @router.get("/rl/observations")
    async def rl_observations(after: str = "0"):
        return await rl_observations_response(rl.observations, after)

    @router.get("/rl/benchmarks")
    async def rl_benchmarks(run_id: str = ""):
        """The run monitor's held-out feed (``eval feed --publish``): the bucket is private, this is its URL."""
        from fastapi.responses import JSONResponse, Response

        from reliquary.eval.run_feed import RUN_ID

        if not RUN_ID.fullmatch(run_id):
            return JSONResponse(status_code=422, content={"reason": "malformed_request"})
        body = None if rl.benchmarks is None else await asyncio.to_thread(rl.benchmarks, run_id)
        if body is None:
            return JSONResponse(status_code=404, content={"reason": "no_feed"})
        return Response(content=body, media_type="application/json", headers={"Cache-Control": "max-age=60"})

    from reliquary.customer_env.rl import mount_rows_routes

    mount_rows_routes(router)

    if rl.settings.episodes:
        from fastapi.responses import JSONResponse as _Json

        from reliquary.validator.rl_async_episodes import episodes_answer

        answer = episodes_answer(rl.settings.episodes, rl.settings.lease_expiry_s)

        @router.get("/rl/episodes")
        async def rl_episodes():
            """The episode envs' blocks this validator grades with (``rl_async_episodes``): the miner builds its
            policies and task prompts from them."""
            return _Json(content=answer, headers={"Cache-Control": "max-age=60"})

    server.mount_rl_lease_router(router)
    if rl.sandbox is not None:
        for sessions in rl.sandbox.routers:
            server.mount_rl_lease_router(sessions)

    from reliquary.validator.rl_miner_submissions import mount_miner_submissions

    mount_miner_submissions(server, rl)


def _single_turn_envs(rl) -> Mapping[str, Any]:
    grader = getattr(getattr(rl, "submissions", None), "grader", None)
    return getattr(grader, "environments", None) or {}


def _signed_episode_sources(rl) -> Mapping[str, Any]:
    """The task source of each signed-episode env (its checker's); a replayed env has none (its miner plays the
    world itself)."""
    grader = getattr(getattr(rl, "submissions", None), "grader", None)
    checkers = getattr(grader, "episodes", None) or {}
    return {name: c.source for name, c in checkers.items() if callable(getattr(getattr(c, "source", None), "prompt", None))}


def lease_prompt(rl, environment: str, prompt_idx: int) -> dict | None:
    """The prompt a lease carries: a single-turn env's text and system turn as the grader renders them, a
    signed-episode env's task prompt; nothing else (no answer, no reward material, no test). None for an env this
    controller does not grade or a replayed env."""
    env = _single_turn_envs(rl).get(environment)
    if env is None:
        source = _signed_episode_sources(rl).get(environment)
        if source is None:
            return None
        text = source.prompt(int(prompt_idx))
        return {"text": text, "system": None} if isinstance(text, str) and text else None
    problem = env.get_problem(int(prompt_idx))
    text = problem.get("prompt") if isinstance(problem, Mapping) else None
    if not isinstance(text, str) or not text:
        return None
    system = problem.get("system") or None
    return {"text": text, "system": system if isinstance(system, str) else None}


def served_prompt_rows(rl) -> dict:
    """``{env: {start, end, exclude?}}`` of the single-turn and signed-episode envs this controller leases (the
    book's ranges)."""
    from reliquary.protocol.rl_prompt_ranges import PromptRows

    ranges = rl.book.config.prompt_range or {}
    out = {}
    for name in (*_single_turn_envs(rl), *_signed_episode_sources(rl)):
        rows = ranges.get(name)
        if isinstance(rows, PromptRows):
            out[name] = {"start": rows.start, "end": rows.end, "exclude": [list(x) for x in rows.exclude]}
        elif isinstance(rows, tuple) and len(rows) == 2:
            out[name] = {"start": int(rows[0]), "end": int(rows[1])}
    return out


async def _lease_admission(rl, environment: str, prompt_idx: int) -> tuple[str, dict] | None:
    """The lease route's ``admit``: an episode env's task needs a fleet that can host its sessions now
    (``RlLeaseSandbox.lease_refusal``); every other lease is the book's alone."""
    sandbox = getattr(rl, "sandbox", None)
    if sandbox is None:
        return None
    return await sandbox.lease_refusal(environment, prompt_idx)


def episode_body_cap(settings: RlAsyncSettings) -> int | None:
    """The inflated ``/rl/submit`` body an episode group may send (None: no episode env, the single-turn cap):
    16 transcripts at their largest plus the tokens, at most ``MAX_EPISODE_SUBMIT_BODY_BYTES``."""
    if not settings.episodes:
        return None
    from reliquary.validator.rl_lease_routes import MAX_EPISODE_SUBMIT_BODY_BYTES

    return MAX_EPISODE_SUBMIT_BODY_BYTES


# --- the verify model at the latest checkpoint -----------------------------------------------------------------
@dataclass
class AuditModel:
    """The validator's verify model, kept at the latest published checkpoint (audits run against the latest, §4.4):
    ``follow_once`` rebuilds the newest version from the board's signed index (``CheckpointSync``) and loads it."""
    model: Any
    sync: Any
    version: int | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    _state: dict | None = None

    async def follow_once(self, board) -> int | None:
        answer = None if board is None else await board.answer()
        if not answer:
            return None
        latest = int(answer["index"]["latest"]["version"])
        if self.version is not None and latest <= self.version:
            return None
        state, version, _ = await asyncio.to_thread(self.sync.sync, answer, self._state, self.version)

        def load() -> None:
            from reliquary.shared.modeling import load_checkpoint_state

            with self.lock:
                load_checkpoint_state(self.model, state)

        await asyncio.to_thread(load)
        self._state, self.version = state, version
        logger.info("audit model at checkpoint %d", version)
        return version

    def audit(self, latest: int | None, submissions, limit: int) -> int | None:
        """Drain audits when the model holds ``latest``; None (nothing run) while it lags."""
        from reliquary.validator.rl_audit import run_rl_audits

        if latest is None or self.version != latest:
            return None
        with self.lock:
            return run_rl_audits(self.model, submissions, limit=limit)


# --- loops ------------------------------------------------------------------------------------------------------
async def _every(step: Callable[[], Any], period: float, name: str) -> None:
    while True:
        try:
            await step()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("rl async %s failed; retrying in %.0fs", name, period)
        await asyncio.sleep(period)


def rl_async_loops(rl: RlAsync, *, archives, audit_model: AuditModel | None = None, audit_limit: int = AUDIT_LIMIT,
                   clock: Callable[[], float] = time.time, every: Mapping[str, float] | None = None,
                   publisher=None, trainer_audits: bool = False, cards=None, spend=None,
                   registry_status=None, closings=None) -> list:
    """The background coroutines of the service (run until cancelled). ``publisher``: the scan log's
    ``ObservationPublisher`` (``rl_observations.scan_publisher``). ``trainer_audits``: the trainer judges the audits
    (``RlSubmissions.take_audits``); the loop here only drops the stale ones. ``cards``: the declared hardware
    broken down per card in the metrics row (``rl_metrics.CardFeed``). ``spend``: a training order's
    ``rl_spend.SpendPublisher``, written after the ledger's settle. ``registry_status``: async, the task's registry
    status; once ``retired`` the auction leases nothing (``RlAuctions.retire``). ``closings``: where a contract
    task on the collector rail writes its closing once nothing can still pay (``RlPayLedger.closing_ready``;
    ``corpus_closing_store.R2ClosingStore``), after the ledger publishes its archives."""
    from reliquary.validator import telemetry
    from reliquary.validator.rl_metrics import METRICS_EVERY_S, controller_metrics
    from reliquary.validator.rl_observations import FLUSH_EVERY_S

    periods = {"expire": EXPIRE_EVERY_S, "audit": AUDIT_EVERY_S, "ledger": LEDGER_EVERY_S, "price": PRICE_EVERY_S,
               "checkpoint": CHECKPOINT_FOLLOW_EVERY_S, "observations": FLUSH_EVERY_S, "metrics": METRICS_EVERY_S,
               "registry": REGISTRY_EVERY_S,
               **dict(every or {})}

    async def expire() -> None:
        await asyncio.to_thread(rl.book.mark_alive)     # first: a stall since the last sweep is our downtime
        expired = await asyncio.to_thread(rl.book.expire_due)
        if expired:
            logger.info("rl leases ended unsubmitted (expired or released): %d", expired)

    async def audit() -> None:
        from reliquary.validator.rl_audit import run_rl_audits

        if trainer_audits:
            await asyncio.to_thread(rl.submissions.drop_stale_audits)
            return
        if audit_model is None:     # no verify model: inconclusive (unpaid, unsanctioned), never a stale verdict
            await asyncio.to_thread(run_rl_audits, None, rl.submissions, limit=audit_limit)
            return
        latest = await asyncio.to_thread(lambda: rl.book.latest_checkpoint)
        await asyncio.to_thread(audit_model.audit, latest, rl.submissions, audit_limit)

    async def ledger() -> None:
        await asyncio.to_thread(rl.ledger.ingest)
        settled = await asyncio.to_thread(rl.ledger.settle)
        for doc in settled:
            logger.info("rl period %d settled: %d hotkeys, scale %.3f", doc["work_period"],
                        len(doc["rewards_by_hotkey"]), doc["scale"])
        if spend is not None:              # first: a failing archive publish does not hold the bill back
            try:
                await spend.write(settled=bool(settled))
            except Exception:
                logger.exception("rl spend summary write failed")
        if archives is not None:
            await rl.ledger.publish(archives)
        if closings is not None and await asyncio.to_thread(rl.ledger.closing_ready):
            from reliquary.validator.corpus_period_settlement import write_closing_document

            task_id = rl.ledger.config.task_id
            # Written once (a conditional put): an object already there is the same task's closing.
            await write_closing_document(closings, rl.ledger.auctions.residual_debts_by_hotkey, task_id, task_id)
            await asyncio.to_thread(rl.ledger.mark_closing_written)
            logger.info("rl task %s: closing written", task_id)

    async def price() -> None:
        now = float(clock())
        if not await asyncio.to_thread(rl.prices.due, now):
            return
        await asyncio.to_thread(lambda: rl.prices.tick(rl.buffer.drain_tick(), rl.book.drain_full(), now,
                                                       lane_full=rl.book.drain_lane_full()))

    async def follow() -> None:
        await audit_model.follow_once(rl.board)

    async def publish() -> None:
        while not publisher.disabled and await publisher.flush() is not None:
            pass

    async def follow_registry() -> None:
        auctions = getattr(rl.book, "auctions", None)
        if auctions is not None and await registry_status() == "retired":
            await asyncio.to_thread(auctions.retire)          # its contracts' state and standing writes

    async def metrics() -> None:
        row = await asyncio.to_thread(controller_metrics, rl, float(clock()), periods["metrics"], cards)
        telemetry.log_training_step(row, step=None)

    loops = [_every(expire, periods["expire"], "expiry sweep"), _every(audit, periods["audit"], "audits"),
             _every(ledger, periods["ledger"], "ledger"), _every(price, periods["price"], "price tick")]
    if telemetry.is_active():
        loops.append(_every(metrics, periods["metrics"], "wandb metrics"))
    if audit_model is not None:
        loops.append(_every(follow, periods["checkpoint"], "audit checkpoint"))
    if publisher is not None:
        loops.append(_every(publish, periods["observations"], "scan log publication"))
    if registry_status is not None:
        loops.append(_every(follow_registry, periods["registry"], "registry status"))
    return loops


# --- the process --------------------------------------------------------------------------------------------------
def _grader_for(names, checkpoint: str, load_kwargs: Mapping[str, Any], episodes: Mapping[str, Any] | None = None,
                blocks: Mapping[str, Any] | None = None):
    """The submission grader and the env prompt ranges, from the run's tokenizer and model config. ``episodes``:
    the signed-episode envs as loaded (``rl_async_episodes.load_episode_environment``): graded by their checkers
    (``GroupGrader.add_episodes``, once the sandbox side is built), prompt range = their block's ``rows``
    (``blocks``; without one, the whole taskset). The
    replayed episode envs of ``names`` (``rl_suite_episodes``) get their checkers here, prompt range = their RL
    range."""
    from types import SimpleNamespace

    from transformers import AutoConfig, GenerationConfig

    from reliquary.environment import load_environment
    from reliquary.protocol.rl_prompt_ranges import rl_prompt_range, rl_prompt_rows
    from reliquary.shared.modeling import (
        force_close_token_ids, load_tokenizer, resolve_eos_token_ids, think_close_token_ids,
    )
    from reliquary.validator.rl_submit import GroupGrader

    tokenizer = load_tokenizer(checkpoint, **load_kwargs)
    config = AutoConfig.from_pretrained(checkpoint, **load_kwargs)
    try:
        generation = GenerationConfig.from_pretrained(checkpoint, **load_kwargs)
    except OSError:
        generation = None
    eos = resolve_eos_token_ids(SimpleNamespace(config=config, generation_config=generation), tokenizer)
    try:
        canonical, think_close = force_close_token_ids(tokenizer), think_close_token_ids(tokenizer)
    except Exception:
        canonical, think_close = (), ()
    from reliquary.validator.rl_suite_episodes import build_suite_checkers, is_replayed_env

    episodes = dict(episodes or {})
    replayed = [name for name in names if name not in episodes and is_replayed_env(name)]
    environments = {name: load_environment(name) for name in names if name not in episodes and name not in replayed}
    vocab = getattr(config, "vocab_size", None) or getattr(getattr(config, "text_config", None), "vocab_size", None)
    from reliquary.validator.rl_submit import PooledScorer

    # Replayed episode envs: the validator replays their worlds (``rl_suite_episodes``, a CPU process pool).
    suites = build_suite_checkers(replayed, tokenizer)
    # Scoring isolated per env, under the window path's wall budget (``PooledScorer``).
    grader = GroupGrader(environments, tokenizer, eos_token_ids=sorted(eos), think_close_ids=think_close,
                         canonical_force_ids=canonical, vocab_size=vocab, scorer=PooledScorer(list(environments)),
                         episodes=suites)
    ranges = {name: rl_prompt_range(name, len(env)) for name, env in environments.items()}
    from reliquary.validator.rl_async_episodes import episode_prompt_rows

    ranges.update({name: episode_prompt_rows(name, (blocks or {}).get(name, {}), len(env))
                   for name, env in episodes.items()})
    ranges.update({name: rl_prompt_rows(name, checker.environment) for name, checker in suites.items()})
    return grader, ranges


def load_episode_environments(settings: RlAsyncSettings, *, build_source=None) -> dict:
    """Each episode env of ``settings`` as loaded (blocking: packages and tasksets)."""
    from reliquary.validator.rl_async_episodes import load_episode_environment

    return {name: load_episode_environment(name, block, build_source=build_source)
            for name, block in settings.episodes.items()}


def renderer_for_checkpoint(checkpoint: str) -> Callable[[Any], Any]:
    """The turn renderer of the run's tokenizer over a policy's harness, tools and surface variant (one per
    combination; variant 0 and no harness: the window validator's). A native harness's is
    ``agentic_swe.NativeRenderers`` of its pin (each episode renders its record 0)."""
    renderers: dict[tuple, Any] = {}

    def renderer_for(policy, variant: int = 0, spec=None):
        """``spec``: one harness of the policy's mix (default: its first, the only one without a mix)."""
        from reliquary.environment.agentic_swe import (
            NativeRenderers, load_turn_renderer, policy_default_harness, policy_pin,
        )

        tools, spec = tuple(policy.tools), spec or policy_default_harness(policy)
        if spec.native:
            pin = policy_pin(policy, spec)
            key = (tools, spec.key, pin["digest"])
            if key not in renderers:
                renderers[key] = NativeRenderers(pin, str(checkpoint))
            return renderers[key]
        key = (tools, spec.key, int(variant))
        if key not in renderers:
            renderers[key] = load_turn_renderer(str(checkpoint), tools=tools, spec=spec, variant=int(variant))
        return renderers[key]

    return renderer_for


def wire_episode_sandbox(rl: RlAsync, config, *, validator_hotkey: str, environments: Mapping[str, Any],
                         renderer_for: Callable[[Any], Any], registration=None, **kwargs):
    """The signed-sandbox side of the episode envs (``rl_async_episodes.build_rl_lease_sandbox`` over the lease
    book) on ``rl``: its checkers grade the episode envs' groups. ``kwargs``: the builder's (tests: fakes)."""
    from reliquary.validator.rl_async_episodes import build_rl_lease_sandbox

    sandbox = build_rl_lease_sandbox(config, validator_hotkey=validator_hotkey, lease_book=rl.book,
                                     environments=environments, policies=rl.settings.episode_policies(),
                                     renderer_for=renderer_for, registration=registration,
                                     task_id=rl.settings.task_id, **kwargs)
    rl.submissions.grader.add_episodes(sandbox.checkers)
    rl.book.sandbox_failure = sandbox.lease_failure      # a lease our sandbox failed is released, not charged
    rl.sandbox = sandbox
    return sandbox


def index_signer_for(wallet, signer_client=None):
    """The checkpoint index's signer: the remote signer's index operation when ``RELIQUARY_SIGNER_URL`` gave one
    (the signer's ``RELIQUARY_SIGNER_RL_RUN`` must name this run), else the local wallet."""
    from reliquary.validator.rl_checkpoint import remote_index_signer, wallet_index_signer

    return remote_index_signer(signer_client) if signer_client is not None else wallet_index_signer(wallet)


def _public_boards(rl: RlAsync, wallet, validator_hotkey: str, signer_client=None):
    """The checkpoint board and the scan log (publisher + board), both over the ``reliquary-public`` bucket and
    signed by the remote signer when ``signer_client`` is given, else by the local wallet. Returns the publisher."""
    from reliquary.infrastructure.storage import public_checkpoint_bucket, public_checkpoint_client
    from reliquary.shared.ckpt_index import index_key
    from reliquary.trainer.ckpt_publisher import R2ObjectStore
    from reliquary.validator.rl_checkpoint import UPLOAD_TTL_SECONDS, RlCheckpointBoard, presigner
    from reliquary.eval.run_feed import feed_key
    from reliquary.validator.rl_observations import ObservationBoard, bucket_io, scan_publisher

    run = rl.settings.run
    client, bucket = public_checkpoint_client(), public_checkpoint_bucket()
    store, presign = R2ObjectStore(client, bucket), presigner(client, bucket)
    rl.presign_put = presigner(client, bucket, UPLOAD_TTL_SECONDS, "put_object")
    rl.presign_get, rl.delete_object = presign, store.delete
    rl.board = RlCheckpointBoard(load_index=lambda: store.get_bytes(index_key(run)),
                                 index_signer=index_signer_for(wallet, signer_client),
                                 validator_hotkey=validator_hotkey, presign=presign)
    put, get = bucket_io(client, bucket)
    rl.public_put = put
    publisher = scan_publisher(rl.book, run=run, task_id=rl.settings.task_id, wallet=wallet, put=put, get=get,
                               signer_client=signer_client)
    rl.observations = ObservationBoard(publisher, presign=presign)
    rl.benchmarks = lambda run_id: store.get_bytes(feed_key(run_id))
    return publisher


def audit_source(env: Mapping[str, str] = os.environ) -> str | None:
    """Where the audit forward runs: ``trainer`` (default: the async trainer judges them on its own weights through
    the trainer link; the validator loads no model), ``remote`` (the proof worker), ``local`` (a device of this
    process) or None (``RELIQUARY_RL_AUDIT_SOURCE=none``: every audit inconclusive). ValueError when both remote and
    local are configured."""
    remote = str(env.get("RELIQUARY_PROOF_EXECUTOR_MODE", "")).strip().lower() == "remote"
    local = bool(str(env.get(AUDIT_DEVICE_ENV, "")).strip())
    if remote and local:
        raise ValueError(f"{AUDIT_DEVICE_ENV} is set while the proof executor is remote: audits run on one of them")
    if remote or local:
        return "remote" if remote else "local"
    chosen = str(env.get(AUDIT_SOURCE_ENV, "")).strip().lower() or "trainer"
    if chosen not in ("trainer", "none"):
        raise ValueError(f"{AUDIT_SOURCE_ENV} must be trainer or none, got {chosen!r}")
    return None if chosen == "none" else "trainer"


def _audit_model(device: str, checkpoint: str, load_kwargs: Mapping[str, Any], validator_hotkey: str,
                 work_dir: Path) -> AuditModel:
    import torch

    from reliquary.constants import ATTN_IMPLEMENTATION
    from reliquary.miner.ckpt_sync import CheckpointSync
    from reliquary.shared.modeling import load_text_generation_model

    model = load_text_generation_model(checkpoint, torch_dtype=torch.bfloat16, attn_implementation=ATTN_IMPLEMENTATION,
                                       **load_kwargs).to(device).eval()
    return AuditModel(model, CheckpointSync(validator_hotkey=validator_hotkey, work_dir=work_dir))


async def run_rl_async_validator(*, wallet, netuid: int, signer_client, http_host: str, http_port: int, entry,
                                 cap: float, checkpoint: str, load_kwargs: Mapping[str, Any] | None = None,
                                 registration_gate: bool = True, subtensor=None, external_ip: str | None = None,
                                 external_port: int | None = None) -> None:
    """Serve the async RL task ``entry`` until interrupted (the weight setter runs beside it, as in window mode)."""
    import uvicorn

    from reliquary.infrastructure.corpus_period_store import R2PeriodArchives
    from reliquary.rl_orders.runtime import (
        ManagedControllerShutdown, requires_owned_training_runtime, supervised_runtime,
    )
    from reliquary.shared.log_levels import unmute_reliquary_loggers
    from reliquary.validator.corpus_settlement import R2Archives
    from reliquary.validator.corpus_validator import _run_corpus_services
    from reliquary.validator.server import ValidatorServer
    from reliquary.validator.service import _validator_state_dir

    order = (getattr(entry, "params", None) or {}).get("training_order")
    if requires_owned_training_runtime(order) and not (
        os.environ.get("RELIQUARY_RL_RUNTIME_ID") and os.environ.get("RELIQUARY_RL_ORDER_SHA256")
    ):
        raise ValueError("a quote-bound training order requires its supervised local runtime")
    unmute_reliquary_loggers()
    load_kwargs = dict(load_kwargs or {})
    settings = rl_async_settings(entry, cap)
    token = os.environ.get(TRAINER_TOKEN_ENV, "").strip()
    bind = trainer_bind() if token else None
    validator_hotkey = wallet.hotkey.ss58_address
    sandbox_config = None
    if settings.episodes:
        from reliquary.validator.sandbox_wiring import SandboxValidatorConfig

        sandbox_config = SandboxValidatorConfig.from_env()
        if sandbox_config is None:
            raise ValueError("set RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE and RELIQUARY_SANDBOX_VALIDATOR_KEY_ID to "
                             f"serve the signed-episode envs {sorted(settings.episodes)}")
    episode_envs = await asyncio.to_thread(load_episode_environments, settings)
    grader, ranges = await asyncio.to_thread(_grader_for, list(settings.targets), checkpoint, load_kwargs,
                                             episode_envs, settings.episodes)
    state_dir = _validator_state_dir()
    state_dir.mkdir(parents=True, exist_ok=True)
    registered = None
    if registration_gate:
        from reliquary.validator.corpus_registration import RegisteredHotkeys, load_registered_hotkeys

        registered = RegisteredHotkeys(load=lambda: load_registered_hotkeys(netuid))
    rl = build_rl_async(settings, path=state_dir / DB_NAME, grader=grader, prompt_range=ranges,
                        coldkey_of=None if registered is None else registered.coldkey)
    training_admission = None
    if order is not None:
        from reliquary.validator.rl_training_orders import TrainingAdmission, load_training_entry

        training_admission = TrainingAdmission(entry, rl.book, load=load_training_entry)
        rl.book.auctions.admission = training_admission.reason
        await training_admission.refresh()
    rl.runtime = supervised_runtime(entry, rl)
    if rl.runtime is not None:
        if rl.book.auctions is None or training_admission is None:
            raise ValueError("a supervised runtime requires a training order with auction admission")
        rl.book.auctions.admission = lambda: rl.runtime.admission_reason() or training_admission.reason()
    from reliquary.validator import telemetry

    telemetry.init(validator_hotkey, {"task_id": settings.task_id, "run": settings.run, "cap": cap,
                                      "targets": dict(settings.targets),
                                      "max_pending_groups": settings.max_pending_groups,
                                      "lane_reserve": settings.lane_reserves(),
                                      "price_mode": getattr(getattr(settings, "price", None), "mode", "per_env"),
                                      "price_tuning": {f: getattr(getattr(settings, "price", None), f, None)
                                                       for f in PRICE_TUNING_FIELDS},
                                      **{key: getattr(settings, key, None) for key in (
                                          "pay_carry_periods", "pay_carry_max_caps", "lane_max_batches",
                                          "batch_env_factor", "pay_outage_fill", "pay_outage_grace_s",
                                          "pay_outage_max_s", "probation_repeat_audit_rate")}},
                   role="controller", version=settings.run)
    publisher = _public_boards(rl, wallet, validator_hotkey, signer_client)
    audit_model, source = None, audit_source()
    if source == "remote":
        from reliquary.validator.remote_rl_audit import RemoteAuditModel

        audit_model = RemoteAuditModel.from_environment()
        logger.info("out-of-zone audits run on the remote proof worker %s", audit_model.worker_id)
    elif source == "local":
        audit_model = await asyncio.to_thread(_audit_model, os.environ[AUDIT_DEVICE_ENV].strip(), checkpoint,
                                              load_kwargs, validator_hotkey, state_dir / "rl-audit-ckpt")
    elif source == "trainer":
        logger.info("out-of-zone audits run on the async trainer (its weights, through the trainer link)")
    else:
        logger.warning("no audit model (%s unset, proof executor not remote): out-of-zone audits conclude "
                       "inconclusive (first scans unpaid, no sanction)", AUDIT_DEVICE_ENV)
    pod_order = training_admission is not None and rl.runtime is None
    if not token and not pod_order:
        logger.warning("%s unset: no trainer link is served; the async trainer cannot connect", TRAINER_TOKEN_ENV)

    if registered is not None:
        if not await registered.refresh():
            logger.warning("subnet registrations unknown at start; miners get 503 until they load")
    if settings.episodes:
        wire_episode_sandbox(rl, sandbox_config, validator_hotkey=validator_hotkey, environments=episode_envs,
                             renderer_for=renderer_for_checkpoint(checkpoint),
                             registration=None if registered is None else registered.reason,
                             require_resources=True)
        await rl.sandbox.start()
    server = ValidatorServer(http_host, http_port, emission_cap=cap)
    mount_rl_async(server, rl, validator_hotkey=validator_hotkey,
                   registration=None if registered is None else registered.reason)
    if pod_order:
        # A training order's pods hold per-pod executor tokens only (never the static one); the public front
        # proxies the trainer link to this port.
        server.app.include_router(build_rl_trainer_router(rl, auth=executor_trainer_auth(
            settings.task_id, detail=lambda: {
                "latest_checkpoint": rl.book.latest_checkpoint,
                "phase": "training" if getattr(rl, "trainer_took_batch", False) else "loading"})))
    from reliquary.validator.miner_setup import DB_NAME as SETUP_DB, MinerSetupStore, build_miner_setup_router
    from reliquary.validator.rl_metrics import CardFeed

    setups = MinerSetupStore(state_dir / SETUP_DB)
    server.mount_rl_lease_router(build_miner_setup_router(
        setups, validator_hotkey=validator_hotkey,
        registration=None if registered is None else registered.reason))
    archives = R2PeriodArchives(guard=R2Archives(served=lambda: (settings.task_id,), served_only=True))
    spend = registry_status = None
    if pod_order:
        from reliquary.validator.rl_spend import SpendPublisher

        spend = SpendPublisher(rl, rl.public_put)         # what the platform bills the order on
        if entry.status == "retired" and rl.book.auctions is not None:
            await asyncio.to_thread(rl.book.auctions.retire)

        async def registry_status() -> str | None:
            from reliquary.infrastructure import task_registry_store

            entries, _ = await task_registry_store.read_registry(strict=False)
            found = entries.get(settings.task_id)
            return None if found is None else found.status
    from reliquary.infrastructure.corpus_closing_store import R2ClosingStore

    closings = R2ClosingStore(guard=R2Archives(served=lambda: (settings.task_id,), served_only=True))
    background = rl_async_loops(rl, archives=archives, audit_model=audit_model, publisher=publisher,
                                trainer_audits=source == "trainer",
                                cards=CardFeed(setups, state_dir / "rl-card-models.json"), spend=spend,
                                registry_status=registry_status, closings=closings)
    if training_admission is not None:
        background.append(training_admission.refresh_forever())
    if rl.runtime is not None:
        async def runtime_limits():
            await asyncio.to_thread(rl.runtime.check_limits)

        background.append(_every(runtime_limits, 1.0, "managed runtime limits"))
    if rl.sandbox is not None:
        background.extend(rl.sandbox.background())
    if registered is not None:
        background.append(registered.refresh_forever())
    if bind is not None:
        trainer_http = uvicorn.Server(uvicorn.Config(build_rl_trainer_app(rl, token=token), host=bind[0],
                                                     port=bind[1], log_level="warning", access_log=False))
        trainer_http.capture_signals = contextlib.nullcontext   # the public server owns the signals
        background.append(trainer_http.serve())
        logger.info("trainer link on %s:%d", *bind)
    if external_ip and (subtensor is not None or signer_client is not None):
        from reliquary.validator.axon import serve_axon_on_chain

        # Through the signer's serve-axon operation when there is one (V1's controller holds no key).
        await serve_axon_on_chain(subtensor, wallet=wallet, netuid=netuid, ip=external_ip,
                                  port=external_port or http_port, signer_client=signer_client)
    else:
        logger.warning("no --external-ip: the axon is not served; miners need --validator-url")
    logger.info("async RL validator: task %s (cap %.3f), run %s, envs %s, latest checkpoint %s",
                settings.task_id, cap, settings.run, dict(settings.targets), rl.book.latest_checkpoint)
    http = uvicorn.Server(uvicorn.Config(server.app, host=http_host, port=http_port, log_level="warning",
                                         access_log=False, timeout_keep_alive=15))
    managed_shutdown = None if rl.runtime is None else ManagedControllerShutdown(rl.runtime)

    async def cleanup() -> None:
        sandbox_error = None
        if managed_shutdown is not None and not managed_shutdown.capture_drain():
            logger.warning("managed controller stop has no durable drain proof; its exit remains non-final")
        if rl.sandbox is not None:
            try:
                await rl.sandbox.stop()
            except Exception as exc:
                logger.exception("rl lease sessions not drained at shutdown")
                if managed_shutdown is not None:
                    sandbox_error = exc
        await publisher.close()
        close_scorer = getattr(getattr(rl.submissions.grader, "scorer", None), "close", None)
        if callable(close_scorer):
            close_scorer()
        await asyncio.to_thread(rl.close)
        telemetry.finish()
        if sandbox_error is not None:
            raise RuntimeError("managed sandbox cleanup did not finish") from sandbox_error
        if managed_shutdown is not None:
            managed_shutdown.cleanup_completed()

    background.append(server._monitor_process_health())
    with contextlib.nullcontext() if managed_shutdown is None else managed_shutdown:
        await _run_corpus_services(http, background, cleanup=cleanup, check_worker_shutdown=managed_shutdown is not None)


__all__ = [
    "ASYNC", "AUDIT_DEVICE_ENV", "AUDIT_SOURCE_ENV", "AuditModel", "MAX_TRAINER_AUDITS", "DB_NAME", "LEASE_MARGIN_PARAM", "LEASE_SPEED_PARAM", "PENDING_PARAM",
    "PLANNED_TOKENS_PARAM", "PRICE_TICK_PARAM", "RL_MODE_ENV", "RUN_ENV", "RlAsync", "RlAsyncSettings", "START_POOL_PARAM",
    "TRAINER_BIND_ENV", "TRAINER_INSECURE_BIND_ENV", "TRAINER_TOKEN_ENV", "WINDOW", "audit_source", "build_rl_async", "build_rl_trainer_app",
    "TrainerAuth", "build_rl_trainer_router", "executor_trainer_auth", "index_signer_for", "mount_rl_async", "rl_async_loops", "rl_async_params",
    "episode_body_cap", "load_episode_environments", "renderer_for_checkpoint", "rl_async_settings", "rl_mode",
    "run_rl_async_validator", "trainer_bind", "wire_episode_sandbox",
]
