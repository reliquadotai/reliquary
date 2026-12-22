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
import logging
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any


from reliquary.agentic.renderers import renderer_for_checkpoint  # noqa: F401 - re-exported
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


__all__ = ["ASYNC", "AUDIT_DEVICE_ENV", "AUDIT_SOURCE_ENV", "AuditModel", "MAX_TRAINER_AUDITS", "DB_NAME",
    "LEASE_MARGIN_PARAM", "LEASE_SPEED_PARAM", "PENDING_PARAM", "PLANNED_TOKENS_PARAM", "PRICE_TICK_PARAM",
    "RL_MODE_ENV", "RUN_ENV", "RlAsync", "RlAsyncSettings", "START_POOL_PARAM", "TRAINER_BIND_ENV",
    "TRAINER_INSECURE_BIND_ENV", "TRAINER_TOKEN_ENV", "WINDOW", "TrainerAuth", "executor_trainer_auth",
    "rl_async_params", "renderer_for_checkpoint"]
