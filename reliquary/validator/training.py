"""GRPO training step for Reliquary v2.1.

Single-step-per-window GRPO implementation: group-relative advantages
computed from the rewards in each ValidSubmission, PPO-clipped surrogate
loss, KL penalty against a frozen reference model (the validator's
starting checkpoint). Linear warmup + flat LR schedule.

By default, uses miner-provided token log-probs (from the GRAIL commit) as
π_old. Production can instead pass the published behavior model and recompute
π_old independently; the KL reference remains a separate policy.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import threading
import time
import warnings
from typing import Any, NamedTuple, Optional

import torch
import torch.utils.checkpoint

from reliquary.validator import optimizer_state, telemetry
from reliquary.constants import (
    ADAM_BETA2, GRAD_CLIP_NORM, GRAD_NORM_SKIP_THRESHOLD, KL_BETA, LEARNING_RATE,
    LR_WARMUP_WINDOWS,
    MICROBATCH_MAX_PADDED_TOKENS, PPO_CLIP_EPSILON_HIGH, PPO_CLIP_EPSILON_LOW,
    PPO_DUAL_CLIP_C,
    LR_RESTART_REWARMUP_WINDOWS,
    PPO_RATIO_OUTSIDE_CLIP_SKIP_THRESHOLD,
    UNPAD_SYNC_CACHE,
)

logger = logging.getLogger(__name__)


_UNPAD_MISSING = object()


def _install_unpad_sync_cache() -> bool:
    """Memoize transformers' ``_get_unpad_data`` per (mask tensor, version).

    Every flash-attention decoder layer calls the helper on the SAME mask
    tensor once per pass (36 layers, in the forward and again in the
    gradient-checkpoint recompute), and each call pays an implicit
    host<->device sync inside ``torch.nonzero`` — on the order of a thousand
    pipeline stalls per train_step for identical results (py-spy profile
    2026-08-20: 12% self time; the live A/B after deploy is the
    authoritative number). A single-slot, thread-local cache keyed on tensor
    identity + ``_version`` returns the SAME tensors (bit-identical, pure
    memoization); ``max_seqlen`` is materialized to a Python int once so
    downstream flash-attn kernels stop re-syncing on the 0-dim tensor at
    every layer. Thread-local: the CUDA autograd worker running the
    recompute gets its own slot (1 miss + 35 hits per replay). In-place
    mask mutation bumps ``_version`` and invalidates. Returns True if
    installed.
    """
    if not UNPAD_SYNC_CACHE:
        return False
    try:
        import transformers.modeling_flash_attention_utils as mfa
    except Exception:  # transformers absent in some test envs
        return False
    original = getattr(mfa, "_get_unpad_data", None)
    if original is None or getattr(original, "_reliquary_unpad_cache", False):
        return original is not None
    try:
        # Arity self-test: if a transformers upgrade ever changes the return
        # shape, stay on stock behavior instead of crashing mid-train_step.
        probe = original(torch.tensor([[1, 1, 0]]))
        if len(probe) != 3:
            raise TypeError(f"expected 3-tuple, got {len(probe)}")
    except Exception:
        logger.exception(
            "unpad sync cache NOT installed: _get_unpad_data contract "
            "changed; running stock (slower, correct)"
        )
        return False
    slot = threading.local()

    def _cached_get_unpad_data(attention_mask):
        version = attention_mask._version
        if (
            getattr(slot, "mask", _UNPAD_MISSING) is attention_mask
            and slot.version == version
        ):
            return slot.result
        # version snapshotted BEFORE the compute: a mutation racing the
        # compute leaves a version mismatch -> fail-closed (recompute).
        indices, cu_seqlens, max_seqlen = original(attention_mask)
        if isinstance(max_seqlen, torch.Tensor):
            # One sync now instead of one per layer at kernel launch; the
            # value is identical (the helper's contract is an int anyway).
            max_seqlen = int(max_seqlen)
        result = (indices, cu_seqlens, max_seqlen)
        # Strong reference pins the tensor so identity cannot be recycled
        # while the entry is live; replaced wholesale on the next new mask.
        slot.mask = attention_mask
        slot.version = version
        slot.result = result
        return result

    def _clear():
        # Drop the slot's pinned tensors (mask + indices ~1 MB GPU per
        # thread). Called at the end of train_step so the memory returns
        # to an allocator already living at the fragmentation cliff.
        for attr in ("mask", "version", "result"):
            if hasattr(slot, attr):
                delattr(slot, attr)

    _cached_get_unpad_data._reliquary_unpad_cache = True
    _cached_get_unpad_data._reliquary_original = original
    _cached_get_unpad_data._reliquary_clear = _clear
    mfa._get_unpad_data = _cached_get_unpad_data
    logger.info("unpad sync cache installed on transformers flash-attention")
    return True


def _clear_unpad_sync_cache() -> None:
    """Release the calling thread's cached unpad slot, if the cache is on."""
    try:
        import transformers.modeling_flash_attention_utils as mfa
    except Exception:
        return
    clear = getattr(
        getattr(mfa, "_get_unpad_data", None), "_reliquary_clear", None
    )
    if callable(clear):
        clear()


_UNPAD_CACHE_INSTALLED = _install_unpad_sync_cache()

# ---------------------------------------------------------------------------
# Module-global state — persists across train_step calls for the same model
# ---------------------------------------------------------------------------

_optimizer: Optional["torch.optim.Optimizer | _MasterWeightOptimizer"] = None
_scheduler: Optional[torch.optim.lr_scheduler.LambdaLR] = None
_optimizer_model_id: Optional[int] = None
_state_writer: Optional[optimizer_state.SnapshotWriter] = None
# Set by the fsdp2 trainer backend (reliquary.trainer.distributed); None means
# one process, today's path byte for byte.
_DIST = None

KL_STAT_MAX_KEYS = frozenset({
    "max", "log_ratio_abs_max", "ppo_log_ratio_abs_max", "pi_old_claim_abs_error_max",
    "draw_rollout_mismatch_max",
})


def _microbatch_budget() -> int:
    """Padded tokens per micro-batch; RELIQUARY_TRAINER_MICROBATCH_TOKENS
    lowers it without a code change (fsdp2 has no OOM halving retry)."""
    raw = os.environ.get("RELIQUARY_TRAINER_MICROBATCH_TOKENS", "").strip()
    if not raw:
        return MICROBATCH_MAX_PADDED_TOKENS
    value = int(raw, 10)
    if value < 1:
        raise ValueError("RELIQUARY_TRAINER_MICROBATCH_TOKENS must be positive")
    return value


def configure_distributed(ctx) -> None:
    global _DIST
    _DIST = ctx


class TrainingStepSkipped(RuntimeError):
    """A deliberately rejected optimizer step that must not be published."""

    def __init__(
        self,
        reason: str,
        grad_norm: float,
        *,
        metrics: dict[str, float] | None = None,
    ) -> None:
        super().__init__(f"{reason}: grad_norm={grad_norm}")
        self.reason = reason
        self.grad_norm = grad_norm
        self.metrics = dict(metrics or {})


def _use_8bit_optimizer(params) -> bool:
    """Whether to build the bitsandbytes paged 8-bit optimizer.

    All three conditions must hold: the profile asks for it, CUDA is present,
    and the parameters themselves live there — GPU availability alone must not
    select a CUDA-only optimizer for host-resident parameters.

    Lazy import so tests can monkeypatch reliquary.constants.
    """
    from reliquary.constants import OPTIMIZER_STATE_8BIT

    params = list(params)
    if not OPTIMIZER_STATE_8BIT:
        return False
    return (
        torch.cuda.is_available()
        and bool(params)
        and all(parameter.device.type == "cuda" for parameter in params)
    )


def _build_optimizer(params) -> torch.optim.Optimizer:
    """CUDA parameters get a bitsandbytes paged optimizer: PagedAdamW8bit
    when OPTIMIZER_STATE_8BIT, else 32-bit PagedAdamW — full-precision
    moments the profile asks for, host-paged so they cost ~nothing resident.
    torch.optim.AdamW is only the no-CUDA / no-bitsandbytes fallback: on
    bf16 params its moments silently inherit bf16 (measured H100 08-12:
    bf16 state, +15.1 GB resident, 37.9 GB step peak vs 16.7 GB paged), so
    it is neither the small nor the precise option.
    """
    params = list(params)
    cuda_params = (
        torch.cuda.is_available()
        and bool(params)
        and all(parameter.device.type == "cuda" for parameter in params)
    )
    if cuda_params:
        use_8bit = _use_8bit_optimizer(params)
        try:
            import bitsandbytes as bnb  # type: ignore[import-not-found]
            cls = bnb.optim.PagedAdamW8bit if use_8bit else bnb.optim.PagedAdamW
            logger.info("Using bitsandbytes %s", cls.__name__)
            return cls(
                params,
                lr=LEARNING_RATE,
                betas=(0.9, ADAM_BETA2),
                eps=1e-8,
                weight_decay=0.01,
            )
        except ImportError:
            logger.warning(
                "bitsandbytes not available — falling back to torch.optim."
                "AdamW (moments inherit the params' dtype)"
            )
    return torch.optim.AdamW(
        params,
        lr=LEARNING_RATE,
        betas=(0.9, ADAM_BETA2),
        eps=1e-8,
        weight_decay=0.01,
    )


def _use_master_weights(params) -> bool:
    """Whether to step fp32 copies: the profile asks for it and some parameter
    is stored below fp32. Lazy import so tests can monkeypatch the flag."""
    from reliquary.constants import OPTIMIZER_MASTER_WEIGHTS

    return OPTIMIZER_MASTER_WEIGHTS and any(
        parameter.dtype in (torch.bfloat16, torch.float16) for parameter in params
    )


# Parameters whose gradients are widened to fp32 per inner step: 1 GiB of
# transient, instead of 4 bytes per parameter for the whole model at once.
_MASTER_STEP_CHUNK_NUMEL = 1 << 28


class _MasterWeightOptimizer:
    """The inner optimizer steps fp32 masters; the model keeps its bf16 weights.

    Forward and backward are unchanged, so the model always holds exactly the
    weights that get published. Each step widens the gradient onto the master,
    steps there and writes the rounded master back, so updates smaller than a
    bf16 ulp accumulate instead of rounding away. A restart rebuilds the
    masters from the published bf16 weights.
    """

    def __init__(self, params, build) -> None:
        self.params = list(params)
        self.masters = [
            torch.nn.Parameter(parameter.detach().to(torch.float32, copy=True))
            for parameter in self.params
        ]
        self.inner = build(self.masters)

    @property
    def param_groups(self):
        return self.inner.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for parameter in self.params:
            if parameter.grad is None:
                continue
            if set_to_none:
                parameter.grad = None
            else:
                parameter.grad.detach_()
                parameter.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        # The inner optimizer skips parameters without a gradient, so stepping
        # one chunk at a time still updates every parameter exactly once.
        pending, numel = [], 0
        for parameter, master in zip(self.params, self.masters):
            if parameter.grad is None:
                continue
            master.grad = parameter.grad.to(torch.float32)
            pending.append((parameter, master))
            numel += parameter.numel()
            if numel >= _MASTER_STEP_CHUNK_NUMEL:
                self._step_chunk(pending)
                pending, numel = [], 0
        if pending:
            self._step_chunk(pending)

    def _step_chunk(self, pending) -> None:
        self.inner.step()
        for parameter, master in pending:
            parameter.copy_(master)
            master.grad = None


def _lazy_init(model, global_step_hint: int | None = None) -> bool:
    """Create optimizer + scheduler on first call for a given model. No-op
    on subsequent calls with the same model. The reference model used for
    KL is no longer built here — it's passed in by the caller (typically
    ``ValidationService.verify_model``) and refreshed externally on each
    publish.
    """
    global _optimizer, _scheduler, _optimizer_model_id
    if _optimizer_model_id == id(model):
        return True

    try:
        if _DIST is not None:
            _reshard_fsdp(model)
        params = list(model.parameters())
    except (AttributeError, TypeError):
        logger.warning("_lazy_init: model has no .parameters(); skipping init")
        return False
    if not params:
        logger.warning("_lazy_init: model.parameters() is empty; skipping init")
        return False

    if _DIST is not None:
        from torch.distributed.tensor import DTensor

        unsharded = [name for name, p in model.named_parameters() if not isinstance(p, DTensor)]
        if unsharded:
            raise RuntimeError(f"fsdp2 optimizer would step unsharded weights: {unsharded[:5]}")
        # FSDP2 shards are fp32 masters already; bitsandbytes cannot step
        # sharded tensors.
        _optimizer = torch.optim.AdamW(
            params, lr=LEARNING_RATE, betas=(0.9, ADAM_BETA2), eps=1e-8, weight_decay=0.01,
        )
    elif _use_master_weights(params):
        _optimizer = _MasterWeightOptimizer(params, _build_optimizer)
        logger.info(
            "fp32 master weights for %d parameters",
            sum(parameter.numel() for parameter in params),
        )
    else:
        _optimizer = _build_optimizer(params)

    hint = max(0, int(global_step_hint or 0))
    restored = hint > 0 and _restore_optimizer_state(hint)
    rewarmup = LR_RESTART_REWARMUP_WINDOWS if hint > 0 and not restored else 0

    def _lr_lambda(step: int) -> float:
        # Linear warmup, then FLAT — DAPO's schedule (§4.1: AdamW, constant
        # 1e-6, linear warmup). No decay term: a run must be stoppable on
        # evidence, not extinguished by a horizon nobody re-derives.
        base = (
            (step + 1) / LR_WARMUP_WINDOWS
            if step < LR_WARMUP_WINDOWS
            else 1.0
        )
        if rewarmup > 0 and step >= hint:
            # Same-run restart: schedule position was restored, but the
            # Adam moments were not (no matching snapshot) — a short ramp over the first
            # ``rewarmup`` windows after boot lets them re-estimate before
            # full LR ((r+1)-denominator: exactly r windows run reduced).
            base *= min(1.0, (step - hint + 1) / (rewarmup + 1))
        return base

    scheduled = (
        _optimizer.inner if isinstance(_optimizer, _MasterWeightOptimizer)
        else _optimizer
    )
    _scheduler = torch.optim.lr_scheduler.LambdaLR(scheduled, _lr_lambda)
    if hint > 0:
        # Restored position: ``hint`` is the EXACT scheduler step count the
        # published checkpoint carried in its profile (never derived from
        # checkpoint numbers — this run's counter was inherited across a
        # weight reset, so checkpoint_n is not a step count). Replaying the
        # warmup on every restart threw away ~10 windows of full-LR updates
        # per crash.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=(
                    r"Detected call of `lr_scheduler\.step\(\)` before "
                    r"`optimizer\.step\(\)`"
                ),
                category=UserWarning,
                module=r"torch\.optim\.lr_scheduler",
            )
            for _ in range(hint):
                _scheduler.step()
        logger.info(
            "LR schedule restored to step %d (same-run restart; re-warmup "
            "over %d windows; lr factor %.4f)", hint, rewarmup,
            _lr_lambda(hint),
        )
    _optimizer_model_id = id(model)
    logger.info("Training state initialised (optimizer, scheduler)")
    return True


def _reshard_fsdp(model) -> None:
    """Register every FSDP2 unit's sharded parameters again. After a forward FSDP2 leaves the unsharded weights
    registered on a unit that does not reshard (the base, ``reshard_after_forward=False``) and on one called outside
    the root's forward (the LM head): an optimizer built from them steps buffers FSDP2 refills from the shards and
    frees, never the shards themselves (teutonic-rl-async-v1, until 2026-10-24: embed_tokens, model.norm and lm_head
    never moved, and the optimizer-state snapshot read freed storage)."""
    from torch.distributed.fsdp import FSDPModule

    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.reshard()


def _stepped():
    """The tensors the optimizer steps (FSDP2 shards or fp32 masters) and the optimizer that holds their state."""
    if isinstance(_optimizer, _MasterWeightOptimizer):
        return _optimizer.masters, _optimizer.inner
    return [p for group in _optimizer.param_groups for p in group["params"]], _optimizer


def _rank_world() -> tuple[int, int]:
    return (_DIST.rank, _DIST.world_size) if _DIST is not None else (0, 1)


def _all_ranks_agree(ok: bool) -> bool:
    if _DIST is None:
        return ok
    flag = torch.tensor([1 if ok else 0], device=_DIST.device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    return bool(flag.item())


def _restore_optimizer_state(hint: int) -> bool:
    """Load this rank's snapshot at schedule step *hint* if every rank has a valid one (collective under FSDP2)."""
    root = optimizer_state.state_dir()
    if root is None:
        return False
    params, optimizer = _stepped()
    rank, world = _rank_world()
    snap, reason = None, "no snapshot"
    try:
        snap = optimizer_state.load(root, rank, world, hint)
        if snap is not None:
            reason = optimizer_state.check(params, snap, hint)
    except Exception as exc:  # noqa: BLE001 - a bad snapshot means a re-warmup, not a crash
        reason = f"unreadable ({exc})"
    if not _all_ranks_agree(reason is None):
        logger.warning("optimizer state not restored at step %d (rank %d: %s)", hint, rank,
                       reason or "another rank has none")
        return False
    optimizer_state.restore(params, optimizer, snap)
    logger.info("optimizer state restored at step %d (Adam moments and fp32 masters; no re-warmup)", hint)
    return True


def _save_optimizer_state() -> None:
    """Snapshot to host now, write in the background; never fails the step."""
    global _state_writer
    root = optimizer_state.state_dir()
    if root is None or _scheduler is None:
        return
    try:
        if _state_writer is None:
            _state_writer = optimizer_state.SnapshotWriter(root, *_rank_world())
        _state_writer.wait()
        started = time.monotonic()
        params, optimizer = _stepped()
        _state_writer.submit(optimizer_state.snapshot(params, optimizer, int(_scheduler.last_epoch)))
        logger.info("optimizer state copied to host at step %d in %.1f s", int(_scheduler.last_epoch),
                    time.monotonic() - started)
    except Exception:  # noqa: BLE001
        logger.exception("optimizer state snapshot failed")


def current_lr_schedule_step() -> int | None:
    """Exact scheduler position (steps taken), or None before first init.

    Written into the checkpoint profile at publish and restored verbatim at
    resume — the ONLY safe source for the schedule position (checkpoint
    numbers are not step counts: this run inherited its counter across a
    weight reset, and publish cadence has changed across protocol versions).
    """
    return int(_scheduler.last_epoch) if _scheduler is not None else None


def reset_training_state() -> None:
    """Clear the module-level singletons. Used by tests to start fresh.

    Production code should never call this — it throws away optimiser
    momentum.
    """
    global _optimizer, _scheduler, _optimizer_model_id, _state_writer
    if _state_writer is not None:
        _state_writer.wait()
    _optimizer = None
    _scheduler = None
    _optimizer_model_id = None
    _state_writer = None


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable without a model)
# ---------------------------------------------------------------------------

def _compute_advantages(rewards: list[float]) -> list[float]:
    """Group-relative normalized advantages.

    mean = mean(rewards); std = pop-std(rewards); return (r - mean) / std.
    Degenerate group (std == 0) → all zeros (no signal, group will be skipped).
    """
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / n
    variance = sum((r - mean) ** 2 for r in rewards) / n
    std = variance ** 0.5
    if std < 1e-8:
        return [0.0] * n
    return [(r - mean) / std for r in rewards]


def _is_masked_from_loss(rollout) -> bool:
    """Whether this rollout is masked out of the policy update (DAPO overlong
    filtering). Its ending is a BUDGET ARTEFACT, not the model's choice, so it
    contributes no PPO or KL gradient and its forward is skipped entirely. Two
    shapes qualify:

      * ``forced``   — math: BFT fired, the answer is an injected guess;
      * ``truncated`` — code: ran to the cap without EOS, so no usable code block.

    Both grade ~0 and therefore hand the gradient a negative advantage that
    teaches "generating long is punished" — the exact mechanism by which the
    first 2B run learned to shorten its math reasoning. Masking only the forced
    case would leave that pathology in place for code, where truncation runs at
    ~10%.

    Read from the rollout's validator-set metadata, NEVER inferred from its
    advantage being 0.0: a legitimate advantage is exactly 0 whenever a reward
    equals its group mean (common with fractional code rewards), and skipping
    those would silently drop their KL term and skew the N_e normalisation.

    All mask flags now default off: filtering was superseded by the soft
    overlong punishment in ``_training_rewards`` (masking made non-termination
    gradient-free — the ckpt84 rumination collapse). The flags remain as
    emergency kill switches.
    """
    from reliquary.constants import (
        MASK_BUDGET_ENDED_FROM_LOSS,
        MASK_CODE_TRUNCATED_FROM_LOSS,
        MASK_MATH_FORCED_FROM_LOSS,
    )

    meta = (getattr(rollout, "commit", None) or {}).get("rollout", {}) or {}
    if bool(meta.get("forced")):
        return (
            MASK_BUDGET_ENDED_FROM_LOSS
            or MASK_MATH_FORCED_FROM_LOSS
        )
    if bool(meta.get("truncated")):
        return (
            MASK_BUDGET_ENDED_FROM_LOSS
            or MASK_CODE_TRUNCATED_FROM_LOSS
        )
    return False


def _shape_advantages(rollouts, advantages):
    """Two-sided length shaping, on ADVANTAGES only (the σ-gate stays on raw
    correctness). Overrides an advantage to −SHAPE_PENALTY when:
      * overlong       — the rollout is cap-truncated; or
      * under-thinking — a non-forced rollout finished early
        (completion_length < SHAPE_LEN_FRAC·BFT_THINKING_BUDGET) and is wrong.
    All inputs are validator-determined (reward re-graded, completion_length
    schema-checked, forced/truncated validator-set). SHAPE_PENALTY == 0 disables
    it.

    Separately, when ``MASK_BUDGET_ENDED_FROM_LOSS`` is set, a forced (BFT-hit)
    rollout's advantage is zeroed — masked from the policy update so the model
    is not taught to shorten its reasoning to dodge the forced-answer penalty.
    Independent of SHAPE_PENALTY. The group mean/std (computed in
    _compute_advantages over the FULL group) and the σ-gate are untouched, so
    only the gradient changes, not the baseline or the reward. The actual skip is
    driven by ``_is_masked_from_loss`` reading the rollout's metadata, not by this
    zero — a legitimate advantage is exactly 0 whenever a reward equals its group
    mean."""
    from reliquary.constants import (
        MASK_BUDGET_ENDED_FROM_LOSS,
        MASK_CODE_TRUNCATED_FROM_LOSS,
        MASK_MATH_FORCED_FROM_LOSS,
        BFT_THINKING_BUDGET,
        SHAPE_LEN_FRAC,
        SHAPE_PENALTY,
    )

    if (
        SHAPE_PENALTY <= 0
        and not MASK_BUDGET_ENDED_FROM_LOSS
        and not MASK_MATH_FORCED_FROM_LOSS
        and not MASK_CODE_TRUNCATED_FROM_LOSS
    ):
        return advantages
    early_cap = SHAPE_LEN_FRAC * BFT_THINKING_BUDGET
    shaped = list(advantages)
    for i, r in enumerate(rollouts):
        meta = (getattr(r, "commit", None) or {}).get("rollout", {}) or {}
        if _is_masked_from_loss(r):
            shaped[i] = 0.0                     # masked from the loss (DAPO)
            continue                            # and never length-shaped
        if meta.get("forced"):
            continue                            # legacy: forced not length-shaped
        if SHAPE_PENALTY <= 0:
            continue                            # length shaping off
        if meta.get("truncated"):
            shaped[i] = -SHAPE_PENALTY          # overlong (cap-truncated)
            continue
        correct = float(getattr(r, "reward", 0.0)) > 0.5
        clen = int(meta.get("completion_length", 0))
        if clen < early_cap and not correct:
            shaped[i] = -SHAPE_PENALTY          # under-thinking (early + wrong)
    return shaped


def _overlong_penalty(length: int, soft: int, hard: int) -> float:
    """DAPO Eq. 13: 0 up to *soft*, linear down to −1 at *hard*, floored at −1."""
    if length <= soft:
        return 0.0
    if length >= hard or hard <= soft:
        return -1.0
    return -(length - soft) / float(hard - soft)


def _overlong_bounds(env_name: str) -> tuple[int, int]:
    """Penalty ramp bounds for an env: the last CACHE tokens before its cap."""
    from reliquary.constants import (
        OVERLONG_PENALTY_CACHE_TOKENS,
        max_new_tokens_for_environment,
    )

    hard = int(max_new_tokens_for_environment(env_name or ""))
    return max(0, hard - OVERLONG_PENALTY_CACHE_TOKENS), hard


def _training_rewards(rollouts) -> list[float]:
    """Rewards used for advantage computation only. ``rollout.reward`` — the
    graded reward driving the σ-gate, auction and emission — is never modified,
    so nothing miner-facing moves.

    Two validator-only corrections (DAPO §3.4 soft overlong punishment):

      * a BFT-forced rollout's grade comes from injected tokens the policy never
        sampled (~43% lucky-correct), so its base reward is zeroed and it pays
        the full penalty — flat, because its length is a protocol constant, and
        a length ramp would let group normalization blow tiny sampled-answer
        length differences up into full-size advantages;
      * a rollout that ran into the last CACHE tokens before the env cap pays a
        linear ramp to −factor, correct or not — being right in 15k tokens must
        score below being right in 5k, or convergence is never taught.
    """
    from reliquary.constants import (
        OVERLONG_PENALTY_FACTOR,
        TRAIN_FORCED_REWARD_ZERO,
    )

    shaped = []
    for rollout in rollouts:
        meta = (getattr(rollout, "commit", None) or {}).get("rollout", {}) or {}
        reward = float(getattr(rollout, "reward", 0.0))
        if bool(meta.get("forced")):
            base = 0.0 if TRAIN_FORCED_REWARD_ZERO else reward
            shaped.append(base - OVERLONG_PENALTY_FACTOR)
            continue
        penalty = 0.0
        if OVERLONG_PENALTY_FACTOR > 0.0:
            soft, hard = _overlong_bounds(getattr(rollout, "env_name", ""))
            length = len(_completion_token_logprobs(rollout))
            penalty = OVERLONG_PENALTY_FACTOR * _overlong_penalty(
                length, soft, hard,
            )
        shaped.append(reward + penalty)
    return shaped


def _overlong_training_metrics(plan) -> dict[str, float]:
    """Describe how the soft overlong punishment reshaped training rewards."""
    from reliquary.constants import (
        OVERLONG_PENALTY_FACTOR,
        TRAIN_FORCED_REWARD_ZERO,
    )

    total = 0
    forced_zeroed = 0
    changed = 0
    delta_sum = 0.0
    for group, _advantages, _scale in plan:
        shaped = _training_rewards(group.rollouts)
        for rollout, value in zip(group.rollouts, shaped):
            total += 1
            raw = float(getattr(rollout, "reward", 0.0))
            meta = (
                (getattr(rollout, "commit", None) or {}).get("rollout", {})
                or {}
            )
            if meta.get("forced") and TRAIN_FORCED_REWARD_ZERO:
                forced_zeroed += 1
            if value != raw:
                changed += 1
            delta_sum += value - raw
    denominator = max(1, total)
    return {
        "train/overlong_penalty_factor": OVERLONG_PENALTY_FACTOR,
        "train/overlong_rollout_count": float(total),
        "train/overlong_forced_zeroed_ratio": forced_zeroed / denominator,
        "train/overlong_changed_ratio": changed / denominator,
        "train/overlong_reward_delta_mean": delta_sum / denominator,
    }


def _shaping_training_metrics(plan) -> dict[str, float]:
    """Describe how often length shaping changes the surviving train plan."""
    from reliquary.constants import (
        BFT_THINKING_BUDGET,
        SHAPE_LEN_FRAC,
        SHAPE_PENALTY,
    )

    total = 0
    overlong = 0
    underthinking = 0
    forced_exempt = 0
    changed = 0
    signed_delta = 0.0
    absolute_delta = 0.0
    early_cap = SHAPE_LEN_FRAC * BFT_THINKING_BUDGET

    for group, shaped_advantages, _scale in plan:
        raw_advantages = _compute_advantages([
            float(rollout.reward) for rollout in group.rollouts
        ])
        for rollout, raw, shaped in zip(
            group.rollouts, raw_advantages, shaped_advantages
        ):
            total += 1
            meta = (getattr(rollout, "commit", None) or {}).get(
                "rollout", {}
            ) or {}
            if meta.get("truncated"):
                overlong += 1
            elif meta.get("forced"):
                forced_exempt += 1
            elif (
                int(meta.get("completion_length", 0)) < early_cap
                and float(getattr(rollout, "reward", 0.0)) <= 0.5
            ):
                underthinking += 1
            delta = float(shaped) - float(raw)
            if abs(delta) > 1e-12:
                changed += 1
            signed_delta += delta
            absolute_delta += abs(delta)

    denominator = max(1, total)
    return {
        "train/shaping_penalty": SHAPE_PENALTY,
        "train/shaping_len_frac": SHAPE_LEN_FRAC,
        "train/shaping_rollout_count": float(total),
        "train/shaping_overlong_ratio": overlong / denominator,
        "train/shaping_underthinking_ratio": underthinking / denominator,
        "train/shaping_forced_exempt_ratio": forced_exempt / denominator,
        "train/shaping_changed_ratio": changed / denominator,
        "train/shaping_advantage_delta_mean": signed_delta / denominator,
        "train/shaping_advantage_abs_delta_mean": absolute_delta / denominator,
    }


def _training_environment_metrics(batches, plan) -> dict[str, float]:
    """Expose reward and gradient-signal balance for each trusted env."""
    buckets: dict[str, dict[str, float]] = {}

    def env_key(rollout) -> str:
        raw_value = getattr(rollout, "env_name", "")
        raw = (
            raw_value.lower()
            if isinstance(raw_value, str) and raw_value
            else "unknown"
        )
        cleaned = "".join(
            char if char.isalnum() or char == "_" else "_" for char in raw
        ).strip("_")
        return cleaned or "unknown"

    def bucket_for(rollout) -> dict[str, float]:
        return buckets.setdefault(env_key(rollout), {
            "groups": 0.0,
            "rollouts": 0.0,
            "reward_sum": 0.0,
            "reward_sq_sum": 0.0,
            "reward_min": math.inf,
            "reward_max": -math.inf,
            "reward_nonzero": 0.0,
            "raw_completion_tokens": 0.0,
            "trainable_completion_tokens": 0.0,
            "plan_groups": 0.0,
            "plan_rollouts": 0.0,
            "abs_adv_weighted_tokens": 0.0,
        })

    for batch in batches:
        for group in batch:
            if not group.rollouts:
                continue
            group_bucket = bucket_for(group.rollouts[0])
            group_bucket["groups"] += 1.0
            for rollout in group.rollouts:
                current = bucket_for(rollout)
                reward = float(rollout.reward)
                old = _completion_token_logprobs(rollout)
                meta = (rollout.commit or {}).get("rollout", {}) or {}
                prompt_length = int(meta.get("prompt_length", 0) or 0)
                trainable_tokens = _trainable_completion_count(
                    rollout, prompt_length, len(old)
                )
                current["rollouts"] += 1.0
                current["reward_sum"] += reward
                current["reward_sq_sum"] += reward * reward
                current["reward_min"] = min(current["reward_min"], reward)
                current["reward_max"] = max(current["reward_max"], reward)
                current["reward_nonzero"] += float(reward > 0.0)
                current["raw_completion_tokens"] += len(old)
                current["trainable_completion_tokens"] += trainable_tokens

    for group, advantages, scale in plan:
        if not group.rollouts:
            continue
        group_bucket = bucket_for(group.rollouts[0])
        group_bucket["plan_groups"] += 1.0
        for rollout, advantage in zip(group.rollouts, advantages):
            current = bucket_for(rollout)
            old = _completion_token_logprobs(rollout)
            meta = (rollout.commit or {}).get("rollout", {}) or {}
            prompt_length = int(meta.get("prompt_length", 0) or 0)
            trainable_tokens = _trainable_completion_count(
                rollout, prompt_length, len(old)
            )
            current["plan_rollouts"] += 1.0
            current["abs_adv_weighted_tokens"] += (
                abs(float(advantage)) * float(scale) * trainable_tokens
            )

    metrics: dict[str, float] = {}
    for environment, values in sorted(buckets.items()):
        prefix = f"train/env/{environment}"
        rollouts = values["rollouts"]
        reward_mean = values["reward_sum"] / max(1.0, rollouts)
        reward_variance = max(
            0.0,
            values["reward_sq_sum"] / max(1.0, rollouts)
            - reward_mean * reward_mean,
        )
        metrics.update({
            f"{prefix}/groups": values["groups"],
            f"{prefix}/rollouts": rollouts,
            f"{prefix}/reward_mean": reward_mean,
            f"{prefix}/reward_std": reward_variance ** 0.5,
            f"{prefix}/reward_min": values["reward_min"],
            f"{prefix}/reward_max": values["reward_max"],
            f"{prefix}/reward_nonzero_ratio": (
                values["reward_nonzero"] / max(1.0, rollouts)
            ),
            f"{prefix}/raw_completion_tokens": values[
                "raw_completion_tokens"
            ],
            f"{prefix}/trainable_completion_tokens": values[
                "trainable_completion_tokens"
            ],
            f"{prefix}/plan_groups": values["plan_groups"],
            f"{prefix}/plan_rollouts": values["plan_rollouts"],
            f"{prefix}/abs_adv_weighted_tokens": values[
                "abs_adv_weighted_tokens"
            ],
        })
    return metrics


def _batch_loss_weights(
    token_counts: list[float],
    raw_weights: Optional[list[float]] = None,
) -> list[float]:
    """Per-token loss scale ``s_b = w_b / N_b`` for token-level-per-env loss.

    ``token_counts[b]`` is batch b's surviving completion-token count (N_b). A
    batch with N_b == 0 is dropped (scale 0). ``raw_weights`` are the relative
    env weights w_e (default equal); they are renormalized over the *present*
    batches so ``Σ_b s_b·N_b == 1``, hence each env contributes exactly its
    weight regardless of token mass. A single present batch gives ``s = 1/N`` —
    the plain global token-level (DAPO) normalization the loss used before.
    """
    n = len(token_counts)
    if raw_weights is None:
        raw_weights = [1.0] * n
    present = [b for b in range(n) if token_counts[b] > 0]
    total_w = sum(raw_weights[b] for b in present)
    scales = [0.0] * n
    if total_w <= 0:
        return scales
    for b in present:
        scales[b] = (raw_weights[b] / total_w) / token_counts[b]
    return scales


def _env_weight_for_batch(batch, env_weights: dict) -> float:
    """Relative loss weight for a batch, read from the ``env_name`` on its first
    rollout (every rollout in a batch shares one env). Unknown/absent → 1.0."""
    for group in batch:
        for rollout in group.rollouts:
            name = getattr(rollout, "env_name", "") or ""
            return float(env_weights.get(name, 1.0))
    return 1.0


def _completion_keep_list(rollout, prompt_length: int, n_completion: int):
    """Return a boolean keep list over completion positions.

    BFT forced-close tokens are validator-accepted but not policy-sampled, so
    they must be excluded from every policy-gradient path and from token-count
    normalization denominators.  Only the batcher's private, validator-derived
    span is trusted; wire metadata is never a training input. ``None`` means
    every completion token is kept.
    """
    # Episode assistant spans are themselves the policy mask; force spans are
    # a legacy single-turn concern and must not be projected onto this compact
    # assistant-only index space.
    if getattr(rollout, "_validated_assistant_spans", None) is not None:
        return None
    force_span = getattr(rollout, "_validated_force_span", None)
    if not force_span:
        return None
    keep = [True] * max(0, int(n_completion))
    fs = max(0, int(force_span[0]) - int(prompt_length))
    fe = min(len(keep), int(force_span[1]) - int(prompt_length))
    if fs < fe:
        keep[fs:fe] = [False] * (fe - fs)
    return keep


def _completion_token_logprobs(rollout) -> list:
    """Normalize either protocol-supported log-prob layout to completion-only."""
    commit = rollout.commit or {}
    tokens = commit.get("tokens", []) or []
    meta = commit.get("rollout", {}) or {}
    prompt_length = int(meta.get("prompt_length", 0) or 0)
    old = list(meta.get("token_logprobs", []) or [])
    positions = _policy_token_positions(rollout)
    if positions:
        if tokens and len(old) == len(tokens):
            return [old[position] for position in positions]
        return old
    if tokens and len(old) == len(tokens):
        return old[prompt_length:]
    return old


def _policy_token_positions(rollout) -> list[int]:
    """Absolute token positions generated by the policy.

    Episode spans are accepted only from the validator-derived private field.
    A wire episode without replayed spans fails closed with no trainable tokens.
    Legacy rollouts retain the contiguous prompt-to-end completion range.
    """

    commit = getattr(rollout, "commit", None) or {}
    tokens = list(commit.get("tokens", []) or [])
    meta = commit.get("rollout", {}) or {}
    episode = meta.get("episode")
    spans = getattr(rollout, "_validated_assistant_spans", None)
    if episode is not None:
        if spans is None:
            return []
        positions: list[int] = []
        previous = 0
        for start, end in spans:
            start, end = int(start), int(end)
            if start < previous or end <= start or end > len(tokens):
                return []
            positions.extend(range(start, end))
            previous = end
        return positions
    prompt_length = int(meta.get("prompt_length", 0) or 0)
    return list(range(prompt_length, len(tokens)))


def _trainable_completion_count(
    rollout,
    prompt_length: int,
    n_completion: int,
) -> int:
    keep = _completion_keep_list(rollout, prompt_length, n_completion)
    if keep is None:
        return max(0, int(n_completion))
    return sum(1 for flag in keep if flag)


def _plan_from_batches(batches, env_weights: Optional[dict] = None):
    """Pass 1 (metadata only, no forward): group-relative advantages + per-batch
    token-level loss weights. ``batches`` is one batch per env (env_mix order,
    see service.py). Returns ``(plan, n_skipped)`` where each plan entry is
    ``(group, advantages, scale)`` and ``scale`` is the per-token weight w_b/N_b
    for the group's env. Degenerate groups (std==0 → zero advantage → no signal)
    are dropped and counted in ``n_skipped``.
    """
    from reliquary.constants import ENV_LOSS_WEIGHTS

    if env_weights is None:
        env_weights = ENV_LOSS_WEIGHTS
    n_batches = len(batches)
    surviving: list[tuple[Any, list[float], int]] = []
    batch_tokens = [0.0] * n_batches
    n_skipped = 0
    for b_idx, batch in enumerate(batches):
        for group in batch:
            advantages = _shape_advantages(
                group.rollouts,
                _compute_advantages(_training_rewards(group.rollouts)),
            )
            if all(a == 0.0 for a in advantages):
                n_skipped += 1
                logger.debug("skipping degenerate group on prompt_idx=%s",
                             getattr(group, "prompt_idx", "?"))
                continue
            surviving.append((group, advantages, b_idx))
            for rollout in group.rollouts:
                # A masked rollout is skipped from the forward
                # (_build_microbatch_items), so it must also leave the N_e
                # denominator here or the surviving tokens are under-normalised.
                if _is_masked_from_loss(rollout):
                    continue
                meta = (rollout.commit or {}).get("rollout", {}) or {}
                old = _completion_token_logprobs(rollout)
                prompt_length = int(meta.get("prompt_length", 0) or 0)
                batch_tokens[b_idx] += _trainable_completion_count(
                    rollout, prompt_length, len(old),
                )

    raw_weights = None
    if env_weights:
        raw_weights = [_env_weight_for_batch(b, env_weights) for b in batches]
    scales = _batch_loss_weights(batch_tokens, raw_weights)
    plan = [(g, a, scales[b]) for g, a, b in surviving]
    return plan, n_skipped


def _bft_training_metrics(plan) -> dict[str, float | int]:
    """Summarize actual BFT exposure in the surviving training plan.

    ``abs_adv_weighted_tokens`` includes the plan's environment scale and is a
    gradient-exposure proxy, not an exact gradient norm. It is sufficient to
    detect a forced path becoming disproportionately influential over time.
    """
    by_path: dict[str, dict[str, float]] = {}
    total_rollouts = 0
    total_raw_tokens = 0
    total_trainable_tokens = 0
    total_injected_tokens = 0
    forced_rollouts = 0
    forced_trainable_tokens = 0
    total_abs_adv_weighted_tokens = 0.0
    forced_abs_adv_weighted_tokens = 0.0

    for group, advantages, scale in plan:
        for rollout, advantage in zip(group.rollouts, advantages):
            meta = (rollout.commit or {}).get("rollout", {}) or {}
            prompt_length = int(meta.get("prompt_length", 0) or 0)
            raw_tokens = len(_completion_token_logprobs(rollout))
            trainable_tokens = _trainable_completion_count(
                rollout, prompt_length, raw_tokens,
            )
            span = getattr(rollout, "_validated_force_span", None)
            injected_tokens = max(0, raw_tokens - trainable_tokens)
            path = str(
                getattr(rollout, "_validated_termination_path", None)
                or "unknown"
            )
            path_metrics = by_path.setdefault(
                path,
                {
                    "rollouts": 0.0,
                    "trainable_tokens": 0.0,
                    "injected_tokens_masked": 0.0,
                    "abs_adv_weighted_tokens": 0.0,
                },
            )
            exposure = (
                abs(float(advantage)) * float(scale) * trainable_tokens
            )
            path_metrics["rollouts"] += 1
            path_metrics["trainable_tokens"] += trainable_tokens
            path_metrics["injected_tokens_masked"] += injected_tokens
            path_metrics["abs_adv_weighted_tokens"] += exposure
            total_abs_adv_weighted_tokens += exposure

            total_rollouts += 1
            total_raw_tokens += raw_tokens
            total_trainable_tokens += trainable_tokens
            total_injected_tokens += injected_tokens
            if span is not None:
                forced_rollouts += 1
                forced_trainable_tokens += trainable_tokens
                forced_abs_adv_weighted_tokens += exposure

    metrics: dict[str, float | int] = {
        "bft/plan_rollouts": total_rollouts,
        "bft/forced_rollouts": forced_rollouts,
        "bft/forced_rollout_ratio": (
            forced_rollouts / total_rollouts if total_rollouts else 0.0
        ),
        "bft/raw_completion_tokens": total_raw_tokens,
        "bft/trainable_completion_tokens": total_trainable_tokens,
        "bft/injected_tokens_masked": total_injected_tokens,
        "bft/injected_token_ratio": (
            total_injected_tokens / total_raw_tokens if total_raw_tokens else 0.0
        ),
        "bft/forced_trainable_token_ratio": (
            forced_trainable_tokens / total_trainable_tokens
            if total_trainable_tokens
            else 0.0
        ),
        "bft/abs_adv_weighted_tokens": total_abs_adv_weighted_tokens,
        "bft/forced_abs_adv_weighted_tokens": (
            forced_abs_adv_weighted_tokens
        ),
        "bft/forced_abs_adv_weighted_token_ratio": (
            forced_abs_adv_weighted_tokens / total_abs_adv_weighted_tokens
            if total_abs_adv_weighted_tokens
            else 0.0
        ),
    }
    for path, values in sorted(by_path.items()):
        prefix = f"bft/path/{path}"
        metrics[f"{prefix}/rollouts"] = int(values["rollouts"])
        metrics[f"{prefix}/trainable_tokens"] = int(
            values["trainable_tokens"]
        )
        metrics[f"{prefix}/injected_tokens_masked"] = int(
            values["injected_tokens_masked"]
        )
        metrics[f"{prefix}/abs_adv_weighted_tokens"] = float(
            values["abs_adv_weighted_tokens"]
        )
    return metrics


# ---------------------------------------------------------------------------
# Per-rollout loss (forward-pass heavy — uses the model)
# ---------------------------------------------------------------------------

# Row-chunk for selected-logprob streaming. Each chunk re-reads the whole
# lm_head weight for however few rows it serves, pinning its arithmetic
# intensity at 2 × chunk FLOP/byte — under an H100's ~295 ridge the GEMM is
# bandwidth-bound, which 64 was. 512 clears it and the curve is flat past that.
_LOGPROB_CHUNK = 512

# Per-row max logit, histogrammed (0.5 wide, 0..128). bf16 rounds logits in
# steps of 0.125 below 32, 0.25 below 64 and 0.5 above: the trainer-vs-sampler
# gap grows with this magnitude (measured 10-12), so the run watches it.
_LOGIT_HIST_WIDTH = 0.5
_LOGIT_HIST_BINS = 256
_logit_hist: Optional[torch.Tensor] = None
# Telemetry only (nothing on the run path reads it), and it costs an fp32 copy of
# each logits chunk: off unless this is "1". Every rank must see the same value
# (it gates an all-reduce under fsdp2).
LOGIT_HISTOGRAM_ENV = "RELIQUARY_TRAINER_LOGIT_HISTOGRAM"


def _logit_histogram_enabled() -> bool:
    return os.environ.get(LOGIT_HISTOGRAM_ENV, "").strip() == "1"


def _reset_logit_histogram() -> None:
    global _logit_hist
    _logit_hist = torch.zeros(_LOGIT_HIST_BINS, dtype=torch.float64)


def _observe_max_logits(logits: torch.Tensor) -> None:
    global _logit_hist
    # The policy forward runs with grad; reference/behavior forwards do not
    # and stay out. The histogram lives on the logits' device: no host sync
    # per chunk, read once at the end of the step.
    if not torch.is_grad_enabled() or not _logit_histogram_enabled():
        return
    with torch.no_grad():
        maxima = logits.detach().float().amax(dim=-1)
        if _logit_hist is None or _logit_hist.device != maxima.device:
            _logit_hist = (
                torch.zeros(_LOGIT_HIST_BINS, dtype=torch.float64)
                if _logit_hist is None else _logit_hist
            ).to(maxima.device)
        index = (maxima / _LOGIT_HIST_WIDTH).floor().clamp_(0, _LOGIT_HIST_BINS - 1).long()
        _logit_hist += torch.bincount(index, minlength=_LOGIT_HIST_BINS).double()


def _histogram_quantile(hist: torch.Tensor, q: float) -> float:
    total = float(hist.sum())
    if total <= 0:
        return 0.0
    cumulative = torch.cumsum(hist, 0)
    index = int(torch.searchsorted(
        cumulative, torch.tensor(q * total, dtype=cumulative.dtype, device=cumulative.device),
    ))
    return (index + 1) * _LOGIT_HIST_WIDTH


def _logit_metrics() -> dict[str, float]:
    if not _logit_histogram_enabled():
        return {}
    hist = (
        _logit_hist if _logit_hist is not None
        else torch.zeros(_LOGIT_HIST_BINS, dtype=torch.float64)
    )
    return {
        "train/max_logit_p50": _histogram_quantile(hist, 0.5),
        "train/max_logit_p90": _histogram_quantile(hist, 0.9),
    }


def _logprob_block(logits_slice: torch.Tensor, indices_slice: torch.Tensor) -> torch.Tensor:
    """log p(idx | row) for one chunk, in fp32. Equivalent to
    ``log_softmax(logits_slice.float(), dim=-1).gather(1, idx).squeeze(1)``.
    """
    logits_f = logits_slice.float()
    lse = torch.logsumexp(logits_f, dim=-1)
    gathered = logits_f.gather(1, indices_slice.unsqueeze(1)).squeeze(1)
    return gathered - lse


def _selected_logprobs(
    logits: torch.Tensor,
    indices: torch.Tensor,
    chunk: int = _LOGPROB_CHUNK,
) -> torch.Tensor:
    """Streaming, fp32-stable equivalent of
    ``log_softmax(logits.float(), dim=-1).gather(1, indices.unsqueeze(1)).squeeze(1)``.

    Materialises at most ``chunk × vocab × 4`` bytes of fp32 at a time
    instead of the full ``N × vocab × 4`` tensor. When ``logits.requires_grad``
    is True, each chunk is wrapped in ``torch.utils.checkpoint`` so backward
    also peaks at one chunk's worth of memory (recompute on demand) rather
    than holding the full fp32 cast for the backward pass.
    """
    n = logits.shape[0]
    use_ckpt = logits.requires_grad
    parts = []
    for i in range(0, n, chunk):
        end = i + chunk
        if use_ckpt:
            part = torch.utils.checkpoint.checkpoint(
                _logprob_block, logits[i:end], indices[i:end],
                use_reentrant=False,
            )
        else:
            part = _logprob_block(logits[i:end], indices[i:end])
        parts.append(part)
    return torch.cat(parts, dim=0)


def training_loss() -> str:
    """``constants.TRAINING_LOSS``, read at call time so tests and processes can switch it."""
    from reliquary import constants

    return constants.TRAINING_LOSS


class _DrawRows(NamedTuple):
    """The forced draw recomputed on the trainer's own logits, one entry per scored row."""

    targets: torch.Tensor     # [N] the scored token: v* where drawn, the miner's elsewhere
    drawn: torch.Tensor       # [N] bool: the row carried a public uniform
    match: torch.Tensor       # [N] bool: drawn and v* is the miner's token
    stochastic: torch.Tensor  # [N] bool: max p under the verifier's stochastic threshold
    entropy: torch.Tensor     # [N] fp32, nats
    gap: torch.Tensor         # [N] fp32: Gumbel score gap of the miner's token (0: it is v*, or not a Gumbel draw)


def _draw_logits(project, weight):
    """The rows -> logits map the forced draw reads, as the verifier computes it: the
    profile's fp32 head (``verifier.fp32_head_matmul``) or the head's own projection. The fp32
    head's weight operand is upcast once here for every chunk of the micro-batch
    (``verifier.fp32_head_weight``), not once per chunk; it lives as long as the map."""
    from reliquary.validator.verifier import fp32_head_matmul, fp32_head_weight, lm_head_fp32

    if not lm_head_fp32():
        return project
    if weight is None:
        raise RuntimeError("fp32 LM head: the forced draw needs the head's weight")
    w = weight.detach().to(torch.bfloat16)
    w32 = fp32_head_weight(w)
    return lambda rows: fp32_head_matmul(rows.reshape(-1, rows.shape[-1]).to(torch.bfloat16),
                                         w, weight_fp32=w32).reshape(*rows.shape[:-1], -1)


def _draw_stats(logits: torch.Tensor, threshold: float, *, scratch: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """(max p < ``threshold``, entropy in nats) per row of ``logits`` [n, vocab], in two full-vocab temporaries
    at most (one when ``scratch``: the logits are the caller's to overwrite). With ``m`` the row max, ``t = x - m``
    and ``s = sum exp(t)``: max p = 1 / s and H = log s - sum(exp(t) t) / s, the softmax entropy without
    materialising log_softmax, probs and their product (four [n, vocab] fp32 tensors before)."""
    t = logits.float()                          # a copy unless the logits are fp32 already
    if t is logits and not scratch:
        t = t.clone()
    m = t.amax(dim=-1, keepdim=True)
    t.sub_(m)                                   # <= 0; -inf rows of a masked vocab stay -inf
    e = t.exp()
    total = e.sum(dim=-1)
    weighted = e.mul_(t).nan_to_num_(0.0).sum(dim=-1)   # exp(-inf) * -inf = nan -> 0, as before
    stochastic = total.reciprocal() < threshold
    entropy = total.log() - weighted / total
    return stochastic, entropy


@torch.no_grad()
def _forced_draw_rows(logits_of, rows, targets, draws, chunk: int = _LOGPROB_CHUNK, *,
                      scratch: bool = False) -> _DrawRows:
    """v* = the profile's forced pick (``forced_sampling.pick_rows``, the verifier's own) of
    each row whose public uniform ``draws[i]`` is known (None: keep the miner's token), plus
    the verifier's stochastic flag and the entropy. ``logits_of`` maps a row chunk to its
    logits; at most ``chunk`` rows of full-vocab logits live at once, and ``pick_rows``
    bounds its own noise workspace (or runs the fused Triton pass). ``scratch``: ``logits_of``
    returns a fresh tensor (a projection), which the stats then overwrite after the pick; an
    identity map over the caller's logits must leave them intact (False)."""
    from reliquary.environment.forced_sampling import DRAW_GUMBEL_MAX, gumbel_gaps, pick_rows
    from reliquary.validator.verifier import draw_settings

    settings = draw_settings()
    n = int(targets.shape[0])
    picked = targets.clone()
    stochastic = torch.zeros(n, dtype=torch.bool, device=targets.device)
    entropy = torch.zeros(n, dtype=torch.float32, device=targets.device)
    gap = torch.zeros(n, dtype=torch.float32, device=targets.device)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        # A no-grad cast must not seed the checkpointed projection's weight cache.
        cache_enabled = torch.is_autocast_cache_enabled()
        try:
            torch.set_autocast_cache_enabled(False)
            logits = logits_of(rows[start:end])
        finally:
            torch.set_autocast_cache_enabled(cache_enabled)
        local = [k for k in range(start, end) if draws[k] is not None]
        if local:
            # The pick first, on the untouched logits; every row drawn (the usual case) needs no copy.
            index = torch.tensor(local, device=targets.device, dtype=torch.long)
            rows_logits = logits if len(local) == end - start else logits.index_select(0, index - start)
            uniforms = [float(draws[k]) for k in local]
            if settings.draw == DRAW_GUMBEL_MAX:
                chosen, gaps = gumbel_gaps(rows_logits, uniforms, targets[index])
                gap[index] = gaps.to(gap.device)
            else:
                chosen = pick_rows(rows_logits, uniforms, draw=settings.draw, t=settings.t,
                                   top_k=settings.top_k, top_p=settings.top_p)
            picked[index] = chosen.to(picked.device)
            del rows_logits
        stochastic[start:end], entropy[start:end] = _draw_stats(logits, settings.stochastic_threshold,
                                                                scratch=scratch)
        del logits
    drawn = torch.tensor([u is not None for u in draws], dtype=torch.bool, device=targets.device)
    return _DrawRows(picked, drawn, drawn & (picked == targets), stochastic, entropy, gap)


def _hidden_logprob_block(
    hidden_slice: torch.Tensor,
    indices_slice: torch.Tensor,
    lm_head,
) -> torch.Tensor:
    # A checkpoint recompute observes every chunk once more: the quantiles
    # are unchanged by a uniform duplication.
    logits = lm_head(hidden_slice)
    _observe_max_logits(logits)
    return _logprob_block(logits, indices_slice)


def _selected_logprobs_from_hidden(
    hidden_rows: torch.Tensor,
    indices: torch.Tensor,
    lm_head,
    chunk: int = _LOGPROB_CHUNK,
    *,
    draws: list | None = None,
    weight: torch.Tensor | None = None,
):
    """Compute selected token logprobs from hidden states in row chunks.

    This avoids materialising the full ``sequence × vocab`` logits tensor that
    HF ``model(...).logits`` returns. Qwen3.5 has a 248k-token vocab, so the
    full-logits path is the difference between fitting long rollouts and
    getting killed by memory pressure. Checkpointing keeps backward memory at
    one chunk by recomputing the LM-head/logsumexp block as needed.

    With ``draws`` (one public uniform or None per row) the scored token is v*,
    the forced pick of these rows' own detached logits (``_forced_draw_rows``),
    and the result is ``(logprobs, _DrawRows)``. ``weight`` is the head's
    weight, for the profile's fp32 head; it defaults to ``lm_head.weight``.
    """
    if getattr(lm_head, "fused_selected_logprobs", False):
        # The FSDP2 head (reliquary.trainer.distributed) runs this same chunk
        # loop inside ONE module call, so its sharded weight is gathered once
        # for every chunk and its gradient reduced once.
        from reliquary.trainer.distributed import OpaqueArg

        return lm_head(hidden_rows, indices, None if draws is None else OpaqueArg(draws), chunk=chunk)
    draw_rows = None
    if draws is not None:
        draw_rows = _forced_draw_rows(
            _draw_logits(lm_head, weight if weight is not None else getattr(lm_head, "weight", None)),
            hidden_rows.detach(), indices, draws, chunk, scratch=True,
        )
        indices = draw_rows.targets
    n = hidden_rows.shape[0]
    use_ckpt = hidden_rows.requires_grad
    parts = []
    for i in range(0, n, chunk):
        end = i + chunk

        def _block(h, idx):
            return _hidden_logprob_block(h, idx, lm_head)

        if use_ckpt:
            part = torch.utils.checkpoint.checkpoint(
                _block, hidden_rows[i:end], indices[i:end],
                use_reentrant=False,
            )
        else:
            part = _block(hidden_rows[i:end], indices[i:end])
        parts.append(part)
    logprobs = torch.cat(parts, dim=0)
    return logprobs if draw_rows is None else (logprobs, draw_rows)


def _base_model_and_lm_head(model):
    base = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    if base is None or lm_head is None or not callable(lm_head):
        return None, None
    return base, lm_head


def _last_hidden_state(outputs):
    hidden = getattr(outputs, "last_hidden_state", None)
    if hidden is not None:
        return hidden
    try:
        return outputs[0]
    except (TypeError, IndexError):
        return None


def _selected_logprobs_for_tokens(model, tokens: torch.Tensor, next_tokens: torch.Tensor) -> torch.Tensor:
    """Selected next-token logprobs without full-sequence logits when possible."""
    base, lm_head = _base_model_and_lm_head(model)
    if base is not None and lm_head is not None:
        try:
            base_out = base(tokens, use_cache=False)
            hidden = _last_hidden_state(base_out)
            if hidden is not None:
                return _selected_logprobs_from_hidden(hidden[0, :-1], next_tokens, lm_head)
        except TypeError:
            # Some tiny test doubles / legacy models don't expose a compatible
            # base forward. Fall back to the standard HF logits contract below.
            pass

    logits = model(tokens, use_cache=False).logits[0]
    return _selected_logprobs(logits[:-1], next_tokens)


def _completion_keep_mask(rollout, prompt_length, n_completion, device):
    """Boolean keep-mask over completion positions with the BFT ``force_span``
    excluded. Returns ``None`` when the rollout is not forced (train every
    completion token, identical to the pre-BFT path)."""
    keep = _completion_keep_list(rollout, prompt_length, n_completion)
    if keep is None:
        return None
    return torch.tensor(keep, dtype=torch.bool, device=device)


def _clipped_surrogate(ratio, advantage):
    """PPO surrogate with DAPO's decoupled clip band (Eq. 10).

    Returns ``(surrogate, clip_active)``. Both the per-rollout and the
    micro-batched path call this, so the band is structurally the same in both
    — the two used to carry independent copies of the clamp expression.
    """
    unclipped = ratio * advantage
    clipped = torch.clamp(
        ratio, 1 - PPO_CLIP_EPSILON_LOW, 1 + PPO_CLIP_EPSILON_HIGH
    ) * advantage
    surrogate = torch.min(unclipped, clipped)
    if math.isfinite(PPO_DUAL_CLIP_C):
        # Dual clip (Eq. 10 code path in verl): floor negative-advantage
        # surrogates at c·A so an exploding ratio cannot dominate the step.
        # advantage may be a Python float (per-rollout _rollout_loss path) or a
        # tensor (micro-batch); coerce so torch.where/maximum get tensor args.
        adv = torch.as_tensor(
            advantage, dtype=surrogate.dtype, device=surrogate.device
        )
        surrogate = torch.where(
            adv < 0,
            torch.maximum(surrogate, PPO_DUAL_CLIP_C * adv),
            surrogate,
        )
    return surrogate, clipped < unclipped


def _validator_completion_logprobs(rollout, n_completion: int):
    """Seal-time verify-pass logprobs for this rollout, or None.

    The batcher attaches ``_validated_completion_logprobs`` — the verifier's
    raw (T=1) log-softmax of each completion token, computed on the frozen
    verify_model during GRAIL proofs. Definitionally the same quantity as the
    behavior forward, so reusing it removes one no-grad forward per token.
    Absent / wrong-length / non-finite values return None (callers fall back
    to the behavior forward, never to miner-claimed values). Lazy import so
    tests can monkeypatch reliquary.constants.
    """
    from reliquary.constants import (
        PI_OLD_FROM_VERIFY_LOGPROBS,
        RECOMPUTE_PI_OLD_FROM_VERIFY,
    )

    # RECOMPUTE_PI_OLD_FROM_VERIFY=0 is the incident switch meaning "pi_old
    # comes from the miner claim"; seal-time verify values are a recompute
    # too, so they must honor it — otherwise the switch silently stops
    # restoring the legacy behavior and incident bisection is confounded.
    if not (PI_OLD_FROM_VERIFY_LOGPROBS and RECOMPUTE_PI_OLD_FROM_VERIFY):
        return None
    values = getattr(rollout, "_validated_completion_logprobs", None)
    if not isinstance(values, list) or len(values) != n_completion:
        return None
    if n_completion == 0:
        return None
    try:
        floats = [float(v) for v in values]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in floats):
        return None
    return floats


def _rollout_loss(
    model,
    ref_model,
    rollout,
    advantage: float,
    device,
    *,
    behavior_model=None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute (ppo_loss, kl_term, n_completion_tokens) for one rollout.

    ``ppo_loss`` and ``kl_term`` are scalars averaged over completion tokens;
    ``n_completion_tokens`` is the count, which lets ``train_step`` apply DAPO
    token-level normalisation (weigh every token equally) by recovering the
    per-token sum as ``mean * n``. Forward passes run in bf16 autocast;
    softmax / log-softmax cast back to fp32 for numerical stability.

    π_old comes from ``behavior_model`` when supplied, otherwise from the
    miner's GRAIL commit. ``ref_model`` is used only for the KL term.
    """
    tokens_list = rollout.commit["tokens"]
    prompt_length = rollout.commit.get("rollout", {}).get("prompt_length", 0)
    old_logprobs_list = _completion_token_logprobs(rollout)

    policy_positions = _policy_token_positions(rollout)
    if prompt_length <= 0 or not old_logprobs_list or not policy_positions:
        raise ValueError("rollout missing prompt_length or token_logprobs")

    tokens = torch.tensor([tokens_list], device=device)  # [1, T]

    # Current model forward pass (with grad). use_cache=False is required
    # for gradient_checkpointing to actually take effect — Qwen defaults
    # use_cache=True which silently disables checkpointing under HF.
    dtype_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) \
        if device.type in ("cuda", "cpu") else torch.autocast(device_type="cpu", enabled=False)
    next_tokens = tokens[0, 1:]  # [T-1]
    with dtype_ctx:
        new_logprobs = _selected_logprobs_for_tokens(model, tokens, next_tokens)

    # Slice to completion tokens only: logits[prompt_length-1] predicts
    # tokens[prompt_length] (first completion token).
    position_index = torch.tensor(
        [position - 1 for position in policy_positions],
        device=device,
        dtype=torch.long,
    )
    new_logprobs_c = new_logprobs.index_select(0, position_index)

    # pi_old from the seal-time verify pass when attached; the no-grad
    # forwards below only run when something still needs them.
    validator_old = _validator_completion_logprobs(
        rollout, int(new_logprobs_c.shape[0])
    )
    need_pi_forward = behavior_model is not None and validator_old is None
    share = behavior_model is ref_model
    need_ref_forward = KL_BETA > 0 or (need_pi_forward and share)

    ref_logprobs_c = None
    if need_ref_forward:
        with torch.no_grad():
            with dtype_ctx:
                ref_logprobs = _selected_logprobs_for_tokens(
                    ref_model, tokens, next_tokens
                )
        ref_logprobs_c = ref_logprobs.index_select(0, position_index)

    behavior_logprobs_c = None
    if need_pi_forward:
        if share:
            behavior_logprobs_c = ref_logprobs_c
        else:
            with torch.no_grad():
                with dtype_ctx:
                    behavior_logprobs = _selected_logprobs_for_tokens(
                        behavior_model, tokens, next_tokens
                    )
            behavior_logprobs_c = behavior_logprobs.index_select(
                0, position_index
            )

    # π_old source: validator > behavior forward > miner claim. The miner
    # length check stays unconditional (protocol invariant), but its tensor
    # is only materialised on the fallback path.
    if len(old_logprobs_list) != len(new_logprobs_c):
        raise ValueError(
            f"log-prob length mismatch: miner reported {len(old_logprobs_list)}, "
            f"model predicts {len(new_logprobs_c)} completion tokens"
        )
    if validator_old is not None:
        old_logprobs = torch.tensor(
            validator_old, device=device, dtype=new_logprobs_c.dtype,
        )
    elif behavior_logprobs_c is not None:
        if len(behavior_logprobs_c) != len(new_logprobs_c):
            raise ValueError("behavior-model completion length mismatch")
        old_logprobs = behavior_logprobs_c.detach()
    else:
        old_logprobs = torch.tensor(
            old_logprobs_list, device=device, dtype=new_logprobs_c.dtype,
        )

    # Mask the validator-injected FORCE span out of the loss. Those actions were
    # not sampled by the policy, so policy-gradient on them is invalid and their
    # tiny probability would blow up the ratio; train thinking-before and the
    # answer-after only. This is injected-action masking, not DAPO overlong
    # filtering (which drops whole overlong samples).
    keep = _completion_keep_mask(
        rollout, prompt_length,
        int(new_logprobs_c.shape[0]), device,
    )

    # PPO clipped surrogate
    log_ratio = new_logprobs_c - old_logprobs
    ratio = torch.exp(log_ratio)
    surr, _clip_active = _clipped_surrogate(ratio, advantage)
    ppo_per_token = -surr

    # KL(π_new || π_ref) — Schulman's k3 estimator:
    #   kl ≈ exp(ref - new) - 1 - (ref - new)
    # Unbiased, low-variance, always ≥ 0.
    if ref_logprobs_c is not None:
        kl_log_ratio = ref_logprobs_c - new_logprobs_c
        kl_per_token = torch.exp(kl_log_ratio) - 1 - kl_log_ratio
    else:
        # KL_BETA == 0 and pi_old did not need the ref forward: the KL term
        # is identically zero rather than merely zero-weighted.
        kl_per_token = torch.zeros_like(new_logprobs_c)

    if keep is not None:
        ppo_per_token = ppo_per_token[keep]
        kl_per_token = kl_per_token[keep]

    n_keep = int(ppo_per_token.shape[0])
    if n_keep == 0:
        # Whole completion masked (degenerate) → no training signal.
        return ppo_per_token.sum(), kl_per_token.sum(), 0

    return ppo_per_token.mean(), kl_per_token.mean(), n_keep


# ---------------------------------------------------------------------------
# Micro-batched forward/backward — pack short rollouts into one forward.
# Numerically ~equivalent to the per-rollout path (bf16 attention-kernel noise
# only); ~2.6× faster on a realistic length mix. See the equivalence tests.
# ---------------------------------------------------------------------------

def _rollout_images(rollout) -> list[str] | None:
    """A rollout's signed images (``SubmittedGroup.images``, carried on its commit), None for a text rollout."""
    return ((getattr(rollout, "commit", None) or {}).get("images") or None) if rollout is not None else None


def _pack_by_token_budget(lengths: list[int], budget: int, alone: frozenset[int] = frozenset()) -> list[list[int]]:
    """Greedy length-sorted bin packing. Each bin's padded cost (n_seqs ×
    longest_seq) stays ≤ budget; a sequence longer than budget bins alone (=
    the legacy one-at-a-time path), so peak memory never exceeds one such bin.
    Returns lists of indices into ``lengths``. ``alone``: indices that bin by
    themselves (rollouts with images: their forward reads their own pixels).
    """
    order = sorted((i for i in range(len(lengths)) if i not in alone), key=lambda i: lengths[i], reverse=True)
    bins: list[list[int]] = [[i] for i in sorted(alone)]
    cur: list[int] = []
    cur_max = 0
    for i in order:
        L = lengths[i]
        if cur and (len(cur) + 1) * max(cur_max, L) > budget:
            bins.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        bins.append(cur)
    return bins


def _batched_completion_logprobs(
    model,
    input_ids,
    attention_mask,
    prompt_lengths,
    lengths,
    policy_positions=None,
    *,
    draws: list | None = None,
    targets: torch.Tensor | None = None,
    vision: dict | None = None,
):
    """Selected next-token logprobs over every rollout's completion tokens in a
    right-padded batch, concatenated in row order. Same per-token values as
    ``_selected_logprobs_for_tokens`` (each row depends only on its own hidden
    state) — only the completion-predicting rows are gathered. Returns
    ``(logprobs[N], seg)`` where ``seg[i]`` is rollout i's completion-token count.

    ``targets`` [N] scores other tokens than the batch's own (the substituted
    v* under a reference forward). ``draws`` [N] (public uniform or None) scores
    v* picked from this forward's logits and returns ``(logprobs, seg, _DrawRows)``.
    ``vision``: a one-row batch's vision inputs (``shared.vision_inputs``), its signed images.
    """
    extra = vision or {}
    device = input_ids.device
    b_rows: list[int] = []
    p_rows: list[int] = []
    seg: list[int] = []
    for i, (p, L) in enumerate(zip(prompt_lengths, lengths)):
        positions = (
            list(range(p, L))
            if policy_positions is None
            else list(policy_positions[i])
        )
        seg.append(len(positions))
        for token_position in positions:
            b_rows.append(i)
            p_rows.append(int(token_position) - 1)
    b_idx = torch.tensor(b_rows, device=device, dtype=torch.long)
    p_idx = torch.tensor(p_rows, device=device, dtype=torch.long)
    if targets is None:
        targets = input_ids[b_idx, p_idx + 1]
    base, lm_head = _base_model_and_lm_head(model)
    if base is not None and lm_head is not None:
        try:
            out = base(input_ids, attention_mask=attention_mask, use_cache=False, **extra)
        except TypeError:
            out = base(input_ids, use_cache=False, **extra)  # doubles without a mask kwarg
        hidden = _last_hidden_state(out)
        if hidden is not None:
            if draws is None:
                return _selected_logprobs_from_hidden(hidden[b_idx, p_idx], targets, lm_head), seg
            logprobs, draw_rows = _selected_logprobs_from_hidden(
                hidden[b_idx, p_idx], targets, lm_head, draws=draws,
            )
            return logprobs, seg, draw_rows
    logits = model(input_ids, attention_mask=attention_mask, use_cache=False, **extra).logits
    if draws is None:
        return _selected_logprobs(logits[b_idx, p_idx], targets), seg
    from reliquary.validator.verifier import lm_head_fp32

    if lm_head_fp32():
        raise RuntimeError("fp32 LM head: this model's logits come materialised from its forward")
    rows = logits[b_idx, p_idx]
    draw_rows = _forced_draw_rows(lambda chunk: chunk, rows.detach(), targets, draws)
    return _selected_logprobs(rows, draw_rows.targets), seg, draw_rows


def _new_kl_stats() -> dict[str, float | int]:
    return {
        "token_count": 0,
        "nonfinite_count": 0,
        "gt_0_1_count": 0,
        "gt_1_count": 0,
        "gt_10_count": 0,
        "max": 0.0,
        "log_ratio_abs_max": 0.0,
        "weighted_ppo": 0.0,
        "weighted_kl": 0.0,
        "ppo_token_count": 0,
        "pi_old_validator_token_count": 0,
        "kl_term_computed_token_count": 0,
        "ppo_clip_active_count": 0,
        "ppo_ratio_below_clip_count": 0,
        "ppo_ratio_above_clip_count": 0,
        "ppo_ratio_nonfinite_count": 0,
        "ppo_log_ratio_abs_max": 0.0,
        "ppo_log_ratio_abs_gt_1_count": 0,
        "ppo_log_ratio_abs_gt_2_count": 0,
        "ppo_log_ratio_abs_gt_5_count": 0,
        "pi_old_claim_token_count": 0,
        "pi_old_claim_abs_error_sum": 0.0,
        "pi_old_claim_abs_error_max": 0.0,
        "pi_old_claim_gt_1e_3_count": 0,
        "ppo_low_p_count": 0,
        "ppo_low_p_outside_count": 0,
        "ppo_high_p_count": 0,
        "ppo_high_p_outside_count": 0,
        # The substitution loss's forced-draw counters, present only under it.
        **(_new_draw_stats() if training_loss() == "substitution" else {}),
    }


def _new_draw_stats() -> dict[str, float | int]:
    return {
        "draw_token_count": 0,
        "draw_drawn_count": 0,
        "draw_substituted_count": 0,
        "draw_stochastic_count": 0,
        "draw_stochastic_match_count": 0,
        "draw_entropy_sum": 0.0,
        "draw_rollout_count": 0,
        "draw_rollout_below_floor_count": 0,
        "draw_rollout_mismatch_max": 0.0,
    }


def _record_kl_stats(
    stats: dict[str, float | int] | None,
    *,
    ppo_tok,
    kl_tok,
    kl_log,
    scale_cat,
    ppo_ratio,
    ppo_log_ratio,
    ppo_clip_active,
    claimed_old,
    behavior_old,
    pi_old_from_validator: bool = False,
    kl_term_computed: bool = True,
    pi_old=None,
) -> None:
    """Accumulate bounded policy-health telemetry after a micro-batch."""
    if stats is None:
        return
    with torch.no_grad():
        values = kl_tok.detach().float()
        log_ratio = kl_log.detach().float()
        stats["token_count"] += values.numel()
        stats["nonfinite_count"] += int((~torch.isfinite(values)).sum())
        stats["gt_0_1_count"] += int((values > 0.1).sum())
        stats["gt_1_count"] += int((values > 1.0).sum())
        stats["gt_10_count"] += int((values > 10.0).sum())
        stats["max"] = max(float(stats["max"]), float(values.max()))
        stats["log_ratio_abs_max"] = max(
            float(stats["log_ratio_abs_max"]),
            float(log_ratio.abs().max()),
        )
        stats["weighted_ppo"] += float((scale_cat * ppo_tok).sum())
        stats["weighted_kl"] += float((scale_cat * kl_tok).sum())
        stats["ppo_token_count"] += ppo_ratio.numel()
        if pi_old_from_validator:
            stats["pi_old_validator_token_count"] += ppo_ratio.numel()
        if kl_term_computed:
            stats["kl_term_computed_token_count"] += ppo_ratio.numel()
        stats["ppo_clip_active_count"] += int(ppo_clip_active.sum())
        stats["ppo_ratio_below_clip_count"] += int(
            (ppo_ratio < 1.0 - PPO_CLIP_EPSILON_LOW).sum()
        )
        stats["ppo_ratio_above_clip_count"] += int(
            (ppo_ratio > 1.0 + PPO_CLIP_EPSILON_HIGH).sum()
        )
        stats["ppo_ratio_nonfinite_count"] += int(
            (~torch.isfinite(ppo_ratio)).sum()
        )
        if pi_old is not None:
            outside = (
                (ppo_ratio < 1.0 - PPO_CLIP_EPSILON_LOW)
                | (ppo_ratio > 1.0 + PPO_CLIP_EPSILON_HIGH)
            )
            low = pi_old.detach().float() < math.log(0.1)
            stats["ppo_low_p_count"] += int(low.sum())
            stats["ppo_low_p_outside_count"] += int((outside & low).sum())
            stats["ppo_high_p_count"] += int((~low).sum())
            stats["ppo_high_p_outside_count"] += int((outside & ~low).sum())
        finite_log_ratio = ppo_log_ratio.detach().float()
        finite_log_ratio = finite_log_ratio[torch.isfinite(finite_log_ratio)]
        if finite_log_ratio.numel():
            abs_log_ratio = finite_log_ratio.abs()
            stats["ppo_log_ratio_abs_max"] = max(
                float(stats["ppo_log_ratio_abs_max"]),
                float(abs_log_ratio.max()),
            )
            stats["ppo_log_ratio_abs_gt_1_count"] += int(
                (abs_log_ratio > 1.0).sum()
            )
            stats["ppo_log_ratio_abs_gt_2_count"] += int(
                (abs_log_ratio > 2.0).sum()
            )
            stats["ppo_log_ratio_abs_gt_5_count"] += int(
                (abs_log_ratio > 5.0).sum()
            )
        if behavior_old is not None:
            claim_error = (
                behavior_old.detach().float()
                - claimed_old.detach().float()
            ).abs()
            finite_claim_error = claim_error[torch.isfinite(claim_error)]
            stats["pi_old_claim_token_count"] += claim_error.numel()
            stats["pi_old_claim_gt_1e_3_count"] += int(
                (claim_error > 1e-3).sum()
            )
            if finite_claim_error.numel():
                stats["pi_old_claim_abs_error_sum"] += float(
                    finite_claim_error.sum()
                )
                stats["pi_old_claim_abs_error_max"] = max(
                    float(stats["pi_old_claim_abs_error_max"]),
                    float(finite_claim_error.max()),
                )


def _record_draw_stats(stats, draw_rows: _DrawRows, keep_seg: list[int], rollouts, floor: float | None = None) -> None:
    """Accumulate the forced-draw counters over the trained (kept) rows, and leave each
    rollout its ``_training_draw_counts = (n_stochastic, n_match)``: the verifier's per-rollout
    statistic, from the training forward (design 4.7, proposed; acceptance does not read it). ``floor``: the rollout
    floor the below-floor count reads (the async gate's; default the window path's forced-seed floor)."""
    if stats is None or "draw_token_count" not in stats:
        return
    from reliquary.constants import FORCED_SEED_ROLLOUT_FLOOR, FORCED_SEED_ROLLOUT_MIN_STOCH

    with torch.no_grad():
        stoch = draw_rows.drawn & draw_rows.stochastic
        stats["draw_token_count"] += int(draw_rows.drawn.numel())
        stats["draw_drawn_count"] += int(draw_rows.drawn.sum())
        stats["draw_substituted_count"] += int((draw_rows.drawn & ~draw_rows.match).sum())
        stats["draw_stochastic_count"] += int(stoch.sum())
        stats["draw_stochastic_match_count"] += int((stoch & draw_rows.match).sum())
        stats["draw_entropy_sum"] += float(draw_rows.entropy.sum())
        owner = torch.repeat_interleave(
            torch.arange(len(keep_seg), device=stoch.device),
            torch.tensor(keep_seg, device=stoch.device),
        )
        per_stoch = torch.bincount(owner, weights=stoch.double(), minlength=len(keep_seg)).tolist()
        per_match = torch.bincount(
            owner, weights=(stoch & draw_rows.match).double(), minlength=len(keep_seg),
        ).tolist()
    for rollout, n_stoch, n_match in zip(rollouts, per_stoch, per_match):
        if rollout is not None:
            rollout._training_draw_counts = (int(n_stoch), int(n_match))
        if n_stoch >= FORCED_SEED_ROLLOUT_MIN_STOCH:
            rate = n_match / n_stoch
            stats["draw_rollout_count"] += 1
            stats["draw_rollout_below_floor_count"] += int(rate < (FORCED_SEED_ROLLOUT_FLOOR if floor is None
                                                                   else floor))
            stats["draw_rollout_mismatch_max"] = max(float(stats["draw_rollout_mismatch_max"]), 1.0 - rate)


def _draw_telemetry_metrics(stats: dict[str, float | int]) -> dict[str, float]:
    if "draw_token_count" not in stats:
        return {}
    drawn = int(stats["draw_drawn_count"])
    stochastic = int(stats["draw_stochastic_count"])
    rollouts = int(stats["draw_rollout_count"])
    return {
        # Share of trained tokens scored as v* instead of the miner's token.
        "train/substitution_rate": int(stats["draw_substituted_count"]) / max(1, drawn),
        # The verifier's match on stochastic positions (max p < 0.99), from this forward.
        "train/draw_match_rate": int(stats["draw_stochastic_match_count"]) / max(1, stochastic),
        "train/draw_stochastic_ratio": stochastic / max(1, drawn),
        # Below 1.0: trained tokens without public uniforms, scored as the miner's token.
        "train/draw_coverage_ratio": drawn / max(1, int(stats["draw_token_count"])),
        "train/entropy": float(stats["draw_entropy_sum"]) / max(1, int(stats["draw_token_count"])),
        "train/draw_rollout_match_min": 1.0 - float(stats["draw_rollout_mismatch_max"]) if rollouts else 1.0,
        "train/draw_rollout_below_floor_ratio": int(stats["draw_rollout_below_floor_count"]) / max(1, rollouts),
    }


def _kl_telemetry_metrics(stats: dict[str, float | int]) -> dict[str, float]:
    token_count = int(stats["token_count"])
    denominator = max(1, token_count)
    weighted_ppo = float(stats["weighted_ppo"])
    weighted_kl = float(stats["weighted_kl"])
    weighted_penalty = KL_BETA * weighted_kl
    ppo_token_count = int(stats["ppo_token_count"])
    ppo_denominator = max(1, ppo_token_count)
    claim_token_count = int(stats["pi_old_claim_token_count"])
    claim_denominator = max(1, claim_token_count)
    return {
        "train/kl_beta": KL_BETA,
        "train/ppo_objective_component": weighted_ppo,
        "train/kl_objective_component": weighted_kl,
        "train/kl_penalty_objective": weighted_penalty,
        "train/kl_to_ppo_abs_ratio": (
            abs(weighted_penalty) / max(abs(weighted_ppo), 1e-12)
        ),
        "train/kl_token_count": float(token_count),
        "train/kl_token_max": float(stats["max"]),
        "train/kl_log_ratio_abs_max": float(stats["log_ratio_abs_max"]),
        "train/kl_token_nonfinite_ratio": (
            int(stats["nonfinite_count"]) / denominator
        ),
        "train/kl_token_gt_0_1_ratio": (
            int(stats["gt_0_1_count"]) / denominator
        ),
        "train/kl_token_gt_1_ratio": int(stats["gt_1_count"]) / denominator,
        "train/kl_token_gt_10_ratio": (
            int(stats["gt_10_count"]) / denominator
        ),
        "train/ppo_clip_active_ratio": (
            int(stats["ppo_clip_active_count"]) / ppo_denominator
        ),
        "train/ppo_ratio_below_clip_ratio": (
            int(stats["ppo_ratio_below_clip_count"]) / ppo_denominator
        ),
        "train/ppo_ratio_above_clip_ratio": (
            int(stats["ppo_ratio_above_clip_count"]) / ppo_denominator
        ),
        "train/ppo_ratio_outside_clip_ratio": (
            (
                int(stats["ppo_ratio_below_clip_count"])
                + int(stats["ppo_ratio_above_clip_count"])
            )
            / ppo_denominator
        ),
        "train/ppo_ratio_nonfinite_ratio": (
            int(stats["ppo_ratio_nonfinite_count"]) / ppo_denominator
        ),
        # Fraction of trained tokens whose pi_old came from the seal-time
        # verify pass (1.0 = full reuse, falling values = silent fallback to
        # the behavior forward — the perf win evaporating visibly).
        "train/pi_old_from_verify_ratio": (
            int(stats["pi_old_validator_token_count"]) / ppo_denominator
        ),
        # 0.0 means the KL term was skipped (KL_BETA==0, ref forward not
        # needed): train/kl reads 0 by construction there, not by measurement.
        "train/kl_term_computed_ratio": (
            int(stats["kl_term_computed_token_count"]) / ppo_denominator
        ),
        "train/ppo_log_ratio_abs_max": float(
            stats["ppo_log_ratio_abs_max"]
        ),
        "train/ppo_log_ratio_abs_gt_1_ratio": (
            int(stats["ppo_log_ratio_abs_gt_1_count"]) / ppo_denominator
        ),
        "train/ppo_log_ratio_abs_gt_2_ratio": (
            int(stats["ppo_log_ratio_abs_gt_2_count"]) / ppo_denominator
        ),
        "train/ppo_log_ratio_abs_gt_5_ratio": (
            int(stats["ppo_log_ratio_abs_gt_5_count"]) / ppo_denominator
        ),
        "train/pi_old_claim_token_count": float(claim_token_count),
        "train/pi_old_claim_abs_error_mean": (
            float(stats["pi_old_claim_abs_error_sum"]) / claim_denominator
        ),
        "train/pi_old_claim_abs_error_max": float(
            stats["pi_old_claim_abs_error_max"]
        ),
        "train/pi_old_claim_gt_1e_3_ratio": (
            int(stats["pi_old_claim_gt_1e_3_count"]) / claim_denominator
        ),
        # The share outside the clip by pi_old probability: bf16 rounding
        # pushes mid/low-probability tokens out first (measured 10-12).
        "train/ppo_outside_clip_ratio_p_lt_0_1": (
            int(stats["ppo_low_p_outside_count"])
            / max(1, int(stats["ppo_low_p_count"]))
        ),
        "train/ppo_outside_clip_ratio_p_ge_0_1": (
            int(stats["ppo_high_p_outside_count"])
            / max(1, int(stats["ppo_high_p_count"]))
        ),
    } | _draw_telemetry_metrics(stats)


def _microbatch_grad(
    model,
    ref_model,
    batch,
    device,
    *,
    atomic,
    kl_stats=None,
    behavior_model=None,
    loss_scale: float = 1.0,
    gate=None,
):
    """Forward + backward one micro-batch. ``batch`` is a list of
    ``(tokens, prompt_length, old_logprobs, advantage, scale, keep)`` where ``scale``
    is the per-token loss weight ``w_e/N_e`` of the rollout's env. Returns
    ``(sum_ppo_mean, sum_kl_mean, n)`` for logging (per-rollout means summed,
    matching the legacy metric).

    ``atomic=True`` commits gradients via ``torch.autograd.grad`` only after the
    backward fully succeeds, so an OOM mid-backward (gradient-checkpoint
    recompute) leaves already-accumulated ``.grad`` untouched — the failed
    micro-batch contributes nothing and a split-retry stays correct.

    ``gate`` (async trainer only, ``reliquary.trainer.async_trainer``; None in window mode) verifies in
    this forward: pi_old is the policy itself (ratio 1, one step per checkpoint), and before the backward
    ``gate.admit(rollouts, tallies)`` gets each rollout's forced-draw tallies and returns which rollouts
    stay in the loss (None: all).
    """
    B = len(batch)
    T = max(len(it[0]) for it in batch)
    # A rollout with images trains alone (``_pack_by_token_budget``), its forwards reading its signed images.
    vision = None
    images = [(_rollout_images(it[9]) if len(it) > 9 else None) for it in batch]
    if any(images):
        if B != 1:
            raise ValueError("a rollout with images trains in a micro-batch of its own")
        from reliquary.shared.vision_inputs import commit_vision

        vision = commit_vision({"tokens": list(batch[0][0]), "images": images[0]}, model, device=device)
    input_ids = torch.zeros(B, T, dtype=torch.long, device=device)
    attn = torch.zeros(B, T, dtype=torch.long, device=device)
    plens, lens, olds, advs, scales, keeps, volds, positions = (
        [], [], [], [], [], [], [], []
    )
    # Substitution loss: one public uniform (or None) per scored row.
    draws = [] if training_loss() == "substitution" else None
    for j, item in enumerate(batch):
        tokens, p, old, adv, scale, keep, vold = item[:7]
        L = len(tokens)
        input_ids[j, :L] = torch.tensor(tokens, device=device)
        attn[j, :L] = 1
        plens.append(p)
        lens.append(L)
        olds.append(old)
        advs.append(adv)
        scales.append(scale)
        keeps.append(keep)
        volds.append(vold)
        positions.append(
            list(item[7]) if len(item) > 7 else list(range(p, L))
        )
        if draws is not None:
            uniforms = item[8] if len(item) > 8 else None
            draws.extend(uniforms if uniforms is not None else [None] * len(positions[-1]))

    # pi_old from the seal-time verify pass when EVERY row carries it; the
    # no-grad forwards below only run when something still needs them.
    use_validator_old = all(v is not None for v in volds)
    need_pi_forward = behavior_model is not None and not use_validator_old
    share = behavior_model is ref_model
    need_ref_forward = KL_BETA > 0 or (need_pi_forward and share)

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=device.type in ("cuda", "cpu")):
        draw_rows = scored = None
        if draws is None:
            new_lp, seg = _batched_completion_logprobs(
                model, input_ids, attn, plens, lens, positions, vision=vision,
            )
        else:
            # The policy term scores v*, picked from this forward's own logits;
            # the reference and behavior forwards score the same tokens.
            new_lp, seg, draw_rows = _batched_completion_logprobs(
                model, input_ids, attn, plens, lens, positions, draws=draws, vision=vision,
            )
            scored = draw_rows.targets
        with torch.no_grad():
            ref_lp = None
            behavior_lp = None
            if need_ref_forward:
                ref_lp, _ = _batched_completion_logprobs(
                    ref_model, input_ids, attn, plens, lens, positions,
                    targets=scored, vision=vision,
                )
            if need_pi_forward:
                if share:
                    behavior_lp = ref_lp
                else:
                    behavior_lp, behavior_seg = _batched_completion_logprobs(
                        behavior_model, input_ids, attn, plens, lens, positions,
                        targets=scored, vision=vision,
                    )
                    if behavior_seg != seg:
                        raise ValueError(
                            "behavior-model completion segments mismatch"
                        )

    claimed_old_cat = torch.tensor(
        [x for old in olds for x in old],
        device=device,
        dtype=new_lp.dtype,
    )
    old_cat = claimed_old_cat
    behavior_old_cat = None
    if use_validator_old:
        behavior_old_cat = torch.tensor(
            [x for vold in volds for x in vold],
            device=device,
            dtype=new_lp.dtype,
        )
        if behavior_old_cat.shape != new_lp.shape:
            raise ValueError("validator pi_old shape mismatch")
        old_cat = behavior_old_cat
    elif behavior_lp is not None:
        if behavior_lp.shape != new_lp.shape:
            raise ValueError("behavior-model completion shape mismatch")
        behavior_old_cat = behavior_lp.detach()
        old_cat = behavior_old_cat
    if draw_rows is not None and behavior_lp is None:
        # pi_old (verify pass or claim) scores the miner's token. Where v* differs, its
        # pi_old is the current policy's own value: the ratio is 1, exact with one step
        # per checkpoint (design 4.7); the behavior forward above scores v* itself.
        old_cat = torch.where(draw_rows.match | ~draw_rows.drawn, old_cat, new_lp.detach())
    adv_cat = torch.tensor(
        [advs[k] for k in range(B) for _ in range(seg[k])],
        device=device,
        dtype=new_lp.dtype,
    )
    scale_cat = torch.tensor(
        [scales[k] for k in range(B) for _ in range(seg[k])],
        device=device,
        dtype=new_lp.dtype,
    )
    suspects = None if gate is None or draw_rows is None else _draw_suspects(
        draw_rows, seg, positions, plens, getattr(gate, "substitute_gap", float("inf")),
        getattr(gate, "eos_ids", frozenset()))
    keep_cat = torch.tensor(
        [flag for keep in keeps for flag in keep],
        device=device,
        dtype=torch.bool,
    )
    new_lp = new_lp[keep_cat]
    if ref_lp is not None:
        ref_lp = ref_lp[keep_cat]
    old_cat = old_cat[keep_cat]
    claimed_old_cat = claimed_old_cat[keep_cat]
    if behavior_old_cat is not None:
        behavior_old_cat = behavior_old_cat[keep_cat]
    adv_cat = adv_cat[keep_cat]
    scale_cat = scale_cat[keep_cat]
    keep_seg = [sum(1 for flag in keep if flag) for keep in keeps]
    if draw_rows is not None:
        draw_rows = _DrawRows(*(field[keep_cat] for field in draw_rows))
    if gate is not None:
        new_lp, ref_lp, old_cat, claimed_old_cat, behavior_old_cat, adv_cat, scale_cat, draw_rows, keep_seg = (
            _gate_rows(gate, kl_stats, batch, new_lp, ref_lp, claimed_old_cat, behavior_old_cat, adv_cat,
                       scale_cat, draw_rows, keep_seg, suspects))
    ppo_log_ratio = new_lp - old_cat
    ratio = torch.exp(ppo_log_ratio)
    surr, clip_active = _clipped_surrogate(ratio, adv_cat)
    ppo_tok = -surr
    if ref_lp is not None:
        kl_log = ref_lp - new_lp
        kl_tok = torch.exp(kl_log) - 1 - kl_log
    else:
        # KL_BETA == 0 and pi_old did not need the ref forward: identically
        # zero KL rather than a zero-weighted computed one.
        kl_log = torch.zeros_like(new_lp)
        kl_tok = torch.zeros_like(new_lp)
    # Token-level (DAPO) normalisation, weighted per-env: scale_cat carries each
    # token's w_e/N_e, so the loss is Σ_e w_e·(token-mean over env e) — no env's
    # raw token mass dominates the shared step.
    loss = (scale_cat * (ppo_tok + KL_BETA * kl_tok)).sum()

    if atomic:
        params = [p for p in model.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        with torch.no_grad():
            for p, g in zip(params, grads):
                if g is None:
                    continue  # param not in this micro-batch's graph -> 0 contribution
                p.grad = g if p.grad is None else p.grad + g
    else:
        # The loss weights are already global: loss_scale (measured when the
        # model was sharded) turns FSDP2's gradient reduction into a sum.
        (loss * loss_scale).backward()

    _record_kl_stats(
        kl_stats if new_lp.numel() else None,
        ppo_tok=ppo_tok,
        kl_tok=kl_tok,
        kl_log=kl_log,
        scale_cat=scale_cat,
        ppo_ratio=ratio,
        ppo_log_ratio=ppo_log_ratio,
        ppo_clip_active=clip_active,
        claimed_old=claimed_old_cat,
        behavior_old=behavior_old_cat,
        pi_old_from_validator=use_validator_old,
        kl_term_computed=ref_lp is not None,
        pi_old=old_cat,
    )
    if draw_rows is not None and gate is None:
        _record_draw_stats(
            kl_stats, draw_rows, keep_seg, [item[9] if len(item) > 9 else None for item in batch],
        )

    sum_ppo = sum_kl = 0.0
    off = 0
    with torch.no_grad():
        for n in keep_seg:
            if n == 0:
                continue  # a rollout the gate kept out of the loss
            sum_ppo += float(ppo_tok[off:off + n].mean())
            sum_kl += float(kl_tok[off:off + n].mean())
            off += n
    return sum_ppo, sum_kl, B


def _rollout_draw_tallies(draw_rows: _DrawRows, keep_seg: list[int]) -> list[tuple[int, int, int, int]]:
    """Per rollout, over its kept rows: (stochastic, stochastic matches, drawn, drawn matches)."""
    with torch.no_grad():
        owner = torch.repeat_interleave(
            torch.arange(len(keep_seg), device=draw_rows.drawn.device),
            torch.tensor(keep_seg, device=draw_rows.drawn.device),
        )
        stoch = draw_rows.drawn & draw_rows.stochastic
        cols = torch.stack([stoch, stoch & draw_rows.match, draw_rows.drawn, draw_rows.drawn & draw_rows.match], 1)
        out = torch.zeros(len(keep_seg), 4, dtype=torch.float64, device=cols.device)
        out.index_add_(0, owner, cols.double())
    return [tuple(int(v) for v in row) for row in out.tolist()]


# Per-rollout drift telemetry row (async gate): fixed width so the gate can all-reduce it per slot.
DRIFT_POSITION_EDGES = (1024, 8192, 32768)          # scored-token position buckets: <1k, 1k-8k, 8k-32k, >=32k
DRIFT_ENTROPY_EDGES = (0.5, 1.5)                    # nats, stochastic positions only
DRIFT_GAP_EDGES = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)  # Gumbel gap of mismatched drawn tokens
_DRIFT_POS = len(DRIFT_POSITION_EDGES) + 1
_DRIFT_ENT = len(DRIFT_ENTROPY_EDGES) + 1
_DRIFT_GAP = len(DRIFT_GAP_EDGES) + 1
# entropy sum, rows | (stochastic, matches) per position bucket | (stochastic, matches) per entropy bucket | gap bins
DRIFT_WIDTH = 2 + 2 * _DRIFT_POS + 2 * _DRIFT_ENT + _DRIFT_GAP


def _rollout_drift_rows(draw_rows: _DrawRows, keep_seg: list[int]) -> list[list[float]]:
    """Per rollout, over its kept rows, the ``DRIFT_WIDTH`` counters the async gate breaks down by lag and env."""
    with torch.no_grad():
        device = draw_rows.drawn.device
        n_seg = len(keep_seg)
        out = torch.zeros(n_seg, DRIFT_WIDTH, dtype=torch.float64, device=device)
        if not n_seg or int(draw_rows.drawn.numel()) == 0:
            return out.tolist()
        lengths = torch.tensor(keep_seg, device=device)
        owner = torch.repeat_interleave(torch.arange(n_seg, device=device), lengths)
        starts = torch.cumsum(lengths, 0) - lengths
        position = torch.arange(owner.numel(), device=device) - starts[owner]
        stoch = (draw_rows.drawn & draw_rows.stochastic).double()
        match = (draw_rows.drawn & draw_rows.stochastic & draw_rows.match).double()
        out[:, 0].index_add_(0, owner, draw_rows.entropy.double())
        out[:, 1].index_add_(0, owner, torch.ones_like(stoch))
        col = 2
        for bucket, count in ((torch.bucketize(position, torch.tensor(DRIFT_POSITION_EDGES, device=device),
                                               right=True), _DRIFT_POS),
                              (torch.bucketize(draw_rows.entropy.float(),
                                               torch.tensor(DRIFT_ENTROPY_EDGES, device=device), right=True),
                               _DRIFT_ENT)):
            flat = torch.zeros(n_seg * count, dtype=torch.float64, device=device)
            index = owner * count + bucket
            out[:, col:col + 2 * count:2] = flat.index_add(0, index, stoch).view(n_seg, count)
            out[:, col + 1:col + 2 * count:2] = flat.index_add(0, index, match).view(n_seg, count)
            col += 2 * count
        miss = (draw_rows.drawn & ~draw_rows.match).double()
        bins = torch.bucketize(draw_rows.gap.float(), torch.tensor(DRIFT_GAP_EDGES, device=device), right=True)
        flat = torch.zeros(n_seg * _DRIFT_GAP, dtype=torch.float64, device=device)
        out[:, col:col + _DRIFT_GAP] = flat.index_add(0, owner * _DRIFT_GAP + bins, miss).view(n_seg, _DRIFT_GAP)
    return out.tolist()


def _draw_suspects(draw_rows: _DrawRows, seg: list[int], positions, plens, substitute_gap: float,
                   stop_ids=frozenset()):
    """Per rollout, over every scored row (before the keep mask): (largest Gumbel gap, [(completion position, v*)]
    of the mismatches whose gap exceeds ``substitute_gap``, or whose pick is one of ``stop_ids`` (the draw ended the
    rollout there, whatever the gap), the last scored row's gap or None when it carried no draw): what the gate's
    gap and termination tests and the re-grading read."""
    with torch.no_grad():
        gaps = draw_rows.gap.tolist()
        picks = draw_rows.targets.tolist()
        drawn = draw_rows.drawn.tolist()
        matched = draw_rows.match.tolist()
    out, offset = [], 0
    for k, n in enumerate(seg):
        rows = range(offset, offset + n)
        offset += n
        last = rows[-1] if n else None
        out.append((max((gaps[r] for r in rows), default=0.0),
                    [(int(positions[k][r - rows.start]) - int(plens[k]), int(picks[r]))
                     for r in rows if gaps[r] > substitute_gap
                     or (drawn[r] and not matched[r] and int(picks[r]) in stop_ids)],
                    None if last is None or not drawn[last] else gaps[last]))
    return out


def _gate_rows(gate, kl_stats, batch, new_lp, ref_lp, claimed_old, behavior_old, adv_cat, scale_cat,
               draw_rows, keep_seg, suspects=None):
    """The async trainer's verification between forward and backward (design 4.7): pi_old := the policy
    (ratio 1), the draw counters recorded over every forwarded rollout, then the rollouts ``gate`` refuses
    (under the floor, or a token too far from the pick) leave the loss."""
    if draw_rows is None:
        raise RuntimeError("the async trainer's gate needs the substitution loss")
    rollouts = [item[9] if len(item) > 9 else None for item in batch]
    _record_draw_stats(kl_stats, draw_rows, keep_seg, rollouts, getattr(gate, "rollout_floor", None))
    for rollout, row in zip(rollouts, _rollout_drift_rows(draw_rows, keep_seg)):
        if rollout is not None:
            rollout._drift_row = row
    admitted = gate.admit(rollouts, _rollout_draw_tallies(draw_rows, keep_seg), suspects)
    old_cat = new_lp.detach()
    if admitted is None or all(admitted):
        return new_lp, ref_lp, old_cat, claimed_old, behavior_old, adv_cat, scale_cat, draw_rows, keep_seg
    rows = torch.repeat_interleave(
        torch.tensor([bool(a) for a in admitted], device=new_lp.device),
        torch.tensor(keep_seg, device=new_lp.device),
    )
    pick = lambda t: None if t is None else t[rows]  # noqa: E731
    return (new_lp[rows], pick(ref_lp), old_cat[rows], claimed_old[rows], pick(behavior_old), adv_cat[rows],
            scale_cat[rows], _DrawRows(*(field[rows] for field in draw_rows)),
            [n if a else 0 for n, a in zip(keep_seg, admitted)])


def _process_microbatch(
    model, ref_model, batch, device, *, atomic, kl_stats=None,
    behavior_model=None, loss_scale: float = 1.0, gate=None,
):
    """One micro-batch; when atomic, on OOM halve and retry down to a single
    sequence (which, if it still OOMs, is a genuine unrecoverable OOM)."""
    if not atomic:
        return _microbatch_grad(
            model, ref_model, batch, device, atomic=False, kl_stats=kl_stats,
            behavior_model=behavior_model, loss_scale=loss_scale, gate=gate,
        )
    oom = False
    try:
        return _microbatch_grad(
            model, ref_model, batch, device, atomic=True, kl_stats=kl_stats,
            behavior_model=behavior_model, gate=gate,
        )
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
        oom = True
    # Reclaim OUTSIDE the except: while it is active its traceback pins the
    # failed forward's frame (and tensors), so empty_cache there frees nothing.
    if oom:
        gc.collect()
        torch.cuda.empty_cache()
        mid = len(batch) // 2
        a = _process_microbatch(
            model, ref_model, batch[:mid], device,
            atomic=True, kl_stats=kl_stats, behavior_model=behavior_model, gate=gate,
        )
        b = _process_microbatch(
            model, ref_model, batch[mid:], device,
            atomic=True, kl_stats=kl_stats, behavior_model=behavior_model, gate=gate,
        )
        return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def _build_microbatch_items(plan):
    """Flatten plan -> list of (tokens, prompt_length, old_logprobs, advantage,
    scale, keep, validator_old_logprobs, positions, draw_uniforms, rollout), dropping rollouts the per-rollout path would have skipped (missing
    prompt_length/token_logprobs, or a miner/model completion-length mismatch).
    ``scale`` is the per-token loss weight w_e/N_e carried from the plan entry."""
    items = []
    for group, advantages, scale in plan:
        for rollout, adv in zip(group.rollouts, advantages):
            if _is_masked_from_loss(rollout):
                # No PPO or KL gradient, so skip the forward entirely — this is
                # what keeps a 16k forced rollout from being materialised. Its
                # tokens also leave N_e in _plan_from_batches.
                continue
            commit = rollout.commit or {}
            tokens = commit.get("tokens")
            meta = commit.get("rollout", {}) or {}
            p = int(meta.get("prompt_length", 0))
            old = _completion_token_logprobs(rollout)
            if not tokens or p <= 0 or not old:
                logger.warning("rollout skipped: missing prompt_length or token_logprobs")
                continue
            positions = _policy_token_positions(rollout)
            n_completion = len(positions)
            if n_completion <= 0 or n_completion != len(old):
                logger.warning("rollout skipped: log-prob length mismatch")
                continue
            keep = _completion_keep_list(rollout, p, n_completion)
            if keep is None:
                keep = [True] * n_completion
            if not any(keep):
                logger.warning("rollout skipped: force span masks all tokens")
                continue
            items.append((
                tokens, p, old, adv, scale, keep,
                _validator_completion_logprobs(rollout, n_completion),
                positions,
                _forced_draw_uniforms(rollout, n_completion),
                rollout,
            ))
    return items


def _forced_draw_uniforms(rollout, n_completion: int):
    """The public uniforms of this rollout's policy positions (``_forced_draw_uniforms``,
    attached by the batcher from the verifier's own stream), or None when absent or the
    wrong length: the substitution loss then scores the miner's tokens for this rollout."""
    values = getattr(rollout, "_forced_draw_uniforms", None)
    if not isinstance(values, (list, tuple)) or len(values) != n_completion or n_completion == 0:
        return None
    return [float(v) for v in values]


def _padding_pass(model, device) -> None:
    """A zero-weight forward/backward through every FSDP unit, so a rank with
    fewer micro-batches joins the same number of collectives as the others."""
    tokens = torch.zeros(1, 2, dtype=torch.long, device=device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=device.type in ("cuda", "cpu")):
        lp, _ = _batched_completion_logprobs(model, tokens, torch.ones_like(tokens), [1], [2])
    (lp.sum() * 0.0).backward()


def _accumulate_grouped_grads(
    model, ref_model, plan, device, *, budget, atomic, kl_stats=None,
    behavior_model=None, gate=None,
):
    """Pack the plan's rollouts into token-budget micro-batches and accumulate
    gradients. Returns ``(total_ppo, total_kl, n_processed)``."""
    items = _build_microbatch_items(plan)
    if not items:
        if _DIST is not None:
            from reliquary.trainer.distributed import check_same_plan

            check_same_plan([0, 0, 0], _DIST)
        return 0.0, 0.0, 0
    lengths = [len(it[0]) for it in items]
    total_ppo = total_kl = 0.0
    n_processed = 0
    bins = _pack_by_token_budget(lengths, budget,
                                 frozenset(k for k, it in enumerate(items) if len(it) > 9 and _rollout_images(it[9])))
    loss_scale = 1.0
    padding_passes = 0
    if _DIST is not None:
        from reliquary.trainer.distributed import assign_bins, check_same_plan

        check_same_plan([len(items), sum(lengths), len(bins)], _DIST)
        costs = [len(b) * max(lengths[i] for i in b) for b in bins]
        split = assign_bins(costs, _DIST.world_size)
        padding_passes = max(len(part) for part in split) - len(split[_DIST.rank])
        bins = [bins[k] for k in split[_DIST.rank]]
        # Measured at shard time: world_size when FSDP2 averages, 1 when it sums.
        loss_scale = float(getattr(model, "reliquary_loss_scale", _DIST.world_size))
    for idxs in bins:
        sp, sk, n = _process_microbatch(
            model, ref_model, [items[i] for i in idxs], device,
            atomic=atomic, kl_stats=kl_stats,
            behavior_model=behavior_model, loss_scale=loss_scale, gate=gate,
        )
        total_ppo += sp
        total_kl += sk
        n_processed += n
    for _ in range(padding_passes):
        _padding_pass(model, device)
    return total_ppo, total_kl, n_processed


# ---------------------------------------------------------------------------
# Main entry point — one GRPO step per call
# ---------------------------------------------------------------------------

def train_step(
    model,
    batches: list,
    *,
    ref_model,
    behavior_model=None,
    window_index: int | None = None,
    global_step_hint: int | None = None,
    gate=None,
) -> Any:
    """Run one GRPO step over the union of *batches*.

    All rollouts across every batch contribute backward calls before a
    single optimizer.step(). *batches* is a list of batches, where each
    batch is a list of group objects (ValidSubmission). Pass ``[batch]``
    for the legacy mono-batch case.

    *ref_model* is the frozen reference policy for the KL penalty. The caller
    owns its lifecycle: production uses either the rolling published
    ``verify_model`` or an explicitly pinned fixed checkpoint.

    *behavior_model*, when supplied, must be the published checkpoint miners
    generated against. It independently supplies PPO's π_old.

    *window_index* is used as the wandb step when telemetry is enabled.
    Safe to omit in tests.

    *gate* (async trainer, ``reliquary.trainer.async_trainer.DrawGate``; None in window mode) makes the
    training forward the verification: rollouts under the floor leave the loss before their backward,
    then ``gate.judge`` pools each group's tallies and a failed group's admitted rollouts are backed out
    by a second pass with negated advantages before the optimizer step (only failed groups pay it).
    """
    if not batches or all(not b for b in batches):
        logger.info("train_step: empty batch, skipping")
        return model

    if not _lazy_init(model, global_step_hint):
        logger.info("train_step: model not initializable (non-torch?), skipping")
        return model
    assert _optimizer is not None and _scheduler is not None
    lr_applied = float(_optimizer.param_groups[0]["lr"])

    model.train()
    device = next(model.parameters()).device

    _optimizer.zero_grad()
    _reset_logit_histogram()

    if _DIST is not None and (
        ref_model is not None or behavior_model is not None or KL_BETA != 0.0
    ):
        raise RuntimeError(
            "fsdp2 trainer requires KL_BETA == 0 and no ref/behavior model"
        )
    n_total_rollouts = sum(len(g.rollouts) for batch in batches for g in batch)

    # Pass 1 (metadata only, no forward): group-relative advantages + per-batch
    # token-level loss weights. Each batch is one env (env_mix order, see
    # service.py), so the loss normalizes token-level *within* a batch and
    # recombines as Σ_e w_e·L_e — a long-completion env (code) cannot dominate a
    # short-completion env (math) through raw token mass. DAPO token-level
    # weighting is preserved inside each env. Degenerate groups (std==0 → zero
    # advantage) carry no signal and are dropped. Completion length comes from
    # the miner-committed token_logprobs, so this costs no extra forward.
    plan, n_skipped = _plan_from_batches(batches)

    if not plan:
        logger.info("train_step: no trainable groups")
        return model
    shaping_metrics = _shaping_training_metrics(plan)
    overlong_metrics = _overlong_training_metrics(plan)
    environment_metrics = _training_environment_metrics(batches, plan)

    # Pass 2: micro-batched forward/backward (token-budget packing). The fast
    # path accumulates straight into .grad; if a micro-batch OOMs, discard the
    # partial grads and retry the whole pass with the atomic split-retry path at
    # a halved budget (atomic = an OOM mid-backward commits no gradient).
    kl_stats = _new_kl_stats()
    budget, atomic = _microbatch_budget(), False
    try:
        total_ppo, total_kl, n_processed = _accumulate_grouped_grads(
            model, ref_model, plan, device,
            budget=budget, atomic=atomic,
            kl_stats=kl_stats,
            behavior_model=behavior_model, gate=gate,
        )
    except torch.cuda.OutOfMemoryError:
        if _DIST is not None:
            raise  # a lone retry would deadlock the other ranks' collectives
        logger.warning("train_step: OOM in micro-batch — retrying atomic at halved budget")
        _optimizer.zero_grad()
        _reset_logit_histogram()
        torch.cuda.empty_cache()
        kl_stats = _new_kl_stats()
        if gate is not None:
            gate.reset()
        budget, atomic = max(1, _microbatch_budget() // 2), True
        total_ppo, total_kl, n_processed = _accumulate_grouped_grads(
            model, ref_model, plan, device,
            budget=budget, atomic=atomic,
            kl_stats=kl_stats,
            behavior_model=behavior_model, gate=gate,
        )
    if gate is not None:
        undo = gate.judge(plan, _DIST)
        if undo:
            _accumulate_grouped_grads(
                model, ref_model, undo, device, budget=budget, atomic=atomic,
                behavior_model=behavior_model, gate=gate.replay(),
            )

    if _DIST is not None:
        from reliquary.trainer.distributed import all_reduce_stats

        totals = {"total_ppo": total_ppo, "total_kl": total_kl, "n_processed": n_processed}
        all_reduce_stats(totals, _DIST, max_keys=frozenset())
        total_ppo = totals["total_ppo"]
        total_kl = totals["total_kl"]
        n_processed = totals["n_processed"]
        all_reduce_stats(kl_stats, _DIST, max_keys=KL_STAT_MAX_KEYS)
        if _logit_histogram_enabled():
            global _logit_hist
            if _logit_hist is None:
                _reset_logit_histogram()
            from reliquary.trainer.distributed import all_reduce_tensor_sum

            _logit_hist = all_reduce_tensor_sum(_logit_hist.to(_DIST.device)).cpu()

    if n_processed == 0:
        logger.info("train_step: no valid rollouts processed")
        return model

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
    if hasattr(grad_norm, "full_tensor"):
        grad_norm = grad_norm.full_tensor()  # FSDP2: a DTensor holding the global norm
    grad_norm_value = float(grad_norm)
    policy_metrics = _kl_telemetry_metrics(kl_stats)
    nonfinite_gradient = not math.isfinite(grad_norm_value)
    nonfinite_policy_ratio = (
        policy_metrics["train/ppo_ratio_nonfinite_ratio"] > 0.0
    )
    gradient_spike = (
        not nonfinite_gradient
        and grad_norm_value > GRAD_NORM_SKIP_THRESHOLD
    )
    policy_ratio_drift = (
        policy_metrics["train/ppo_ratio_outside_clip_ratio"]
        > PPO_RATIO_OUTSIDE_CLIP_SKIP_THRESHOLD
    )
    if (
        nonfinite_gradient
        or nonfinite_policy_ratio
        or gradient_spike
        or policy_ratio_drift
    ):
        if nonfinite_gradient:
            reason = "nonfinite_gradient"
        elif nonfinite_policy_ratio:
            reason = "nonfinite_policy_ratio"
        elif gradient_spike:
            reason = "gradient_spike"
        else:
            reason = "policy_ratio_drift"
        logger.warning(
            "train_step: rejected %s grad_norm=%s grad_threshold=%s "
            "ppo_outside_clip=%.6g ppo_threshold=%.6g; "
            "optimizer and checkpoint cadence unchanged",
            reason,
            grad_norm_value,
            GRAD_NORM_SKIP_THRESHOLD,
            policy_metrics["train/ppo_ratio_outside_clip_ratio"],
            PPO_RATIO_OUTSIDE_CLIP_SKIP_THRESHOLD,
        )
        failure_metrics = policy_metrics
        failure_metrics.update({
            "train/ppo_loss": total_ppo / n_processed,
            "train/kl": total_kl / n_processed,
            "train/grad_norm": grad_norm_value,
            "train/lr_applied": lr_applied,
            "train/lr_next": lr_applied,
            "train/step_skipped_nonfinite": float(nonfinite_gradient),
            "train/step_skipped_nonfinite_policy_ratio": float(
                nonfinite_policy_ratio
            ),
            "train/step_skipped_grad_spike": float(gradient_spike),
            "train/step_skipped_policy_ratio_drift": float(
                policy_ratio_drift
            ),
            "train/ppo_ratio_outside_clip_skip_threshold": (
                PPO_RATIO_OUTSIDE_CLIP_SKIP_THRESHOLD
            ),
            "train/pi_old_recomputed": float(behavior_model is not None),
            "train/rollouts_processed": n_processed,
            "train/rollouts_total": n_total_rollouts,
            "train/valid_rollout_ratio": n_processed / n_total_rollouts,
        })
        failure_metrics.update(_bft_training_metrics(plan))
        failure_metrics.update(shaping_metrics)
        failure_metrics.update(overlong_metrics)
        failure_metrics.update(environment_metrics)
        failure_metrics.update(_logit_metrics())
        if gate is not None:
            failure_metrics.update(gate.metrics())
        telemetry.log_training_step(failure_metrics, step=window_index)
        _optimizer.zero_grad(set_to_none=True)
        raise TrainingStepSkipped(
            reason,
            grad_norm_value,
            metrics=failure_metrics,
        )
    _optimizer.step()
    _scheduler.step()
    _save_optimizer_state()
    # Backward (and its checkpoint recomputes) are done: release this
    # thread's pinned unpad slot so the ~1 MB goes back to the allocator.
    _clear_unpad_sync_cache()
    lr_next = float(_scheduler.get_last_lr()[0])

    logger.info(
        "train_step: lr_applied=%.2e lr_next=%.2e ppo=%.4f kl=%.4f "
        "grad_norm=%.3f rollouts=%d/%d",
        lr_applied, lr_next, total_ppo / n_processed, total_kl / n_processed,
        float(grad_norm), n_processed, n_total_rollouts,
    )

    # Emit structured metrics to wandb (no-op if telemetry disabled).
    all_rewards = [r.reward for batch in batches for g in batch for r in g.rollouts]
    n_rewards = len(all_rewards)
    reward_mean = sum(all_rewards) / n_rewards
    reward_var = sum((r - reward_mean) ** 2 for r in all_rewards) / n_rewards
    reward_std = reward_var ** 0.5
    n_groups = sum(len(batch) for batch in batches)
    metrics = {
        # Keep ``train/lr`` as the historical post-scheduler value while
        # exposing the rate that actually produced this update explicitly.
        "train/lr": lr_next,
        "train/lr_applied": lr_applied,
        "train/lr_next": lr_next,
        "train/ppo_loss": total_ppo / n_processed,
        "train/kl": total_kl / n_processed,
        "train/grad_norm": float(grad_norm),
        "train/grad_clip_ratio": float(grad_norm) / GRAD_CLIP_NORM,
        "train/grad_was_clipped": float(grad_norm > GRAD_CLIP_NORM),
        "train/step_skipped_nonfinite": 0.0,
        "train/step_skipped_nonfinite_policy_ratio": 0.0,
        "train/step_skipped_grad_spike": 0.0,
        "train/step_skipped_policy_ratio_drift": 0.0,
        "train/ppo_ratio_outside_clip_skip_threshold": (
            PPO_RATIO_OUTSIDE_CLIP_SKIP_THRESHOLD
        ),
        "train/pi_old_recomputed": float(behavior_model is not None),
        "train/rollouts_processed": n_processed,
        "train/rollouts_total": n_total_rollouts,
        "train/valid_rollout_ratio": n_processed / n_total_rollouts,
        "rewards/mean": reward_mean,
        "rewards/std": reward_std,
        "rewards/min": min(all_rewards),
        "rewards/max": max(all_rewards),
        "batch/n_groups": n_groups,
        "batch/n_degenerate_groups": n_skipped,
        "batch/degenerate_ratio": n_skipped / n_groups,
    }
    metrics.update(_kl_telemetry_metrics(kl_stats))
    metrics.update(_bft_training_metrics(plan))
    metrics.update(shaping_metrics)
    metrics.update(overlong_metrics)
    metrics.update(environment_metrics)
    metrics.update(_logit_metrics())
    if gate is not None:
        metrics.update(gate.metrics())
    telemetry.log_training_step(metrics, step=window_index)

    return model
