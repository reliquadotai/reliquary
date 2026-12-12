"""GRAIL proof verification — primitives used by GrpoWindowBatcher.

The orchestration lives in `reliquary.validator.batcher`. This module only
exposes the per-commit checks that touch the model or the signature scheme.
"""

import ast
import base64
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import torch

from reliquary.constants import (
    CHALLENGE_K,
    LAYER_INDEX,
    MIN_EOS_PROBABILITY,
    T_PROTO,
)
from reliquary.shared.modeling import LOGIT_SOFTCAP_ATTR, resolve_eos_token_ids
from reliquary.environment.registry import get_environment_spec

logger = logging.getLogger(__name__)

_GPU_VOCAB_FLOAT_WORKSPACE_BYTES = 256 * 1024 * 1024
_UTILITY_ENTROPY_MAX_POSITIONS = 64


class DrawSettings(NamedTuple):
    """The forced draw the active profile prescribes, as the verifier checks it."""

    draw: str
    t: float
    top_k: int
    top_p: float
    stochastic_threshold: float
    # In the draw's own miss units: CDF distance, or Gumbel relative score shortfall.
    boundary_epsilon: float


def draw_settings() -> DrawSettings:
    """Read at call time, so a process checks the draw its profile declares."""
    from reliquary import constants
    from reliquary.environment.forced_sampling import DRAW_GUMBEL_MAX

    gumbel = constants.FORCED_DRAW == DRAW_GUMBEL_MAX
    return DrawSettings(
        draw=constants.FORCED_DRAW,
        t=T_PROTO,
        top_k=constants.TOP_K_PROTO,
        top_p=constants.TOP_P_PROTO,
        stochastic_threshold=constants.FORCED_SEED_STOCHASTIC_MAXPROB,
        boundary_epsilon=(
            constants.FORCED_SEED_GUMBEL_BOUNDARY_EPSILON
            if gumbel else constants.FORCED_SEED_CDF_BOUNDARY_EPSILON
        ),
    )


def lm_head_fp32() -> bool:
    """Whether the profile's logits come from an fp32 LM head (``sampling.lm_head_fp32``)."""
    from reliquary import constants

    return bool(constants.LM_HEAD_FP32)


def _uses_math_bft_environment(env_name: str | None) -> bool:
    try:
        return (
            get_environment_spec(str(env_name or "")).termination_policy
            == "math_bft"
        )
    except ValueError:
        return False


@dataclass(frozen=True)
class _CodeSemanticSpan:
    start: int
    end: int
    label: str


@dataclass
class ProofResult:
    """Return value of verify_commitment_proofs.

    ``has_sparse_outputs`` discriminates the production path from legacy
    test stubs. When True, the sparse fields below carry the validator's
    precomputed values from the forward pass — used by the behavioural
    checks (termination / logprob / distribution) instead of round-tripping
    the full logits tensor through PCIe. When False the batcher skips
    behavioural checks; this preserves the prior contract under which a
    stub returning empty logits opted the rollout out of behavioural
    enforcement.

    ``sketch_diff_max`` is the worst per-position |miner_sketch -
    validator_sketch| across the K sketch-challenge positions, surfaced
    for post-hoc threshold calibration even when the proof passed the
    current tolerance.
    """

    all_passed: bool
    passed: int
    checked: int
    sketch_diff_max: int = 0
    has_sparse_outputs: bool = False
    # Accepted for backwards-compatibility with stubs that constructed
    # ``ProofResult(..., logits=torch.empty(0))`` before the keep-on-GPU
    # refactor. Production never populates this — sparse fields below
    # carry everything the behavioural checks need. Default is a tiny
    # empty tensor; stubs that opt into behavioural enforcement should
    # set has_sparse_outputs=True and populate the sparse fields.
    logits: Any = field(default_factory=lambda: torch.empty(0))
    # Termination: EOS probability mass at logits[seq_len - 2]. None when
    # the model has no eos_token_id configured or seq_len < 2.
    p_stop: float | None = None
    # Logprob challenge: absolute token positions sampled by
    # indices_from_root_in_range, paired with the validator's
    # log-softmax(logits[idx - 1])[tokens[idx]] for each. Empty when
    # completion_length < CHALLENGE_K or any sampled index is out of
    # range — the logprob check treats that as a deterministic fail.
    challenge_lp_indices: list[int] = field(default_factory=list)
    challenge_lp_values: list[float] = field(default_factory=list)
    # Distribution check: chosen-token probability under T_PROTO at each
    # valid completion-producing position. One float per (t-1, t) pair
    # where prompt_length <= t < prompt_length + completion_length. May
    # be shorter than completion_length when boundary positions are
    # skipped (t == 0, t - 1 >= seq_len, t >= len(tokens)).
    completion_chosen_probs: list[float] = field(default_factory=list)
    # Token authenticity: argmax probability and argmax token id under T_PROTO,
    # aligned 1:1 with completion_chosen_probs (same surviving steps).
    completion_argmax_probs: list[float] = field(default_factory=list)
    completion_argmax_ids: list[int] = field(default_factory=list)
    # Research-only utility telemetry computed from the same proof forward.
    # Entropy is full-policy entropy before top-k/top-p at T_PROTO, sampled at
    # up to 64 evenly spaced completion positions. Hidden vectors are
    # float16/base64 to keep private window bundles compact.
    completion_entropies: list[float] = field(default_factory=list)
    hidden_start_f16_b64: str | None = None
    hidden_delta_f16_b64: str | None = None
    hidden_dim: int = 0
    hidden_end_completion_offset: int | None = None
    representation_shift_l2: float | None = None
    # Forced-seed consistency: how many completion positions were stochastic
    # under T_PROTO (argmax prob < FORCED_SEED_STOCHASTIC_MAXPROB) and how
    # many of those matched the forced inverse-CDF pick. Both 0 when the
    # caller didn't supply seed_u_values (protocol_version 0 rollouts).
    seed_n_stochastic: int = 0
    seed_n_match: int = 0
    seed_n_positions: int = 0
    seed_n_boundary_match: int = 0
    seed_n_hard_mismatch: int = 0
    seed_n_deterministic_hard_mismatch: int = 0
    seed_n_miss_gt_0_01: int = 0
    seed_n_miss_gt_0_05: int = 0
    seed_n_miss_gt_0_10: int = 0
    seed_max_cdf_miss: float = 0.0
    seed_first_hard_mismatch_offset: int | None = None
    # Termination escape: True when the final token IS the protocol's forced
    # inverse-CDF pick at the position that produced it. The miner cannot choose
    # where the public u selects EOS, so a match proves a legal draw regardless
    # of how improbable it was. None when there is no u-stream (pre-forced-seed
    # rollouts) or the rollout does not end on a stop token.
    terminal_pick_ok: bool | None = None
    # Distance from the public uniform to the submitted terminal token's CDF
    # interval. This is telemetry only and never relaxes termination.
    terminal_pick_cdf_miss: float | None = None
    # True when an unforced BFT rollout's phase-1 ``</think>`` token is the
    # exact public forced-seed pick at that position. This lets the validator
    # recognize the reference miner's natural 2048+512 local cap without
    # trusting a miner-supplied flag or permitting an injected close token.
    natural_close_pick_ok: bool | None = None
    natural_close_pick_cdf_miss: float | None = None
    # TOPLOC, when the task's contract names it; all_passed stays GRAIL's.
    toploc_checked: bool = False
    toploc_passed: bool = False
    toploc_reason: str | None = None
    toploc_worst_exp: int = 0
    toploc_worst_mant_mean: float = 0.0
    toploc_worst_mant_median: float = 0.0
    # Signed episodes only: every model turn ending on a stop token ends on the forced pick.
    # None: no such turn checked, or not a signed episode.
    episode_stop_picks_ok: bool | None = None
    episode_stop_first_bad_turn: int | None = None
    # Telemetry only (never a relaxation): the first failed turn's distance to its stop's CDF interval.
    episode_stop_cdf_miss: float | None = None


def verify_signature(commit: dict, hotkey: str) -> bool:
    """Hard check: verify Ed25519 signature on commit binding."""
    from reliquary.protocol.signatures import verify_commit_signature

    return verify_commit_signature(commit, hotkey)


def _eos_set_from_model(model: Any, tokenizer: Any) -> set[int]:
    """Resolve all stop tokens used by termination and p_stop checks."""
    return resolve_eos_token_ids(model, tokenizer)


def bft_forced_cap_length(rollout_meta: dict) -> int | None:
    """Return the local forced-BFT cap for rollout metadata, if applicable.

    Forced BFT rollouts stop at thinking budget + canonical FORCE span + answer
    budget, which is intentionally lower than the global hard schema cap. The
    force span is byte-validated later by ``validate_force_span``; this helper
    only lets termination logic recognize the intended BFT local cap.
    """
    if not rollout_meta.get("forced"):
        return None
    span = rollout_meta.get("force_span")
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        return None
    try:
        start = int(span[0])
        end = int(span[1])
    except (TypeError, ValueError):
        return None
    if end <= start:
        return None

    from reliquary.constants import BFT_ANSWER_BUDGET, BFT_THINKING_BUDGET

    return BFT_THINKING_BUDGET + (end - start) + BFT_ANSWER_BUDGET


def is_forced_bft_cap_termination(commit: dict) -> bool:
    """True when a forced BFT rollout reached its local answer cap."""
    rollout_meta = commit.get("rollout", {}) or {}
    cap = bft_forced_cap_length(rollout_meta)
    if cap is None:
        return False
    try:
        completion_length = int(rollout_meta.get("completion_length", 0))
    except (TypeError, ValueError):
        return False
    return completion_length == cap


def is_natural_bft_cap_candidate(
    commit: dict,
    tokenizer: Any,
    *,
    env_name: str | None,
) -> bool:
    """Return whether *commit* has the structural natural-BFT cap shape.

    The reference miner runs 2048 phase-1 tokens. If that stream naturally
    emitted the atomic ``</think>`` token but did not emit EOS, it continues
    for exactly 512 answer tokens without an injected FORCE span. The cheap
    HTTP preflight may use this structural predicate to let such a rollout
    reach the GPU. Final acceptance additionally requires
    ``ProofResult.natural_close_pick_ok`` so a miner cannot manufacture the
    close token.
    """
    if not _uses_math_bft_environment(env_name):
        return False

    rollout_meta = commit.get("rollout", {}) or {}
    if rollout_meta.get("forced") or rollout_meta.get("force_span") not in (None, []):
        return False

    from reliquary.constants import BFT_ANSWER_BUDGET, BFT_THINKING_BUDGET
    from reliquary.shared.modeling import has_think_close, think_close_token_ids

    try:
        prompt_length = int(rollout_meta.get("prompt_length", 0))
        completion_length = int(rollout_meta.get("completion_length", 0))
    except (TypeError, ValueError):
        return False
    if completion_length != BFT_THINKING_BUDGET + BFT_ANSWER_BUDGET:
        return False

    tokens = list(commit.get("tokens") or [])
    if prompt_length + completion_length != len(tokens):
        return False
    try:
        close_ids = set(think_close_token_ids(tokenizer))
    except Exception:
        return False
    phase1 = tokens[
        prompt_length: prompt_length + BFT_THINKING_BUDGET
    ]
    return has_think_close(phase1, close_ids)


def verify_termination(
    commit: dict,
    tokenizer: Any,
    proof: "ProofResult | None" = None,
    model: Any = None,
    *,
    env_name: str | None = None,
    require_forced_terminal_pick: bool = False,
) -> bool:
    """Two paths to a valid termination, both gaming-safe:

    Path 1 — max-length termination: total token sequence (prompt +
    completion) reached the network-wide protocol cap
    ``MAX_NEW_TOKENS_PROTOCOL_CAP``. The miner ran out of context window.
    We check the *total* length rather than ``completion_length`` alone
    because honest miners running under a ``max_model_len`` ceiling
    (e.g. vLLM, where prompt + generation ≤ max_model_len) can never
    satisfy ``completion_length ≥ cap``.

    Path 2 — natural EOS termination: ``tokens[-1]`` is one of the
    configured stop tokens. Under the forced-seed v6 contract it must be the
    exact inverse-CDF pick. Legacy profiles accept either

      (a) its probability mass at the previous position's softmax
          (``p_stop``) is at least ``MIN_EOS_PROBABILITY``, or
      (b) it IS the protocol's forced inverse-CDF pick at that position
          (``terminal_pick_ok``).

    The probability gate catches sampler-forced stops at near-zero
    probability that wouldn't pass an honest decode. On its own it also
    rejects the *honest* case where the forced stream drew EOS mid-reasoning
    from the nucleus by chance — a legal but improbable stop the miner cannot
    resample away. (b) recovers exactly those: ``u`` is a public hash of the
    window randomness, so a miner cannot choose where it selects EOS, and a
    forged stop still fails. Both values are precomputed on GPU by
    ``verify_commitment_proofs`` and carried on ``proof`` — there's no
    per-call softmax on a CPU logits tensor.
    """
    from reliquary.constants import (
        MAX_NEW_TOKENS_PROTOCOL_CAP,
        max_new_tokens_for_environment,
    )

    tokens = commit["tokens"]
    rollout_meta = commit.get("rollout", {}) or {}
    completion_length = int(rollout_meta.get("completion_length", 0))
    prompt_length = int(rollout_meta.get("prompt_length", 0))
    protocol_cap = (
        max_new_tokens_for_environment(env_name)
        if env_name is not None
        else MAX_NEW_TOKENS_PROTOCOL_CAP
    )

    if (
        prompt_length + completion_length >= protocol_cap
        or (
            _uses_math_bft_environment(env_name)
            and is_forced_bft_cap_termination(commit)
        )
    ):
        return True
    if (
        is_natural_bft_cap_candidate(commit, tokenizer, env_name=env_name)
        and proof is not None
        and proof.natural_close_pick_ok is True
    ):
        return True

    eos_set = _eos_set_from_model(model, tokenizer)
    total_length = prompt_length + completion_length
    if not eos_set:
        logger.warning(
            "termination_fail reason=no_eos_set prompt_length=%d "
            "completion_length=%d total=%d cap=%d",
            prompt_length, completion_length, total_length,
            protocol_cap,
        )
        return False

    last_tok = int(tokens[-1])
    in_eos = last_tok in eos_set
    p_stop = proof.p_stop if proof is not None else None
    forced_pick = bool(proof.terminal_pick_ok) if proof is not None else False
    if p_stop is None:
        logger.warning(
            "termination_fail reason=no_p_stop prompt_length=%d "
            "completion_length=%d total=%d cap=%d last_token=%d",
            prompt_length, completion_length, total_length,
            protocol_cap, last_tok,
        )
        return False

    ok = in_eos and (
        forced_pick
        if require_forced_terminal_pick
        else p_stop >= MIN_EOS_PROBABILITY or forced_pick
    )
    if not ok:
        logger.warning(
            "termination_fail prompt_length=%d completion_length=%d "
            "total=%d cap=%d last_token=%d in_eos=%s p_stop=%.5f "
            "min_p=%.3f forced_pick=%s eos_set=%s",
            prompt_length, completion_length, total_length,
            protocol_cap,
            last_tok, in_eos, p_stop, MIN_EOS_PROBABILITY, forced_pick,
            sorted(eos_set),
        )
    return ok


def is_cap_truncation(
    commit: dict,
    tokenizer: Any,
    proof: "ProofResult | None" = None,
    model: Any = None,
    *,
    env_name: str | None = None,
    require_forced_terminal_pick: bool = False,
) -> bool:
    """Return True when a cap-hit rollout did not naturally stop on EOS.

    ``verify_termination`` accepts the protocol cap path so one honest runaway
    rollout can remain usable. The batcher still needs to count those cap hits
    as truncations when the EOS probability gate did not pass, otherwise a
    miner can force every rollout to max length and bypass the existing
    per-submission truncation budget.
    """
    from reliquary.constants import (
        MAX_NEW_TOKENS_PROTOCOL_CAP,
        max_new_tokens_for_environment,
    )

    rollout_meta = commit.get("rollout", {}) or {}
    completion_length = int(rollout_meta.get("completion_length", 0))
    prompt_length = int(rollout_meta.get("prompt_length", 0))
    protocol_cap = (
        max_new_tokens_for_environment(env_name)
        if env_name is not None
        else MAX_NEW_TOKENS_PROTOCOL_CAP
    )
    if (
        _uses_math_bft_environment(env_name)
        and is_forced_bft_cap_termination(commit)
    ):
        return False
    if (
        is_natural_bft_cap_candidate(commit, tokenizer, env_name=env_name)
        and proof is not None
        and proof.natural_close_pick_ok is True
    ):
        return False

    if prompt_length + completion_length < protocol_cap:
        return False

    eos_set = _eos_set_from_model(model, tokenizer)
    if not eos_set:
        return True

    tokens = commit.get("tokens") or []
    if not tokens:
        return True

    p_stop = proof.p_stop if proof is not None else None
    forced_pick = bool(proof.terminal_pick_ok) if proof is not None else False
    return not (
        int(tokens[-1]) in eos_set
        and p_stop is not None
        and (
            forced_pick
            if require_forced_terminal_pick
            else p_stop >= MIN_EOS_PROBABILITY or forced_pick
        )
    )


def has_eos_padding(
    commit: dict,
    tokenizer: Any,
    model: Any = None,
) -> bool:
    """Return True when completion tokens continue after an EOS token.

    Honest generation should stop at the first EOS; the reference miner also
    truncates there before building the proof. Keeping extra EOS tokens (or any
    tokens after EOS) manufactures long, high-probability tails that satisfy
    the logprob/distribution checks while poisoning training with stop-token
    padding.
    """
    eos_set = _eos_set_from_model(model, tokenizer)
    if not eos_set:
        return False

    tokens = list(commit.get("tokens") or [])
    rollout_meta = commit.get("rollout", {}) or {}
    prompt_length = int(rollout_meta.get("prompt_length", 0))
    completion_length = int(rollout_meta.get("completion_length", 0))
    completion = tokens[prompt_length: prompt_length + completion_length]
    eos_positions = [
        idx for idx, token in enumerate(completion) if int(token) in eos_set
    ]
    if not eos_positions:
        return False
    return len(eos_positions) > 1 or eos_positions[0] != len(completion) - 1


class _LazyLogitRows:
    """Read-only row view of ``lm_head(hidden)`` that never builds the block.

    The full [seq_len, vocab] tensor is 8.2 GB at production scale (16.5k
    tokens x 248k vocab), allocated once per rollout and 8 times per proof on
    a GPU already past its allocator cliff. Every consumer below only ever
    reads rows out of it, so this computes lm_head on the rows asked for and
    nothing else — including skipping the prompt rows, which nothing reads.

    Duck-types the read-only tensor surface those consumers use (integer,
    slice and tensor indexing, ``index_select``, ``shape``, ``size``,
    ``device``) so the shared ``forced_sampling`` chunk loop works unchanged.

    Rows are NOT bit-identical to indexing a materialised ``lm_head(hidden)``:
    projecting [n, hidden] and [seq_len, hidden] selects different kernels and
    accumulation orders, which measures at 1-2 ulps. That matters because the
    forced-seed gate enforces *exact* inverse-CDF picks, so the drift is what
    could flip an honest miner's verdict. It moves the CDF by ~6e-8 against a
    FORCED_SEED_CDF_BOUNDARY_EPSILON of 2e-3; the bound is asserted in
    tests/unit/test_verifier_fused_lm_head.py.
    """

    def __init__(self, hidden: torch.Tensor, lm_head: Any, vocab_size: int, *,
                 fp32_head: bool = False) -> None:
        self._hidden = hidden
        self._lm_head = lm_head
        self._fp32_head = bool(fp32_head)
        self._weight_fp32 = cached_fp32_head_weight(lm_head) if self._fp32_head else None
        self.shape = torch.Size((int(hidden.shape[0]), int(vocab_size)))

    @property
    def device(self) -> Any:
        return self._hidden.device

    def size(self, dim: int | None = None) -> Any:
        return self.shape if dim is None else self.shape[dim]

    def _project(self, rows: torch.Tensor) -> torch.Tensor:
        # The rows are projected after the caller's no_grad forward has
        # returned, so guard here too: a graph held on lm_head weights would
        # retain exactly the memory this class exists to free.
        with torch.no_grad():
            if self._fp32_head:
                logits = _fp32_head_logits(rows, self._lm_head, weight_fp32=self._weight_fp32)
            else:
                logits = self._lm_head(rows)
            return apply_logit_softcap(logits, self._lm_head)


    def index_select(self, dim: int, index: torch.Tensor) -> torch.Tensor:
        if dim != 0:
            raise ValueError("_LazyLogitRows only selects along rows")
        return self._project(self._hidden.index_select(0, index))

    def __getitem__(self, key: Any) -> torch.Tensor:
        return self._project(self._hidden[key])


_MM_OUT_DTYPE: bool | None = None


def _mm_has_out_dtype() -> bool:
    """Whether this torch's ``torch.mm`` takes ``out_dtype`` on CUDA (probed once on a 1x1 product)."""
    global _MM_OUT_DTYPE
    if _MM_OUT_DTYPE is None:
        try:
            one = torch.ones(1, 1, dtype=torch.bfloat16, device="cuda")
            torch.mm(one, one, out_dtype=torch.float32)
            _MM_OUT_DTYPE = True
        except TypeError:
            _MM_OUT_DTYPE = False
    return _MM_OUT_DTYPE


# Half dtypes whose values TF32 (11-bit significand) holds exactly: bf16 (8 bits) and fp16 (11 bits). Their fp32
# head runs on TF32 tensor cores with the same products as an fp32 SGEMM (only the summation order differs).
_TF32_EXACT = (torch.bfloat16, torch.float16)


def _tf32_exact_cuda(rows, weight) -> bool:
    """Both operands on CUDA in one half dtype TF32 holds exactly (``_TF32_EXACT``)."""
    return bool(rows.is_cuda and rows.dtype == weight.dtype and weight.dtype in _TF32_EXACT)


def fp32_head_weight(weight: torch.Tensor) -> torch.Tensor | None:
    """The fp32 operand ``fp32_head_matmul`` would cast ``weight`` to on every call, cast once, for a caller that
    projects many row chunks through the same weight (the forced draw of a micro-batch: 4 GB re-cast per 512-row
    chunk on the 9B costs as much as the TF32 product). None when the call needs no cast (``out_dtype``, or not a
    bf16 or fp16 CUDA weight) or ``RELIQUARY_FP32_HEAD_WEIGHT_CACHE=0``."""
    import os

    if os.environ.get("RELIQUARY_FP32_HEAD_WEIGHT_CACHE", "1") == "0":
        return None
    weight = weight.detach()
    if not _tf32_exact_cuda(weight, weight) or _mm_has_out_dtype():
        return None
    return weight.float()


def fp32_head_matmul(rows: torch.Tensor, weight: torch.Tensor, *,
                     weight_fp32: torch.Tensor | None = None) -> torch.Tensor:
    """``sampling.lm_head_fp32``: rows @ W.T with fp32 products and accumulation, fp32 out. With bf16 operands on
    CUDA (production) it is the cuBLAS call vLLM's ``head_dtype=float32`` makes (``torch.mm(..., out_dtype=
    float32)``, tensor cores; 13.7x faster than an fp32 SGEMM at 2048 rows of the 9B on H100, 1 different Gumbel
    pick in 381k, 2026-10-16). On a torch without ``out_dtype`` (2.7, the pinned one) the same tensor-core product:
    the operands upcast to fp32 with TF32 on. A bf16 value (8-bit significand) is exact in TF32 (11-bit), so TF32
    rounds nothing and the products and fp32 accumulation are those of ``out_dtype``; only the summation order may
    differ. With TF32 off this fallback ran the head 10x slower: ~65 % of every training step on
    teutonic-rl-async-v1 (2026-10-23). fp16 operands take the same path (an 11-bit significand, exact in TF32).
    Any other operands: an fp32 matmul with TF32 off. ``weight_fp32``:
    ``fp32_head_weight(weight)``, the same upcast done once by the caller (the products are unchanged).
    bf16 x bf16 products are exact in fp32: only the summation order differs (~4e-4 at most on the 9B)."""
    weight = weight.detach()
    # fp16 as bf16: its values are exact in TF32 too (an fp16 order's audit ran 2.1x slower on the fp32 SGEMM).
    half_cuda = _tf32_exact_cuda(rows, weight)
    if half_cuda and _mm_has_out_dtype():
        with torch.autocast(device_type="cuda", enabled=False):
            return torch.mm(rows, weight.T, out_dtype=torch.float32)
    # no out_dtype in this torch (or not half CUDA): the same products through TF32 below
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = half_cuda
    try:
        with torch.autocast(device_type=rows.device.type, enabled=False):
            rhs = weight_fp32 if weight_fp32 is not None and half_cuda else weight.float()
            return rows.float() @ rhs.T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def apply_logit_softcap(logits: torch.Tensor, lm_head: Any) -> torch.Tensor:
    """``cap * tanh(logits / cap)`` when the model caps its final logits (Gemma: ``final_logit_softcapping``,
    marked on the head by ``shared.modeling``), as its own forward and vLLM do before any sampling; else as is."""
    cap = getattr(lm_head, LOGIT_SOFTCAP_ATTR, None)
    if not cap:
        return logits
    return torch.tanh(logits / cap) * cap


def _fp32_head_logits(rows: torch.Tensor, lm_head: Any, *, weight_fp32: torch.Tensor | None = None) -> torch.Tensor:
    if getattr(lm_head, "bias", None) is not None:
        raise RuntimeError("fp32 LM head: a biased head is not supported")
    return fp32_head_matmul(rows.reshape(-1, rows.shape[-1]), lm_head.weight,
                            weight_fp32=weight_fp32).reshape(*rows.shape[:-1], -1)


_HEAD_WEIGHT_CACHE_ATTR = "_reliquary_fp32_head_weight"


def cached_fp32_head_weight(lm_head: Any) -> torch.Tensor | None:
    """``fp32_head_weight`` of ``lm_head``, cast once and kept on the module until its weight changes (a swap or a
    delta writes it in place and bumps its version). The audit projects a sequence's rows in hundreds of chunks:
    re-cast per chunk, the head took ~60 % of the warped verify on the 9B (H200, torch 2.7, 2026-11-07)."""
    weight = getattr(lm_head, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return None
    try:
        stamp = (weight.data_ptr(), weight._version, tuple(weight.shape))
    except RuntimeError:  # an inference-mode tensor has no version counter: never cached
        return fp32_head_weight(weight)
    held = getattr(lm_head, _HEAD_WEIGHT_CACHE_ATTR, None)
    if held is not None and held[0] == stamp:
        return held[1]
    cast = fp32_head_weight(weight)
    try:
        object.__setattr__(lm_head, _HEAD_WEIGHT_CACHE_ATTR, (stamp, cast) if cast is not None else None)
    except (AttributeError, TypeError):
        pass
    return cast


def _lm_head_vocab_size(lm_head: Any) -> int | None:
    """Vocabulary width of an lm_head without projecting anything through it."""
    out_features = getattr(lm_head, "out_features", None)
    if isinstance(out_features, int) and out_features > 0:
        return out_features
    weight = getattr(lm_head, "weight", None)
    if weight is not None and getattr(weight, "ndim", 0) == 2:
        return int(weight.shape[0])
    return None


def policy_token_positions(
    tokens: list[int], rollout_meta: dict[str, Any]
) -> list[int]:
    """Absolute sampled-token positions for legacy or Episode v1 traces."""

    episode = rollout_meta.get("episode")
    if isinstance(episode, dict):
        positions: list[int] = []
        previous = 0
        for raw_span in episode.get("assistant_spans") or []:
            if not isinstance(raw_span, (list, tuple)) or len(raw_span) != 2:
                return []
            start, end = int(raw_span[0]), int(raw_span[1])
            if start < previous or end <= start or end > len(tokens):
                return []
            positions.extend(range(start, end))
            previous = end
        return positions
    prompt_length = int(rollout_meta.get("prompt_length", 0))
    completion_length = int(rollout_meta.get("completion_length", 0))
    return _completion_valid_t(
        tokens, prompt_length, completion_length, len(tokens)
    )


def signed_episode_spans(rollout_meta: dict[str, Any], seq_len: int) -> list[tuple[int, int]] | None:
    """The model spans of a signed episode; None for any other rollout, ``[]`` when malformed
    (no proof passes an empty span list). Read strictly: integer pairs, ordered, non-empty,
    non-overlapping, inside the sequence and after the declared prompt."""
    from reliquary.protocol.submission import is_signed_episode

    if not is_signed_episode(rollout_meta):
        return None
    episode = rollout_meta["episode"]
    raw_spans = episode.get("assistant_spans")
    if not isinstance(raw_spans, (list, tuple)):
        return []
    try:
        prompt_length = int(rollout_meta.get("prompt_length", 0))
    except (TypeError, ValueError, OverflowError):
        return []
    spans: list[tuple[int, int]] = []
    previous = max(1, prompt_length)
    for raw in raw_spans:
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            return []
        if not all(type(value) is int for value in raw):
            return []
        start, end = raw
        if start < previous or end <= start or end > seq_len:
            return []
        spans.append((start, end))
        previous = end
    return spans


def _episode_stop_picks(
    logits_gpu: Any,
    tokens: list[int],
    spans: list[tuple[int, int]],
    policy_positions: list[int],
    stop_ids: set[int],
    seed_u_values: list[float],
) -> tuple[bool | None, int | None, float | None]:
    """Each model turn that ends on a stop token (a natural stop or a tool-call stop) must end
    on the profile's forced pick for ``u_j`` over ``logits[t - 1]``, ``j`` its model-token offset in the episode.
    A turn cut by its cap ends on no stop: the admission's structural check (exactly the cap) covers it.
    ``(True, None, None)`` when every checked turn passed, ``(False, turn, cdf_miss)`` at the first that did
    not (a stop the u-stream does not reach fails too, with no distance), ``(None, None, None)`` when no turn
    ended on a stop. ``cdf_miss`` is telemetry only."""
    if not stop_ids:
        return None, None, None
    offset_of = {position: offset for offset, position in enumerate(policy_positions)}
    checked = False
    for turn, (_start, end) in enumerate(spans):
        t = end - 1
        if int(tokens[t]) not in stop_ids:
            continue
        offset = offset_of.get(t)
        if offset is None or offset >= len(seed_u_values):
            return False, turn, None
        exact, miss = _forced_pick_diagnostics(logits_gpu[t - 1], int(tokens[t]), seed_u_values[offset])
        checked = True
        if not exact:
            return False, turn, min(1.0, max(0.0, float(miss)))
    return (True, None, None) if checked else (None, None, None)


def proof_challenge_indices(
    tokens: list[int],
    rollout_meta: dict[str, Any],
    randomness: str,
) -> list[int]:
    """Select GRAIL positions from the policy span for Episode v1.

    Tool observations and renderer separators are validator-produced and
    replayed byte-exactly. V8 therefore spends its bounded sketch challenges
    only on model-generated assistant tokens. Legacy v7 keeps its historical
    full-sequence selection unchanged.
    """

    from reliquary.protocol.crypto import indices_from_root

    episode = rollout_meta.get("episode")
    if isinstance(episode, dict):
        policy_positions = policy_token_positions(tokens, rollout_meta)
        if not policy_positions:
            return []
        relative = indices_from_root(
            tokens,
            randomness,
            len(policy_positions),
            min(CHALLENGE_K, len(policy_positions)),
        )
        return [policy_positions[index] for index in relative]
    return indices_from_root(
        tokens,
        randomness,
        len(tokens),
        min(CHALLENGE_K, len(tokens)),
    )


def forward_single_layer_for_batch(model: Any, tokens: torch.Tensor, mask: Any, layer_index: int, **kwargs: Any):
    """One pass for several rollouts at once. Named apart so a test can watch it run."""
    from reliquary.shared.forward import forward_single_layer

    with torch.no_grad():
        return forward_single_layer(model, tokens, mask, layer_index, **kwargs)


def plan_verification_passes(
    commits: list[dict], *, token_budget: int, pad: bool = False,
) -> list[list[int]]:
    """Group rollouts into the passes that will verify them.

    Without padding, only rollouts of the same token count travel together, and the verdicts are
    the ones one-at-a-time verification returns, to the bit. That is the safe grouping, and on
    real traffic it is barely a grouping at all: completions that terminate on their own almost
    never share a length, measured at 1.02 rollouts per pass over 384 real groups of sixteen.

    With padding, rollouts of nearby length share a pass and each row is cut back to its own
    tokens afterwards. Nothing a row reads comes from the padding: attention here is causal, so a
    position never sees a later one, and the tokens after a rollout's end are later ones. What the
    padding can still move is the arithmetic — a wider batch tiles and reduces differently — and
    that is a property of the kernel, not of this code.

    Sorted by length so a pass pads as little as possible, and budgeted on the padded width, which
    is what actually lands on the card.
    """
    order = sorted(range(len(commits)), key=lambda index: len(commits[index]["tokens"]))
    if not pad:
        by_length: dict[int, list[int]] = {}
        for index in order:
            by_length.setdefault(len(commits[index]["tokens"]), []).append(index)
        passes = []
        for length, members in sorted(by_length.items()):
            per_pass = max(1, token_budget // max(1, length))
            for start in range(0, len(members), per_pass):
                passes.append(members[start : start + per_pass])
        return passes
    passes, current, widest = [], [], 0
    for index in order:
        length = len(commits[index]["tokens"])
        width = max(widest, length)
        if current and width * (len(current) + 1) > token_budget:
            passes.append(current)
            current, widest, width = [], 0, length
        current.append(index)
        widest = width
    if current:
        passes.append(current)
    return passes


def forward_rows_for_batch(
    commits: list[dict],
    model: Any,
    *,
    token_budget: int | None = None,
    pad: bool = False,
) -> dict[int, tuple[Any, Any]]:
    """The rows of a pass, one entry per rollout, keyed by its position in the list.

    Split out so a worker can pay the traversal once for a batch and hand each rollout its rows
    when the proof for it arrives. Each rollout is handed exactly its own tokens' rows: what sat
    beside it in the pass, and what was padded after it, are cut away here.
    """
    from reliquary.constants import LAYER_INDEX, PROOF_BATCH_TOKEN_BUDGET

    budget = PROOF_BATCH_TOKEN_BUDGET if token_budget is None else token_budget
    device = next(model.parameters()).device
    materialize = _lm_head_vocab_size(getattr(model, "lm_head", None)) is None
    rows: dict[int, tuple[Any, Any]] = {}
    # A rollout with images (``images``: the signed ones admission attached, ``shared.vision_inputs``) is verified alone: its vision
    # tower reads its own images where its placeholders are.
    from reliquary.shared.vision_inputs import commit_vision

    seen = [index for index, commit in enumerate(commits) if commit.get("images")]
    for index in seen:
        tokens = torch.tensor([commits[index]["tokens"]], dtype=torch.long, device=device)
        vision = commit_vision(commits[index], model, device=device)
        hidden, logits = forward_single_layer_for_batch(model, tokens, None, LAYER_INDEX,
                                                        materialize_logits=materialize, vision=vision)
        rows[index] = (hidden[0], None if logits is None else logits[0])
    text_only = [commit for commit in commits if not commit.get("images")]
    positions = [index for index, commit in enumerate(commits) if not commit.get("images")]
    for group in plan_verification_passes(text_only, token_budget=budget, pad=pad):
        group = [positions[i] for i in group]
        lengths = [len(commits[index]["tokens"]) for index in group]
        width = max(lengths)
        # Padded with zeros rather than a token of the rollout's own: a causal position never
        # reads what comes after it, so what the padding is cannot reach a row, but what it is
        # must not depend on the rollout either, or two validators would pad differently.
        batch = torch.zeros((len(group), width), dtype=torch.long, device=device)
        for row, index in enumerate(group):
            batch[row, : lengths[row]] = torch.tensor(
                commits[index]["tokens"], dtype=torch.long, device=device,
            )
        hidden, logits = forward_single_layer_for_batch(
            model, batch, None, LAYER_INDEX, materialize_logits=materialize,
        )
        for row, index in enumerate(group):
            end = lengths[row]
            rows[index] = (
                hidden[row, :end],
                None if logits is None else logits[row, :end],
            )
    return rows


def verify_commitment_proofs_batch(
    commits: list[dict],
    model: Any,
    window_randomness: str,
    *,
    tokenizer: Any = None,
    seed_u_values: list[list[float] | None] | None = None,
    token_budget: int | None = None,
    pad: bool = False,
) -> list[ProofResult]:
    """Verify several rollouts with one traversal of the model per pass.

    A resident replica barely notices; a streamed one pays a full traversal for every forward, so
    verifying one rollout at a time would pay it over and over. Measured on an H100 with
    Qwen3-30B-A3B: 7.6 s for a single rollout against 0.22 s each at thirty-two.
    """
    from reliquary.constants import LAYER_INDEX, PROOF_BATCH_TOKEN_BUDGET

    rows = forward_rows_for_batch(commits, model, token_budget=token_budget, pad=pad)
    results: list[Any] = []
    for index, commit in enumerate(commits):
        seeds = None if seed_u_values is None else seed_u_values[index]
        results.append(
            verify_commitment_proofs(
                commit,
                model,
                window_randomness,
                tokenizer=tokenizer,
                seed_u_values=seeds,
                forward=rows[index],
            )
        )
    return results


def proof_forward_rows(model: Any, tokens: list[int], *, forward: tuple[Any, Any] | None = None,
                       device: Any = None, images: list[str] | None = None) -> tuple[torch.Tensor, Any]:
    """The proof path's forward of one sequence: (hidden [seq_len, hidden], logit rows [seq_len, vocab]).

    Batch 1 on the model's device unless ``forward`` hands this sequence's rows out of a batched pass.
    ``images``: the sequence's signed images (data URIs, prompt order), read by the vision tower where its
    placeholders are (``shared.vision_inputs``); None for a text sequence.
    The logit rows are projected lazily through ``lm_head`` (in fp32 when the profile's
    ``sampling.lm_head_fp32`` says so); a model without a separable head returns its materialised logits."""
    from reliquary.shared.forward import forward_single_layer

    lm_head = getattr(model, "lm_head", None)
    # Row-wise projection needs a separable head whose width we can read
    # without projecting; anything else keeps the old materialised block.
    vocab_size = _lm_head_vocab_size(lm_head)
    can_project_rows = vocab_size is not None
    if forward is not None:
        # This rollout's rows out of a pass that ran for several of them: one traversal of the
        # model serves the whole batch, which is what makes a streamed replica affordable.
        hidden_states_gpu, logits_batch = forward
    else:
        if device is None:
            device = next(model.parameters()).device
        input_ids = torch.tensor([list(tokens)], device=device)
        vision = None
        if images:
            from reliquary.shared.vision_inputs import commit_vision

            vision = commit_vision({"tokens": list(tokens), "images": list(images)}, model, device=device)
        with torch.no_grad():
            hidden_rows, logits_rows = forward_single_layer(
                model, input_ids, None, LAYER_INDEX,
                materialize_logits=not can_project_rows, vision=vision,
            )
        hidden_states_gpu = hidden_rows[0]
        logits_batch = None if logits_rows is None else logits_rows[0]

    fp32_head = lm_head_fp32()
    if logits_batch is None:
        return hidden_states_gpu, _LazyLogitRows(hidden_states_gpu, lm_head, vocab_size,
                                                 fp32_head=fp32_head)
    if fp32_head:
        raise RuntimeError("fp32 LM head: this model's logits come materialised from its "
                           "forward, not from a separable lm_head")
    return hidden_states_gpu, logits_batch  # [seq_len, vocab_size], kept on GPU


def verify_commitment_proofs(
    commit: dict,
    model: Any,
    window_randomness: str,
    *,
    tokenizer: Any = None,
    seed_u_values: list[float] | None = None,
    forward: tuple[Any, Any] | None = None,
) -> ProofResult:
    """Hard check: verify GRAIL sketch commitments against the model
    forward pass, AND precompute the sparse values the behavioural
    checks consume downstream.

    The body forward runs once on GPU. The lm_head runs once on GPU.
    Everything the behavioural checks need (p_stop for termination, the
    validator's logprob at K logprob-challenge positions, the chosen-
    token probability under T_PROTO at every completion position) is
    computed on GPU and transferred to CPU as a handful of floats —
    NOT as a [seq_len, vocab] tensor (which would dominate the wall-clock
    cost via PCIe). Only the per-position hidden states needed by the
    sketch verification move to CPU as a [seq_len, hidden_dim] tensor,
    which is two orders of magnitude smaller than the logits would be.

    ``seed_u_values``, when provided, are the forced per-position uniforms
    for this rollout (completion-offset indexed); the seed-consistency
    counts are computed on GPU the same way. When None (pre-forced-seed
    clients), ``seed_n_stochastic``/``seed_n_match`` stay at 0 — no-op.
    """
    from reliquary.protocol.grail_verifier import GRAILVerifier
    from reliquary.shared.hf_compat import resolve_hidden_size
    from reliquary.validator.utility_telemetry import utility_telemetry_enabled

    tokens = commit["tokens"]
    commitments = commit["commitments"]
    rollout_meta = commit.get("rollout", {}) or {}
    prompt_length = int(rollout_meta.get("prompt_length", 0))
    completion_length = int(rollout_meta.get("completion_length", 0))
    policy_positions = policy_token_positions(tokens, rollout_meta)

    seq_len = len(tokens)
    signed_spans = signed_episode_spans(rollout_meta, seq_len)
    capture_utility = utility_telemetry_enabled()

    # SECURITY: Always use the validator's independently-computed randomness.
    # A miner who controls the randomness can predict which positions are
    # challenged and only forge those.
    randomness = window_randomness

    hidden_dim = resolve_hidden_size(model)
    verifier = GRAILVerifier(hidden_dim=hidden_dim)
    r_vec = verifier.generate_r_vec(randomness)

    challenge_indices = proof_challenge_indices(
        tokens,
        rollout_meta,
        randomness,
    )
    challenge_domain_size = (
        len(policy_positions)
        if isinstance(rollout_meta.get("episode"), dict)
        else seq_len
    )
    expected_challenges = min(CHALLENGE_K, challenge_domain_size)

    device = next(model.parameters()).device
    hidden_states_gpu, logits_gpu = proof_forward_rows(model, tokens, forward=forward, device=device)

    p_stop = _gpu_p_stop(
        logits_gpu, seq_len, _eos_set_from_model(model, tokenizer), device,
    )
    challenge_lp_indices, challenge_lp_values = _gpu_challenge_logprobs(
        logits_gpu, tokens, prompt_length, completion_length, randomness, device,
        policy_positions=policy_positions,
    )
    (
        completion_chosen_probs,
        completion_argmax_probs,
        completion_argmax_ids,
        completion_entropies,
    ) = _gpu_completion_token_stats(
        logits_gpu, tokens, prompt_length, completion_length, seq_len, device,
        include_entropy=capture_utility,
        policy_positions=policy_positions,
    )

    seed_n_stochastic = 0
    seed_n_match = 0
    seed_n_positions = 0
    seed_n_boundary_match = 0
    seed_n_hard_mismatch = 0
    seed_n_deterministic_hard_mismatch = 0
    seed_n_miss_gt_0_01 = 0
    seed_n_miss_gt_0_05 = 0
    seed_n_miss_gt_0_10 = 0
    seed_max_cdf_miss = 0.0
    seed_first_hard_mismatch_offset = None
    terminal_pick_ok = None
    terminal_pick_cdf_miss = None
    natural_close_pick_ok = None
    natural_close_pick_cdf_miss = None
    episode_stop_picks_ok = None
    episode_stop_first_bad_turn = None
    episode_stop_cdf_miss = None
    if seed_u_values is not None:
        valid_t = policy_positions
        # Exclude BFT-injected force_span tokens: validator-accepted but not
        # policy-sampled, so they never came from the forced stream and would
        # false-mismatch (mirrors training._completion_keep_list). force_span
        # is (start, end) in absolute token positions.
        # Only a FORCED rollout has a legitimate span to exclude, and only a
        # well-formed 2-element one; ignore it otherwise so a non-forced
        # force_span=[0, huge] cannot exclude every position and void the gate.
        force_span = rollout_meta.get("force_span")
        # A signed episode has no injected span: every model position was drawn.
        if (signed_spans is None and rollout_meta.get("forced")
                and isinstance(force_span, (list, tuple)) and len(force_span) == 2):
            try:
                fs0, fs1 = int(force_span[0]), int(force_span[1])
            except (TypeError, ValueError, OverflowError):
                # The canonical force-span gate rejects this later. Keep all
                # positions in the seed check here and, critically, do not let
                # malformed untrusted metadata abort the verifier worker.
                fs0, fs1 = 0, 0
        else:
            fs0, fs1 = 0, 0
        # completion offset j = t - prompt_length indexes seed_u_values.
        seed_pairs = [
            (offset, t) for offset, t in enumerate(valid_t)
            if offset < len(seed_u_values) and not (fs0 <= t < fs1)
        ]
        seed_t = [t for _offset, t in seed_pairs]
        if seed_t:
            seed_tokens = [tokens[t] for t in seed_t]
            seed_u = [seed_u_values[offset] for offset, _t in seed_pairs]
            seed_diagnostics = _gpu_seed_consistency_diagnostics(
                logits_gpu, seed_tokens, seed_u,
                position_offsets=[offset for offset, _t in seed_pairs],
                logit_positions=[t - 1 for t in seed_t],
            )
            seed_n_stochastic = seed_diagnostics.n_stochastic
            seed_n_match = seed_diagnostics.n_exact_match
            seed_n_positions = seed_diagnostics.n_positions
            seed_n_boundary_match = seed_diagnostics.n_boundary_match
            seed_n_hard_mismatch = seed_diagnostics.n_hard_mismatch
            seed_n_deterministic_hard_mismatch = (
                seed_diagnostics.n_deterministic_hard_mismatch
            )
            seed_n_miss_gt_0_01 = seed_diagnostics.n_miss_gt_0_01
            seed_n_miss_gt_0_05 = seed_diagnostics.n_miss_gt_0_05
            seed_n_miss_gt_0_10 = seed_diagnostics.n_miss_gt_0_10
            seed_max_cdf_miss = seed_diagnostics.max_cdf_miss
            seed_first_hard_mismatch_offset = (
                seed_diagnostics.first_hard_mismatch_offset
            )
        if isinstance(rollout_meta.get("episode"), dict):
            terminal_pick_ok, terminal_pick_cdf_miss = None, None
        else:
            terminal_pick_ok, terminal_pick_cdf_miss = (
            _gpu_terminal_forced_pick_diagnostics(
                logits_gpu, tokens, prompt_length, seq_len,
                _eos_set_from_model(model, tokenizer), seed_u_values,
                (fs0, fs1),
            )
            )
        if signed_spans is not None:
            natural_close_pick_ok, natural_close_pick_cdf_miss = None, None
        else:
            (
                natural_close_pick_ok,
                natural_close_pick_cdf_miss,
            ) = _gpu_natural_close_forced_pick_diagnostics(
                logits_gpu, tokens, prompt_length, completion_length, seq_len,
                tokenizer, seed_u_values, rollout_meta,
            )
        if signed_spans:
            episode_stop_picks_ok, episode_stop_first_bad_turn, episode_stop_cdf_miss = _episode_stop_picks(
                logits_gpu, tokens, signed_spans, policy_positions,
                _eos_set_from_model(model, tokenizer), seed_u_values,
            )
        elif signed_spans is not None:
            # A malformed signed episode: fail closed, with or without a TOPLOC spec to judge it.
            episode_stop_picks_ok, episode_stop_first_bad_turn = False, None

    hidden_states = hidden_states_gpu.detach().to("cpu")
    if signed_spans is not None:
        from reliquary.validator.toploc_check import toploc_span_verdict

        toploc = toploc_span_verdict(hidden_states, commit, signed_spans)
    else:
        from reliquary.validator.toploc_check import toploc_verdict

        toploc = toploc_verdict(hidden_states, commit, prompt_length)
    if capture_utility:
        (
            hidden_start_f16_b64,
            hidden_delta_f16_b64,
            hidden_dim,
            hidden_end_completion_offset,
            representation_shift_l2,
        ) = _hidden_anchor_telemetry(
            hidden_states,
            tokens,
            prompt_length,
            completion_length,
            _eos_set_from_model(model, tokenizer),
            rollout_meta,
        )
    else:
        hidden_start_f16_b64 = None
        hidden_delta_f16_b64 = None
        hidden_dim = 0
        hidden_end_completion_offset = None
        representation_shift_l2 = None

    passed = 0
    checked = 0
    sketch_diff_max = 0
    for idx in challenge_indices:
        if idx >= seq_len:
            continue
        checked += 1
        miner_commit = commitments[idx]
        validator_hidden = hidden_states[idx]
        valid, diag = verifier.verify_commitment(
            validator_hidden, miner_commit, r_vec, seq_len, idx
        )
        sketch_diff = int((diag or {}).get("sketch_diff", 0))
        if sketch_diff > sketch_diff_max:
            sketch_diff_max = sketch_diff
        if valid:
            passed += 1

    # SECURITY: All expected challenge positions must be checked and pass.
    # A miner cannot benefit from having fewer positions verified.
    all_passed = bool(
        expected_challenges > 0
        and passed == checked
        and checked == expected_challenges
    )
    return ProofResult(
        all_passed=all_passed,
        passed=passed,
        checked=checked,
        sketch_diff_max=sketch_diff_max,
        has_sparse_outputs=True,
        p_stop=p_stop,
        challenge_lp_indices=challenge_lp_indices,
        challenge_lp_values=challenge_lp_values,
        completion_chosen_probs=completion_chosen_probs,
        completion_argmax_probs=completion_argmax_probs,
        completion_argmax_ids=completion_argmax_ids,
        completion_entropies=completion_entropies,
        hidden_start_f16_b64=hidden_start_f16_b64,
        hidden_delta_f16_b64=hidden_delta_f16_b64,
        hidden_dim=hidden_dim,
        hidden_end_completion_offset=hidden_end_completion_offset,
        representation_shift_l2=representation_shift_l2,
        seed_n_stochastic=seed_n_stochastic,
        seed_n_match=seed_n_match,
        seed_n_positions=seed_n_positions,
        seed_n_boundary_match=seed_n_boundary_match,
        seed_n_hard_mismatch=seed_n_hard_mismatch,
        seed_n_deterministic_hard_mismatch=(
            seed_n_deterministic_hard_mismatch
        ),
        seed_n_miss_gt_0_01=seed_n_miss_gt_0_01,
        seed_n_miss_gt_0_05=seed_n_miss_gt_0_05,
        seed_n_miss_gt_0_10=seed_n_miss_gt_0_10,
        seed_max_cdf_miss=seed_max_cdf_miss,
        seed_first_hard_mismatch_offset=seed_first_hard_mismatch_offset,
        terminal_pick_ok=terminal_pick_ok,
        terminal_pick_cdf_miss=terminal_pick_cdf_miss,
        natural_close_pick_ok=natural_close_pick_ok,
        natural_close_pick_cdf_miss=natural_close_pick_cdf_miss,
        toploc_checked=toploc is not None,
        toploc_passed=bool(toploc and toploc.passed),
        toploc_reason=None if toploc is None else toploc.reason,
        toploc_worst_exp=0 if toploc is None else int(toploc.worst_exp),
        toploc_worst_mant_mean=0.0 if toploc is None else float(toploc.worst_mant_mean),
        toploc_worst_mant_median=0.0 if toploc is None else float(toploc.worst_mant_median),
        episode_stop_picks_ok=episode_stop_picks_ok,
        episode_stop_first_bad_turn=episode_stop_first_bad_turn,
        episode_stop_cdf_miss=episode_stop_cdf_miss,
    )


def _forced_pick_diagnostics(
    logits: torch.Tensor,
    token_id: int,
    u: float,
) -> tuple[bool, float]:
    """Return exact-pick status and the distance to it under the profile's draw:
    the CDF-interval distance (inverse_cdf) or the relative score shortfall
    (gumbel_max), both in [0, 1] and telemetry only."""
    from reliquary.environment.forced_sampling import forced_pick_diagnostics

    settings = draw_settings()
    return forced_pick_diagnostics(
        logits, int(token_id), u, draw=settings.draw,
        t=settings.t, top_k=settings.top_k, top_p=settings.top_p,
    )


def _gpu_terminal_forced_pick_diagnostics(
    logits_gpu: torch.Tensor,
    tokens: list[int],
    prompt_length: int,
    seq_len: int,
    eos_set: set[int],
    seed_u_values: list[float],
    force_span: tuple[int, int],
) -> tuple[bool | None, float | None]:
    """Diagnose whether the final token is the forced inverse-CDF pick.

    Recomputes the protocol draw the miner was obliged to make at the position
    that produced ``tokens[-1]``: the profile's pick for ``u_j`` over ``logits[t-1]``. A match means
    the stop was the one legal token there — the miner cannot steer ``u``, so this
    cannot be manufactured, while a forged EOS (injected where ``u`` selected some
    other token) does not match.

    None when the rollout does not end on a stop token, the terminal position is
    an injected BFT force-span token (never sampled), or the u-stream does not
    reach it — in all three cases termination falls back to the p_stop floor.
    """
    if seq_len < 2 or not eos_set or not tokens:
        return None, None
    if int(tokens[-1]) not in eos_set:
        return None, None

    t = seq_len - 1                     # position of the final token
    j = t - prompt_length               # its completion offset, indexing u
    if j < 0 or j >= len(seed_u_values):
        return None, None
    fs0, fs1 = force_span
    if fs0 <= t < fs1:
        return None, None

    return _forced_pick_diagnostics(
        logits_gpu[t - 1], int(tokens[-1]), seed_u_values[j]
    )


def _gpu_terminal_forced_pick(
    logits_gpu: torch.Tensor,
    tokens: list[int],
    prompt_length: int,
    seq_len: int,
    eos_set: set[int],
    seed_u_values: list[float],
    force_span: tuple[int, int],
) -> bool | None:
    """Compatibility wrapper returning only exact terminal-pick status."""
    exact, _ = _gpu_terminal_forced_pick_diagnostics(
        logits_gpu, tokens, prompt_length, seq_len, eos_set,
        seed_u_values, force_span,
    )
    return exact


def _gpu_natural_close_forced_pick_diagnostics(
    logits_gpu: torch.Tensor,
    tokens: list[int],
    prompt_length: int,
    completion_length: int,
    seq_len: int,
    tokenizer: Any,
    seed_u_values: list[float],
    rollout_meta: dict,
) -> tuple[bool | None, float | None]:
    """Prove and measure a natural BFT ``</think>`` public draw."""
    from reliquary.constants import (
        BFT_ANSWER_BUDGET,
        BFT_THINKING_BUDGET,
    )
    from reliquary.shared.modeling import think_close_token_ids

    if rollout_meta.get("forced") or rollout_meta.get("force_span") not in (None, []):
        return None, None
    if completion_length != BFT_THINKING_BUDGET + BFT_ANSWER_BUDGET:
        return None, None
    try:
        close_ids = set(think_close_token_ids(tokenizer))
    except Exception:
        return None, None

    phase1_end = min(
        prompt_length + BFT_THINKING_BUDGET,
        prompt_length + completion_length,
        len(tokens),
        seq_len,
    )
    close_positions = [
        pos for pos in range(prompt_length, phase1_end)
        if int(tokens[pos]) in close_ids and pos > 0
    ]
    if not close_positions:
        return None, None

    min_miss: float | None = None
    for pos in close_positions:
        j = pos - prompt_length
        if j >= len(seed_u_values):
            continue
        exact, miss = _forced_pick_diagnostics(
            logits_gpu[pos - 1], int(tokens[pos]), seed_u_values[j]
        )
        min_miss = miss if min_miss is None else min(min_miss, miss)
        if exact:
            return True, 0.0
    return False, min_miss


def _gpu_p_stop(
    logits_gpu: torch.Tensor,
    seq_len: int,
    eos_set: set[int],
    device: Any,
) -> float | None:
    if seq_len < 2 or not eos_set:
        return None
    probs_last = torch.softmax(logits_gpu[seq_len - 2].float(), dim=-1)
    eos_idx_tensor = torch.tensor(
        sorted(eos_set), device=device, dtype=torch.long,
    )
    return float(probs_last[eos_idx_tensor].sum().item())


def _gpu_challenge_logprobs(
    logits_gpu: torch.Tensor,
    tokens: list[int],
    prompt_length: int,
    completion_length: int,
    randomness: str,
    device: Any,
    *,
    policy_positions: list[int] | None = None,
) -> tuple[list[int], list[float]]:
    """Recompute the validator's log-prob at each logprob-challenge index.

    Returns ``(indices, values)`` of equal length. Both empty when the
    completion is too short to sample CHALLENGE_K positions, when the
    sampler returns fewer than K indices (defensive), or when any
    sampled position would read out-of-range — the logprob check treats
    that as a fail at the call site.
    """
    from reliquary.protocol.crypto import indices_from_root_in_range

    candidates = (
        list(policy_positions)
        if policy_positions is not None
        else list(range(prompt_length, prompt_length + completion_length))
    )
    if len(candidates) < CHALLENGE_K:
        return [], []
    if policy_positions is None:
        challenge_idxs = indices_from_root_in_range(
            tokens, randomness,
            prompt_length, prompt_length + completion_length,
            CHALLENGE_K,
        )
    else:
        from reliquary.protocol.crypto import indices_from_root

        offsets = indices_from_root(
            tokens, randomness, len(candidates), CHALLENGE_K
        )
        challenge_idxs = [candidates[offset] for offset in offsets]
    if len(challenge_idxs) != CHALLENGE_K:
        return [], []

    positions = [i - 1 for i in challenge_idxs]
    seq_len = logits_gpu.size(0)
    if any(p < 0 or p >= seq_len for p in positions):
        return [], []

    pos_tensor = torch.tensor(positions, device=device, dtype=torch.long)
    tok_tensor = torch.tensor(
        [tokens[i] for i in challenge_idxs], device=device, dtype=torch.long,
    )
    selected = logits_gpu[pos_tensor].float()
    log_probs = torch.log_softmax(selected, dim=-1)
    chosen = log_probs.gather(1, tok_tensor.unsqueeze(1)).squeeze(1)
    return list(challenge_idxs), chosen.tolist()


def _completion_valid_t(
    tokens: list[int], prompt_length: int, completion_length: int, seq_len: int,
) -> list[int]:
    """Completion positions t predicting tokens[t] from logits[t-1], i.e.
    t in [prompt_length, prompt_length + completion_length) with t > 0,
    t - 1 < seq_len, and t < len(tokens). Shared by the token-stats and
    seed-consistency checks so both walk the identical alignment.
    """
    if completion_length <= 0:
        return []
    t_start = prompt_length
    t_end = min(prompt_length + completion_length, len(tokens), seq_len + 1)
    return [t for t in range(t_start, t_end) if t > 0 and t - 1 < seq_len]


def _gpu_completion_token_stats(
    logits_gpu: torch.Tensor,
    tokens: list[int],
    prompt_length: int,
    completion_length: int,
    seq_len: int,
    device: Any,
    *,
    include_entropy: bool = True,
    policy_positions: list[int] | None = None,
) -> tuple[list[float], list[float], list[int], list[float]]:
    """Per completion-producing position under T_PROTO, on GPU, vectorised:
    chosen-token prob, argmax prob, argmax token id, and full-policy entropy.
    The four lists are aligned 1:1. Boundary positions (t == 0,
    t - 1 >= seq_len, t >= len(tokens)) are skipped identically across all
    four.
    """
    valid_t = (
        list(policy_positions)
        if policy_positions is not None
        else _completion_valid_t(
            tokens, prompt_length, completion_length, seq_len
        )
    )
    if not valid_t:
        return [], [], [], []

    vocab_size = max(1, int(logits_gpu.shape[-1]))
    chunk_rows = max(1, _GPU_VOCAB_FLOAT_WORKSPACE_BYTES // (vocab_size * 4))
    chosen_values: list[float] = []
    argmax_prob_values: list[float] = []
    argmax_id_values: list[int] = []
    entropy_values: list[float] = []
    entropy_rows = set(
        _stratified_indices(len(valid_t), _UTILITY_ENTROPY_MAX_POSITIONS)
        if include_entropy
        else []
    )
    for start in range(0, len(valid_t), chunk_rows):
        chunk_t = valid_t[start:start + chunk_rows]
        pos_tensor = torch.tensor(
            [t - 1 for t in chunk_t], device=device, dtype=torch.long,
        )
        tok_tensor = torch.tensor(
            [tokens[t] for t in chunk_t], device=device, dtype=torch.long,
        )
        scaled = logits_gpu.index_select(0, pos_tensor).float() / float(T_PROTO)
        probs = scaled.softmax(dim=-1)
        chosen = probs.gather(1, tok_tensor.unsqueeze(1)).squeeze(1)
        amax_probs, amax_ids = probs.max(dim=-1)
        entropy_local_rows = [
            index - start
            for index in range(start, start + len(chunk_t))
            if index in entropy_rows
        ]
        if entropy_local_rows:
            entropy_positions = torch.tensor(
                entropy_local_rows, device=device, dtype=torch.long
            )
            entropy_scaled = scaled.index_select(0, entropy_positions)
            entropy_probs = probs.index_select(0, entropy_positions)
            # H(p) = -sum(p * log_softmax(z)) avoids cancellation between
            # large, nearly equal terms for concentrated policies. The full
            # vocabulary is used at each bounded sampled position.
            entropy = -entropy_probs.mul_(
                torch.log_softmax(entropy_scaled, dim=-1)
            ).sum(dim=-1)
            entropy_values.extend(entropy.tolist())
        chosen_values.extend(chosen.tolist())
        argmax_prob_values.extend(amax_probs.tolist())
        argmax_id_values.extend(amax_ids.tolist())
    return (
        chosen_values,
        argmax_prob_values,
        argmax_id_values,
        entropy_values,
    )


def _stratified_indices(count: int, limit: int) -> list[int]:
    """Return deterministic, endpoint-inclusive positions across a sequence."""
    count = max(0, int(count))
    limit = max(0, int(limit))
    if not count or not limit:
        return []
    if count <= limit:
        return list(range(count))
    if limit == 1:
        return [count // 2]
    return sorted({
        round(index * (count - 1) / (limit - 1))
        for index in range(limit)
    })


def _hidden_anchor_telemetry(
    hidden_states: torch.Tensor,
    tokens: list[int],
    prompt_length: int,
    completion_length: int,
    eos_ids: set[int],
    rollout_meta: dict[str, Any],
) -> tuple[str | None, str | None, int, int | None, float | None]:
    """Extract compact SHIFT-style start and reasoning-delta anchors."""
    if hidden_states.ndim != 2 or prompt_length <= 0 or completion_length <= 0:
        return None, None, 0, None, None
    seq_len = min(len(tokens), int(hidden_states.shape[0]))
    start_idx = prompt_length - 1
    if start_idx < 0 or start_idx >= seq_len:
        return None, None, 0, None, None

    force_start = force_end = -1
    force_span = rollout_meta.get("force_span")
    if (
        rollout_meta.get("forced")
        and isinstance(force_span, (list, tuple))
        and len(force_span) == 2
    ):
        try:
            force_start, force_end = int(force_span[0]), int(force_span[1])
        except (TypeError, ValueError, OverflowError):
            force_start = force_end = -1

    completion_end = min(prompt_length + completion_length, seq_len)
    end_idx: int | None = None
    for candidate in range(completion_end - 1, prompt_length - 1, -1):
        if force_start <= candidate < force_end:
            continue
        if int(tokens[candidate]) in eos_ids:
            continue
        end_idx = candidate
        break
    if end_idx is None:
        return None, None, 0, None, None

    start = hidden_states[start_idx].detach().float().contiguous()
    delta = (
        hidden_states[end_idx].detach().float() - start
    ).contiguous()
    start_f16 = start.to(dtype=torch.float16).numpy().tobytes()
    delta_f16 = delta.to(dtype=torch.float16).numpy().tobytes()
    return (
        base64.b64encode(start_f16).decode("ascii"),
        base64.b64encode(delta_f16).decode("ascii"),
        int(start.numel()),
        int(end_idx - prompt_length),
        float(torch.linalg.vector_norm(delta).item()),
    )


def _gpu_seed_consistency(
    logits_slice: torch.Tensor,
    token_ids: list[int],
    u_values: list[float],
) -> tuple[int, int]:
    """Teacher-forced seed-consistency counts, computed on
    ``logits_slice.device`` end-to-end. ``logits_slice`` is [n, vocab]
    (position i predicts ``token_ids[i]`` against forced draw
    ``u_values[i]``); only the two returned ints leave the GPU — the
    [n, vocab] slice itself is never copied to CPU (vocab ~248k makes a
    full-completion transfer ~1GB/rollout). Reuses the miner's exact
    warp+inverse-CDF algorithm so honest miners can't false-mismatch.
    """
    diagnostics = _gpu_seed_consistency_diagnostics(
        logits_slice, token_ids, u_values,
    )
    return diagnostics.n_stochastic, diagnostics.n_exact_match


def _gpu_seed_consistency_diagnostics(
    logits_slice: torch.Tensor,
    token_ids: list[int],
    u_values: list[float],
    *,
    position_offsets: list[int] | None = None,
    logit_positions: list[int] | None = None,
):
    from reliquary.environment.forced_sampling import (
        seed_consistency_diagnostics,
    )

    settings = draw_settings()
    return seed_consistency_diagnostics(
        logits_slice,
        list(token_ids),
        list(u_values),
        t=settings.t,
        top_k=settings.top_k,
        top_p=settings.top_p,
        stochastic_threshold=settings.stochastic_threshold,
        boundary_epsilon=settings.boundary_epsilon,
        position_offsets=position_offsets,
        logit_positions=logit_positions,
        draw=settings.draw,
    )


def verify_reward_claim(
    env: Any,
    problem: dict,
    completion_text: str,
    claimed: float,
    *,
    tolerance: float = 1e-6,
) -> bool:
    """Re-compute the env's reward on *completion_text* and compare to *claimed*.

    Miners declare the reward of each completion in their submission (saves
    validator compute when they can pre-filter out-of-zone) but the validator
    re-runs ``env.compute_reward`` to check honesty. A mismatch means the
    miner lied about reward, warranting rejection.

    Returns True iff |env_reward - claimed| <= tolerance. The small tolerance
    absorbs float64 formatting round-trip (JSON serialisation) noise.
    """
    try:
        actual = float(env.compute_reward(problem, completion_text))
        claimed_f = float(claimed)
    except Exception:
        return False
    return (
        math.isfinite(actual)
        and math.isfinite(claimed_f)
        and abs(actual - claimed_f) <= tolerance
    )


def rewards_std(rewards: list[float]) -> float:
    """Population standard deviation of a rollout group's rewards.

    Returns 0.0 for empty or single-element lists (degenerate — no
    information). The population formula (divide by n, not n-1) is
    used because we want the std of THIS specific sample, not an
    estimator of the underlying distribution's std.
    """
    n = len(rewards)
    if n < 2:
        return 0.0
    mean = sum(rewards) / n
    variance = sum((r - mean) ** 2 for r in rewards) / n
    return variance ** 0.5


def is_in_zone(sigma: float, *, bootstrap: bool = False) -> bool:
    """True iff *sigma* exceeds the minimum threshold for training signal.

    A group with σ below this is dropped because its rollouts cluster
    too tightly for the normalised advantage (r - μ) / σ to carry a
    usable gradient signal.
    """
    from reliquary.constants import BOOTSTRAP_SIGMA_MIN, SIGMA_MIN

    if sigma < 1e-8:
        return False   # degenerate
    return sigma >= (BOOTSTRAP_SIGMA_MIN if bootstrap else SIGMA_MIN)


def verify_logprobs_claim(
    tokens: list[int],
    prompt_length: int,
    completion_length: int,
    claimed_logprobs: list[float],
    proof: "ProofResult",
    *,
    policy_positions: list[int] | None = None,
) -> tuple[bool, float]:
    """Hard check: validate miner-claimed per-token logprobs against the
    validator's precomputed log-probs at K=CHALLENGE_K challenged
    positions.

    For each challenge position ``i`` carried on ``proof``, compute
    ``dev_i = exp(|validator_lp - miner_lp|) - 1`` and compare the
    **median** across the K positions against ``LOGPROB_IS_EPS``.

    Median (not mean) is robust to the bf16 outliers honest miners see
    on cross-GPU runs.

    ``claimed_logprobs`` accepts two layouts:
    - Full-sequence (length == len(tokens)): prompt positions ignored,
      completion positions read directly by absolute index.
    - Completion-only (length == completion_length): position-j entry
      corresponds to absolute index ``prompt_length + j``.

    Returns ``(is_valid, median_dev)``. ``median_dev`` is ``inf`` when
    the check cannot be executed (completion too short, malformed
    payload, or the proof carries no challenge values).
    """
    import math
    from statistics import median

    from reliquary.constants import LOGPROB_IS_EPS

    if completion_length < CHALLENGE_K:
        return False, float("inf")
    if not proof.challenge_lp_indices or not proof.challenge_lp_values:
        return False, float("inf")
    if len(proof.challenge_lp_indices) != CHALLENGE_K:
        return False, float("inf")
    if len(proof.challenge_lp_values) != CHALLENGE_K:
        return False, float("inf")

    if len(claimed_logprobs) == len(tokens):
        def miner_lp_at(abs_idx: int) -> float:
            return float(claimed_logprobs[abs_idx])
    elif len(claimed_logprobs) == completion_length:
        policy_offset = (
            {position: offset for offset, position in enumerate(policy_positions)}
            if policy_positions is not None
            else None
        )

        def miner_lp_at(abs_idx: int) -> float:
            offset = (
                policy_offset[abs_idx]
                if policy_offset is not None
                else abs_idx - prompt_length
            )
            return float(claimed_logprobs[offset])
    else:
        return False, float("inf")

    devs: list[float] = []
    for abs_idx, model_lp in zip(
        proof.challenge_lp_indices, proof.challenge_lp_values
    ):
        devs.append(math.exp(abs(float(model_lp) - miner_lp_at(abs_idx))) - 1.0)

    median_dev = float(median(devs))
    return median_dev <= LOGPROB_IS_EPS, median_dev


def evaluate_token_distribution(
    tokens: list[int],
    prompt_length: int,
    completion_length: int,
    proof: "ProofResult",
    *,
    exempt_positions: set[int] | None = None,
) -> tuple[bool | None, dict]:
    """Soft check: detect suspicious chosen-token probability distributions.

    Reads ``proof.completion_chosen_probs`` — the validator's per-step
    probability of the token the miner emitted, computed on GPU during
    the forward pass — and compares summary stats against the
    SAMPLING_* thresholds.

    Returns ``(is_valid, metrics)``:
      - ``True``   — distribution is consistent with sampling from the
                     validator's model at T_PROTO
      - ``False``  — suspicious (median or q10 collapsed below threshold)
      - ``None``   — insufficient steps (< SAMPLING_MIN_STEPS) — caller
                     defaults to accept

    ``metrics`` carries ``mean``, ``median``, ``q10``, ``low_frac``,
    ``high_frac`` regardless of the decision (empty dict only when
    there's insufficient data).
    """
    import numpy as np

    from reliquary.constants import (
        SAMPLING_HIGH_P,
        SAMPLING_LOW_P,
        SAMPLING_LOW_Q10_MAX,
        SAMPLING_MEDIAN_LOW_MAX,
        SAMPLING_MIN_STEPS,
    )

    if completion_length < SAMPLING_MIN_STEPS:
        return None, {}
    probs = proof.completion_chosen_probs
    if exempt_positions:
        probs = [p for i, p in enumerate(probs) if i not in exempt_positions]
    if len(probs) < SAMPLING_MIN_STEPS:
        return None, {}

    x = np.asarray(probs, dtype=np.float64)
    metrics = {
        "mean":      float(x.mean()),
        "median":    float(np.median(x)),
        "q10":       float(np.quantile(x, 0.10)),
        "low_frac":  float((x <= SAMPLING_LOW_P).mean()),
        "high_frac": float((x >= SAMPLING_HIGH_P).mean()),
    }

    suspicious = (
        metrics["median"] < SAMPLING_MEDIAN_LOW_MAX
        or metrics["q10"] < SAMPLING_LOW_Q10_MAX
    )
    return (not suspicious), metrics


def validate_force_span(
    tokens: list[int],
    rollout_meta: dict,
    canonical_force_ids: list[int],
    prompt_length: int,
    *,
    thinking_budget: int,
    think_close_ids: set[int],
) -> tuple[bool, set[int]]:
    """BFT carve-out gate. For a forced rollout, verify the declared
    ``force_span``:
      * content  — byte-exactly the canonical FORCE ids (which begin with the
        atomic ``</think>`` id);
      * position — starts exactly ``thinking_budget`` tokens into the completion;
      * honesty  — no atomic ``</think>`` appears before it.

    Returns ``(ok, exempt)`` where ``exempt`` is the set of completion-relative
    positions to skip in the per-token authenticity / distribution checks. A
    non-forced rollout is ``(True, set())`` (no carve); an invalid span is
    ``(False, set())``.
    """
    if not rollout_meta.get("forced"):
        return True, set()
    # Profiles without BFT (v4+) never produce an honest forced rollout, so any
    # forced claim is tampering. Fail closed here rather than relying on the
    # budget arithmetic below staying rejective at thinking_budget == 0 — a
    # valid span EXEMPTS its positions from the per-token authenticity and
    # distribution checks, so this is a carve-out an attacker would want.
    # Lazy import so tests can monkeypatch reliquary.constants.
    from reliquary.constants import BFT_ENABLED

    if not BFT_ENABLED:
        return False, set()
    span = rollout_meta.get("force_span")
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        return False, set()
    try:
        start, end = int(span[0]), int(span[1])
    except (TypeError, ValueError, OverflowError):
        return False, set()
    if not (prompt_length <= start < end <= len(tokens)):
        return False, set()
    if start - prompt_length != int(thinking_budget):
        return False, set()
    if any(int(t) in think_close_ids for t in tokens[prompt_length:start]):
        return False, set()
    if list(tokens[start:end]) != list(canonical_force_ids):
        return False, set()
    return True, set(range(start - prompt_length, end - prompt_length))


def evaluate_token_authenticity(
    proof: "ProofResult",
    *,
    threshold: float | None = None,
    argmax_conf: float | None = None,
    tokens: list[int] | None = None,
    prompt_length: int = 0,
    completion_length: int = 0,
    tokenizer: Any = None,
    numeric_threshold: float | None = None,
    exempt_positions: set[int] | None = None,
) -> tuple[bool, dict]:
    """Hard check on the GPU-forward token probs. Two collapse signatures:
    (1) any token below ``threshold`` is a gross injection;
    (2) an answer-bearing numeric token (digit, or sign/decimal adjacent to a
    digit) below ``numeric_threshold`` while argmax >= ``argmax_conf`` is an
    edited value (the arithmetic-result edit the boxed check misses). The
    numeric pass runs only when ``tokens`` and ``tokenizer`` are supplied.
    ``ok=True`` when no stats are available.
    """
    from reliquary.constants import TOKEN_AUTH_ARGMAX_CONF, TOKEN_AUTH_THRESHOLD

    if threshold is None:
        threshold = TOKEN_AUTH_THRESHOLD
    if argmax_conf is None:
        argmax_conf = TOKEN_AUTH_ARGMAX_CONF
    if numeric_threshold is None:
        numeric_threshold = NUMERIC_AUTH_THRESHOLD
    chosen = proof.completion_chosen_probs
    amax = proof.completion_argmax_probs
    if not chosen or not amax:
        return True, {}
    exempt = exempt_positions or set()
    comp = digit_ids = sign_ids = None
    if tokens is not None and tokenizer is not None and completion_length > 0:
        comp = list(tokens[prompt_length: prompt_length + completion_length])
        digit_ids, sign_ids = _numeric_token_ids(tokenizer)
    n = min(len(chosen), len(amax))
    for j in range(n):
        if j in exempt:
            continue
        if chosen[j] < threshold:
            ids = proof.completion_argmax_ids
            return False, {
                "pos": j,
                "p_chosen": float(chosen[j]),
                "p_argmax": float(amax[j]),
                "argmax_id": (ids[j] if j < len(ids) else None),
            }
        if comp is not None and j < len(comp):
            t = comp[j]
            numeric = t in digit_ids or (
                t in sign_ids
                and (
                    (j > 0 and comp[j - 1] in digit_ids)
                    or (j + 1 < len(comp) and comp[j + 1] in digit_ids)
                )
            )
            if numeric and chosen[j] < numeric_threshold and amax[j] >= argmax_conf:
                return False, {
                    "pos": j,
                    "kind": "numeric",
                    "p_chosen": float(chosen[j]),
                    "p_argmax": float(amax[j]),
                    "token_id": int(t),
                }
    return True, {}


def evaluate_all_token_auth_shadow(
    proof: "ProofResult",
    *,
    threshold: float | None = None,
    argmax_conf: float | None = None,
    tokens: list[int] | None = None,
    prompt_length: int = 0,
    completion_length: int = 0,
    tokenizer: Any = None,
    include_findings: bool = False,
    max_findings: int | None = None,
    context_chars: int = 80,
    exempt_positions: set[int] | None = None,
) -> tuple[bool, dict]:
    """Aggregate all-token argmax-gated authenticity shadow check.

    This observes the broader detector proposed for plausible token edits:
    a chosen completion token below ``threshold`` is suspicious only when the
    validator model was highly confident in a different argmax. It returns
    aggregate metrics by default; callers can archive counts/minima without
    exposing exact positions in public R2 data. Validator-private callers may
    opt into ``finding_details`` for local forensics.
    """
    from reliquary.constants import (
        ALL_TOKEN_AUTH_SHADOW_ARGMAX_CONF,
        ALL_TOKEN_AUTH_SHADOW_THRESHOLD,
    )

    if threshold is None:
        threshold = ALL_TOKEN_AUTH_SHADOW_THRESHOLD
    if argmax_conf is None:
        argmax_conf = ALL_TOKEN_AUTH_SHADOW_ARGMAX_CONF
    chosen = proof.completion_chosen_probs
    amax = proof.completion_argmax_probs
    if not chosen or not amax:
        return True, {}

    n = min(len(chosen), len(amax))
    if n <= 0:
        return True, {}

    exempt = exempt_positions or set()
    min_prob: float | None = None
    findings = 0
    finding_min_prob: float | None = None
    finding_details: list[dict[str, Any]] = []
    completion_tokens: list[int] = []
    argmax_ids = proof.completion_argmax_ids
    if tokens is not None and completion_length > 0:
        completion_tokens = list(
            tokens[prompt_length: prompt_length + completion_length]
        )
    for j in range(n):
        if j in exempt:
            continue
        p = float(chosen[j])
        if min_prob is None or p < min_prob:
            min_prob = p
        if p < threshold and float(amax[j]) >= argmax_conf:
            findings += 1
            if finding_min_prob is None or p < finding_min_prob:
                finding_min_prob = p
            if include_findings and (
                max_findings is None or len(finding_details) < max_findings
            ):
                token_id = (
                    int(completion_tokens[j])
                    if j < len(completion_tokens)
                    else None
                )
                argmax_id = (
                    int(argmax_ids[j])
                    if j < len(argmax_ids)
                    else None
                )
                finding_details.append({
                    "completion_pos": j,
                    "absolute_token_pos": prompt_length + j,
                    "p_chosen": p,
                    "p_argmax": float(amax[j]),
                    "token_id": token_id,
                    "token_text": _safe_decode_ids(tokenizer, [token_id]),
                    "argmax_id": argmax_id,
                    "argmax_text": _safe_decode_ids(tokenizer, [argmax_id]),
                    "completion_context": _completion_context_for_position(
                        completion_tokens,
                        j,
                        tokenizer,
                        context_chars=context_chars,
                    ),
                })

    metrics = {
        "n_tokens": n,
        "min_prob": min_prob,
        "threshold": float(threshold),
        "argmax_conf": float(argmax_conf),
        "findings": findings,
        "finding_min_prob": finding_min_prob,
    }
    if include_findings:
        metrics["finding_details"] = finding_details
    return (findings == 0), metrics


def _safe_decode_ids(tokenizer: Any, ids: list[int | None]) -> str | None:
    if tokenizer is None or any(t is None for t in ids):
        return None
    try:
        return str(tokenizer.decode(
            [int(t) for t in ids],
            skip_special_tokens=False,
        ))
    except TypeError:
        try:
            return str(tokenizer.decode([int(t) for t in ids]))
        except Exception:
            return None
    except Exception:
        return None


def _completion_context_for_position(
    completion_tokens: list[int],
    pos: int,
    tokenizer: Any,
    *,
    context_chars: int,
) -> str | None:
    if tokenizer is None or not completion_tokens or pos >= len(completion_tokens):
        return None
    radius = 32
    left = _safe_decode_ids(
        tokenizer,
        completion_tokens[max(0, pos - radius): pos],
    ) or ""
    token = _safe_decode_ids(tokenizer, [completion_tokens[pos]]) or ""
    right = _safe_decode_ids(
        tokenizer,
        completion_tokens[pos + 1: pos + 1 + radius],
    ) or ""
    chars = max(0, int(context_chars))
    return f"{left[-chars:]}{token}{right[:chars]}"


_COMPARE_OP_RE = re.compile(
    r"\bnot\s+in\b|\bis\s+not\b|==|!=|<=|>=|<|>|\bis\b|\bin\b"
)
_BINOP_RE = re.compile(r"\*\*|//|<<|>>|[@+\-*/%&|^]")
_BOOLOP_RE = re.compile(r"\b(?:and|or)\b")
_UNARYOP_RE = re.compile(r"\bnot\b|[+\-~]")


def _line_offsets(source: str) -> list[int]:
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _node_span(
    source: str,
    offsets: list[int],
    node: ast.AST,
) -> tuple[int, int] | None:
    lineno = getattr(node, "lineno", None)
    end_lineno = getattr(node, "end_lineno", None)
    col = getattr(node, "col_offset", None)
    end_col = getattr(node, "end_col_offset", None)
    if None in (lineno, end_lineno, col, end_col):
        return None
    if (
        lineno < 1
        or end_lineno < 1
        or lineno >= len(offsets)
        or end_lineno >= len(offsets)
    ):
        return None
    start = offsets[lineno - 1] + int(col)
    end = offsets[end_lineno - 1] + int(end_col)
    if 0 <= start < end <= len(source):
        return start, end
    return None


def _add_span(
    spans: list[_CodeSemanticSpan],
    seen: set[tuple[int, int, str]],
    start: int,
    end: int,
    label: str,
) -> None:
    if start < 0 or end <= start:
        return
    key = (start, end, label)
    if key not in seen:
        seen.add(key)
        spans.append(_CodeSemanticSpan(start, end, label))


def _add_between_operator_span(
    source: str,
    spans: list[_CodeSemanticSpan],
    seen: set[tuple[int, int, str]],
    start: int,
    end: int,
    pattern: re.Pattern,
    label: str,
) -> None:
    if end <= start:
        return
    fragment = source[start:end]
    match = pattern.search(fragment)
    if match is None:
        return
    _add_span(spans, seen, start + match.start(), start + match.end(), label)


def _constant_label(value: Any) -> str | None:
    if isinstance(value, bool):
        return "constant:bool"
    if value is None:
        return "constant:none"
    if isinstance(value, (int, float, complex)) and not isinstance(value, bool):
        return "constant:number"
    if isinstance(value, str):
        return "constant:string"
    return None


def _code_semantic_spans(source: str) -> list[_CodeSemanticSpan]:
    """AST-sensitive spans where a tiny edit can flip OpenCode reward.

    These spans are deliberately broader than a final enforcement policy should
    be; the caller uses them for shadow telemetry first. Calibration can then
    decide which labels are safe to hard-reject.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    offsets = _line_offsets(source)
    spans: list[_CodeSemanticSpan] = []
    seen: set[tuple[int, int, str]] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            left_span = _node_span(source, offsets, node.left)
            for comparator in node.comparators:
                right_span = _node_span(source, offsets, comparator)
                if left_span is not None and right_span is not None:
                    _add_between_operator_span(
                        source, spans, seen,
                        left_span[1], right_span[0],
                        _COMPARE_OP_RE, "compare_op",
                    )
                left_span = right_span
        elif isinstance(node, ast.BinOp):
            left_span = _node_span(source, offsets, node.left)
            right_span = _node_span(source, offsets, node.right)
            if left_span is not None and right_span is not None:
                _add_between_operator_span(
                    source, spans, seen,
                    left_span[1], right_span[0],
                    _BINOP_RE, "binary_op",
                )
        elif isinstance(node, ast.BoolOp):
            value_spans = [
                span for value in node.values
                if (span := _node_span(source, offsets, value)) is not None
            ]
            for left, right in zip(value_spans, value_spans[1:]):
                _add_between_operator_span(
                    source, spans, seen,
                    left[1], right[0],
                    _BOOLOP_RE, "bool_op",
                )
        elif isinstance(node, ast.UnaryOp):
            node_span = _node_span(source, offsets, node)
            operand_span = _node_span(source, offsets, node.operand)
            if node_span is not None and operand_span is not None:
                _add_between_operator_span(
                    source, spans, seen,
                    node_span[0], operand_span[0],
                    _UNARYOP_RE, "unary_op",
                )
        elif isinstance(node, ast.keyword):
            value_span = _node_span(source, offsets, node.value)
            if value_span is not None:
                label = f"keyword:{node.arg or 'unpack'}"
                _add_span(spans, seen, value_span[0], value_span[1], label)
        elif isinstance(node, ast.Constant):
            label = _constant_label(node.value)
            node_span = _node_span(source, offsets, node)
            if label is not None and node_span is not None:
                _add_span(spans, seen, node_span[0], node_span[1], label)
        elif isinstance(node, ast.Return) and node.value is not None:
            value_span = _node_span(source, offsets, node.value)
            if value_span is not None:
                _add_span(spans, seen, value_span[0], value_span[1], "return_expr")
        elif isinstance(node, ast.Subscript):
            slice_span = _node_span(source, offsets, node.slice)
            if slice_span is not None:
                _add_span(spans, seen, slice_span[0], slice_span[1], "subscript_slice")

    return spans


def _completion_token_offsets(
    completion_tokens: list[int],
    tokenizer: Any,
) -> tuple[str, list[tuple[int, int]]]:
    offsets: list[tuple[int, int]] = []
    text = ""
    for tok in completion_tokens:
        frag = tokenizer.decode([int(tok)], skip_special_tokens=False)
        offsets.append((len(text), len(text) + len(frag)))
        text += frag
    return text, offsets


def _span_priority(span: _CodeSemanticSpan) -> tuple[int, int, str]:
    label = span.label
    if label.startswith("keyword:") or label.endswith("_op"):
        label_priority = 0
    elif label in {"subscript_slice", "constant:bool", "constant:number"}:
        label_priority = 1
    else:
        label_priority = 2
    return (span.end - span.start, label_priority, label)


def evaluate_code_semantic_token_authenticity(
    tokens: list[int],
    prompt_length: int,
    completion_length: int,
    proof: "ProofResult",
    tokenizer: Any,
    *,
    threshold: float | None = None,
    argmax_conf: float | None = None,
    include_findings: bool = False,
    max_findings: int | None = None,
    context_chars: int = 80,
    entry_name: str | None = None,
) -> tuple[bool, dict]:
    """Shadow check for post-hoc edits to OpenCode semantic tokens.

    Generic token auth is intentionally tuned for near-impossible injections.
    Code reward, however, can flip on plausible alternate tokens such as
    ``True``/``False``, comparison operators, or keyword values like
    ``reverse=True``. This helper maps AST-sensitive spans back to completion
    tokens and flags low-probability chosen tokens only when the model was
    confident of a different argmax.

    Returns ``(ok, metrics)``. ``ok=False`` means suspicious telemetry was
    found; callers may keep this in shadow mode by logging/archive only.
    """
    from reliquary.constants import (
        CODE_SEMANTIC_AUTH_ARGMAX_CONF,
        CODE_SEMANTIC_AUTH_THRESHOLD,
    )

    if threshold is None:
        threshold = CODE_SEMANTIC_AUTH_THRESHOLD
    if argmax_conf is None:
        argmax_conf = CODE_SEMANTIC_AUTH_ARGMAX_CONF
    if completion_length <= 0 or tokenizer is None:
        return True, {}
    probs = proof.completion_chosen_probs
    amax = proof.completion_argmax_probs
    if not probs or not amax:
        return True, {}

    completion_tokens = list(tokens[prompt_length: prompt_length + completion_length])
    completion_text, offsets = _completion_token_offsets(completion_tokens, tokenizer)
    from reliquary.environment.opencodeinstruct import _select_python_span

    extracted = _select_python_span(
        completion_text,
        entry_name=entry_name,
    )
    if extracted is None:
        return True, {}
    code, code_start, _code_end = extracted
    spans = _code_semantic_spans(code)
    if not spans:
        return True, {}

    semantic_by_pos: dict[int, str] = {}
    for span in sorted(spans, key=_span_priority):
        start = code_start + span.start
        end = code_start + span.end
        for pos, (tok_start, tok_end) in enumerate(offsets):
            if tok_end <= start or tok_start >= end:
                continue
            semantic_by_pos.setdefault(pos, span.label)

    if not semantic_by_pos:
        return True, {}

    selected: list[float] = []
    findings: list[dict[str, Any]] = []
    finding_details: list[dict[str, Any]] = []
    argmax_ids = proof.completion_argmax_ids
    n = min(len(probs), len(amax), len(completion_tokens))
    for pos in sorted(semantic_by_pos):
        if pos >= n:
            continue
        p = float(probs[pos])
        selected.append(p)
        if p < threshold and float(amax[pos]) >= argmax_conf:
            tok_start, tok_end = offsets[pos]
            label = semantic_by_pos[pos]
            token_id = int(completion_tokens[pos])
            argmax_id = (
                int(argmax_ids[pos])
                if pos < len(argmax_ids)
                else None
            )
            finding = {
                "pos": pos,
                "label": label,
                "p_chosen": p,
                "p_argmax": float(amax[pos]),
                "token_id": token_id,
                "token_text": (_safe_decode_ids(tokenizer, [token_id]) or "")[:32],
            }
            findings.append(finding)
            if include_findings and (
                max_findings is None or len(finding_details) < max_findings
            ):
                code_tok_start = max(0, tok_start - code_start)
                code_tok_end = max(code_tok_start, tok_end - code_start)
                finding_details.append({
                    "completion_pos": pos,
                    "absolute_token_pos": prompt_length + pos,
                    "label": label,
                    "p_chosen": p,
                    "p_argmax": float(amax[pos]),
                    "token_id": token_id,
                    "token_text": _safe_decode_ids(tokenizer, [token_id]),
                    "argmax_id": argmax_id,
                    "argmax_text": _safe_decode_ids(tokenizer, [argmax_id]),
                    "completion_char_start": tok_start,
                    "completion_char_end": tok_end,
                    "code_char_start": code_tok_start,
                    "code_char_end": code_tok_end,
                    "completion_context": _completion_context_for_position(
                        completion_tokens,
                        pos,
                        tokenizer,
                        context_chars=context_chars,
                    ),
                    "code_context": _text_context_for_span(
                        code,
                        code_tok_start,
                        code_tok_end,
                        context_chars=context_chars,
                    ),
                })

    if not selected:
        return True, {}
    metrics = {
        "n_spans": len(spans),
        "n_tokens": len(semantic_by_pos),
        "min_prob": min(selected),
        "threshold": float(threshold),
        "argmax_conf": float(argmax_conf),
        "findings": len(findings),
        "finding_min_prob": (
            min(f["p_chosen"] for f in findings)
            if findings
            else None
        ),
    }
    if findings:
        first = findings[0]
        metrics.update({
            "first_pos": first["pos"],
            "first_label": first["label"],
            "first_p_chosen": first["p_chosen"],
            "first_p_argmax": first["p_argmax"],
            "first_token_id": first["token_id"],
            "first_token_text": first["token_text"],
        })
    if include_findings:
        metrics["finding_details"] = finding_details
    return (len(findings) == 0), metrics


def _text_context_for_span(
    text: str,
    start: int,
    end: int,
    *,
    context_chars: int,
) -> str:
    chars = max(0, int(context_chars))
    left = max(0, start - chars)
    right = min(len(text), end + chars)
    return text[left:right]


def _find_last_boxed_token_range(
    completion_tokens: list[int],
    tokenizer: Any,
) -> tuple[int, int] | None:
    """Return ``(start, end)`` completion-relative token indices (inclusive)
    that cover the content between ``{`` and ``}`` of the last
    ``\\boxed{...}`` or ``\\fbox{...}`` in the decoded completion. ``None`` if
    no closed boxed answer is present.

    Walks token-by-token decode to map text offsets back to token positions.
    Matches ``_last_boxed_only_string`` in the OMI env so the filter targets
    the same substring the reward parser keys on.
    """
    if not completion_tokens:
        return None
    offsets: list[tuple[int, int]] = []
    cum = ""
    for tok in completion_tokens:
        frag = tokenizer.decode([int(tok)], skip_special_tokens=False)
        offsets.append((len(cum), len(cum) + len(frag)))
        cum += frag

    idx = max(cum.rfind("\\boxed{"), cum.rfind("\\fbox{"))
    if idx < 0:
        return None
    try:
        open_idx = cum.index("{", idx)
    except ValueError:
        return None
    depth = 0
    close_idx = -1
    for j in range(open_idx, len(cum)):
        c = cum[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                close_idx = j
                break
    if close_idx < 0:
        return None

    content_start = open_idx + 1
    content_end = close_idx  # exclusive

    start_tok = end_tok = None
    for i, (s, e) in enumerate(offsets):
        if start_tok is None and e > content_start:
            start_tok = i
        if s < content_end:
            end_tok = i
    if start_tok is None or end_tok is None:
        return None
    return start_tok, end_tok


def evaluate_boxed_answer_probability(
    tokens: list[int],
    prompt_length: int,
    completion_length: int,
    proof: "ProofResult",
    tokenizer: Any,
    *,
    threshold: float | None = None,
) -> tuple[bool, dict]:
    """Hard check (OMI-specific): every token inside the last ``\\boxed{...}``
    must have chosen-token probability ≥ ``threshold``.

    The OMI reward parser extracts the answer from the last ``\\boxed{...}``;
    a miner can flip a wrong rollout to right by swapping a few answer tokens
    post-hoc. The validator's forward pass on the tampered tokens shows a
    collapsed chosen probability at those positions, while honest sampling
    keeps boxed-answer probabilities high (>0.5 in measurements).

    Returns ``(ok, metrics)`` where ``metrics`` carries ``min_prob`` and
    ``n_tokens`` for telemetry. ``ok=True`` when no boxed answer is present
    or no probabilities are available — the filter only fires on a concrete
    low-probability boxed token.
    """
    from reliquary.constants import BOXED_ANSWER_MIN_PROB, TOKEN_AUTH_ARGMAX_CONF

    if threshold is None:
        threshold = BOXED_ANSWER_MIN_PROB
    if completion_length <= 0:
        return True, {}
    probs = proof.completion_chosen_probs
    if not probs:
        return True, {}
    amax = proof.completion_argmax_probs

    completion_tokens = list(tokens[prompt_length: prompt_length + completion_length])
    rng = _find_last_boxed_token_range(completion_tokens, tokenizer)
    if rng is None:
        return True, {}
    start, end = rng

    selected: list[float] = []
    tampered = False
    for i in range(start, end + 1):
        if 0 <= i < len(probs):
            p = float(probs[i])
            selected.append(p)
            # A collapsed boxed token is a swap only if the model was confident
            # of a different token there. A low prob with no confident argmax is
            # genuine sampling uncertainty — don't reject (avoids vLLM->HF drift
            # false positives near the threshold).
            if p < threshold and i < len(amax) and amax[i] >= TOKEN_AUTH_ARGMAX_CONF:
                tampered = True
    if not selected:
        return True, {}
    metrics = {"min_prob": min(selected), "n_tokens": len(selected)}
    return (not tampered), metrics


# Numeric-edit threshold (defined here, not in constants/env): an answer-bearing
# numeric token below this while argmax >= conf is an edited value. Folded into
# evaluate_token_authenticity. Set at the measured 0%-FP point.
NUMERIC_AUTH_THRESHOLD = 1e-6

_NUMERIC_ID_CACHE: dict[int, tuple[frozenset[int], frozenset[int]]] = {}


def _numeric_token_ids(tokenizer: Any) -> tuple[frozenset[int], frozenset[int]]:
    """``(digit_ids, sign_ids)`` for the vocab, built once per tokenizer.
    sign_ids = standalone ``- + . /`` tokens (numeric only when digit-adjacent)."""
    key = id(tokenizer)
    cached = _NUMERIC_ID_CACHE.get(key)
    if cached is not None:
        return cached
    digit_ids: set[int] = set()
    sign_ids: set[int] = set()
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if not callable(get_vocab):
        out = (frozenset(), frozenset())
        _NUMERIC_ID_CACHE[key] = out
        return out
    for tid in get_vocab().values():
        s = tokenizer.decode([int(tid)]).strip()
        if not s:
            continue
        if s.isdigit():
            digit_ids.add(int(tid))
        elif s in ("-", "+", ".", "/", "−"):
            sign_ids.add(int(tid))
    out = (frozenset(digit_ids), frozenset(sign_ids))
    _NUMERIC_ID_CACHE[key] = out
    return out
