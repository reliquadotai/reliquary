"""GRAIL proof verification — primitives used by GrpoWindowBatcher.

The orchestration lives in `reliquary.validator.batcher`. This module only
exposes the per-commit checks that touch the model or the signature scheme.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import torch

from reliquary.constants import LAYER_INDEX, T_PROTO
from reliquary.shared.modeling import LOGIT_SOFTCAP_ATTR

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


_COMPARE_OP_RE = re.compile(
    r"\bnot\s+in\b|\bis\s+not\b|==|!=|<=|>=|<|>|\bis\b|\bin\b"
)
_BINOP_RE = re.compile(r"\*\*|//|<<|>>|[@+\-*/%&|^]")
_BOOLOP_RE = re.compile(r"\b(?:and|or)\b")
_UNARYOP_RE = re.compile(r"\bnot\b|[+\-~]")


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
