"""GRAIL Protocol Constants.

Immutable values that all network participants must agree on.
No os.getenv() overrides. Changes require coordinated deployment.
"""

import hashlib as _hashlib
import math as _math
import os as _os

from reliquary.protocol.profiles import ACTIVE_PROTOCOL_PROFILE
from reliquary.environment.grader import (
    GRADER_EVAL_TIMEOUT_SECONDS as GRADER_EVAL_TIMEOUT_SECONDS,
    GRADER_POOL_SIZE as GRADER_POOL_SIZE,
    GRADER_SOCKET_PATH as GRADER_SOCKET_PATH,
)
from reliquary.shared.task_id import parse_task_ids
from reliquary.shared import (
    SERVICE_OBSERVATION_FLUSH_SECONDS as SERVICE_OBSERVATION_FLUSH_SECONDS,
    SERVICE_OBSERVATION_SEGMENT_MAX_EVENTS as SERVICE_OBSERVATION_SEGMENT_MAX_EVENTS,
)

# ────────────────  GRAIL PROOF VERSION  ────────────────

GRAIL_PROOF_VERSION = "v7"
# Episode v1 commits bind structured actions and assistant spans in addition to
# the token/commitment payload. Legacy single-turn profiles remain on v7.
GRAIL_EPISODE_PROOF_VERSION = "v8"

# ────────────────  CRYPTOGRAPHIC CONSTANTS  ────────────────

# Mersenne prime for modular sketch arithmetic.
PRIME_Q = 2_147_483_647

# Number of random challenge positions per completion.
CHALLENGE_K = 32

# PRF domain labels for different randomness derivations.
RNG_LABEL = {"sketch": b"sketch", "open": b"open", "sat": b"sat"}

# Transformer layer index for hidden state extraction (-1 = last layer).
LAYER_INDEX = -1

# Top-K activation selection for sketch computation.
PROOF_TOPK = 16

# Logarithmic bucketing: buckets per sign (16 total = 8 positive + 8 negative).
PROOF_NUM_BUCKETS = 8

# Bounded coefficient range for sketch robustness: r in [-127, 127].
PROOF_COEFF_RANGE = 127

# Sketch tolerance at position 0. Keep this synchronized with the current
# production calibration and docs/mining.md. The value is deliberately higher
# than the strict same-GPU cheater-curve threshold to leave room for honest
# cross-kernel / cross-GPU numerical drift during the Qwen3.5 rollout.
PROOF_SKETCH_TOLERANCE_BASE = 5000

# Sketch tolerance sqrt growth factor per position.
# tolerance(P) = base + growth * sqrt(P).
PROOF_SKETCH_TOLERANCE_GROWTH = 5.0

# Attention implementation forced across all model loading paths.
# Override with GRAIL_ATTN_IMPL for test envs without flash-attn compiled
# (e.g. "eager" or "sdpa"). Production runs must stay on flash_attention_2
# because sketch commitments are bit-sensitive to attention kernel variance.

ATTN_IMPLEMENTATION = _os.environ.get("GRAIL_ATTN_IMPL", "flash_attention_2")

# How many tokens one verification pass puts on the card at once. A pass costs one traversal of
# the model, which a streamed replica pays in full, so the budget wants to be as large as the card
# allows: measured at 13.5 GB of device memory for 65k tokens in flight on a 2048-wide model, and
# a pass of 32 rollouts costs 0.22 s each against 7.6 s for one alone.
PROOF_BATCH_TOKEN_BUDGET = int(_os.environ.get("RELIQUARY_PROOF_BATCH_TOKENS", "262144"))

# How many of a request's rollouts one warming pass covers. A group is what a miner submits, so
# warming a group at a time is what makes the pass shared without holding rows for rollouts the
# loop may never reach. The worker still splits the slice into passes by token budget.
PROOF_WARM_ROLLOUTS = int(_os.environ.get("RELIQUARY_PROOF_WARM_ROLLOUTS", "16"))
if PROOF_WARM_ROLLOUTS < 1:
    raise ValueError("RELIQUARY_PROOF_WARM_ROLLOUTS must be at least 1")

# Whether a pass may hold rollouts of different lengths, padded to the widest and cut back after.
# "auto" pads for a streamed replica and not for a resident one: rollouts that terminate on their
# own almost never share a token count, so without padding a streamed slot pays a traversal per
# rollout and the batching it exists for does not happen; while a resident slot has no throughput
# problem to solve and keeps returning, to the bit, what one-at-a-time verification always did.
PROOF_BATCH_PADDING = _os.environ.get("RELIQUARY_PROOF_BATCH_PADDING", "auto").strip().lower()
if PROOF_BATCH_PADDING not in {"auto", "on", "off"}:
    raise ValueError("RELIQUARY_PROOF_BATCH_PADDING must be 'auto', 'on' or 'off'")

# Fraction of proofs a resident slot also runs through the streamed traversal, comparing the two
# and reporting when they differ. The oracle only exists while the model still fits on one card,
# which is exactly the window before the cutover: 0 outside it, because it doubles the forward.
PROOF_SHADOW_FRACTION = float(_os.environ.get("RELIQUARY_PROOF_SHADOW_FRACTION", "0"))
if not 0.0 <= PROOF_SHADOW_FRACTION <= 1.0:
    raise ValueError("RELIQUARY_PROOF_SHADOW_FRACTION must be between 0 and 1")

PROTOCOL_PROFILE_ID = ACTIVE_PROTOCOL_PROFILE.profile_id
PROTOCOL_MODEL_ID = ACTIVE_PROTOCOL_PROFILE.model_id
PROTOCOL_MODEL_REVISION = ACTIVE_PROTOCOL_PROFILE.model_revision
PROTOCOL_VERSION = ACTIVE_PROTOCOL_PROFILE.protocol_version
# Draw ordering among equal-difficulty candidates. Part of the signed profile
# contract, so a miner reads the rule it competes under; None on v2.
PROTOCOL_THROUGHPUT_TIEBREAK = ACTIVE_PROTOCOL_PROFILE.throughput_tiebreak
PROTOCOL_GENERATION_CONTRACT = (
    ACTIVE_PROTOCOL_PROFILE.to_generation_contract()
)

# Model architectures this image can actually run, drawn from the HF configs
# behind the nine compiled profiles in reliquary/protocol/profiles.py: dense
# Qwen3 (Qwen/Qwen3-4B-Base, seven profiles), Qwen3.5's conditional
# generation class (Qwen/Qwen3.5-2B and -4B, including the default profile;
# see reliquary/shared/modeling.py's `_is_qwen35_conditional_config`) and its
# text-only class (the Teutonic profile's checkpoint). Orders also run Gemma 4
# and the MoE Qwen classes, each entry with what it was measured on. A task
# contract naming anything else is refused at startup rather than at the first
# forward pass.
#
# The one table: ``architectures[0]`` of a model's config.json that both the
# miner (vLLM, decode capture) and the verifier (HF prefill, TOPLOC) are known
# to handle, each with the tests, fixtures and runbook records behind it
# (``path`` or ``path::text it contains``). Dataset orders on any model are
# refused ``architecture_unsupported`` at qualification for anything else;
# ``GET /admin/v1/architectures`` serves it. A new entry needs its own evidence.
SUPPORTED_ARCHITECTURES: dict[str, tuple[str, ...]] = {
    # Dense Qwen3 (Qwen/Qwen3-4B-Base): the 2026-09-22 H100 bench and the
    # 2026-09-24 rehearsal measured vLLM capture + HF verification on it.
    "Qwen3ForCausalLM": (
        "tests/unit/test_modeling_helpers.py::test_legacy_config_uses_causal_lm_auto_class",
        "tests/unit/test_corpus_end_to_end.py::model_architecture=\"Qwen3ForCausalLM\"",
        "scripts/corpus_e2e.py::--honest-model\", default=\"Qwen/Qwen3-4B-Base\"",
        "docs/runbooks/corpus-task-launch.md::Qwen3-4B-Base (906bfd4b), on one H100",
    ),
    # Qwen3.5's conditional-generation class, served text-only (the miner's
    # limit_mm rule, the verifier's text-config load): the production corpus
    # jobs on Qwen/Qwen3.8-27B since 2026-09-26.
    "Qwen3_5ForConditionalGeneration": (
        "tests/unit/test_modeling_helpers.py::test_qwen35_conditional_config_uses_image_text_auto_class",
        "tests/unit/test_modeling_helpers.py::test_a_text_only_load_takes_the_language_model_of_a_multimodal_checkpoint",
        "tests/unit/test_corpus_miner.py::test_a_vision_checkpoint_is_served_text_only",
        "tests/unit/test_corpus_audit_batched.py::measured\non Qwen3.8-27B",
        "tests/fixtures/corpus_code_v1_contract.json::\"model_architecture\":\"Qwen3_5ForConditionalGeneration\"",
        "tests/fixtures/live_registry_2026_09_30.json::Qwen3_5ForConditionalGeneration",
    ),
    # Qwen3.5's text-only class (Teutonic-I with Qwen3.5 attention grafted, and
    # its SFT checkpoints): the 2026-09-25 H100 rehearsal measured vLLM capture
    # + HF verification on teutonic-i-graft-sft-cot-v2, every check passed.
    "Qwen3_5ForCausalLM": (
        "tests/unit/test_modeling_helpers.py::test_qwen35_text_config_uses_causal_lm_auto_class",
        "docs/runbooks/corpus-task-launch.md::(`teutonic-i-graft-sft-cot-v2@d5256c5`) against Qwen3.5-4B",
    ),
    # Gemma 4 (google/gemma-4-31b-it), served text-only like Qwen3.5's conditional class: its text weights load
    # under model.language_model (shared.modeling key mapping), its final logits are softcapped (the verifier
    # applies the cap), its 512-wide global heads take sdpa, and its turns end on <turn|> (turn_end_token_id).
    # 2026-11-05 H200 parity, the miner's VllmGenerator (vLLM 0.30) against the audit executor's scorer
    # (torch 2.7): 32/32 forced-draw samples passed, 99.85 % median match, max gap 1.30 (4/32 without the cap).
    "Gemma4ForConditionalGeneration": (
        "tests/unit/test_modeling_helpers.py::test_gemma4_text_only_load_maps_language_model_weights",
        "tests/unit/test_modeling_helpers.py::test_a_softcapped_head_is_capped_by_the_verifier",
        "tests/unit/test_modeling_helpers.py::test_turn_end_token_prefers_a_declared_turn_terminator",
    ),
    # Mixture-of-experts Qwen (Qwen/Qwen3.5-35B-A3B and Qwen/Qwen3.6-35B-A3B, one class served text-only like the
    # dense conditional class; and Qwen/Qwen3-30B-A3B). Who routes is a family's choice (``models.MoeAudit``): a
    # family that replays routing is verified on the miner's committed routing, the others are routed by the
    # verifier itself, as these were. 2026-11-16 H200, vLLM 0.30 forced draw against the HF forward (torch 2.13),
    # ~2k-token samples at T 1 under the default draw judge:
    # Qwen3.5-35B-A3B 576/576 accepted (0.58 % of positions missed, max gap 1.06); Qwen3-30B-A3B 286/288 (two
    # refused uncharged: a router near-tie flips an expert, gap up to 9.2); a top-4-expert miner 0/192, charged.
    "Qwen3_5MoeForConditionalGeneration": (
        "tests/unit/test_moe_loading.py::Qwen3_5MoeForConditionalGeneration",
        "tests/unit/test_corpus_miner.py::test_a_vision_checkpoint_is_served_text_only",
    ),
    "Qwen3MoeForCausalLM": (
        "tests/unit/test_moe_loading.py::Qwen3MoeForCausalLM",
    ),
    # Qwen/Qwen4-35B-A3B, served text-only, on the qwen4 stack (vLLM V2 runner, transformers 5.27), verified on the
    # miner's routing: 2026-12-16 H200 honest samples matched 0.992 (worst 0.977). Forced draw on the V2 runner:
    # docs/design/measurements/2026-12-qwen4-forced-draw-v2.md.
    "Qwen4MoeForConditionalGeneration": (
        "tests/unit/test_moe_loading.py::Qwen4MoeForConditionalGeneration",
        "docs/design/measurements/2026-12-qwen4-forced-draw-v2.md::TRACE_OK",
    ),
}
SUPPORTED_MODEL_ARCHITECTURES = frozenset(SUPPORTED_ARCHITECTURES)
# The entries above measured with routed experts. A class can ship dense and MoE checkpoints under one name
# (Gemma 4: 31B dense, 26B-A4B with experts); only these were measured with experts.
MOE_ARCHITECTURES = frozenset({"Qwen3_5MoeForConditionalGeneration", "Qwen3MoeForCausalLM",
                               "Qwen4MoeForConditionalGeneration"})
# What ``architecture_of`` appends to a class name whose checkpoint routes experts unmeasured.
UNMEASURED_EXPERTS_SUFFIX = "+experts"


def architecture_of(config: dict) -> str | None:
    """``architectures[0]`` of a config.json, with ``UNMEASURED_EXPERTS_SUFFIX`` when the checkpoint routes
    experts and its class is not in ``MOE_ARCHITECTURES``: the name is then in no table and the model is refused
    ``architecture_unsupported``. None: no architecture named."""
    names = config.get("architectures") or []
    if not names:
        return None
    name = str(names[0])
    text = config.get("text_config") or {}
    experts = any(bool(c.get(k)) for c in (config, text)
                  for k in ("num_experts", "num_local_experts", "n_routed_experts", "enable_moe_block"))
    return f"{name}{UNMEASURED_EXPERTS_SUFFIX}" if experts and name not in MOE_ARCHITECTURES else name

# ────────────────  TIMING (CONSENSUS)  ────────────────

# Blocks per window — 5 blocks × 12s ≈ 60s.
# All roles use this to determine window boundaries. With a typical tempo of
# 360 blocks, the EMA covers 72 windows of scoring history per on-chain
# weight submission, providing ~72× smoothing of miner scores over the epoch.
WINDOW_LENGTH = 5

# Bittensor block time target average (seconds).
BLOCK_TIME_SECONDS = 12

# Typical variance in block production time (seconds).
BLOCK_TIME_VARIANCE = 3

# Network latency allowance for file uploads (seconds).
NETWORK_UPLOAD_LATENCY = 30

# Grace period = block variance + upload latency. Profiles pin this explicitly
# so a miner and validator cannot silently disagree after a timing change.
UPLOAD_GRACE_PERIOD = ACTIVE_PROTOCOL_PROFILE.upload_grace_seconds
assert UPLOAD_GRACE_PERIOD == BLOCK_TIME_VARIANCE + NETWORK_UPLOAD_LATENCY

# A miner may commit a completed submission before the auction deadline and
# finish uploading the matching body during this bounded reveal interval. The
# grace never extends generation: the matching body must actually start
# arriving before the collection cutoff to arm it.
SUBMISSION_UPLOAD_GRACE_SECONDS = float(UPLOAD_GRACE_PERIOD)

# Bound request headers before an ASGI scope exists. Uvicorn's keep-alive
# timeout does not cover a fresh connection that is still sending headers.
SUBMISSION_HEADER_READ_TIMEOUT_SECONDS = float(
    _os.environ.get("RELIQUARY_SUBMISSION_HEADER_READ_TIMEOUT_SECONDS", "5")
)
if SUBMISSION_HEADER_READ_TIMEOUT_SECONDS <= 0:
    raise ValueError(
        "RELIQUARY_SUBMISSION_HEADER_READ_TIMEOUT_SECONDS must be positive"
    )

# A signed precommit is at most 16 KiB and has no reason to remain partially
# uploaded. Bound its transport lifetime independently from the collection
# interval so header-only and slow-body requests cannot retain HTTP tasks.
PRECOMMIT_BODY_READ_TIMEOUT_SECONDS = float(
    _os.environ.get("RELIQUARY_PRECOMMIT_BODY_READ_TIMEOUT_SECONDS", "10")
)
if PRECOMMIT_BODY_READ_TIMEOUT_SECONDS <= 0:
    raise ValueError(
        "RELIQUARY_PRECOMMIT_BODY_READ_TIMEOUT_SECONDS must be positive"
    )

# ────────────────  ROLLOUT GENERATION  ────────────────

# Per-environment generation ceilings are part of the signed profile contract.
# The schema ceiling remains the maximum across environments; every
# environment-aware termination path must use ``max_new_tokens_for_environment``.
MAX_NEW_TOKENS_PROTOCOL_CAP_BY_ENV = {
    environment: profile.max_new_tokens
    for environment, profile in ACTIVE_PROTOCOL_PROFILE.environments.items()
}
MAX_NEW_TOKENS_PROTOCOL_CAP = max(
    MAX_NEW_TOKENS_PROTOCOL_CAP_BY_ENV.values()
)


def max_new_tokens_for_environment(environment: str) -> int:
    """Return the active cap; custom legacy/test environments use schema max."""

    return MAX_NEW_TOKENS_PROTOCOL_CAP_BY_ENV.get(
        environment,
        MAX_NEW_TOKENS_PROTOCOL_CAP,
    )


def episode_limits_for_environment(environment: str) -> tuple[int, int, int] | None:
    """Return action-token, episode-token and observation-byte limits."""

    profile = ACTIVE_PROTOCOL_PROFILE.environments.get(environment)
    episode = profile.episode if profile is not None else None
    if episode is None:
        return None
    return (
        int(episode.max_action_tokens),
        int(episode.max_episode_tokens),
        int(episode.max_observation_bytes),
    )

# Budget-Forced Termination (BFT): if a rollout has not emitted </think> by
# BFT_THINKING_BUDGET tokens, the miner appends BFT_FORCE_TEMPLATE and samples
# the answer in BFT_ANSWER_BUDGET more tokens, so it terminates with a real
# (gradeable) answer instead of an unparseable thinking truncation. H200 sweeps
# on real OpenMathInstruct prompts found 2048/512 to match 2048/256 reward
# (5/6) with better EOS rate, while 4096/256 was slower and lower reward.
_MATH_PROFILE = ACTIVE_PROTOCOL_PROFILE.environments.get("openmathinstruct")
_MATH_BFT_PROFILE = _MATH_PROFILE.bft if _MATH_PROFILE is not None else None
MATH_ANSWER_FORMAT = (
    _MATH_PROFILE.answer_format if _MATH_PROFILE is not None else None
)
if _MATH_PROFILE is not None and MATH_ANSWER_FORMAT not in (
    "boxed",
    "boxed_or_trailing_number",
):
    raise ValueError("openmathinstruct profile must declare an answer format")
BFT_ENABLED = _MATH_BFT_PROFILE is not None
# 2026-07 Qwen3.5-4B behavior study (held-out OMI, vLLM): the 4B thinks a median
# of 3766 / p90 11297 tokens before </think>; a 2048 budget would force-cut ~45%
# of its *productive* reasoning. A 32768-budget probe on the rollouts that don't
# finish at 16384 found only 23% just needed more room (62% of those correct)
# while 77% never conclude even at 32k (43% detectable loops). So the answer is a
# HIGH cap (not unbounded): ~15.6k captures ~95% of productive reasoning while
# bounding looper compute. Sized so thinking + answer + a force-span margin
# lands exactly on MAX_NEW_TOKENS_PROTOCOL_CAP (16384). WIRE CONSTANT — miner generates to it and the verifier
# checks against it, so both sides must ship the same value (coordinated deploy).
BFT_THINKING_BUDGET = (
    _MATH_BFT_PROFILE.thinking_budget if _MATH_BFT_PROFILE else 0
)
BFT_ANSWER_BUDGET = (
    _MATH_BFT_PROFILE.answer_budget if _MATH_BFT_PROFILE else 0
)
BFT_FORCE_TEMPLATE = "</think>\n\nFinal Answer: \\boxed{"
# Clean-cap vs forced-answer at the budget. True (legacy): an unterminated rollout
# is force-closed with BFT_FORCE_TEMPLATE + a sampled answer. False (clean-cap):
# it is left truncated and grades as bad_termination (an honest failure — the
# verifier already rejects an unterminated, non-forced, sub-protocol-cap rollout).
# On the 2B the forced answer was a coin-flip that dominated reward variance; the
# 4B is capable enough that within-group variance exists without it, so clean-cap
# is the less-polluted signal. Kept True for a STAGED rollout: bump the budget to
# 16k first (contract-consistent), then flip this to False once miners ship it.
# WIRE-AFFECTING — flipping requires a coordinated miner+validator deploy.
BFT_FORCE_ANSWER = bool(
    _MATH_BFT_PROFILE and _MATH_BFT_PROFILE.force_answer
)
# DAPO-style overlong filtering, now OFF by default on every profile. Masking
# made non-termination gradient-free while terminated-and-wrong stayed punished
# in proportion to length — the inverted incentive behind the ckpt84 rumination
# collapse (hard-prompt EOS 84%→50%). Superseded by the soft overlong
# punishment below; these flags remain as emergency kill switches.
#
# Masked rollouts STAY in the group mean/std (baseline unchanged, DAPO Eq. 9) and
# in the sigma gate / auction / emission — the economic layer keeps scoring them,
# so a miner cannot dodge a wrong answer by not terminating. Because the zeros
# stay in the mean, the surviving terminated-and-correct rollouts get LARGER
# advantages: the pressure is toward finishing correctly, not toward rambling.
# Validator-only TRAINING controls — no miner/wire change. The aggregate flag
# remains an explicit experiment switch for both environments. Whether a rollout
# is masked is read from validator metadata via training._is_masked_from_loss,
# never inferred from an advantage of 0.0.
MASK_BUDGET_ENDED_FROM_LOSS = (
    _os.environ.get("RELIQUARY_MASK_BUDGET_ENDED_FROM_LOSS", "0")
    not in ("0", "false", "False")
)
MASK_MATH_FORCED_FROM_LOSS = (
    _os.environ.get("RELIQUARY_MASK_MATH_FORCED_FROM_LOSS", "0")
    not in ("0", "false", "False")
)
MASK_CODE_TRUNCATED_FROM_LOSS = (
    _os.environ.get("RELIQUARY_MASK_CODE_TRUNCATED_FROM_LOSS", "0")
    not in ("0", "false", "False")
)
# The global cap must leave room for a forced completion (thinking + force-span +
# answer). Guard against a future budget bump that would make forced rollouts
# exceed the schema cap and get rejected.
assert (
    max_new_tokens_for_environment("openmathinstruct")
    > BFT_THINKING_BUDGET + BFT_ANSWER_BUDGET
), (
    "the Math protocol cap must exceed BFT_THINKING_BUDGET + "
    "BFT_ANSWER_BUDGET to fit the forced answer's force-template span"
)

# v4+ ships a raw-completion protocol: prompts are encoded with no chat template
# at all. This cannot be inferred from the tokenizer, which is the trap — a
# "-Base" repo ships the family tokenizer config, chat template included, so
# Qwen3-4B-Base DECLARES one it was never trained on. Left to auto-detection the
# v4 prompt would silently take the chat path, wrapping the problem in role
# markers the base model has no learned behaviour for and (because the template
# mentions enable_thinking) opening a <think> block on a model chosen precisely
# because it never opens one. One switch drives both encode_prompt and
# render_canonical_prompt so the encoded tokens and prompt_content_sha256 can
# never describe different prompts.
RAW_COMPLETION_PROMPTS = ACTIVE_PROTOCOL_PROFILE.prompt_encoding == "raw"
if ACTIVE_PROTOCOL_PROFILE.prompt_encoding not in ("raw", "chat_template"):
    raise ValueError("protocol profile declares an unknown prompt encoding")

# v4+ restricts the OMI manifest to the canonical `train-*` shards. The
# train_1M/2M/5M shards are curated subsets OF train, so including them
# duplicates 8,000,000 rows (36.4% of the index space) and draws the curated
# rows 2-4x too often. Changing this changes len(env), which is prompt-range
# consensus, so it is only safe at a profile cutover.
def omi_train_shards_only(protocol_version: int) -> bool:
    return int(protocol_version) >= 4


OMI_TRAIN_SHARDS_ONLY = omi_train_shards_only(PROTOCOL_VERSION)

# Prompt sources whose rows depend on the process's protocol version, so a
# process serving several corpus jobs must answer each gate as every job would.
PROTOCOL_GATED_PROMPT_SOURCES = {"openmathinstruct": omi_train_shards_only}

# Two-sided length reward shaping (applied to ADVANTAGES, not the σ-gate).
# Under-thinking side: a non-forced rollout that finished early
# (completion_length < SHAPE_LEN_FRAC · BFT_THINKING_BUDGET) and is wrong gets its
# advantage set to −SHAPE_PENALTY. Overlong side: a cap-truncated rollout gets
# the same penalty. These are validator-only objective controls, not generation
# or wire constants, so operators can calibrate them without changing miners.
# SHAPE_PENALTY = 0 disables shaping.
SHAPE_PENALTY = float(_os.environ.get("RELIQUARY_SHAPE_PENALTY", "0"))
if not _math.isfinite(SHAPE_PENALTY) or not 0.0 <= SHAPE_PENALTY <= 10.0:
    raise ValueError(
        "RELIQUARY_SHAPE_PENALTY must be finite and within [0, 10]"
    )
SHAPE_LEN_FRAC = float(_os.environ.get("RELIQUARY_SHAPE_LEN_FRAC", "0.5"))
if not _math.isfinite(SHAPE_LEN_FRAC) or not 0.0 < SHAPE_LEN_FRAC <= 1.0:
    raise ValueError(
        "RELIQUARY_SHAPE_LEN_FRAC must be finite and within (0, 1]"
    )

# Soft overlong punishment (DAPO Eq. 13), applied to TRAINING rewards only in
# training._training_rewards — the graded reward that drives the σ-gate, the
# auction and emission is untouched, so miner economics cannot move. A rollout
# that runs into the last OVERLONG_PENALTY_CACHE_TOKENS before its env cap pays
# a linear penalty reaching −factor at the cap, correct or not. 0 disables.
# 0.5 matches DAPO's penalty-to-correctness ratio: they use 1.0 on the 2-wide
# {−1,+1} reward scale, ours is [0,1].
# Protocol 10 (async RL): 0.1, a mild zone near the cap on top of the failure reward a truncated rollout gets.
OVERLONG_PENALTY_FACTOR = float(_os.environ.get(
    "RELIQUARY_OVERLONG_PENALTY_FACTOR",
    "0.1" if PROTOCOL_VERSION >= 10 else "0.5" if PROTOCOL_VERSION >= 3 else "0",
))
if (
    not _math.isfinite(OVERLONG_PENALTY_FACTOR)
    or not 0.0 <= OVERLONG_PENALTY_FACTOR <= 10.0
):
    raise ValueError(
        "RELIQUARY_OVERLONG_PENALTY_FACTOR must be finite and within [0, 10]"
    )
OVERLONG_PENALTY_CACHE_TOKENS = int(_os.environ.get(
    "RELIQUARY_OVERLONG_PENALTY_CACHE_TOKENS", "4096"
))
if OVERLONG_PENALTY_CACHE_TOKENS <= 0:
    raise ValueError(
        "RELIQUARY_OVERLONG_PENALTY_CACHE_TOKENS must be positive"
    )
# A BFT-forced rollout's grade comes from validator-injected tokens the policy
# never sampled — a coin flip that lands correct ~43% of the time (R2, v3 era).
# Crediting the policy for that flip is what kept rumination reinforced, so the
# forced rollout's base TRAINING reward is zeroed and it pays the full overlong
# penalty flat (its length is a protocol constant, not a choice). This is
# clean-cap semantics without the BFT_FORCE_ANSWER wire change; the miner is
# still paid for a lucky forced answer.
TRAIN_FORCED_REWARD_ZERO = (
    _os.environ.get(
        "RELIQUARY_TRAIN_FORCED_REWARD_ZERO",
        "1" if PROTOCOL_VERSION >= 3 else "0",
    )
    not in ("0", "false", "False")
)

# Cap/non-EOS truncation budget per submission. A single missing-EOS rollout
# can be an honest local max-token accident; repeated missing-EOS rollouts in
# one GRPO group are a sampling policy, not a rare exception, and have become
# the main manufactured-loser path.
MAX_TRUNCATED_PER_SUBMISSION = 1
BOOTSTRAP_MAX_TRUNCATED_PER_SUBMISSION = 1
# Both environments keep the single-truncation ceiling. The former Code
# allowance of three was inconsistent across admission paths and was not safe
# under fractional rewards. V3 prices the one unknown outcome over the exact
# validator-known reward lattice.
# Code has no BFT to force termination, so the 4B loops to the cap on ~10% of
# code rollouts; at eight rollouts that puts two or more truncations in ~19% of
# HONEST groups, which a ceiling of one rejects wholesale. Three brings that to
# ~0.5%. The exactness objection to a larger allowance is answered by
# robust_truncation_utility pricing every JOINT assignment of the unknowns, so
# the manufactured-truncation guarantee does not weaken as this rises. Math
# stays at one: BFT terminates every rollout, so a truncated math rollout means
# a non-compliant client.
MAX_TRUNCATED_PER_SUBMISSION_BY_ENV: dict[str, int] = {
    "opencodeinstruct": 3,
}


def max_truncated_for_environment(
    environment: str,
    *,
    bootstrap: bool = False,
) -> int:
    if bootstrap:
        return BOOTSTRAP_MAX_TRUNCATED_PER_SUBMISSION
    return MAX_TRUNCATED_PER_SUBMISSION_BY_ENV.get(
        environment,
        MAX_TRUNCATED_PER_SUBMISSION,
    )

# Group-level reward-shape guard. The live attack manufactures binary reward
# vectors such as 11110000 while cutting every zero-reward rollout to the same
# local cap (120/150/4500 tokens). Exact repeated loser lengths are vanishingly
# unlikely under natural sampling, especially when they occupy the ordered
# suffix of the reward vector.
REWARD_SHAPE_ZERO_MODE_MIN_LENGTH = 64
REWARD_SHAPE_ZERO_MODE_MIN_SHARE = 0.75
REWARD_SHAPE_MIN_REPEATED_ZERO_ROLLOUTS = 2
REWARD_SHAPE_MIN_EXACT_ZERO_ROLLOUTS = 3

# Training quarantine policy. Quarantine is intentionally conservative: it
# skips train_step for windows whose selected batch has high-confidence poison
# signatures, while still archiving the window so emissions/forensics remain
# visible.
TRAINING_QUARANTINE_ENABLED = True
TRAINING_QUARANTINE_MAX_REWARD_VECTOR_SHARE = 0.75
TRAINING_QUARANTINE_REWARD_VECTOR_MIN_GROUPS = 4
TRAINING_QUARANTINE_MAX_MEAN_COMPLETION_LENGTH = 24576
TRAINING_QUARANTINE_MAX_SINGLE_COMPLETION_LENGTH = 32768
TRAINING_QUARANTINE_EXTREME_LENGTH_MIN_ROLLOUTS = 4
TRAINING_QUARANTINE_EXTREME_LENGTH_MIN_GROUPS = 3
TRAINING_QUARANTINE_REJECT_SPIKE_MIN = 32
TRAINING_QUARANTINE_REWARD_SHAPE_MIN_GROUPS = 2
TRAINING_QUARANTINE_LONG_ZERO_TAIL_MIN_LENGTH = 16384

# Soft cap on per-hotkey entries persisted to ``archive["rejected"]`` per
# window. Beyond this, ``reject_counts`` still increments but no metadata is
# appended — protects the R2 payload size against a flood of garbage
# submissions from a single attacker.
REJECTED_LIST_CAP_PER_HOTKEY = 5

# ────────────────  GRPO BATCHING  ────────────────

# Default HTTP port the validator listens on for miner submissions.
VALIDATOR_HTTP_PORT = 8888

# Productive admission has two layers. The first 64 candidates are the
# long-standing primary population target. Another 32 challenger positions are
# available by default so the short groups that arrive first cannot close the
# population before longer answers have had a realistic chance to land.
#
# The total is validator-owned and may be raised to 128 operationally without a
# miner cutover. It is intentionally independent of the 32-candidate ranked GPU
# proof prefix: only candidates that can still win are proven at seal.
PRIMARY_PROOF_GRADING_ATTEMPTS_PER_WINDOW = 64
MAX_PROOF_GRADING_ATTEMPTS_PER_WINDOW = int(
    _os.environ.get(
        "RELIQUARY_MAX_PROOF_GRADING_ATTEMPTS_PER_WINDOW", "96"
    )
)

# Hard ceiling on total productive grading attempts (reward computation)
# admitted per window — the anti-DoS / queue bound and the outer cap on retained
# auction candidates.
# Counts every grading attempt that actually starts and is never refunded.
# Pending work reserves capacity separately, so a degenerate-reward flood cannot
# grow the bounded submit queue or saturate the grader pool while discarded
# queue items do not burn work that never ran.
# It is consumed before deferred GRAIL proof, so coupling it to the smaller
# seal-time proof prefix would let a small set of hotkeys fill an environment
# with forged commitments before any GPU authentication runs.

# The ceiling above bounds PRODUCTIVE admission: a submission that never
# reached the grader (protocol conformance) or whose reward simply landed
# outside the difficulty band is refunded, so one miner's always-invalid
# flood cannot hold receipts the rest of the fleet needs to fill the window.
# Refunding alone would leave grading work bounded only by the per-hotkey
# quota times the fleet size, so this second, never-refunded ceiling caps the
# total grading starts a window can be made to run. Keep this fixed at the
# historical 256 even when the productive population changes: it is a
# denial-of-service backstop, not a slot budget.
MAX_GRADING_STARTS_PER_WINDOW = 256

if not (
    PRIMARY_PROOF_GRADING_ATTEMPTS_PER_WINDOW
    <= MAX_PROOF_GRADING_ATTEMPTS_PER_WINDOW
    <= 128
):
    raise ValueError(
        "RELIQUARY_MAX_PROOF_GRADING_ATTEMPTS_PER_WINDOW must be between "
        f"{PRIMARY_PROOF_GRADING_ATTEMPTS_PER_WINDOW} and "
        "128"
    )

# Seal-time GRAIL work is serial and an adversarial ranked prefix may fail one
# candidate after another. The attempt ceiling bounds cardinality; this second
# bound limits elapsed GPU time. It is checked between groups, so one in-flight
# group may finish after the budget expires.
MAX_PROOF_WALL_SECONDS = float(
    _os.environ.get("RELIQUARY_MAX_PROOF_WALL_SECONDS", "240")
)

# Retained submission payload bounds. JSON bytes are measured from the parsed
# Pydantic request before queue insertion. The per-environment ceiling is
# independent for Math and Code; with the canonical two-env mix the aggregate
# retained ceiling is 1 GiB. Python object overhead is higher than JSON size,
# hence the deliberately conservative limits relative to host RAM.
MAX_SUBMISSION_PAYLOAD_BYTES = int(
    _os.environ.get(
        "RELIQUARY_MAX_SUBMISSION_PAYLOAD_BYTES", str(64 * 1024 * 1024)
    )
)
MAX_PENDING_SUBMISSION_BYTES_PER_HOTKEY = int(
    _os.environ.get(
        "RELIQUARY_MAX_PENDING_SUBMISSION_BYTES_PER_HOTKEY",
        str(128 * 1024 * 1024),
    )
)
MAX_PENDING_SUBMISSION_BYTES_PER_ENV = int(
    _os.environ.get(
        "RELIQUARY_MAX_PENDING_SUBMISSION_BYTES_PER_ENV",
        str(512 * 1024 * 1024),
    )
)

if MAX_PROOF_WALL_SECONDS <= 0:
    raise ValueError("RELIQUARY_MAX_PROOF_WALL_SECONDS must be positive")
if MAX_SUBMISSION_PAYLOAD_BYTES <= 0:
    raise ValueError("RELIQUARY_MAX_SUBMISSION_PAYLOAD_BYTES must be positive")
if MAX_PENDING_SUBMISSION_BYTES_PER_HOTKEY < MAX_SUBMISSION_PAYLOAD_BYTES:
    raise ValueError(
        "per-hotkey pending byte cap must allow one maximum-size submission"
    )
if (
    MAX_PENDING_SUBMISSION_BYTES_PER_ENV
    < MAX_PENDING_SUBMISSION_BYTES_PER_HOTKEY
):
    raise ValueError("per-environment pending byte cap must cover hotkey cap")
# Absolute server-side bound across active and draining environment queues.
# Per-batcher reservation caps remain the primary bound; this is the final
# backstop during a window swap or prolonged GPU stall.
MAX_PENDING_PROOF_QUEUE_DEPTH = 64

# Reward admission runs before deferred GRAIL proof. Math grading benefits from
# bounded CPU parallelism; four Code group workers each fan sixteen rollouts through
# the shared capacity-bounded remote executor client. These are validator-runtime capacities, not miner
# wire constants.
#
# These budget a whole RESOURCE CLASS and are split across the environments
# running on it — they are not per-environment counts. They were per-environment
# until per-environment admission queues landed, so a deployment carrying an
# explicit value has to multiply it by the number of environments on that class
# to keep the capacity it had: two CPU environments at four processes each is
# RELIQUARY_MATH_ADMISSION_WORKERS=8, not 4. Grading concurrency is what drains
# the admission queue, so halving it silently is the one way per-environment
# queues cost throughput instead of adding it. See `admission_pool_allocation`.
MATH_ADMISSION_WORKERS = int(
    _os.environ.get("RELIQUARY_MATH_ADMISSION_WORKERS", "8")
)
CODE_ADMISSION_WORKERS = int(
    _os.environ.get("RELIQUARY_CODE_ADMISSION_WORKERS", "4")
)
if not 1 <= MATH_ADMISSION_WORKERS <= 16:
    raise ValueError("RELIQUARY_MATH_ADMISSION_WORKERS must be within [1, 16]")
if not 1 <= CODE_ADMISSION_WORKERS <= 8:
    raise ValueError("RELIQUARY_CODE_ADMISSION_WORKERS must be within [1, 8]")

# A hotkey that repeatedly reaches the expensive proof path and then fails
# behavioural/integrity checks should not be allowed to consume the whole
# window's scarce proof budget. Allow a small number of misses for honest
# stack drift, then reject further proof admissions from that hotkey until the
# next window.
MAX_EXPENSIVE_PROOF_FAILURES_PER_HOTKEY_PER_WINDOW = 2

# A coldkey may own many hotkeys, so a hotkey-only debt limit does not bound a
# single operator's seal-time GPU denial of service. Applied independently per
# environment after ownership is resolved from the window's metagraph snapshot.
MAX_EXPENSIVE_PROOF_FAILURES_PER_OPERATOR_PER_WINDOW = 4

# Registered-hotkey admission cache. Registration changes at chain cadence, not
# submission cadence: refresh once per tempo-equivalent interval at a quiescent
# pre-window boundary. Request handling only reads the immutable snapshot.
REGISTERED_HOTKEY_CACHE_TTL_SECONDS = float(360 * BLOCK_TIME_SECONDS)
REGISTERED_HOTKEY_STALE_GRACE_SECONDS = float(
    2 * REGISTERED_HOTKEY_CACHE_TTL_SECONDS
)
REGISTERED_HOTKEY_REFRESH_TIMEOUT_SECONDS = 20.0

# After the B-th distinct prompt records a seal-trigger drand round, admit only
# a small tail of same-round stragglers. The hard window cap above remains the
# outer bound; this cap protects the boundary fair-split extension from turning
# one drand burst into an unbounded proof backlog.
MAX_POST_TRIGGER_PROOF_CANDIDATES = 8

# Safety timeout for the pre-seal drain phase. Auction environments stop new
# admission at the collection deadline, drain work that arrived before it, then
# freeze the pending population. Legacy mode uses the same bound after its seal
# trigger. A stuck queue cannot freeze checkpoints indefinitely.
MAX_SEAL_QUEUE_DRAIN_SECONDS = 60.0

# Auction reveals are already bounded by 64 receipts and 8/4 isolated workers.
# After upload grace closes, wait for the complete accepted population. If this
# emergency wall is ever reached, abort the whole window instead of training a
# timing-dependent partial snapshot.
AUCTION_ADMISSION_DRAIN_DEADLINE_SECONDS = 390.0

# Liveness poll interval while an OPEN validator window waits for either a
# normal seal trigger or an exhausted proof-admission queue. This prevents a
# window from waiting WINDOW_TIMEOUT_SECONDS after all admitted proof work has
# drained but fewer than B valid submissions survived validation.
PROOF_ADMISSION_STALL_POLL_SECONDS = 0.5

# Legacy-selector sparse-window liveness breaker. Production auction
# environments use their adaptive poll plus hard collection ceiling instead;
# these values remain for the emergency kill-switch path and any out-of-scope
# environment.
SPARSE_VALID_IDLE_SEAL_SECONDS = 300.0
SPARSE_VALID_IDLE_MIN_DISTINCT_PROMPTS = 4
SPARSE_VALID_MAX_WINDOW_SECONDS = 900.0

# Collection timing is versioned with the generation budget. The advertised
# value remains the hard ceiling. Adaptive close may finish between 60 s and
# this ceiling only after the primary population exists, the previous GPU half
# has finished, admission and uploads are drained, and the candidate stream has
# been quiet for a drand round. This preserves pipeline throughput while the 32
# extra challenger positions protect longer answers from the old 64-candidate
# arrival cutoff.
WINDOW_COLLECTION_SECONDS = float(
    ACTIVE_PROTOCOL_PROFILE.collection_seconds
)
AUCTION_EARLY_CLOSE_MIN_SECONDS = 60.0
AUCTION_EARLY_CLOSE_QUIET_SECONDS = 3.0
if not (
    0 < AUCTION_EARLY_CLOSE_MIN_SECONDS < WINDOW_COLLECTION_SECONDS
):
    raise ValueError(
        "adaptive auction minimum must be below the collection ceiling"
    )

# Difficulty-auction v2: number of ranked-pass non-winners proven per window
# purely for the forensic auth gates (token-auth, distribution, forced-seed),
# which otherwise only ever run on the winners. Selection is keyed by a drand
# beacon fetched after the collection deadline, so miners cannot grind it.
FORENSIC_SAMPLE_PER_WINDOW = 2

# UID that receives unused slot emission budget (the burn address).
#
# Unset resolves the current subnet owner's hotkey on-chain, then its current
# metagraph UID. This follows ownership and re-registration instead of assuming
# the owner stays at UID 0. RELIQUARY_UID_BURN remains an emergency explicit
# override.
_UID_BURN_RAW = _os.environ.get("RELIQUARY_UID_BURN", "").strip()
UID_BURN: int | None = int(_UID_BURN_RAW) if _UID_BURN_RAW else None
if UID_BURN is not None and UID_BURN < 0:
    raise ValueError("RELIQUARY_UID_BURN must be a non-negative uid")

# A collector for part of the unpaid share, instead of the burn.
#
# PAYOUT_HOTKEY is an SS58 hotkey, resolved to its UID at every weight-set in
# the same metagraph snapshot as the owner's. With no UID there, the owner's
# own hotkey, or one held by the subnet owner's coldkey (the chain keeps an
# owner hotkey's incentive), its part burns: never a guessed UID.
#
# PAYOUT_TIERS is the part of the unpaid share it receives, by chain block:
# ((activation block, fraction), ...), blocks strictly increasing. The weights
# set for an epoch route the fraction of the last tier whose activation block
# is at or before the block that epoch ends at (its epoch id, the same for
# every submission in it); before the first tier, none. The rest burns.
#
# Code only, never the environment: every validator with a permit must route
# alike, or Yuma consensus clips the collector's weight. A tier is a release
# that appends one (block, fraction) at least two tempos ahead, so every
# validator holds it, the trainer restarted by hand included, before it takes
# effect; they then all switch in the same epoch, whenever each restarted
# (docs/runbooks/collector-payouts.md). None and (), the defaults: the unpaid
# share burns whole, as it always did.
#
# PAYOUT_COLDKEY is the coldkey that must own PAYOUT_HOTKEY in the snapshot.
# Registering a hotkey needs no signature of that hotkey, so whoever registers
# a published address first owns it; with a pin, a hotkey held by any other
# coldkey gets nothing and its part burns. A fraction above 0 needs all three.
#
# The collector's part of the unpaid share: 1% from block 9_649_458, then 100% from block 9_649_819. The first block is at
# least two tempos after the finalized head when it was chosen
# (scripts/payout_tier_block.py); the hotkey was registered on the subnet by
# PAYOUT_COLDKEY before this release.
PAYOUT_HOTKEY: str | None = "5Eejxbwzns7cKuk6SZJHf5bUT315tCfFeD7jsXtSKnPVeA8t"
PAYOUT_COLDKEY: str | None = "5GnNQsWNuFJZuDwwTKA22a178M3ibeiBCVmNHEMq8NooUBbF"
PAYOUT_TIERS: tuple[tuple[int, float], ...] = ((9_649_458, 0.01), (9_649_819, 1.0))

_BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_SS58_PREFIX = 42


def is_ss58_account(address) -> bool:
    """Whether ``address`` is an SS58 address (generic prefix 42) of a 32-byte
    account with a valid checksum: base58, then blake2b-512 of ``SS58PRE`` and
    the payload, whose first two bytes end the address."""
    if not isinstance(address, str) or not address or any(c not in _BASE58 for c in address):
        return False
    number = 0
    for c in address:
        number = number * 58 + _BASE58.index(c)
    raw = number.to_bytes((number.bit_length() + 7) // 8, "big")
    raw = b"\0" * (len(address) - len(address.lstrip("1"))) + raw
    if len(raw) != 35 or raw[0] != _SS58_PREFIX:
        return False
    return raw[33:] == _hashlib.blake2b(b"SS58PRE" + raw[:33], digest_size=64).digest()[:2]


def payout_settings(hotkey: str | None, tiers) -> tuple[str | None, tuple[tuple[int, float], ...]]:
    """``(PAYOUT_HOTKEY, PAYOUT_TIERS)`` checked: a hotkey is None or an SS58
    account with a valid checksum; tiers are (block, fraction) pairs, blocks
    whole, at least 0 and strictly increasing, fractions numbers in [0, 1], and
    any fraction above 0 only with a hotkey. Anything else refuses to import."""
    if hotkey is not None and not is_ss58_account(hotkey):
        raise ValueError(f"PAYOUT_HOTKEY={hotkey!r} is not an SS58 address with a valid checksum")
    if not isinstance(tiers, tuple):
        raise ValueError(f"PAYOUT_TIERS must be a tuple of (block, fraction), got {tiers!r}")
    checked: list[tuple[int, float]] = []
    for tier in tiers:
        if not isinstance(tier, tuple) or len(tier) != 2:
            raise ValueError(f"a payout tier is (activation block, fraction), got {tier!r}")
        block, fraction = tier
        if isinstance(block, bool) or not isinstance(block, int) or block < 0:
            raise ValueError(f"a payout tier's activation block must be a whole number >= 0, got {block!r}")
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0.0 <= fraction <= 1.0:
            raise ValueError(f"a payout tier's fraction must be a number in [0.0, 1.0], got {fraction!r}")  # NaN too
        if checked and block <= checked[-1][0]:
            raise ValueError(f"payout tiers' activation blocks must increase, got {block} after {checked[-1][0]}")
        if fraction > 0.0 and hotkey is None:
            raise ValueError("a payout tier routes a fraction above 0 but PAYOUT_HOTKEY is None")
        checked.append((block, float(fraction)))
    return hotkey, tuple(checked)


def payout_fraction(tiers, epoch_block: int | None) -> float:
    """The collector's fraction for the weights set for the epoch that ends at
    ``epoch_block``: the last tier at or before it; 0 before the first tier or
    with no block."""
    if epoch_block is None:
        return 0.0
    fraction = 0.0
    for block, tier_fraction in tiers:
        if block <= int(epoch_block):
            fraction = tier_fraction
    return fraction


def payout_coldkey_setting(coldkey: str | None, hotkey: str | None, tiers) -> str | None:
    """``PAYOUT_COLDKEY`` checked: None or an SS58 account with a valid checksum,
    other than the hotkey, and set whenever a tier routes a fraction above 0."""
    if coldkey is not None and not is_ss58_account(coldkey):
        raise ValueError(f"PAYOUT_COLDKEY={coldkey!r} is not an SS58 address with a valid checksum")
    if coldkey is not None and coldkey == hotkey:
        raise ValueError("PAYOUT_COLDKEY is the coldkey that owns PAYOUT_HOTKEY, not the hotkey itself")
    if coldkey is None and any(fraction > 0.0 for _, fraction in tiers):
        raise ValueError("a payout tier routes a fraction above 0 but PAYOUT_COLDKEY is None")
    return coldkey


PAYOUT_HOTKEY, PAYOUT_TIERS = payout_settings(PAYOUT_HOTKEY, PAYOUT_TIERS)
PAYOUT_COLDKEY = payout_coldkey_setting(PAYOUT_COLDKEY, PAYOUT_HOTKEY, PAYOUT_TIERS)

# The account the collector's surplus is burned through (docs/runbooks/collector-payouts.md, "Automatic burn"),
# pinned in reliquary/payout_burn_account.py: the signing host's image carries that module, not this one. None,
# the default: no burn transfer is planned, signed or burned.
from reliquary.payout_burn_account import PAYOUT_BURN_COLDKEY  # noqa: E402


def payout_burn_setting(account: str | None, hotkey: str | None, coldkey: str | None) -> str | None:
    """``PAYOUT_BURN_COLDKEY`` checked: None, or an SS58 account with a valid checksum that is neither the
    collector's hotkey nor its coldkey. Anything else refuses to import."""
    if account is None:
        return None
    if not is_ss58_account(account):
        raise ValueError(f"PAYOUT_BURN_COLDKEY={account!r} is not an SS58 address with a valid checksum")
    if account in (hotkey, coldkey):
        raise ValueError("PAYOUT_BURN_COLDKEY is an account of its own, not the collector's hotkey or coldkey")
    return account


PAYOUT_BURN_COLDKEY = payout_burn_setting(PAYOUT_BURN_COLDKEY, PAYOUT_HOTKEY, PAYOUT_COLDKEY)

# The fixed share (docs/design/2026-11-29-base-task-design.md section 8): a reserve of every weight-set, split
# by the output tokens of the period archives entered in each period, every model alike for now (R34), every rail
# (the collector's and the base's included), and replayed on the archives' own schedule. The global clamp never touches it: the tasks are scaled
# to fit 1 - FIXED_SHARE, what that cuts is listed per hotkey for a manual payout, and a period with no tokens
# burns its reserve. Code only, like PAYOUT_TIERS: it is on for the weights of every epoch ending at or after
# FIXED_SHARE_ACTIVATION_BLOCK, a block set by a release at least two tempos ahead. None: off, the weights are
# exactly what they were.
FIXED_SHARE = 0.10
# On from block 9,645,900 (set 2026-12-04 at block 9,645,453: about 1.5 h ahead).
FIXED_SHARE_ACTIVATION_BLOCK: int | None = 9_645_900


def fixed_share_at(activation_block: int | None, epoch_block: int | None, share: float = FIXED_SHARE) -> float:
    """The fixed share of the weights set for the epoch ending at ``epoch_block``: ``share`` from the
    activation block on, 0 before it, with no activation block or with no block."""
    if activation_block is None or epoch_block is None or int(epoch_block) < int(activation_block):
        return 0.0
    return float(share)


if not 0.0 <= FIXED_SHARE < 1.0:
    raise ValueError(f"FIXED_SHARE must be in [0, 1), got {FIXED_SHARE!r}")
if FIXED_SHARE_ACTIVATION_BLOCK is not None and (isinstance(FIXED_SHARE_ACTIVATION_BLOCK, bool)
                                                 or not isinstance(FIXED_SHARE_ACTIVATION_BLOCK, int)
                                                 or FIXED_SHARE_ACTIVATION_BLOCK < 0):
    raise ValueError(f"FIXED_SHARE_ACTIVATION_BLOCK must be None or a block >= 0, got "
                     f"{FIXED_SHARE_ACTIVATION_BLOCK!r}")

# ────────────────  CONTINUOUS VALIDATION  ────────────────

# How often the validator polls for new state (seconds).
POLL_INTERVAL_SECONDS = 10

# ────────────────  WEIGHT SUBMISSION  ────────────────

# Submit weights when blocks_until_next_epoch <= this value. Tuned so all
# validators of a netuid land in the same ~20-block window (≈4 min on
# 12s/block) and read near-identical R2 archive snapshots, then converge
# to identical weights via the deterministic EMA replay.
EPOCH_SUBMIT_LEAD_BLOCKS = 20

# ────────────────  HUGGING FACE CHECKPOINT PUBLISHING  ────────────────

# How often to publish the current in-memory model to Hugging Face. Keep the
# serving behavior policy close enough to the training policy that PPO's ratio
# contract remains meaningful, while avoiding a multi-GB upload on every step.
# This also sets how many optimizer steps share one pi_old: verify_model is a
# frozen snapshot of the last published checkpoint, and miners generate from it,
# so publication IS the pi_old refresh.
#
# DAPO §4.1 samples a rollout batch of 512 prompts x 16 responses = 8,192
# sequences and consumes it in 16 gradient updates at mini-batch 512. v4's
# per-window batch is already exactly that mini-batch (2 envs x 16 prompts x 16
# rollouts = 512), so publishing every 16 windows reproduces their structure:
# 16 steps over 8,192 sequences from one pi_old. At 4 it is 4 steps over 2,048.
#
# The cost is drift: pi_theta moves 16 steps from pi_old instead of 4, so the
# clip does more work. That is what eps_high=0.28 is for; the backstop that
# STOPS a run drifting too far — PPO_RATIO_OUTSIDE_CLIP_SKIP_THRESHOLD — is
# armed at 0.5 on v4. Watch train/ppo_ratio_outside_clip_ratio and tighten it
# from real telemetry once the run's normal late-interval level is known.
CHECKPOINT_PUBLISH_INTERVAL_WINDOWS = int(_os.environ.get(
    "RELIQUARY_CHECKPOINT_PUBLISH_INTERVAL_WINDOWS",
    "16" if PROTOCOL_VERSION >= 4 else "4",
))
if CHECKPOINT_PUBLISH_INTERVAL_WINDOWS <= 0:
    raise ValueError(
        "RELIQUARY_CHECKPOINT_PUBLISH_INTERVAL_WINDOWS must be positive"
    )


# Default HF repo target for published checkpoints. Operator may
# override via --hf-repo-id CLI arg. Must be a writable repo id for
# the validator's HF token.
DEFAULT_HF_REPO_ID = "aivolutionedge/reliquary-sn"

# ────────────────  GRPO MARKET (v2)  ────────────────

# Minimum reward-std for a group to pass the zone filter. For binary
# Bernoulli rewards the 0.43 steady-state gate admits k ∈ [2, 6] for M=8
# (σ at k=2/6 ≈ 0.433); for continuous rewards it drops groups whose rollouts
# clustered too tight to carry meaningful GRPO signal.
#
# v4 lowers the gate to DAPO's dynamic-sampling intent: admit any group with a
# spread of correctness. For M=16 binary rewards the extreme non-degenerate
# groups k=1 and k=15 have σ = √(1/16·15/16) = 0.2421, so a 0.24 floor admits
# every k ∈ [1, 15] while the degenerate k=0 / k=16 (σ=0) stay rejected. The
# old 0.43 floor rejected k ∈ {1,2,3,13,14,15}, starving the trainer of exactly
# the rare-correct (hard) and near-all-correct (easy) prompts DAPO learns from.
#
# 0.24, not 0.0: a 0.0 floor would also admit near-degenerate CONTINUOUS (code)
# groups — fractional test-pass rewards clustered at e.g. 0.48-0.52 have a tiny
# but > 1e-8 σ — which carry no usable GRPO gradient. 0.24 keeps filtering
# those while passing every binary variance group. This is the pragmatic
# binary-faithful port; the fully faithful `metric=acc` (binarise correctness,
# drop all-same) is deferred.
#
# NOTE: the gate also governs admission/payment, so this widens what is PAID and
# softens the manufactured-variance surface — deliberate, see the v4 cutover
# plan; the auction value σ-weighting and forced-seed / distribution layers are
# the remaining defense. v3 keeps 0.43/0.33 so live economics are byte-identical.
# The async RL lifecycle (rl-async-design.md §4.4) is a 16-rollout protocol: it uses the v4 gate whatever the
# active profile.
SIGMA_MIN_V4 = 0.24
SIGMA_MIN = SIGMA_MIN_V4 if PROTOCOL_VERSION >= 4 else 0.43
BOOTSTRAP_SIGMA_MIN = 0.22 if PROTOCOL_VERSION >= 4 else 0.33

# Number of rollouts per submission (= size of each GRPO group).
M_ROLLOUTS = ACTIVE_PROTOCOL_PROFILE.sampling.rollouts

# Maximum proven winners and uniform reward slots per active environment.
# Distinct prompt representatives feed GRPO.
#
# v4 doubles it alongside G. The two fix different errors: G shrinks the
# per-group advantage bias, B_BATCH shrinks the across-prompt gradient
# variance. Affordable because v4 rollouts are ~500 tokens against v3's 16,220
# — 4x the sequences at an eighth of the token budget. The break-even against
# today's load is a ~4,000-token median, which is roughly where DAPO's own
# length curve lands by end of run (their Fig. 7a), so this is the number to
# watch as training lengthens responses, NOT the slot count.
B_BATCH = 16 if PROTOCOL_VERSION >= 4 else 8


# (env_name, prompts_per_batch). Sum across entries = total prompts
# processed per optimizer step: 2 × B_BATCH prompts × M_ROLLOUTS sequences.
# v3: 16 × 8 = 128. v4: 32 × 16 = 512.
ENVIRONMENT_MIX: list[tuple[str, int]] = [
    (
        name,
        B_BATCH if profile.batch_target is None else int(profile.batch_target),
    )
    for name, profile in ACTIVE_PROTOCOL_PROFILE.environments.items()
]


def _require_environment_corpora() -> None:
    """Refuse to boot a profile whose corpus is not on this machine.

    An environment whose corpus lives outside the wheel loads it lazily, so
    without this the validator starts, wins prompts, and fails on the first
    task of the first window. Fail at import instead, where the operator can
    still read why.
    """
    from reliquary.environment.registry import get_environment_spec

    for name, _ in ENVIRONMENT_MIX:
        try:
            spec = get_environment_spec(name)
        except (KeyError, ValueError):
            continue  # unknown names are the environment list's business
        if spec.interaction_mode == "episode" and int(ACTIVE_PROTOCOL_PROFILE.protocol_version) >= 10:
            # A replayed env of an async profile is loaded at startup by the processes that serve it (the
            # validator's checkers, a miner mining it), and only by them: the others never need its corpus.
            continue
        variable = spec.required_data_env_var
        if variable and not _os.environ.get(variable):
            raise ValueError(
                f"the {PROTOCOL_PROFILE_ID!r} profile names {name!r}, whose "
                f"corpus is not vendored; set {variable} to the directory "
                "holding it"
            )


_require_environment_corpora()

# Auction-v3 deliberately narrows only the ranked GPU proof prefix: B_BATCH
# winners plus B_BATCH possible failed candidates per environment. Derived from
# B_BATCH rather than written as a literal, so a batch-size change cannot leave
# the ranked prefix unable to prove the slots it must fill. A v3 fleet
# qualifies this full ceiling plus the independent forensic budget.
MAX_RANKED_PROOF_ATTEMPTS_PER_WINDOW = (
    2 * B_BATCH if PROTOCOL_VERSION >= 3 else 64
)

# ────────────────  FILL-CLOSED WINDOW (v6)  ────────────────

# The v6 window ends when every environment holds its target of PROVEN
# groups rather than when a clock expires. Gated so the auction path stays
# live and byte-identical for v4/v5: a validator reaches this code only by
# selecting the v6 profile AND arming the capability.
#
# Fails closed unless the active profile IS v6, regardless of the env var.
# FILL_CLOSED_TARGET_GROUPS_PER_ENV below derives from B_BATCH and
# CHECKPOINT_PUBLISH_INTERVAL_WINDOWS, and both are profile-dependent (v2
# gives 32, v4/v5 give 256, v6 gives 256) -- so arming this under any
# non-v6 profile would silently size a v6-shaped window from another
# protocol's batch shape instead of refusing to run.
_FILL_CLOSED_REQUESTED = _os.environ.get(
    "RELIQUARY_EXPERIMENTAL_FILL_CLOSED_ENABLED", "0"
).strip().lower() in {"1", "true", "yes", "on"}
_FILL_CLOSED_PROFILE_ID = "qwen3-4b-base-dapo-fill-closed-v6"
# Profiles that cannot run without fill-closed.
_FILL_CLOSED_REQUIRED_PROFILE_IDS = {
    _FILL_CLOSED_PROFILE_ID,
    "qwen3-4b-base-dapo-reliquary-v1",
}
# Profiles that may run with it. The Teutonic suite also serves the corpus
# tasks, which run timed windows, so it accepts fill-closed without requiring
# it. Nothing in the fill-closed path reads the model: the window's shape is
# B_BATCH, the publish interval and the environment list, all set below.
_FILL_CLOSED_PROFILE_IDS = {
    *_FILL_CLOSED_REQUIRED_PROFILE_IDS,
    "teutonic-9b-reliquary-suite-v9-dev1",
}
if _os.environ.get("RELIQUARY_EXPERIMENTAL_CHECKPOINT_EPOCH_ENABLED", "0").strip().lower() not in {"", "0", "false", "no", "off"}:
    raise ValueError("RELIQUARY_EXPERIMENTAL_CHECKPOINT_EPOCH_ENABLED is retired; remove it")
FILL_CLOSED_ENABLED = (
    PROTOCOL_PROFILE_ID in _FILL_CLOSED_PROFILE_IDS
    and _FILL_CLOSED_REQUESTED
)

if _FILL_CLOSED_REQUESTED and PROTOCOL_PROFILE_ID not in _FILL_CLOSED_PROFILE_IDS:
    raise ValueError(
        "RELIQUARY_EXPERIMENTAL_FILL_CLOSED_ENABLED requires the exact "
        f"fill-closed profiles {sorted(_FILL_CLOSED_PROFILE_IDS)!r}"
    )
if PROTOCOL_PROFILE_ID in _FILL_CLOSED_REQUIRED_PROFILE_IDS and not FILL_CLOSED_ENABLED:
    raise ValueError(
        f"the {PROTOCOL_PROFILE_ID!r} profile requires its explicit "
        "experimental fill-closed capability"
    )
if FILL_CLOSED_ENABLED:
    # A fill-closed pick takes B_BATCH groups from every environment: the
    # assembler, the active-window record and its recovery all hold that shape
    # and refuse any other. An environment's weight in the window is its
    # emission share, not a smaller group count, so a profile's per-environment
    # batch_target (sized for the timed auction window) does not apply here.
    ENVIRONMENT_MIX = [(name, B_BATCH) for name, _ in ENVIRONMENT_MIX]

# The durable key stride cannot change in an existing training run. A smaller
# operational pick target closes earlier and pads the unused keys with tombstones.
FILL_CLOSED_EMISSIONS_PER_WINDOW = CHECKPOINT_PUBLISH_INTERVAL_WINDOWS
FILL_CLOSED_PICKS_PER_WINDOW = int(_os.environ.get(
    "RELIQUARY_FILL_CLOSED_PICKS_PER_WINDOW", str(FILL_CLOSED_EMISSIONS_PER_WINDOW),
))
if not 1 <= FILL_CLOSED_PICKS_PER_WINDOW <= FILL_CLOSED_EMISSIONS_PER_WINDOW:
    raise ValueError("fill-closed picks must fit the immutable journal key range")
FILL_CLOSED_TARGET_GROUPS_PER_ENV = int(_os.environ.get(
    "RELIQUARY_FILL_CLOSED_TARGET_GROUPS_PER_ENV", str(FILL_CLOSED_PICKS_PER_WINDOW * B_BATCH),
))
if FILL_CLOSED_TARGET_GROUPS_PER_ENV != FILL_CLOSED_PICKS_PER_WINDOW * B_BATCH:
    raise ValueError("fill-closed target must equal picks per window * B_BATCH within the journal range")
_FILL_CLOSED_TRAINABLE_GROUPS_PER_ENV = FILL_CLOSED_TARGET_GROUPS_PER_ENV

# Next RL run (service-contract/v2). Inert unless a service task is configured.
SERVICE_EXPLORATION_AUDIT_BUDGET_PER_ENV = int(_os.environ.get(
    "RELIQUARY_SERVICE_EXPLORATION_AUDIT_BUDGET_PER_ENV", str(FILL_CLOSED_TARGET_GROUPS_PER_ENV)))
SERVICE_EXPLORATION_AUDIT_PRIORITY = 5
# A hotkey still in exploration probation may hold at most this many reserved rows whose audit has not
# passed, per (window, env): it cannot squat the whole per-env cap with fake groups before its first audit.
PROBATION_PENDING_LIMIT = 4
# Graded audit sanction (R31, amended). The class of a failed audit is that of its STRONGEST failure: an
# audit that fails a statistical gate is re-proven with the statistical gates off, and any failure there
# makes it deterministic. A DETERMINISTIC forgery (proof/TOPLOC mismatch, token authenticity, forged
# termination, forced-seed hard CDF mismatch) bans for the order's ``ban_seconds`` and forfeits the window.
# A STATISTICAL-only failure (threshold checks: forced-seed agreement floors, logprob, distribution, ...)
# forfeits the window, does NOT ban, and puts the hotkey back in probation (100 % audit) until it has
# ``SERVICE_REPROBATION_PASSES`` new passed audits counted from its last failure of ANY class (a hotkey
# whose deterministic ban expired comes back in probation too). Recidivism: the ban applies when more than
# ``SERVICE_STATISTICAL_FAIL_MAX`` of the hotkey's last ``SERVICE_STATISTICAL_FAIL_WINDOW`` NON-FORCED
# (drawn at the base rate) concluded audits failed statistically; forced (probation) audits never count, so
# passing the forced re-probation audits cannot dilute the failures.
# TO RECALIBRATE at qualification from the measured honest false-reject rate of the statistical stages.
SERVICE_REPROBATION_PASSES = 20
SERVICE_STATISTICAL_FAIL_WINDOW = 20
SERVICE_STATISTICAL_FAIL_MAX = 3
# Exploration audits (decision C, R15). They run as they are drawn on a plan of their own at
# ``SERVICE_EXPLORATION_AUDIT_PRIORITY``. At most ``..._INFLIGHT`` are handed to the proof scheduler at a
# time, so the queue order (past-probation hotkeys first) is decided at the last moment; of every
# ``..._PROBATION_EVERY`` audits handed over while the window runs, one goes to a hotkey still in
# probation when one waits, so newcomers see audits every window.
SERVICE_EXPLORATION_AUDIT_INFLIGHT = 2
SERVICE_EXPLORATION_PROBATION_EVERY = 4
SERVICE_EXPLORATION_TICK_SECONDS = 1.0
# Non-training acceptances (exploration and unproven observations) one hotkey may have in one (window, env)
# batcher. Beyond it the submission is refused before its payload is retained (R26): the sybil bound on the
# memory these groups hold for the audit.
SERVICE_NON_TRAINING_PER_HOTKEY_WINDOW_ENV = 32
# Seal drain. After the window seals the validator stops admitting exploration, waits at most
# ``..._DRAW_WAIT_ROUNDS`` drand rounds for pending draws, proves EVERY queued audit of a hotkey past
# probation (at most ``..._DRAIN_SECONDS`` in all) and lets hotkeys still in probation use only the first
# ``..._DRAIN_PROBATION_SECONDS`` of that wait. Then it finalizes whatever is left as unaudited (unpaid,
# never sanctioned), so a stuck proof can delay a window by the bound and never by more.
SERVICE_EXPLORATION_DRAW_WAIT_ROUNDS = 2
SERVICE_EXPLORATION_DRAIN_SECONDS = float(_os.environ.get("RELIQUARY_SERVICE_EXPLORATION_DRAIN_SECONDS", "600"))
SERVICE_EXPLORATION_DRAIN_PROBATION_SECONDS = float(
    _os.environ.get("RELIQUARY_SERVICE_EXPLORATION_DRAIN_PROBATION_SECONDS", "120"))

# Backstop only. A window normally ends on its fill; this stops stalled
# candidate supply holding one open forever, and seals whatever is proven.
#
# 1800 was sized against a 4B policy answering in 8,192 tokens. It did not stay
# a backstop: production had to cut picks per window from the profile's 16 to 7
# to fit under it, which buys the deadline with more than half the training
# signal a window could carry. A bound that is met by shrinking the work is
# setting the cadence, which is exactly what this is not for.
#
# Six hours, because the next policy is larger on every axis at once — roughly
# twice the parameters, up to four times the token ceiling on maths, and a
# multi-turn environment whose rollouts are conversations rather than answers.
# Guessing the product of those and cutting it fine would repeat the mistake.
#
# A high value is safe here, and that is not an assumption: a window whose
# proof-admission queue drains seals immediately on the liveness path (see
# PROOF_ADMISSION_STALL_POLL_SECONDS), so this only ever extends a window where
# work is still arriving. What it costs is a genuinely stuck window sealing
# late; what it buys is never again sealing a healthy one short.
#
# It cannot move alone. The coherence check by WINDOW_TIMEOUT_SECONDS requires
# `this * 2 < that` whenever proofs are unbounded, which is how production
# runs, so 1800 against 7200 was exactly half the budget rather than a number
# someone picked. Both move together and the ratio is preserved.
FILL_CLOSED_MAX_SECONDS = float(_os.environ.get(
    "RELIQUARY_FILL_CLOSED_MAX_SECONDS", "21600"
))
if not _math.isfinite(FILL_CLOSED_MAX_SECONDS) or FILL_CLOSED_MAX_SECONDS <= 0:
    raise ValueError("RELIQUARY_FILL_CLOSED_MAX_SECONDS must be positive")

# Explicit opt-in: bounded online service may stop before trainer demand.
# Strict service has no early dispatch cutoff and uses the admission budget
# only to replace completed failures until trainer demand is met.
FILL_CLOSED_PROOF_SERVICE_MODE = _os.environ.get(
    "RELIQUARY_FILL_CLOSED_PROOF_SERVICE_MODE", "strict"
)
if FILL_CLOSED_PROOF_SERVICE_MODE not in {"strict", "bounded"}:
    raise ValueError("RELIQUARY_FILL_CLOSED_PROOF_SERVICE_MODE must be strict or bounded")
FILL_CLOSED_BOUNDED_PROOFS = FILL_CLOSED_PROOF_SERVICE_MODE == "bounded"
if FILL_CLOSED_BOUNDED_PROOFS and not FILL_CLOSED_ENABLED:
    raise ValueError("bounded proof service requires the explicit fill-closed profile")
FILL_CLOSED_PROOF_DRAIN_SECONDS = float(_os.environ.get(
    "RELIQUARY_FILL_CLOSED_PROOF_DRAIN_SECONDS", "240"
))
if (not _math.isfinite(FILL_CLOSED_PROOF_DRAIN_SECONDS)
        or FILL_CLOSED_PROOF_DRAIN_SECONDS <= 0):
    raise ValueError("RELIQUARY_FILL_CLOSED_PROOF_DRAIN_SECONDS must be positive")
FILL_CLOSED_PROOF_DISPATCH_SECONDS = FILL_CLOSED_MAX_SECONDS - (
    FILL_CLOSED_PROOF_DRAIN_SECONDS if FILL_CLOSED_BOUNDED_PROOFS else 0
)

# A fill-closed precommit must leave enough time for its advertised upload
# grace before the window's hard backstop.  Reusing the profile's 100-second
# collection value made the macro window keep running while ingress had already
# closed.  This capability-local horizon fixes that seam without widening the
# V4/V5 collection window or changing any profile contract.
FILL_CLOSED_PRECOMMIT_SECONDS = float(_os.environ.get(
    "RELIQUARY_FILL_CLOSED_PRECOMMIT_SECONDS",
    str(FILL_CLOSED_PROOF_DISPATCH_SECONDS - SUBMISSION_UPLOAD_GRACE_SECONDS),
))
if (
    not _math.isfinite(FILL_CLOSED_PRECOMMIT_SECONDS)
    or FILL_CLOSED_PRECOMMIT_SECONDS <= 0
    or FILL_CLOSED_PRECOMMIT_SECONDS + SUBMISSION_UPLOAD_GRACE_SECONDS
    > FILL_CLOSED_PROOF_DISPATCH_SECONDS
):
    raise ValueError(
        "RELIQUARY_FILL_CLOSED_PRECOMMIT_SECONDS must be positive and leave "
        "SUBMISSION_UPLOAD_GRACE_SECONDS before "
        "the proof dispatch cutoff (including the bounded proof drain margin)"
    )

# Qualification-only bound on productive admissions per environment. It is
# separate from the pick target and remains monotonic for a window.
FILL_CLOSED_ADMISSION_BUDGET_PER_ENV = int(_os.environ.get(
    "RELIQUARY_FILL_CLOSED_ADMISSION_BUDGET_PER_ENV",
    str(2 * FILL_CLOSED_TARGET_GROUPS_PER_ENV),
))
_FILL_CLOSED_MAX_ADMISSION_BUDGET_PER_ENV = (
    2 * _FILL_CLOSED_TRAINABLE_GROUPS_PER_ENV
)
if not (
    _FILL_CLOSED_TRAINABLE_GROUPS_PER_ENV
    <= FILL_CLOSED_ADMISSION_BUDGET_PER_ENV
    <= _FILL_CLOSED_MAX_ADMISSION_BUDGET_PER_ENV
):
    raise ValueError(
        "RELIQUARY_FILL_CLOSED_ADMISSION_BUDGET_PER_ENV must be between "
        "FILL_CLOSED_TARGET_GROUPS_PER_ENV and twice the full window's "
        "trainable capacity"
    )

# Grading starts include protocol-valid bodies that later prove unproductive;
# keep that anti-DoS wall distinct from the productive admission budget.  It is
# explicit here because the generic batcher constructor's legacy fallback is
# intentionally not a v6 policy.  The upper bound is finite and capability
# local, so arming fill-closed cannot silently widen the global V4/V5 ceiling.
FILL_CLOSED_GRADING_START_BUDGET_PER_ENV = int(_os.environ.get(
    "RELIQUARY_FILL_CLOSED_GRADING_START_BUDGET_PER_ENV",
    str(2 * FILL_CLOSED_ADMISSION_BUDGET_PER_ENV),
))
if not (
    FILL_CLOSED_ADMISSION_BUDGET_PER_ENV
    <= FILL_CLOSED_GRADING_START_BUDGET_PER_ENV
    <= 4 * _FILL_CLOSED_TRAINABLE_GROUPS_PER_ENV
):
    raise ValueError(
        "RELIQUARY_FILL_CLOSED_GRADING_START_BUDGET_PER_ENV must be at "
        "least the admission budget and at most four times the full "
        "window's trainable capacity"
    )

# Qualification-only pacing parameters. The first pick uses a wall-clock
# floor; subsequent picks are bounded by the durable trainer cursor and the
# configured pipeline depth.
FILL_CLOSED_FIRST_PICK_SECONDS = float(_os.environ.get(
    "RELIQUARY_FILL_CLOSED_FIRST_PICK_SECONDS", "30"
))
if (
    not _math.isfinite(FILL_CLOSED_FIRST_PICK_SECONDS)
    or FILL_CLOSED_FIRST_PICK_SECONDS < 0
):
    raise ValueError(
        "RELIQUARY_FILL_CLOSED_FIRST_PICK_SECONDS must be finite and >= 0"
    )

FILL_CLOSED_PICK_PIPELINE_DEPTH = int(_os.environ.get(
    "RELIQUARY_FILL_CLOSED_PICK_PIPELINE_DEPTH", "1"
))
if not (
    1 <= FILL_CLOSED_PICK_PIPELINE_DEPTH <= FILL_CLOSED_EMISSIONS_PER_WINDOW
):
    # Depth 0 would gate pick 1 on a batch that pick 1 itself produces --
    # a deadlock every window until the backstop. Depth past the window's
    # own emission count would put EVERY pick on the time floor, which is
    # the unpaced behaviour the amendment exists to remove.
    raise ValueError(
        "RELIQUARY_FILL_CLOSED_PICK_PIPELINE_DEPTH must be in [1, "
        f"{FILL_CLOSED_EMISSIONS_PER_WINDOW}]"
    )

# Public identifiers for the v6 ordering change. Historical schema-v1 active
# windows used rate then payload size; new windows use monotone FIFO.
LEGACY_FILL_CLOSED_SELECTION_POLICY = "throughput-payload/v1"
FILL_CLOSED_SELECTION_POLICY = "fifo-ingress/v1"

# Runtime default for CLI/Docker operators. OpenCode remains available through
# ENVIRONMENT_MIX, but code execution is opt-in until the runsc canary and
# miner rollout are coordinated.
DEFAULT_ENVIRONMENTS: str = "openmathinstruct"

# Number of micro-batches accumulated before an optimizer step. Derived
# from the mix — one micro-batch per active env. Not separately tunable
# to keep semantics simple.
GRAD_ACCUM_STEPS: int = len(ENVIRONMENT_MIX)

# Per-env weight in the GRPO loss. The step normalizes token-level *within*
# each env (each batch is one env), then recombines as Σ_e w_e·L_e. Empty =
# equal weights (renormalized over the envs present in a window) — so a
# long-completion env (code) cannot dominate a short-completion env (math) via
# raw token mass. Override to bias the mix, e.g. {"openmathinstruct": 2.0,
# "opencodeinstruct": 1.0}; unlisted envs default to 1.0.
ENV_LOSS_WEIGHTS: dict[str, float] = {}

# Sampling fixed at protocol level. Miners who use different values produce
# samples from a different distribution -> biased GRPO gradient. Keep these
# values exactly mirrored by the miner generation path and the validator's
# chosen-token probability checks.
T_PROTO = ACTIVE_PROTOCOL_PROFILE.sampling.temperature

# Top-p and top-k for sampling (fixed alongside T_PROTO).
TOP_P_PROTO = ACTIVE_PROTOCOL_PROFILE.sampling.top_p
TOP_K_PROTO = ACTIVE_PROTOCOL_PROFILE.sampling.top_k
DO_SAMPLE_PROTO = ACTIVE_PROTOCOL_PROFILE.sampling.do_sample
# Which public pick every forced token must be ("inverse_cdf" or "gumbel_max"), and
# whether the LM head's logits are fp32 on the miner's engine and the validator's
# proof forward. Both from the profile; see reliquary.environment.forced_sampling.
FORCED_DRAW = ACTIVE_PROTOCOL_PROFILE.sampling.draw
LM_HEAD_FP32 = ACTIVE_PROTOCOL_PROFILE.sampling.lm_head_fp32
# The token the policy term scores (docs/rl-async-design.md 4.7). "current": the miner's
# token. "substitution": v*, the forced pick recomputed from the trainer's own logits with
# the rollout's public uniforms, equal to the miner's token wherever they agree. On by
# default under the Gumbel draw only; RELIQUARY_TRAINING_LOSS is the guard.
TRAINING_LOSSES = ("current", "substitution")
TRAINING_LOSS = _os.environ.get("RELIQUARY_TRAINING_LOSS", "").strip().lower() or (
    "substitution" if FORCED_DRAW == "gumbel_max" else "current"
)
if TRAINING_LOSS not in TRAINING_LOSSES:
    raise ValueError(f"RELIQUARY_TRAINING_LOSS must be one of {TRAINING_LOSSES}, got {TRAINING_LOSS!r}")

# Do not add miner-only logits processors here. A presence/repetition penalty
# changes the sampling policy; unless the validator also recomputes and verifies
# the same penalized old logprobs, PPO/DAPO trains against the wrong pi_old.

# A prompt that entered the training batch is ineligible for B_BATCH for
# the next N windows (= training steps). Forces curriculum rotation so
# the policy has time to shift between reuses.
# v2.3 + OpenMathInstruct (14M prompts): bumped from 200 to 1_000_000 so
# each prompt is effectively single-use across the lifetime of any
# realistic training run (1M windows ≈ 700 days at 5 blocks × 12s). The
# 14M-prompt env supplies enough fresh material without needing reuse.
BATCH_PROMPT_COOLDOWN_WINDOWS = 1_000_000


def thinking_for_environment(environment: str) -> bool:
    """Whether this environment's prompts open a reasoning block.

    Read by both prompt renderers — the one that produces the tokens a miner
    generates from, and the one that feeds `prompt_content_sha256` — so they
    cannot disagree. A disagreement between those two is not rejected; it is
    dropped silently at seal.
    """

    profile = ACTIVE_PROTOCOL_PROFILE.environments.get(environment)
    declared = getattr(profile, "thinking", None)
    return True if declared is None else bool(declared)


def prompt_cooldown_windows_for_environment(environment: str) -> int:
    """The cooldown this environment declares, or the global default.

    The default above was sized for a 14M-prompt corpus, where a million
    windows means "single use for the life of the run". A curated corpus turns
    that into starvation rather than rotation: at eight prompts per window a
    2,285-task environment is spent in three days and then serves nothing at
    all. An environment that knows its corpus is small says so in the profile.
    """

    profile = ACTIVE_PROTOCOL_PROFILE.environments.get(environment)
    declared = getattr(profile, "prompt_cooldown_windows", None)
    if declared is None:
        return BATCH_PROMPT_COOLDOWN_WINDOWS
    return int(declared)

# Cooldown is restored at startup from a run-keyed snapshot persisted to R2
# (see CooldownMap.export_state + service._restore_cooldown), so the FULL
# cooldown survives a restart without replaying the whole
# BATCH_PROMPT_COOLDOWN_WINDOWS history. COOLDOWN_REBUILD_LOOKBACK now only
# bounds the *gap replay* — the windows recorded between the last snapshot and
# the restart — so it just needs to comfortably exceed the snapshot cadence
# (CHECKPOINT_PUBLISH_INTERVAL_WINDOWS). It is also the scan size for the
# no-snapshot fallback. The old 300 default under-covered the 1M horizon and
# let prompts beyond 300 windows back re-enter the batch (replay exploit).
COOLDOWN_REBUILD_LOOKBACK = int(
    _os.environ.get("COOLDOWN_REBUILD_LOOKBACK", "2000")
)

# Identity the cooldown snapshot is keyed by. Stable across restarts of the
# SAME training run (successive checkpoints share it); change it when starting a
# fresh training so the cooldown resets to zero — a fresh model must be allowed
# to re-see every prompt.
TRAINING_RUN_ID = (
    _os.environ.get("RELIQUARY_TRAINING_RUN_ID", "default").strip() or "default"
)

# Which task this process serves. "default" keeps the legacy archive paths, so
# the running task is untouched by the existence of any other.
try:
    TASK_IDS = parse_task_ids(_os.environ.get("RELIQUARY_TASK_ID"))
except ValueError as _exc:
    # A deployment typo, not a bug: refuse with the corpus refusals' exit code.
    import sys as _sys

    print(f"error: RELIQUARY_TASK_ID is unusable: {_exc}", file=_sys.stderr)
    raise SystemExit(4) from None
# Several ids are a corpus-only configuration: `validate` refuses any other
# mechanism among them before anything reads this single id.
TASK_ID = TASK_IDS[0]

# How often (in windows) to persist the cooldown snapshot, INDEPENDENT of the
# checkpoint-publish cadence. Publishing can stall (training starvation, HF
# publish failures) while windows keep advancing, which would let the snapshot
# fall arbitrarily far behind current_window — beyond what the gap replay
# (COOLDOWN_REBUILD_LOOKBACK) can recover, re-opening the replay exploit. A small
# fixed cadence keeps snapshot_window within this many windows of current.
COOLDOWN_SNAPSHOT_INTERVAL_WINDOWS = max(
    1, int(_os.environ.get("COOLDOWN_SNAPSHOT_INTERVAL_WINDOWS", "10"))
)

# Per-window prompt range (anti pre-curation). Each window, miner and
# validator derive the same contiguous slice of the prompt index space from
# the shared per-window randomness; once enforcement is armed only
# submissions whose prompt_idx falls in the slice are accepted. A static or
# shared bank of pre-curated prompts then lands in-range only
# ~PROMPT_RANGE_SIZE/len(env) of windows. See reliquary/shared/prompt_range.py.
PROMPT_RANGE_SIZE = int(_os.environ.get("PROMPT_RANGE_SIZE", "5000"))

# Window number from which the validator hard-enforces the prompt range.
# Below this window the slice is NOT enforced (current behavior, no rejects),
# so the upgraded miner client can ship ahead of the cutover. The default is
# a "never enforce" sentinel: set PROMPT_RANGE_ENFORCE_FROM_WINDOW=N* to the
# agreed cutover window AFTER the gated client is released and announced,
# otherwise un-upgraded miners are rejected ~every window.
PROMPT_RANGE_ENFORCE_FROM_WINDOW = int(
    _os.environ.get("PROMPT_RANGE_ENFORCE_FROM_WINDOW", str(2 ** 63 - 1))
)

# Per-rollout content dedup horizon. Independent of and strictly longer
# than the prompt cooldown: cooldown lets a prompt come back for fresh
# content, the hash set blacklists the specific (tokens) of every rollout
# already trained on. Startup rebuild is bounded for restart latency;
# operators can widen HASH_DEDUP_RETENTION_WINDOWS when they explicitly
# want a longer replay horizon and are willing to pay the R2 scan cost.
HASH_DEDUP_RETENTION_WINDOWS = int(
    _os.environ.get("HASH_DEDUP_RETENTION_WINDOWS", "300")
)

# Max submissions any single hotkey can send per window (per-env: one batcher
# per environment). Counter resets at every new window. Excess submissions are
# HTTP-rejected as RATE_LIMITED before touching the validation pipeline; a
# precommit reserves one unit and its reveal does not re-consume, so it is one
# unit per prompt either way.
#
# At exactly B_BATCH a hotkey can cover every prompt slot but has ZERO headroom:
# a single retry (dropped packet, transient reject) is the (B_BATCH+1)th and is
# rate-limited out. v4 doubles it to 2·B_BATCH for one full re-coverage of
# retry/improvement margin. Safe to widen because the EXPENSIVE seal-time GRAIL
# work is capped independently (MAX_RANKED_PROOF_ATTEMPTS = 2·B_BATCH, grading =
# MAX_PROOF_GRADING_ATTEMPTS), so this only widens cheap admission bandwidth,
# not GPU proof load. v3 stays at B_BATCH so live economics are byte-identical.
# Fill-closed windows contain multiple batches; permit one hotkey to cover
# the full window with the same 2x attempt margin. GPU/admission budgets and
# proof-failure limits remain independently enforced. Legacy quotas stay fixed.
MAX_SUBMISSIONS_PER_HOTKEY_PER_WINDOW = (
    2 * FILL_CLOSED_EMISSIONS_PER_WINDOW * B_BATCH if FILL_CLOSED_ENABLED
    else 2 * B_BATCH if PROTOCOL_VERSION >= 4 else B_BATCH
)

# A signed upload precommit grants only a bounded right to upload.  There is no
# global receipt ceiling: any global counter can be deliberately burned before
# honest bodies arrive.  Per-identity active bounds keep receipt memory finite
# while actual chunks remain subject to the existing byte caps.
MAX_PENDING_UPLOAD_PRECOMMITS_PER_HOTKEY = B_BATCH
MAX_PENDING_UPLOAD_PRECOMMITS_PER_OPERATOR = B_BATCH

# Repeated canonical prompt-binding failures identify an incompatible miner
# client before any useful grading/proof work can happen.  Three mismatches in
# a bounded rolling window arm a persistent circuit breaker for both the hotkey
# and its metagraph operator.  Once a cooldown elapses, exactly one signed
# precommit is admitted as a compatibility canary; another mismatch escalates
# the cooldown.  Only that exact canary can clear an armed identity.
#
# This is validator-local admission policy (no wire/protocol change).  Keep an
# operational kill switch so a deployment can be rolled back without an image
# rebuild if unexpected false positives are observed.
PROMPT_MISMATCH_CIRCUIT_ENABLED = _os.environ.get(
    "RELIQUARY_PROMPT_MISMATCH_CIRCUIT_ENABLED", "1"
).strip().lower() not in {"0", "false", "no", "off"}
PROMPT_MISMATCH_CIRCUIT_FAILURE_THRESHOLD = 3
PROMPT_MISMATCH_CIRCUIT_FAILURE_WINDOW_WINDOWS = 10
PROMPT_MISMATCH_CIRCUIT_COOLDOWN_WINDOWS = (10, 50, 250)

# A signed upload receipt is only a network grace token: until its exact body
# starts arriving it must neither consume productive grading capacity nor keep
# a window open past collection. Repeated receipts that never start an upload
# are tracked at the immutable metagraph-operator scope so rotating hotkeys
# cannot recreate the squatting channel.
NO_REVEAL_CIRCUIT_ENABLED = _os.environ.get(
    "RELIQUARY_NO_REVEAL_CIRCUIT_ENABLED", "1"
).strip().lower() not in {"0", "false", "no", "off"}
NO_REVEAL_CIRCUIT_FAILURE_THRESHOLD = 4
NO_REVEAL_CIRCUIT_FAILURE_WINDOW_WINDOWS = 10
NO_REVEAL_CIRCUIT_COOLDOWN_WINDOWS = (10, 50, 250)

# Adaptive auction close. off | shadow (records eligibility, changes nothing) |
# enforce. Production already runs enforce; keeping the switch provides an
# immediate rollback without introducing a staging-only activation gate. Empty
# means unset — a bare env-file line must not crash the boot.
AUCTION_EARLY_CLOSE_MODE = (
    _os.environ.get("RELIQUARY_AUCTION_EARLY_CLOSE_MODE", "").strip().lower()
    or "shadow"
)
if AUCTION_EARLY_CLOSE_MODE not in {"off", "shadow", "enforce"}:
    raise ValueError(
        "RELIQUARY_AUCTION_EARLY_CLOSE_MODE must be off, shadow or enforce"
    )

# Process-isolated auction preparation. These hard per-candidate walls make the
# accepted receipt population drainable even when submitted math or code is
# pathological. They do not control GPU proof time, which has its own budget.
MATH_ADMISSION_WALL_SECONDS = 45.0
CODE_ADMISSION_WALL_SECONDS = 20.0
# A stdio-program group (competitive code) runs one program per hidden test and rollout: up to ~250 x 16 runs, each a
# fork in a gVisor worker (~15 ms for an honest program). The async submission path adds this much wall per run to
# CODE_ADMISSION_WALL_SECONDS, up to the max: a 20 s budget for 4,000 runs made every group that was mostly right
# on a big problem overrun, and the pool replacement took the groups queued behind it down with it.
STDIO_ADMISSION_SECONDS_PER_RUN = 0.05
STDIO_ADMISSION_MAX_WALL_SECONDS = 300.0
ADMISSION_PROCESS_MAX_TASKS = 128

# Per-hotkey cap on BAD_ENVELOPE_SIGNATURE rejects per window. The
# envelope-signature gate (PR #35) deliberately does NOT bump
# ``_per_window_counts`` on bad-sig rejects so an anonymous spoofer
# cannot drain a victim's legitimate quota by spamming bogus packets
# under the victim's hotkey — that anti-DoS property is preserved.
#
# This cap closes a follow-on side-channel discovered in the wild: the
# zero-quota bad-envelope channel was being used by the LEGITIMATE
# hotkey owner to warm HTTP/1.1 keep-alive connections at zero quota
# cost (fire ~24 bogus POSTs to prime sockets, then ride the warm
# connections for the real signed POSTs and gain a ~20-30 ms RTT edge
# on the seal-trigger race against honest single-instance miners).
#
# Two defences combine in the fix:
#   1. ``Connection: close`` is set on every BAD_ENVELOPE_SIGNATURE
#      response, so the warm-up cannot happen (server tears the socket
#      down immediately; attacker pays handshake on the next packet).
#   2. This per-hotkey cap bounds bandwidth and verdict-ring noise even
#      against an attacker who doesn't care about priming — past the cap
#      the response is still BAD_ENVELOPE_SIGNATURE but the verdict is
#      no longer appended to the per-hotkey ring (which would otherwise
#      let a spoofer flood the victim's ``/verdicts/{hotkey}`` history
#      with junk that displaces legitimate entries).
#
# Crucially the per-hotkey rate-limit quota is never moved by these
# rejects, so PR #35's invariant holds end-to-end: an anonymous spoofer
# firing N bad packets against victim V's hotkey writes at most
# ``MAX_BAD_ENVELOPE_PER_HOTKEY_PER_WINDOW`` verdict-ring entries and
# burns N handshakes, but V's full legitimate quota is untouched.
#
# Cap of 2 is low because honest miners have no reason to emit multiple
# bad envelopes per window — anything beyond a single accidental signing
# bug strongly suggests intent.
MAX_BAD_ENVELOPE_PER_HOTKEY_PER_WINDOW = 2

# When True, /submit verifies ``envelope_signature`` before any per-hotkey
# rate-limit increment, and rejects unsigned / malformed / wrong-signer
# requests as BAD_ENVELOPE_SIGNATURE. This closes the trivial DoS where
# any caller can spam 8 unsigned packets claiming a victim's
# ``miner_hotkey`` and exhaust the per-window counter — locking the real
# miner out of the slot for the rest of the window. See
# ``reliquary.protocol.signatures.build_envelope_binding`` and the PR
# that introduced this flag for the full vector.
#
# Set to False ONLY for a rolling miner upgrade window: once all live
# miners are publishing envelope sigs, set to True (default). The
# False path is the pre-PR behaviour and remains DoS-exposed.

# Armed production mechanism. Math and Code use the same admission path; their
# independent resource accounting is enforced per environment.
DIFFICULTY_AUCTION_ENFORCE = _os.environ.get(
    "RELIQUARY_DIFFICULTY_AUCTION_ENFORCE", "1"
).strip().lower() not in ("0", "false", "no", "off", "")
if FILL_CLOSED_ENABLED and not DIFFICULTY_AUCTION_ENFORCE:
    raise ValueError(
        "v6 fill-closed requires RELIQUARY_DIFFICULTY_AUCTION_ENFORCE=1"
    )
DIFFICULTY_AUCTION_ENVIRONMENTS = tuple(
    ACTIVE_PROTOCOL_PROFILE.environments
)

ENFORCE_ENVELOPE_SIGNATURE = _os.environ.get(
    "RELIQUARY_ENFORCE_ENVELOPE_SIGNATURE", "1"
).strip().lower() not in ("0", "false", "no", "off", "")

# Recompute the exact root emitted by existing wire-v1 miners. The check ships
# in shadow mode because privately maintained miners may have copied or
# reimplemented the historical serializer. Once live telemetry demonstrates
# byte parity, operators can enable rejection without changing miner payloads
# or signatures.
LEGACY_MERKLE_ROOT_ENFORCE = _os.environ.get(
    "RELIQUARY_LEGACY_MERKLE_ROOT_ENFORCE", "false"
).strip().lower() in ("1", "true", "yes", "on")

# Max graded pending submissions retained per prompt per window. Once reached,
# further submissions for that prompt are rejected as PROMPT_FULL before any
# deferred GPU proof. Auction logical dedup separately permits only one claim
# per (operator, prompt), so this cap bounds distinct-operator crowding.
MAX_SUBMISSIONS_PER_PROMPT = 10

# Legacy counterfactual retained for the emergency kill-switch path. Production
# auction environments emit an armed schema through the same historical field
# name for dashboard compatibility; this computation runs only when production
# auction enforcement is disabled for an environment.
DIFFICULTY_AUCTION_SHADOW_ENABLED = _os.environ.get(
    "RELIQUARY_DIFFICULTY_AUCTION_SHADOW_ENABLED", "1"
).strip().lower() not in ("0", "false", "no", "off", "")
DIFFICULTY_AUCTION_SHADOW_ENVIRONMENTS = ("openmathinstruct",)
DIFFICULTY_AUCTION_DELTA = 1.0

# Flat auction valuation: every in-zone group ranks (and records) the same
# value, so slot selection reduces to the sigma gate plus the throughput /
# arrival tie-breaks. Removes the k=2 value peak (the Sybil duel target), the
# manufactured-zero premium (+68% at k=6 under the peaked value function), and
# the difficulty-hunting incentive: the batch k-distribution becomes the
# natural corpus-times-model distribution, DAPO-style uniform + filter.
#
# Measured on production winners (.r2_analysis/_kcost.py, windows 27410-27494,
# math): median generation cost is flat across k — 127.6k/127.6k/127.1k/
# 127.0k/126.5k tokens for k=2..6 — while value-per-token under delta=1 pays
# k=2 three times k=6 (2.55 vs 0.86 per Mtok). Same cost, 3x the pay: the
# peak is pure incentive distortion, and the trained pool sits at mode k=2
# (39% math, 65-88% code). Flat pay-per-token is ~7.87/Mtok for every k.
#
# Per-slot payment is already flat (pool / B_BATCH), so this changes which
# groups win slots, never how much a slot pays. Default off.
DIFFICULTY_AUCTION_FLAT_VALUE = _os.environ.get(
    "RELIQUARY_DIFFICULTY_AUCTION_FLAT_VALUE", "0"
).strip().lower() in ("1", "true", "yes", "on")

# Conservative valuation of truncated rollouts (closes the manufactured-zero
# hole). The auction pays more for HARD prompts (value peaks at low k), so a
# miner can inflate a prompt's value by breaking one of its own correct
# rollouts: suppressing EOS runs it to max_tokens, where it grades 0 and the
# prompt looks harder. Measured on the live value function, one manufactured
# zero at k=6 is worth +68%. GPU tests showed this is NOT reliably detectable —
# an EOS-suppressed rollout looks like honest rambling, and any detector is
# farmable (a miner retries prompts until one evades).
#
# So price it instead of policing it: a truncated rollout has no gradeable
# answer, and the validator cannot know whether it would have been correct, so
# the group is valued under the interpretation LEAST favourable to the miner
# (min over "j of the truncated were actually correct", j = 0..t). The true
# outcome is always one of those interpretations, so a manipulated group can
# never score above its honest value — verified exhaustively over every
# (k, truncated-correct, truncated-wrong) combination: 0 profitable cases.
# Cost: an honestly-rambling group is also valued down, worst at high k (easy
# prompts, already near-worthless) and mildest at low k (−7% at k=2), which is
# where the auction competition actually happens. It also lets
# MAX_TRUNCATED_PER_SUBMISSION be relaxed: groups that are rejected outright
# today (earning zero) become admissible and earn a conservative value instead.
# Auction/emission only — training keeps the real reward vector.
# Declared in code, not by environment: this decides HOW MUCH a submission is
# worth, and a miner cannot read the validator's environment. An env-only
# scoring rule is invisible to the people it prices — and it silently reverts on
# a clean redeploy (see DRAND_ROUND_BACKWARD_TOLERANCE, which rejected honest
# miners for exactly that reason). Turning this on is a one-line PR: reviewable,
# versioned, announced.
CONSERVATIVE_TRUNCATION_VALUE = False
# V3 uses the exact reward lattice and includes sigma eligibility in the
# minimization. The older endpoint-only scorer remains available solely for
# historical replay tests and must never be activated as the v3 defense.
ROBUST_TRUNCATION_UTILITY_ENABLED = PROTOCOL_VERSION >= 3
# The live proof budget currently caps each environment at 96 grading attempts.
# Keep an independent ceiling so a future admission change cannot turn passive
# telemetry into unbounded seal-time CPU or archive growth.
DIFFICULTY_AUCTION_SHADOW_MAX_CANDIDATES = int(
    _os.environ.get("RELIQUARY_DIFFICULTY_AUCTION_SHADOW_MAX_CANDIDATES", "96")
)
DIFFICULTY_AUCTION_SHADOW_MAX_SLOTS_PER_OPERATOR = int(
    _os.environ.get(
        "RELIQUARY_DIFFICULTY_AUCTION_SHADOW_MAX_SLOTS_PER_OPERATOR", "2"
    )
)
if DIFFICULTY_AUCTION_SHADOW_MAX_SLOTS_PER_OPERATOR <= 0:
    raise ValueError(
        "RELIQUARY_DIFFICULTY_AUCTION_SHADOW_MAX_SLOTS_PER_OPERATOR "
        "must be positive"
    )

# How many drand-quicknet rounds backward of the validator's current round
# the batcher accepts on the ``drand_round`` field. Default = 0: strict
# equality. The miner must attach the drand round currently in progress
# at HTTP arrival.
#
# Why zero is safe now
# --------------------
# The two reasons the tolerance was widened in earlier iterations are
# both eliminated by the v2.3 fixes on this branch:
#
#   * Worker-side dequeue lag (PR #31 → tol=10). The seal/drand re-check
#     used to run on the worker, minutes after arrival under GRAIL queue
#     backpressure. Removed by the arrival-time refactor — drand is now
#     checked only once at HTTP arrival, against the middleware-stamped
#     ``t_arrival``.
#   * RTT boundary crossing (commit 8b7f483 → tol=1). A miner firing at
#     t=2.99 s of round R would land at the validator at t=3.00 s of
#     R+1. Well-behaved miners are expected to apply a small boundary-
#     safety margin client-side and sleep past the boundary if their
#     corrected clock is within a few hundred ms of one. With both
#     sides NTP-synced and the miner respecting the safety window, no
#     honest submission should land in the wrong drand round.
#
# Submitted drand no longer participates in auction rank, but accepting an old
# round still weakens the signed freshness contract and makes replay analysis
# ambiguous. Keep this at zero. Cross-continent body upload is handled by the
# signed precommit/reveal grace, whose drand observation is fixed when the small
# precommit reaches the validator; widening this tolerance is not the transport
# fix.
# Tests pin specific values explicitly via
# ``GrpoWindowBatcher(drand_round_backward_tolerance=...)``.
#
# Forward direction is also zero (FUTURE_ROUND is unrecoverable: a miner
# that attaches round R+1 hasn't seen σ_{R+1} yet, so they're cheating).
DRAND_ROUND_BACKWARD_TOLERANCE = int(
    _os.environ.get("DRAND_ROUND_BACKWARD_TOLERANCE", "0")
)

# Bootstrap phase: first BOOTSTRAP_WINDOWS of a new subnet/checkpoint use
# relaxed thresholds to keep the batch filling while miner pop + env
# coverage are thin.
BOOTSTRAP_WINDOWS = 100

# First on-chain block at which this subnet deployed v2. Used to
# determine bootstrap eligibility. Set at the coordinated cutover.
SUBNET_START_BLOCK = 0

# ────────────────  v2.1 BATCH-DRIVEN WINDOWS  ────────────────

# Safety-net timeout: a window auto-seals after this many seconds even
# if fewer than B valid submissions have landed. The unused slots burn.
# Set generously — this is a backstop, not the cadence.
#
# Raised with FILL_CLOSED_MAX_SECONDS rather than on its own merits: the two
# are bound by the coherence check below, which in the unbounded proof mode
# production runs requires `backstop * 2 < this`. The backstop is the number
# with a reason; this one is three times it, so the invariant holds with room
# rather than exactly.
#
# This is also the binding one operationally. The backstop reads an environment
# variable, so it can be tuned on a running fleet; this is a literal, so a
# backstop above half of it cannot start at all. Leaving it low is what made
# 1800 unraisable without a deploy.
WINDOW_TIMEOUT_SECONDS = 64800
if FILL_CLOSED_ENABLED and (
    FILL_CLOSED_MAX_SECONDS * (1 if FILL_CLOSED_BOUNDED_PROOFS else 2)
    >= WINDOW_TIMEOUT_SECONDS
):
    raise ValueError("fill proof deadline must finish before the service window timeout")


# Local directory for staged checkpoint files before R2 upload.
CHECKPOINT_STAGING_DIR_DEFAULT = "reliquary/state/checkpoints"

# ────────────────  SCORING  ────────────────

# EMA smoothing factor for miner score. 2/(N+1) with N=72 (the EMA history depth).
# gives a ~25-window half-life — a miner that stops contributing loses
# half their score in ~25 windows.
EMA_ALPHA = 2.0 / (72 + 1)  # ≈ 0.0274

# A hotkey below this share of the miner total is ramped down and what it loses
# is shared out among the miners above it: the floor decides who is paid, never
# how much burns. Off by default: a floor cuts small GPUs out of emissions
# entirely. A task can still declare its own.
_MIN_INCENTIVE_SHARE_RAW = _os.environ.get("RELIQUARY_MIN_INCENTIVE_SHARE", "0.0")
try:
    MIN_INCENTIVE_SHARE = float(_MIN_INCENTIVE_SHARE_RAW)
except ValueError as _exc:
    raise ValueError(
        f"RELIQUARY_MIN_INCENTIVE_SHARE={_MIN_INCENTIVE_SHARE_RAW!r} is not a number"
    ) from _exc
if not 0.0 <= MIN_INCENTIVE_SHARE < 1.0 or MIN_INCENTIVE_SHARE != MIN_INCENTIVE_SHARE:
    raise ValueError("RELIQUARY_MIN_INCENTIVE_SHARE must be in [0.0, 1.0)")

# Below this share, a hotkey is paid nothing at all; between here and
# MIN_INCENTIVE_SHARE it is paid a linearly ramping fraction of its share
# rather than falling off a cliff at the floor. A 2%-or-nothing cliff gives an
# infinite marginal return to crossing it, which pays miners to merge
# hotkeys — concentration is exactly what a floor meant to protect against
# should not reward. `start == MIN_INCENTIVE_SHARE` degenerates to today's
# cliff exactly.
_MIN_INCENTIVE_RAMP_START_RAW = _os.environ.get(
    "RELIQUARY_MIN_INCENTIVE_RAMP_START", "0.0"
)
try:
    MIN_INCENTIVE_RAMP_START = float(_MIN_INCENTIVE_RAMP_START_RAW)
except ValueError as _exc:
    raise ValueError(
        f"RELIQUARY_MIN_INCENTIVE_RAMP_START={_MIN_INCENTIVE_RAMP_START_RAW!r} "
        "is not a number"
    ) from _exc
if (
    not 0.0 <= MIN_INCENTIVE_RAMP_START <= MIN_INCENTIVE_SHARE
    or MIN_INCENTIVE_RAMP_START != MIN_INCENTIVE_RAMP_START
):
    raise ValueError(
        "RELIQUARY_MIN_INCENTIVE_RAMP_START="
        f"{MIN_INCENTIVE_RAMP_START} must be between 0.0 and "
        f"MIN_INCENTIVE_SHARE={MIN_INCENTIVE_SHARE}"
    )

# Whether each window's pool follows the discovered emission price. Armed by
# default; "0" is the kill switch, and the price is then only published.
EMISSION_PRICE_ARMED = _os.environ.get(
    "RELIQUARY_EMISSION_PRICE_ARMED", "1"
).strip().lower() in ("1", "true", "yes", "on")

# ────────────────  GRPO TRAINING (v2.1)  ────────────────

# Learning rate for AdamW. RL fine-tuning on pretrained LLMs is sensitive;
# too high = collapse. Empirical drift measurement (scripts/measure_sketch_drift.py)
# showed 5e-7 produced a sketch delta of ~600 (≈10 % of the 6000 sketch
# tolerance) over 50 training steps — effectively indistinguishable from the
# base model, which also means stale-model cheaters pass GRAIL. Matched
# DAPO / R1-Zero-scale literature (1e-6 to 5e-6) by bumping to 5e-6. The 9B async launch (protocol 10) runs 2e-6
# (decision N, user 2026-10-17): 5e-6 learns faster but widens the honest drift of lagged miners.
_PROFILE_LEARNING_RATE = "2e-6" if PROTOCOL_VERSION >= 10 else "1e-6" if PROTOCOL_VERSION >= 3 else "5e-6"
LEARNING_RATE = float(
    _os.environ.get("RELIQUARY_LEARNING_RATE", _PROFILE_LEARNING_RATE)
)
if not _math.isfinite(LEARNING_RATE) or not 0.0 < LEARNING_RATE <= 1e-3:
    raise ValueError(
        "RELIQUARY_LEARNING_RATE must be finite and within (0, 1e-3]"
    )

# PPO clip range. Standard in GRPO/RLHF literature.
# PPO clip band, decoupled per DAPO §3.1 (Clip-Higher). The UPPER clip is what
# bounds how fast a low-probability token can grow: at a symmetric 0.2, a token
# at p=0.01 can reach at most 0.012 while one at p=0.9 reaches 1.08, so
# exploitation tokens grow freely and exploration tokens cannot. Raising only
# eps_high reopens exploration without loosening the downside.
#
# These read as true ratio bounds only from v4 on, because v4 sampling makes
# warp() the identity so the trainer's ratio lives in the space the samples came
# from. Pre-v4 the two spaces differ by a token-dependent factor, so the band is
# left symmetric there rather than nominally "tuned" against a moving target.
# Optimizer precision. A 1e-6 step is under half a bf16 ulp once |w| >= 5.1e-4,
# so stepping bf16 weights in place drops it whatever the moments' precision:
# on the v1 trainer 0.01% of those weights moved over 112 checkpoints. v9 steps
# fp32 master weights instead, against which 8-bit moments track fp32 AdamW
# (cosine 1.000 on Teutonic-I tensors). Earlier profiles keep their dynamics;
# both knobs are env-overridable.
OPTIMIZER_MASTER_WEIGHTS = (
    _os.environ.get(
        "RELIQUARY_OPTIMIZER_MASTER_WEIGHTS",
        "1" if PROTOCOL_VERSION >= 9 else "0",
    )
    not in ("0", "false", "False")
)
OPTIMIZER_STATE_8BIT = (
    _os.environ.get(
        "RELIQUARY_OPTIMIZER_STATE_8BIT",
        "0" if 4 <= PROTOCOL_VERSION < 9 else "1",
    )
    not in ("0", "false", "False")
)

# Which engine the miner generates single-turn rollouts on. transformers is the
# reference; "vllm" runs the same forced draw through a vLLM logits processor,
# measured level on seed agreement (0.964-0.980 per group against 0.970-0.974)
# and worth ~12x the throughput, since a transformers decode step costs ~31 ms
# whatever the batch. The proof always stays on the transformers copy.
MINER_GENERATION_BACKEND = _os.environ.get(
    "RELIQUARY_MINER_GENERATION_BACKEND", "transformers"
).strip().lower()
if MINER_GENERATION_BACKEND not in ("transformers", "vllm"):
    raise ValueError(
        "RELIQUARY_MINER_GENERATION_BACKEND must be 'transformers' or 'vllm'"
    )
# Concurrent rollouts the vLLM engine keeps in flight. 256 measured 6,050 tok/s
# on an H200; the ceiling is the KV cache, which vLLM pages.
MINER_VLLM_MAX_NUM_SEQS = int(
    _os.environ.get("RELIQUARY_MINER_VLLM_MAX_NUM_SEQS", "256")
)


PPO_CLIP_EPSILON_LOW = 0.2
PPO_CLIP_EPSILON_HIGH = 0.28 if PROTOCOL_VERSION >= 4 else 0.2

# Dual clip (verl's clip_ratio_c, set to 10.0 in the DAPO reference script):
# with a negative advantage min(r·A, clip·A) follows r·A unbounded, so one
# exploding-ratio token can dominate a step; floor the surrogate at c·A.
# inf pre-v4 keeps live training byte-identical.
PPO_DUAL_CLIP_C = 10.0 if PROTOCOL_VERSION >= 4 else float("inf")

# Optional pre-step trust-region circuit breaker. A value of 1.0 is the
# compatibility default and cannot trigger because the observed fraction is at
# most 1. Recovery runs can set a lower calibrated ceiling so an unpublished
# policy that has drifted too far from the serving behavior policy is never
# stepped or published.
# v4 arms it at 0.5: a coarse backstop for the 16-window pi_old interval with
# KL off — only catastrophic drift trips it, and a trip triggers the adaptive
# early publication (fresh pi_old), not a livelock. Tighten from telemetry.
PPO_RATIO_OUTSIDE_CLIP_SKIP_THRESHOLD = float(_os.environ.get(
    "RELIQUARY_PPO_RATIO_OUTSIDE_CLIP_SKIP_THRESHOLD",
    "0.5" if PROTOCOL_VERSION >= 4 else "1.0",
))
if (
    not _math.isfinite(PPO_RATIO_OUTSIDE_CLIP_SKIP_THRESHOLD)
    or not 0.0 < PPO_RATIO_OUTSIDE_CLIP_SKIP_THRESHOLD <= 1.0
):
    raise ValueError(
        "RELIQUARY_PPO_RATIO_OUTSIDE_CLIP_SKIP_THRESHOLD must be finite "
        "and within (0, 1]"
    )

# KL penalty weight. The correct value depends on the reference lifecycle:
# DeepSeekMath reports 0.04, while DAPO removes the reference KL term entirely.
# Neither choice transfers mechanically to this smaller mixed-domain online
# run. Keep the current value as the compatibility default, but make it
# operator-configurable so fixed-reference recovery can be calibrated without
# another code release.
# v4 follows DAPO §2.3 and removes the KL term outright: over a long-CoT run the
# policy diverges from the initial model anyway, so the restriction buys nothing
# while costing the exploration Clip-Higher exists to protect. β=0 leaves the
# circuit breakers as the collapse guard; the calibrated fallback is a PINNED
# KL_BASE_MODEL (the run's own ck0) plus an explicit β, never the rolling
# reference, which anchors nothing beyond ~4 windows.
_PROFILE_KL_BETA = (
    "0.0" if PROTOCOL_VERSION >= 4
    else "0.01" if PROTOCOL_VERSION >= 3
    else "0.04"
)
KL_BETA = float(_os.environ.get("RELIQUARY_KL_BETA", _PROFILE_KL_BETA))
if not 0.0 <= KL_BETA <= 1.0:
    raise ValueError("RELIQUARY_KL_BETA must be finite and within [0, 1]")
KL_BETA_EXPLICIT = "RELIQUARY_KL_BETA" in _os.environ

# Optional fixed KL reference checkpoint. This should normally be the run's ck0
# policy, not an unrelated raw pretrained model. Fixed mode is an explicit
# reproducibility contract: the value must be "repo@<full HF commit SHA>".
# Empty keeps the legacy rolling last-published verify_model reference.
KL_BASE_MODEL = _os.environ.get("RELIQUARY_KL_BASE_MODEL", "").strip()

# Max gradient norm before step — standard RL stability guard.
GRAD_CLIP_NORM = 1.0

# Reject a pathological update direction before optimizer.step(). Gradient
# clipping caps magnitude, but a 10k-scale pre-clip gradient can still move the
# model in a corrupted direction. The default is far above the observed healthy
# band (~1-8) while catching the 2026-07-16 production spike (10,432).
GRAD_NORM_SKIP_THRESHOLD = float(
    _os.environ.get("RELIQUARY_GRAD_NORM_SKIP_THRESHOLD", "100.0")
)
if (
    not _math.isfinite(GRAD_NORM_SKIP_THRESHOLD)
    or GRAD_NORM_SKIP_THRESHOLD <= 0.0
):
    raise ValueError(
        "RELIQUARY_GRAD_NORM_SKIP_THRESHOLD must be finite and positive"
    )

# PPO's old policy is the published checkpoint miners generated against. When
# enabled, recompute those log-probabilities with verify_model rather than
# trusting the miner-provided vector. A fixed KL anchor remains a separate model.
#
# Default ON: with the rolling KL reference, ref_model IS verify_model and the
# trainer aliases the forward (behavior_lp = ref_lp), so the exact pi_old costs
# zero extra forwards — while removing miner-fidelity noise (quantization,
# kernels, hardware) from the PPO ratio and activating the pi_old_claim_*
# telemetry that separates that noise from genuine checkpoint staleness.
RECOMPUTE_PI_OLD_FROM_VERIFY = _os.environ.get(
    "RELIQUARY_RECOMPUTE_PI_OLD_FROM_VERIFY", "true"
).strip().lower() in ("1", "true", "yes", "on")

# Reuse the seal-time verify-pass logprobs as pi_old instead of re-running the
# behavior forward in train_step. The verifier already computes, on the SAME
# frozen verify_model and the same tokens, the raw (T=1) log-softmax of every
# completion token during GRAIL proofs; recomputing it at train time is a
# second identical no-grad forward. Definitionally equal to the behavior
# forward for any profile (both are raw log-softmax of verify_model); the only
# delta is bf16 batch-shape noise (~1e-2 logprob), far inside the clip band.
# Rollouts lacking attached verify logprobs fall back to the behavior forward
# (never to miner-claimed values). Kill-switch, no redeploy: set to 0.
PI_OLD_FROM_VERIFY_LOGPROBS = _os.environ.get(
    "RELIQUARY_PI_OLD_FROM_VERIFY_LOGPROBS", "true"
).strip().lower() in ("1", "true", "yes", "on")

# Pipelined window collection. When on, the next
# window's collection opens BEFORE the previous window's GPU half (proofs +
# train) runs, hiding the collection deadline entirely under GPU work:
# cycle -> max(GPU, collection) ~= P+T. Nothing is proven before its own
# deadline, the GPU stays strictly serial, and the verify-model swap at
# publish is deferred until the last window generated under the old
# checkpoint has been proven. Default OFF: flipped per-deploy in the compose
# overlay after a soak of the serial path on the same image.
PIPELINED_WINDOWS = _os.environ.get(
    "RELIQUARY_PIPELINED_WINDOWS", "0"
).strip().lower() in ("1", "true", "yes", "on")

# Detached-trainer plumbing (spec 2026-08-21-detached-trainer-r2).
# WRITE_TRAINING_PAYLOADS turns on the per-window R2 training payload
# (and tombstone) writer; it is independent from the trainer cutover so
# a shadow trainer can consume live payloads while in-process training
# still runs. DETACHED_TRAINER removes the in-process train/publish and
# swaps checkpoints from the trainer's R2 candidate manifest instead.
WRITE_TRAINING_PAYLOADS = _os.environ.get(
    "RELIQUARY_WRITE_TRAINING_PAYLOADS", "0"
).strip().lower() in ("1", "true", "yes", "on")
DETACHED_TRAINER = _os.environ.get(
    "RELIQUARY_DETACHED_TRAINER", "0"
).strip().lower() in ("1", "true", "yes", "on")

# Memoize transformers' flash-attention unpad metadata per attention mask.
# The stock helper runs once per decoder layer per pass on the SAME mask
# tensor and contains torch.nonzero — an implicit host<->device sync — so one
# train_step pays on the order of a thousand pipeline stalls for identical
# results (py-spy 2026-08-20: 12% self time; the live A/B is authoritative).
# Bit-identical memoization. Kill-switch read at import: flipping it
# requires a validator restart.
UNPAD_SYNC_CACHE = _os.environ.get(
    "RELIQUARY_UNPAD_SYNC_CACHE", "1"
).strip().lower() in ("1", "true", "yes", "on")

# Optional persistent canary ceiling. When non-zero, a validator whose current
# published checkpoint is already at or above this number keeps serving and
# accumulating but performs no further optimizer steps. Unlike an in-process
# step counter, this remains effective after a watchdog restart because the
# checkpoint number is bootstrapped from Hugging Face.
TRAIN_UNTIL_CHECKPOINT_N = int(
    _os.environ.get("RELIQUARY_TRAIN_UNTIL_CHECKPOINT_N", "0")
)
if TRAIN_UNTIL_CHECKPOINT_N < 0:
    raise ValueError("RELIQUARY_TRAIN_UNTIL_CHECKPOINT_N must be non-negative")

# train_step micro-batching: cap on padded tokens (n_seqs × longest_seq) per
# forward/backward. Short rollouts pack together; a rollout longer than this
# runs alone (= the legacy one-at-a-time path), so peak memory never exceeds a
# single sequence of this length. Sized at the protocol completion cap.
MICROBATCH_MAX_PADDED_TOKENS = 32768

# Linear LR warmup for the first N training steps (= N windows sealed).
# After it the schedule is FLAT, per DAPO §4.1 (AdamW, constant LR + linear
# warmup). The 10k-window cosine that used to follow reached factor 0.49 in
# 5.5 days at the live cadence — a run decaying to a halt nobody had chosen.
# Protocol 10 (async, one step per checkpoint on ~8k rollouts): 8 steps (decision N).
LR_WARMUP_WINDOWS = int(_os.environ.get("RELIQUARY_LR_WARMUP_STEPS", "8" if PROTOCOL_VERSION >= 10 else "10"))
if LR_WARMUP_WINDOWS < 1:
    raise ValueError("RELIQUARY_LR_WARMUP_STEPS must be at least 1")
# AdamW's second-moment decay (every optimizer the trainer builds). A run of a few hundred steps may want 0.99.
ADAM_BETA2 = float(_os.environ.get("RELIQUARY_ADAM_BETA2", "0.999"))
if not _math.isfinite(ADAM_BETA2) or not 0.0 < ADAM_BETA2 < 1.0:
    raise ValueError("RELIQUARY_ADAM_BETA2 must be in (0, 1)")

# Short LR re-ramp applied after a process restart WITHIN the same training
# run: the schedule position is reconstructed from the published checkpoint
# count (so the full warmup no longer replays on every restart), but Adam
# moments are not persisted — this many windows of ramp lets them re-estimate
# before full LR. A NEW run (fresh repo, or a checkpoint published under a
# different RELIQUARY_TRAINING_RUN_ID) still gets the full warmup.
LR_RESTART_REWARMUP_WINDOWS = int(
    _os.environ.get("RELIQUARY_LR_RESTART_REWARMUP_WINDOWS", "2")
)
if LR_RESTART_REWARMUP_WINDOWS < 0:
    raise ValueError("RELIQUARY_LR_RESTART_REWARMUP_WINDOWS must be >= 0")

# Default base model (HF repo id). Served as the reference for KL and the
# cold-start checkpoint.
DEFAULT_BASE_MODEL = PROTOCOL_MODEL_ID
DEFAULT_BASE_MODEL_REVISION = PROTOCOL_MODEL_REVISION

# ────────────────  WANDB TELEMETRY (opt-in, validator-only)  ────────────────

# Wandb project name used by validator-side telemetry. Operators can
# override with the WANDB_PROJECT env var.
WANDB_PROJECT = "reliquary-validator"

# Bumping this constant (or setting RELIQUARY_WANDB_VERSION) starts a
# fresh wandb run. Same value across restarts → wandb resumes the
# existing run (resume="allow").
WANDB_TRAINING_VERSION = _os.environ.get("RELIQUARY_WANDB_VERSION", "v1")

# ────────────────  BEHAVIOURAL VALIDATORS  ────────────────
# Thresholds calibrated in the original grail repo against ~430k honest
# cross-GPU / cross-attn / cross-batch trials with 0 % false-positive
# rate. Do not re-tune without the same empirical setup.

# Minimum probability the model must have assigned to EOS at the position
# that produced it. Below this threshold, the rollout is presumed to be
# artificially truncated (a miner truncating mid-reasoning to lock in a
# favourable partial output). Upstream grail uses 0.02; we lowered to 0.01
# after Qwen-family + T_PROTO=0.9 prod logs showed honest EOS clustering just
# below 0.02. Mid-reasoning forgery still fails (p_stop typically < 0.001).
# v4 (full-support T=1.0) values below were calibrated on H100 2026-08-12:
# 40 honest Qwen3-4B-Base rollouts, real OMI prompts, 16384 cap, generation
# through the miner's forced-seed path and verification through this repo's
# validator functions, same box (a LOWER bound on cross-stack drift).
MIN_EOS_PROBABILITY = 0.001 if PROTOCOL_VERSION >= 4 else 0.01

# LogprobValidator: max allowed median importance-sampling deviation
# across K=CHALLENGE_K positions. dev_i = exp(|model_lp - miner_lp|) - 1.
# Reverted to GRAIL upstream's 0.10 (calibrated at 0% FP, ~50% headroom
# over the worst honest case). The previous 0.01 was tightened against
# same-stack miners observed at ~0.00013 median dev, but cross-stack
# honest drift (transformers 4.x miner ↔ 5.x validator) sits around
# 0.03-0.04 and was getting falsely rejected. 0.10 still flags clearly
# stale or forged checkpoints (cheater drift grows quickly past 0.10),
# while making the network functional for the majority of honest setups.
LOGPROB_IS_EPS = 0.10

# DistributionValidator: chosen-token probability thresholds. A "chosen
# token" is the token the miner sampled at step t; its probability under
# the validator's model (at the protocol temperature) is
# p_t = softmax(logits_{t-1} / T)[token_t].
SAMPLING_MIN_STEPS = 30         # completion must be at least this long
SAMPLING_LOW_P = 0.10           # prob <= this → "low" chosen token
SAMPLING_HIGH_P = 0.90           # prob >= this → "high" chosen token
# v4: honest full-support sampling legitimately visits the tail, so both
# floors drop to sit under the calibrated honest minima (median 0.121,
# q10 0.00064) while staying far above forged-token mass (~1/vocab ≈ 7e-6).
SAMPLING_MEDIAN_LOW_MAX = (
    0.05 if PROTOCOL_VERSION >= 4 else 0.30
)                               # median chosen prob must be above
SAMPLING_LOW_Q10_MAX = (
    0.0002 if PROTOCOL_VERSION >= 4 else 0.025
)                               # 10th-percentile must be above

# OpenMath final-answer tamper guard. The reward parser keys off the last
# \boxed{...} content; swapping a few tokens there flips the reward without
# moving median/q10. Tampered tokens land at p ≈ 1/vocab (~10⁻⁵ or lower)
# under the validator's forward; honest low-confidence answer tokens stay
# above ~10⁻³. Threshold sits in the gap.
BOXED_ANSWER_MIN_PROB = 0.001

# Token authenticity: a completion token whose chosen probability collapses
# below this while the model's argmax sits at >= TOKEN_AUTH_ARGMAX_CONF was not
# sampled — it was injected. Calibrated on 550k honest vLLM->HF tokens (floor
# 3.5e-7); measured injections <= 1e-13.
TOKEN_AUTH_THRESHOLD = 1e-8
TOKEN_AUTH_ARGMAX_CONF = 0.99
# Shadow mode: compute + log the check without rejecting. Flip to True once prod
# shadow logs confirm zero false positives.
TOKEN_AUTH_ENFORCE = True

# All-token argmax-gated authenticity gate: a chosen completion token below this
# threshold while the model's argmax is >= the confidence bound is flagged.
# v5 samples the full distribution via a public inverse CDF, so a low-probability
# token can be the legal seed-selected token. Keep telemetry, but do not reject
# on this signal alone.
ALL_TOKEN_AUTH_SHADOW_THRESHOLD = 1e-5
ALL_TOKEN_AUTH_SHADOW_ARGMAX_CONF = TOKEN_AUTH_ARGMAX_CONF
# Fill-closed keeps V5's full-support sampler: a legal tail draw is still
# telemetry, not proof of tampering. Other V6 development profiles are separate.
ALL_TOKEN_AUTH_ENFORCE = PROTOCOL_VERSION != 5 and not FILL_CLOSED_ENABLED

# OpenCode semantic-token authenticity shadow gate. Generic token auth catches
# near-impossible injections, and numeric auth catches many literal edits, but
# plausible code edits can live at probabilities far above 1e-10. In shadow
# mode, flag low-probability tokens that fall inside AST-sensitive code spans
# (operators, boolean/keyword values, return/index/literal regions). Keep this
# disabled until honest OpenCode calibration proves an acceptable false-positive
# rate.
CODE_SEMANTIC_AUTH_THRESHOLD = 0.001
CODE_SEMANTIC_AUTH_ARGMAX_CONF = TOKEN_AUTH_ARGMAX_CONF
CODE_SEMANTIC_AUTH_ENFORCE = False

# ──────────────── FORCED-SEED SAMPLING ────────────────
# Domain separation for the per-position public uniform u_{i,t}.
FORCED_SEED_DOMAIN = f"reliquary-forced-seed-v{PROTOCOL_VERSION}"
# A position counts toward the seed-consistency check only if its warped max
# probability is below this (i.e. the forced draw actually chooses the token).
FORCED_SEED_STOCHASTIC_MAXPROB = 0.99
# Reject a group whose stochastic-position match rate is below this floor.
# Keep the wire-v1 acceptance floor unchanged during the telemetry-only
# rollout. Live 2026-07-14 data supports a future 0.90 candidate, but changing
# acceptance policy belongs to the announced miner/protocol cutover after the
# exact-CDF shadow gate has been calibrated across implementations.
# Group-aggregate floor: _forced_seed_verdict sums (n_stoch, n_match) over ALL
# rollouts of a prompt, so this gates the GROUP mean — ~0.95 for honest miners
# at every sampling envelope (measured: v4 short groups 0.948-0.981, the 16k
# aggregate 0.9495, v3 unchanged) while a pregenerated group scores 0.59-0.67
# (H100 red-team 2026-08-12). 0.80 sits mid-gap, ~13pt margin on both sides.
# It never needed a v4 value: only the per-ROLLOUT floor below had to drop for
# v4's tail-heavy single-rollout drift. The 08-12 calibration briefly set this
# to 0.70, which left only 3pt over pregeneration — reverted.
FORCED_SEED_CONSISTENCY_FLOOR = 0.80
# Below this many stochastic positions in a group, the gate abstains (accepts)
# rather than risk a false reject on thin signal.
FORCED_SEED_MIN_STOCH_POSITIONS = 30
# Per-rollout hardening: the group-average floor dilutes a partial swap (7
# honest rollouts at ~0.96 + 1 curated at ~0.60 still passes the group floor).
# Reject a
# group if ANY single rollout with enough stochastic positions falls below this
# per-rollout floor. Set lower than the group floor to absorb the higher
# single-rollout variance (empirical single-rollout: honest 0.94-1.0, non-forced
# 0.52-0.65); shadow-only until calibrated on the live floor.
# Per-rollout floor: catches a partial swap hidden in a single rollout that the
# group mean would dilute. v4 lowers it because full-support single-rollout
# honest match bottoms at 0.78 (16k, same-box) against v3's tighter envelope;
# 0.70 stays 8pt under that while still catching a 10%-swapped rollout (0.59-
# 0.66 measured, 08-12). Reconfirm against cross-stack drift during shadow.
FORCED_SEED_ROLLOUT_FLOOR = 0.70 if PROTOCOL_VERSION >= 4 else 0.75
# A single rollout is judged only if it carries at least this many stochastic
# positions; below it the per-rollout check abstains (never false-reject a
# short / peaked honest rollout).
FORCED_SEED_ROLLOUT_MIN_STOCH = 20
# Candidate tolerance for exact per-position CDF interval verification.
# A mismatch farther than this from the submitted token's validator-computed
# interval is a hard mismatch rather than numerical boundary ambiguity. The
# exact gate ships in telemetry mode until live incremental-vs-teacher-forced
# distance data establishes a consensus-safe epsilon.
FORCED_SEED_CDF_BOUNDARY_EPSILON = 0.002
# The same tolerance for the gumbel_max draw, in its miss units: the relative score
# shortfall 1 - exp(-(s_win - s_token)) of logit + G (forced_sampling). A candidate
# for the same telemetry-first rollout as the CDF one; FORCED_SEED_CDF_ENFORCE arms both.
FORCED_SEED_GUMBEL_BOUNDARY_EPSILON = 0.05
# Async RL (rl-async-design.md §4.4, §4.6): the per-rollout match floor on stochastic positions under the Gumbel
# draw, against the latest checkpoint. One value for the trainer's verification, the audit and the pay ledger.
# 0.90: trainer-vs-vLLM bf16 noise leaves a few honest rollouts just under 0.95 even at lag 0, and the gap tests
# already judge each mismatch. PLACEHOLDER, to confirm on the 9B.
RL_ROLLOUT_MATCH_FLOOR = 0.90
# The pooled match floor a group must reach (trainer and audit alike), on 16 rollouts (honest pool 0.986).
# PLACEHOLDER, as above.
RL_GROUP_MATCH_FLOOR = 0.90
# An audited rollout that follows the draw (match >= the floor) yet carries more than this many hard mismatches at
# near-deterministic positions (max p >= FORCED_SEED_STOCHASTIC_MAXPROB, Gumbel shortfall beyond the boundary
# epsilon) was edited after the draw: deterministic forgery. PLACEHOLDER: calibrate on honest lag-2 rollouts.
RL_AUDIT_FORGERY_MISMATCH_TOLERANCE = 1
# That allowance is per this many near-deterministic positions of the rollout (rounded up, at least one block):
# bf16 noise leaves a rare honest hard mismatch, so a long rollout gets proportionally more. PLACEHOLDER.
RL_AUDIT_FORGERY_MISMATCH_POSITIONS = 4096
# An audit runs against the latest checkpoint; one queued longer than this many checkpoints after its lease's is
# dropped unjudged (inconclusive: unpaid, no probation effect) instead of judged on drifted weights. PLACEHOLDER.
RL_AUDIT_MAX_LAG = 4
# A rollout whose match falls this far under the rollout floor is no honest noise (honest single rollouts bottom
# around 0.8): its whole group is rejected (trainer) or fails (audit) as statistical evidence, so a forged rollout
# (e.g. one [EOS] that moves a 16/16 group into the zone) cannot ride on 15 honest ones. PLACEHOLDER.
RL_FORGERY_MATCH_FLOOR = 0.5
# Gumbel gap of a mismatched token: the best score minus the miner's token's score (s = logit + G). Honest gaps grow
# with the trainer's drift. A rollout with a gap over the tolerance is not trained nor paid; a mismatch over the
# substitute gap is re-graded with the trainer's pick (the reward must not change).
# PLACEHOLDERS: calibrate on the logged gaps of a real run.
RL_GAP_TOLERANCE = 8.0
RL_SUBSTITUTE_GAP = 3.0
# A rollout that ends on EOS: the final EOS needs a gap of at most RL_TERMINAL_GAP. No probability floor: an honest
# draw ends on an unlikely EOS too. PLACEHOLDER, as above.
RL_TERMINAL_GAP = 1.0
# The model tokens (16 x 64) an out-of-zone group needs for its first-scan pay: a group of near-empty rollouts
# verifies nothing and earns nothing. PLACEHOLDER.
RL_FIRST_SCAN_MIN_TOKENS = 1024
FORCED_SEED_CDF_ENFORCE = _os.environ.get(
    "FORCED_SEED_CDF_ENFORCE", "false"
).strip().lower() in ("1", "true", "yes", "on")
# Master switch for forced-seed ENFORCEMENT. False = shadow (compute + log the
# consistency score, never reject); True = enforce (reject a group / rollout
# below the floors). Ships True so merging the branch arms the gate directly --
# merge ONLY once miners run the forced-seed client, else honest legacy miners
# are rejected. Env override (FORCED_SEED_ENFORCE=false) is a no-redeploy kill
# switch; any non-truthy value disables (never crashes, never auto-arms garbage).
FORCED_SEED_ENFORCE = _os.environ.get(
    "FORCED_SEED_ENFORCE", "true"
).strip().lower() in ("1", "true", "yes", "on")
# Wire-advertised on BatchSubmissionRequest.protocol_version by clients that
# sample from the forced stream (0 = legacy/pre-forced-seed). Lets the operator
# identify clients that implement the forced stream.
# v2 drops the hotkey from the forced seed (u_at) to kill multi-hotkey variance
# farming — a coordinated miner+validator change, so it bumps the version.
# This runtime implements only the v2 stream. With a checkpoint pinned and
# forced-seed enforcement enabled, the validator rejects every other advertised
# version before quota, reward grading, or proof admission. Deploy miners and
# validator as a coordinated hard cutover; FORCED_SEED_ENFORCE=false is the
# emergency compatibility switch.
FORCED_SEED_PROTOCOL_VERSION = PROTOCOL_VERSION

# Operator assertion that the CURRENT runtime is at least as fast on the proof
# path as the one the proof-capacity manifest benchmarked (e.g. right after a
# kernel upgrade such as installing causal-conv1d). Lets the stored
# qualification carry over as a conservative lower bound instead of
# crash-looping the weight-setter on the runtime-fingerprint check. Fail-closed
# by default. NEVER assert this for a change that could slow proofs down —
# re-run the capacity benchmark instead.
PROOF_CAPACITY_ACCEPT_FASTER_RUNTIME = (
    _os.environ.get("RELIQUARY_PROOF_CAPACITY_ACCEPT_FASTER_RUNTIME", "0")
    not in ("0", "false", "False")
)


# Run the GRAIL proof plane in a dedicated process, one per proof device.
#
# The proof thread releases and re-acquires the GIL on every CUDA op — hundreds
# of times per forward. Sharing an interpreter with the event loop, which holds
# the GIL in long blocks to parse submission bodies and spawn admission
# workers, convoys it off the lock. Measured 2026-08-23 on an H100: the same
# forward costs 28.7 ms alone and 29.6 s against one CPU-bound python thread;
# in production the partial convoy showed up as 161 ms of wall time per
# forward, and 75% of a 139 s seal half.
#
# Every kernel, shape and dtype is identical to the in-process path, so no
# accept/reject decision can shift.
#
# The earlier note here said a second worker on one GPU measures x1.04 because
# the CUDA contexts time-slice, and that the replica MOVES so device memory is
# unchanged. The time-slicing is real — see PROOF_SLOTS_PER_DEVICE, which is
# what an MPS server fixes — but the move is not: nothing frees this process's
# pair, so isolation ADDS a replica. Measured on the live validator
# 2026-08-25: 31.4 GB in the main process (two replicas plus their allocator
# blocks, sm=0 across a full proof burst) beside 10.3 GB in the worker. See
# proof_worker.validator_replica_device, which now keeps this process's pair
# on the CPU whenever the plane is isolated.
#
# Off by default; the isolated plane requires the detached-trainer checkpoint
# intake, which is what stages a snapshot directory the worker can reload from.
PROOF_PROCESS_ISOLATION = (
    _os.environ.get("RELIQUARY_PROOF_PROCESS_ISOLATION", "0")
    .strip().lower() in {"1", "true", "yes", "on"}
)

# Proof processes per GPU. Isolation gave the proof interpreter its own GIL;
# slots give the card more than one interpreter feeding it.
#
# One proof costs 60 ms + 0.0145 ms/token — 87% fixed dispatch at the median
# v5 rollout — and the card idles at 39% utilisation while a single slot runs.
# Measured 2026-08-25 on an H100 PCIe over 192 real archived rollouts, the
# production stack and the production checkpoint:
#
#   slots      no MPS    with MPS
#       1      12.5 s      12.1 s
#       2       9.1 s       6.3 s
#       4       8.3 s       5.7 s
#       8           -       5.8 s   (plateau: the GPU is the limit here)
#
# Reproduced on a second H100 PCIe after three review rounds: 11.7 / 6.9 / 5.9
# at 1 / 2 / 4 slots, i.e. ~2x. Quote the range, not a third digit — the
# baseline moves a few percent between cards.
#
# Without an MPS server the CUDA contexts time-slice, which is the x1.04 the
# original isolation note recorded; with one they genuinely overlap. Every
# slot runs the same batch=1 path, and the whole matrix returned 192/192
# rollouts bit-identical on all_passed, sketch diff, p_stop, the seed
# counters, argmax ids and chosen probabilities — MPS included.
#
# Each slot holds its own replica: 10.2 GB, flat in rollout length (512 ->
# 8959 tokens moves peak allocation by 0.20 GB, because the proof path never
# materialises the [seq, vocab] block and chunks every vocabulary pass).
# Budget slots against free VRAM, not against the length distribution.
PROOF_SLOTS_PER_DEVICE = int(
    _os.environ.get("RELIQUARY_PROOF_SLOTS_PER_DEVICE", "1")
)
if PROOF_SLOTS_PER_DEVICE < 1:
    raise ValueError("RELIQUARY_PROOF_SLOTS_PER_DEVICE must be at least 1")

# Hard bound on one request to a proof worker. Generous next to the measured
# p95 (9.8 s at the qualified worst case) because the wall the plane really
# cares about is MAX_PROOF_WALL_SECONDS; this only stops a wedged child from
# parking the scheduler's device thread in a blocking read forever.
PROOF_WORKER_REQUEST_TIMEOUT_SECONDS = float(
    _os.environ.get("RELIQUARY_PROOF_WORKER_REQUEST_TIMEOUT_SECONDS", "300")
)
if PROOF_WORKER_REQUEST_TIMEOUT_SECONDS <= 0:
    raise ValueError(
        "RELIQUARY_PROOF_WORKER_REQUEST_TIMEOUT_SECONDS must be positive"
    )
# Proof batches the controller keeps in flight per remote slot, so uploads and
# downloads overlap GPU work. 1 keeps slot ids and behaviour unchanged.
PROOF_PIPELINE_DEPTH = int(_os.environ.get("RELIQUARY_PROOF_PIPELINE_DEPTH", "1"))

# Loading an 8 GB replica from a staged snapshot is slower than a proof.
PROOF_WORKER_RELOAD_TIMEOUT_SECONDS = float(
    _os.environ.get("RELIQUARY_PROOF_WORKER_RELOAD_TIMEOUT_SECONDS", "900")
)
if PROOF_WORKER_RELOAD_TIMEOUT_SECONDS <= 0:
    raise ValueError(
        "RELIQUARY_PROOF_WORKER_RELOAD_TIMEOUT_SECONDS must be positive"
    )
