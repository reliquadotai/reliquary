"""The registry's plain data types: no import of reliquary.constants, so protocol.profiles can read the families."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

Task = Literal["batch", "eval", "agentic", "rl_lora", "rl_full"]
State = Literal["open", "early_access", "closed"]
TASKS: tuple[Task, ...] = ("batch", "eval", "agentic", "rl_lora", "rl_full")
SCHEMA = "reliquary/models/v1"
# Software stacks: the pins (vLLM, transformers, torch) and the images built from them. "v1" is the original one.
STACKS: tuple[str, ...] = ("v1", "qwen4")


@dataclass(frozen=True)
class Base:
    repo: str
    revision: str
    miles_model_type: str | None


@dataclass(frozen=True)
class Shape:
    hidden_size: int
    num_layers: int
    experts: int | None


@dataclass(frozen=True)
class RlFit:
    gpu: str
    gpu_count: int
    tp: int
    max_context: int
    tokens_per_hour: int
    measured: bool


@dataclass(frozen=True)
class LoraSpec:
    gpu_families: tuple[str, ...]
    tp: int
    max_lora_rank: int
    # The cookbook renderers a managed loop runs with: one for a mix that thinks, one for a mix that does not.
    renderer_thinking: str
    renderer_no_thinking: str
    # Miles native LoRA (--megatron-to-hf-mode raw) on these target groups; None: the launcher's defaults.
    native_targets: str | None = None
    # Module-name suffixes an uploaded adapter may touch; empty = no adapter market for the family.
    allowed_targets: tuple[str, ...] = ()
    # Tokens per GPU a managed loop's Miles gateway is booted with (``--max-tokens-per-gpu``); None: the launcher's.
    gateway_context: int | None = None
    # Expert parallelism of the gateway (``--ep``): an MoE base's experts split over ``tp * ep`` GPUs. TP above 1
    # turns on sequence parallel, which the routing stats refuse; EP keeps TP 1.
    ep: int = 1
    # Miles ``--log-probs-backend`` of the gateway; None: the launcher's (torch). ``fused`` streams the logits through
    # Triton kernels instead of keeping an fp32 softmax per chunk, which long episodes need.
    log_probs_backend: str | None = None
    # Miles multimodal model provider a gateway boots with when the order's envs show images (``--tinker-vision``);
    # None: image envs do not train on this family.
    vision_provider: str | None = None

    @property
    def gpus(self) -> int:
        """The GPUs a gateway runs on."""
        return self.tp * self.ep


@dataclass(frozen=True)
class MoeAudit:
    """How a MoE family's samples are audited: on the miner's committed routing (``replay``), with a per-sequence
    match floor and a per-miner group rule over its last ``group_size`` audited sequences.

    ``group_bands`` (increasing row positions) and ``group_thresholds`` (one more than the bounds) give the group
    threshold of a row by its position: ``group_thresholds[b]`` holds for rows below ``group_bands[b]`` and at or
    past the previous bound, the last one for rows at or past the last bound. With no bands every row takes
    ``group_threshold``.

    ``draw_floor`` is the match floor of a sequence served with an adapter; ``base_draw_floor``,
    ``base_gap_tolerance`` and ``base_far_rate`` (the share of its tokens that may be far from the pick; 0: one a
    sample) judge one served on the base model alone (None: as with an adapter). They leave room for
    faithful optimised weights (FP8), which are not measured under an adapter."""
    replay: bool
    draw_floor: float
    inv_epsilon: float
    group_size: int
    group_threshold: float
    calibrated_on: str
    top_k: int
    reveal_deadline_s: int = 600
    commitment_ttl_s: int = 14400
    group_bands: tuple[int, ...] = ()
    group_thresholds: tuple[float, ...] = ()
    # The group window decides only once it also holds this many completion rows (0: on its sequences alone).
    group_min_rows: int = 0
    # Short of group_min_rows, the window still fails over this many times its allowance (0: it waits).
    group_early_factor: float = 0.0
    base_draw_floor: float | None = None
    base_gap_tolerance: float | None = None
    base_far_rate: float = 0.0

    def group_allowance(self, *, first_row: int, rows: int, layers: int) -> float:
        """The cells over a sequence may carry in its group window: ``layers`` times the threshold of each of rows
        ``first_row .. first_row+rows-1``, summed."""
        if not self.group_bands:
            return float(rows * layers) * self.group_threshold
        total, lo, end = 0.0, first_row, first_row + rows
        for bound, threshold in zip(self.group_bands, self.group_thresholds[:-1]):
            if lo >= end:
                break
            if lo < bound:
                hi = min(end, bound)
                total += (hi - lo) * threshold
                lo = hi
        if lo < end:
            total += (end - lo) * self.group_thresholds[-1]
        return total * layers


@dataclass(frozen=True)
class MarketFactors:
    """The per-base market's work-unit table: output tokens weigh ``f[band]``, the band read on the sequence's final
    length against ``edges`` (an edge belongs to the lower band); input tokens to compute weigh ``g``."""
    edges: tuple[int, ...]
    f: tuple[float, ...]
    g: float


@dataclass(frozen=True)
class Family:
    id: str
    label: str
    architecture: str
    shape: Shape
    params_b_total: float
    params_b_active: float
    bases: tuple[Base, ...]
    tasks: Mapping[Task, State]
    renderer: str | None
    rl_fit: tuple[RlFit, ...]
    lora: LoraSpec | None
    stack: str = "v1"
    moe_audit: MoeAudit | None = None
    market_factors: MarketFactors | None = None
    # Its adapters reach miners in vLLM form (each projection its own LoRA): no rewrite, no stacked rank.
    lora_published_vllm_form: bool = False
    # The token ids of ``<think>`` and ``</think>``: a prompt left open on the first makes the model reason before
    # its answer.
    think_ids: tuple[int, int] | None = None
