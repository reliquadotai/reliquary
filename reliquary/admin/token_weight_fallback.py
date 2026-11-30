"""The formula fallback of an unmeasured checkpoint's token weight (design 2026-11-29 section 8): active
parameters / 27e9, rounded to 0.05, read from the checkpoint's own files on the Hub.

Admin side only. The weight setter and the settlers read the published table (``shared.token_weights``) and
never this module, so nothing in consensus reads the Hub. The admin writes a fallback when an order is created
(``admin.service``); an operator writes one with ``reliquary token-weights set-fallback``.

A config is untrusted (an order's customer may write it), so the estimate:
- reads the fields the architecture's own loader reads: a ``text_config`` only for a known multimodal wrapper,
  expert keys only for a known mixture-of-experts class;
- is bounded by the checkpoint's total parameters (``model.safetensors.index.json`` ``metadata.total_size`` over
  the bytes per parameter), which the weights themselves fix;
- is capped at ``FALLBACK_CAP``: an estimate above it is written at the cap, flagged ``needs_measure``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from reliquary.shared.token_weights import (
    FALLBACK_CAP,
    REFERENCE_ACTIVE_PARAMETERS,
    round_weight,
    split_checkpoint,
)

ConfigReader = Callable[[str, str], Mapping[str, Any]]
# (repo, revision) -> bytes of tensor data in the checkpoint.
TotalSizeReader = Callable[[str, str], int]

# Classes whose loader reads the language model from ``text_config``.
MULTIMODAL_WRAPPERS = frozenset({
    "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration", "Gemma3ForConditionalGeneration",
    "Gemma4ForConditionalGeneration", "Mistral3ForConditionalGeneration", "Llama4ForConditionalGeneration",
    "Qwen3VLForConditionalGeneration", "Qwen3VLMoeForConditionalGeneration", "LlavaForConditionalGeneration",
})
# Classes whose loader routes experts (Gemma 4 ships dense and MoE checkpoints under one class).
MOE_CLASSES = frozenset({
    "Qwen3_5MoeForConditionalGeneration", "Qwen3MoeForCausalLM", "Qwen2MoeForCausalLM", "Qwen3NextForCausalLM",
    "MixtralForCausalLM", "DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM", "OlmoeForCausalLM",
    "GptOssForCausalLM", "Glm4MoeForCausalLM", "Llama4ForConditionalGeneration",
    "Qwen3VLMoeForConditionalGeneration", "Gemma4ForConditionalGeneration",
})
# The same, by ``model_type``, for a config that names no class.
_WRAPPER_TYPES = frozenset({"qwen3_5", "qwen3_5_moe", "gemma3", "gemma4", "mistral3", "llama4", "qwen3_vl",
                            "qwen3_vl_moe", "llava"})
_MOE_TYPES = frozenset({"qwen3_5_moe", "qwen3_moe", "qwen2_moe", "qwen3_next", "mixtral", "deepseek_v2",
                        "deepseek_v3", "olmoe", "gpt_oss", "glm4_moe", "llama4", "qwen3_vl_moe", "gemma4"})
_DTYPE_BYTES = {"float32": 4, "float": 4, "bfloat16": 2, "float16": 2, "half": 2, "float8_e4m3fn": 1,
                "float8_e5m2": 1}


@dataclass(frozen=True)
class Fallback:
    weight: float
    needs_measure: bool
    active: int
    total: int


def _family(config: Mapping[str, Any]) -> tuple[bool, bool]:
    """(multimodal wrapper, routes experts), by ``architectures[0]``, else ``model_type``."""
    names = config.get("architectures")
    if isinstance(names, list) and names and isinstance(names[0], str):
        return names[0] in MULTIMODAL_WRAPPERS, names[0] in MOE_CLASSES
    kind = config.get("model_type")
    return kind in _WRAPPER_TYPES, kind in _MOE_TYPES


def active_parameters(config: Mapping[str, Any]) -> int:
    """Parameters one output token runs through: attention and MLP per layer (a MoE's routed experts per token,
    its shared experts and router), embeddings and an untied head.

    Only the fields the class's loader reads count: ``text_config`` for a known multimodal wrapper, expert keys
    for a known MoE class; anything else in the config is ignored. Every attention layer is counted at
    full-attention shape (hybrid linear-attention layers are approximate)."""
    wrapper, moe = _family(config)
    c = config["text_config"] if wrapper and isinstance(config.get("text_config"), Mapping) else config
    try:
        h, layers, vocab = int(c["hidden_size"]), int(c["num_hidden_layers"]), int(c["vocab_size"])
        heads = int(c["num_attention_heads"])
        kv_heads = int(c.get("num_key_value_heads") or heads)
        head_dim = int(c.get("head_dim") or h // heads)
        attention = 2 * h * heads * head_dim + 2 * h * kv_heads * head_dim
        experts = (c.get("num_experts") or c.get("num_local_experts") or c.get("n_routed_experts")) if moe else None
        if experts:
            expert_size = int(c.get("moe_intermediate_size") or c["intermediate_size"])
            per_token = int(c.get("num_experts_per_tok") or c["top_k_experts"])
            mlp = 3 * h * expert_size * min(per_token, int(experts)) + h * int(experts)
            mlp += 3 * h * int(c.get("shared_expert_intermediate_size") or 0)
            mlp += 3 * h * expert_size * int(c.get("n_shared_experts") or 0)
        else:
            mlp = 3 * h * int(c["intermediate_size"])
        values = (h, layers, vocab, heads, kv_heads, head_dim, mlp)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"config does not give an active parameter count: {exc!r}") from exc
    if min(values) <= 0:
        raise ValueError(f"config gives a non-positive dimension: {values}")
    embeddings = vocab * h * (1 if c.get("tie_word_embeddings", config.get("tie_word_embeddings")) else 2)
    return layers * (attention + mlp) + embeddings


def bytes_per_parameter(config: Mapping[str, Any]) -> float:
    """What one stored parameter weighs: the quantization's bits when it names them (8 for FP8), else the dtype's
    size. An unknown quantization counts 4 bits and an unknown dtype 1 byte: the bound stays loose, never
    tighter than the weights."""
    text = config.get("text_config") if isinstance(config.get("text_config"), Mapping) else {}
    quant = config.get("quantization_config") or text.get("quantization_config")
    if isinstance(quant, Mapping):
        bits = quant.get("bits") or quant.get("num_bits") or quant.get("weight_bits")
        if bits is None and "fp8" in str(quant.get("quant_method", "")).lower():
            bits = 8
        try:
            bits = int(bits)
        except (TypeError, ValueError):
            bits = 0
        return bits / 8 if 0 < bits <= 32 else 0.5
    dtype = config.get("torch_dtype") or config.get("dtype") or text.get("torch_dtype") or text.get("dtype")
    return float(_DTYPE_BYTES.get(str(dtype), 1))


def estimate_fallback(checkpoint: str, *, read_config: ConfigReader,
                      read_total_size: TotalSizeReader) -> Fallback:
    """``checkpoint``'s fallback: its active parameters, bounded by its total parameters, over 27e9, rounded;
    above ``FALLBACK_CAP`` it is the cap, flagged ``needs_measure``. Raises when either read fails or the config
    gives no count."""
    repo, revision = split_checkpoint(checkpoint)
    config = read_config(repo, revision)
    active = active_parameters(config)
    size = read_total_size(repo, revision)
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError(f"{checkpoint}: no total size of its weights ({size!r})")
    total = int(size / bytes_per_parameter(config))
    ratio = min(active, total) / REFERENCE_ACTIVE_PARAMETERS
    if ratio > FALLBACK_CAP:
        return Fallback(weight=FALLBACK_CAP, needs_measure=True, active=active, total=total)
    return Fallback(weight=round_weight(ratio), needs_measure=False, active=active, total=total)


def hub_config(repo: str, revision: str) -> Mapping[str, Any]:
    """A checkpoint's ``config.json`` at its pinned revision, from the Hub (cached locally by huggingface_hub)."""
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(repo, "config.json", revision=revision), encoding="utf-8") as handle:
        return json.load(handle)


def hub_total_size(repo: str, revision: str) -> int:
    """``metadata.total_size`` of the checkpoint's ``model.safetensors.index.json``; a single-file checkpoint (no
    index) sums its top-level ``*.safetensors`` files."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        path = hf_hub_download(repo, "model.safetensors.index.json", revision=revision)
    except EntryNotFoundError:
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        return sum(int(s.size or 0) for s in info.siblings or ()
                   if "/" not in s.rfilename and s.rfilename.endswith(".safetensors"))
    with open(path, encoding="utf-8") as handle:
        return int(json.load(handle)["metadata"]["total_size"])


def hub_estimate(read_config: ConfigReader | None = None,
                 read_total_size: TotalSizeReader | None = None) -> Callable[[str], Fallback]:
    """The estimate the admin and the CLI write, reading the Hub unless readers are given."""
    def estimate(checkpoint: str) -> Fallback:
        return estimate_fallback(checkpoint, read_config=read_config or hub_config,
                                 read_total_size=read_total_size or hub_total_size)
    return estimate


__all__ = ["FALLBACK_CAP", "Fallback", "active_parameters", "bytes_per_parameter", "estimate_fallback",
           "hub_config", "hub_estimate", "hub_total_size"]
