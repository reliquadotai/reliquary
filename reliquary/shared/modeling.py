"""Shared HuggingFace model/tokenizer helpers.

The validator, miner, and offline tools must agree on loader selection,
tokenizer padding, and EOS semantics. Keep those choices here so model-family
changes do not drift across call sites.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any


MODEL_SNAPSHOT_ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "model*.safetensors",
    "model.safetensors.index.json",
    "tokenizer*",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "processor_config.json",
    "image_processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
]


def _is_mock_like(value: Any) -> bool:
    return value is not None and value.__class__.__module__.startswith("unittest.mock")


def _config_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "cache_dir",
        "force_download",
        "local_files_only",
        "proxies",
        "revision",
        "subfolder",
        "token",
        "trust_remote_code",
    }
    return {k: v for k, v in kwargs.items() if k in allowed}


# The attribute that carries a model's final-logit softcap on its LM head, for the readers that project hidden
# states through the head themselves (``validator.verifier``): the model's own forward applies it after the head.
LOGIT_SOFTCAP_ATTR = "reliquary_logit_softcap"


# Multimodal checkpoints whose text weights the text-only causal LM must be told where to find.
TEXT_WEIGHTS_UNDER_LANGUAGE_MODEL = frozenset({"gemma4"})
# MoE families whose experts run one fixed implementation. transformers 5.27's "auto" picks batched or grouped per
# call from GPU properties torch 2.7 lacks (H200 2026-12-18, AttributeError memory_clock_rate); a fixed one also
# gives the same logits on every batch size. grouped_mm reads each expert once (batched_mm copies them per token).
FIXED_EXPERTS_IMPLEMENTATION = {"qwen4_moe": "grouped_mm"}


FLASH_ATTN_MAX_HEAD_DIM = 256


def max_head_dim(config: Any) -> int:
    """The widest attention head a text config declares (Gemma 4 has a wider one on its global layers)."""
    dims = [getattr(config, name, None) for name in ("head_dim", "global_head_dim")]
    hidden, heads = getattr(config, "hidden_size", None), getattr(config, "num_attention_heads", None)
    if hidden and heads:
        dims.append(hidden // heads)
    return max((int(d) for d in dims if isinstance(d, int)), default=0)


def logit_softcap(config: Any) -> float | None:
    """``final_logit_softcapping`` of a config or of its text config (Gemma 2 and 4), None when it has none."""
    for c in (config, getattr(config, "text_config", None)):
        cap = getattr(c, "final_logit_softcapping", None) if c is not None else None
        if cap:
            return float(cap)
    return None


def mark_logit_softcap(model: Any) -> Any:
    """Mark the model's final-logit softcap on its LM head (``LOGIT_SOFTCAP_ATTR``); the model, returned."""
    cap = logit_softcap(getattr(model, "config", None))
    head = getattr(model, "lm_head", None)
    if cap is not None and head is not None:
        setattr(head, LOGIT_SOFTCAP_ATTR, cap)
    return model


# The gated delta rule kernels a linear-attention layer holds (transformers' Qwen3.5 / Qwen3-Next GatedDeltaNet).
GATED_DELTA_KERNELS = ("chunk_gated_delta_rule", "recurrent_gated_delta_rule")
_FP32_STATE_ATTR = "reliquary_fp32_state"
_GATED_DELTA_TENSORS = ("query", "key", "value", "q", "k", "v", "beta")


def _fp32_state_kernel(kernel):
    """``kernel`` called on fp32 q/k/v/beta, its output back in the value's dtype. fla keeps its per-chunk states
    (``h``) and WY factors (``w``, ``u``) in the dtype of its inputs: given fp32, the recurrent state stays fp32
    between chunks, as the checkpoint declares and vLLM keeps it."""
    import torch

    def run(*args, **kwargs):
        value = args[2] if len(args) > 2 else kwargs.get("value", kwargs.get("v"))
        dtype = getattr(value, "dtype", None)
        args = tuple(a.float() if i < 3 and torch.is_tensor(a) else a for i, a in enumerate(args))
        kwargs = {k: v.float() if k in _GATED_DELTA_TENSORS and torch.is_tensor(v) else v for k, v in kwargs.items()}
        out = kernel(*args, **kwargs)
        if dtype is None or dtype == torch.float32:
            return out
        if isinstance(out, tuple):
            return (out[0].to(dtype), *out[1:])
        return out.to(dtype)

    setattr(run, _FP32_STATE_ATTR, True)
    run.reliquary_kernel = kernel
    return run


# Opt-in switch for ``honour_recurrent_state_dtype`` in ``load_text_only_model``. Off by default: the fp32 state made
# Qwen3.8-27B's audit 78.2 GB / 61.7 s against 72.4 GB / 35.9 s at the production batch, and a 64k or 96k row ran out
# of an H100's 80 GB (2026-12-10). Off, the state stays in the compute dtype (bf16 job: bf16, fp16 job: fp16).
FP32_RECURRENT_STATE_ENV = "RELIQUARY_FP32_RECURRENT_STATE"


def fp32_recurrent_state_enabled() -> bool:
    """Whether ``load_text_only_model`` keeps a declared fp32 recurrent state (``FP32_RECURRENT_STATE_ENV``)."""
    return os.environ.get(FP32_RECURRENT_STATE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def honour_recurrent_state_dtype(model: Any) -> Any:
    """Run every gated delta rule kernel with an fp32 recurrent state when the checkpoint declares one
    (``mamba_ssm_dtype: float32``, Qwen3.5); the model, returned.

    A bf16 model otherwise rounds that state to bf16 at every 64-token chunk. On an ill-conditioned fine-tune the
    rounding flips near-certain picks that vLLM, which keeps the declared fp32 state, makes the other way: the
    forced-draw audit refused honest samples (tiny226/affine-v2-mimo-uid685, 2026-12-10). The cost is ~10% of an
    audit's time and ~11 GB more peak memory at the production batch (H100, Qwen3.5-9B)."""
    config = getattr(model, "config", None)
    declared = getattr(config, "mamba_ssm_dtype", None) or getattr(
        getattr(config, "text_config", None), "mamba_ssm_dtype", None)
    modules = getattr(model, "modules", None)
    if str(declared) not in ("float32", "torch.float32") or not callable(modules):
        return model
    for module in modules():
        for name in GATED_DELTA_KERNELS:
            kernel = getattr(module, name, None)
            if callable(kernel) and not getattr(kernel, _FP32_STATE_ATTR, False):
                setattr(module, name, _fp32_state_kernel(kernel))
    return model


@contextlib.contextmanager
def _bf16_recurrent_state(model: Any):
    """The gated delta rule kernels on the model's own dtype, as before ``honour_recurrent_state_dtype``."""
    swapped = []
    for module in model.modules():
        for name in GATED_DELTA_KERNELS:
            kernel = getattr(module, name, None)
            if getattr(kernel, _FP32_STATE_ATTR, False):
                swapped.append((module, name, kernel))
                setattr(module, name, kernel.reliquary_kernel)
    try:
        yield
    finally:
        for module, name, kernel in swapped:
            setattr(module, name, kernel)


@contextlib.contextmanager
def _attention(model: Any, implementation: str):
    config = getattr(model, "config", None)
    before = getattr(config, "_attn_implementation", None)
    model.set_attn_implementation(implementation)
    try:
        yield
    finally:
        model.set_attn_implementation(before)


@contextlib.contextmanager
def _both(*contexts):
    with contextlib.ExitStack() as stack:
        for context in contexts:
            stack.enter_context(context())
        yield


def numerics_variants(model: Any) -> list[tuple[str, Any]]:
    """The model's other honest computations, as ``(name, context factory)``: inside the context the same
    weights compute the same function by another route (the recurrent state in the model's dtype, the attention
    through torch's sdpa kernel instead of FlashAttention). The forced-draw audit rescores a far miss under each
    (``corpus.draw_audit.excuse_fragile``): one they do not all make is a position the model is ill-conditioned
    at, not an edit. Empty when the model has no other route."""
    modules = getattr(model, "modules", None)
    state = callable(modules) and any(getattr(getattr(m, name, None), _FP32_STATE_ATTR, False)
                                      for m in modules() for name in GATED_DELTA_KERNELS)
    attention = (getattr(getattr(model, "config", None), "_attn_implementation", None) == "flash_attention_2"
                 and callable(getattr(model, "set_attn_implementation", None)))
    variants = []
    if state:
        variants.append(("bf16 recurrent state", lambda: _bf16_recurrent_state(model)))
    if attention:
        variants.append(("sdpa attention", lambda: _attention(model, "sdpa")))
    if state and attention:
        variants.append(("bf16 recurrent state + sdpa attention",
                         lambda: _both(lambda: _bf16_recurrent_state(model), lambda: _attention(model, "sdpa"))))
    return variants


def _is_qwen35_conditional_config(config: Any) -> bool:
    if getattr(config, "model_type", None) != "qwen3_5":
        return False
    architectures = getattr(config, "architectures", None) or []
    return "Qwen3_5ForConditionalGeneration" in architectures


def auto_model_class_for_config(config: Any):
    """Return the correct transformers auto-class for a loaded config."""
    if _is_qwen35_conditional_config(config):
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText

    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM


def _causal_lm_class(text_config):
    """The causal LM class transformers maps ``text_config`` to; None when it maps none."""
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM._model_mapping[type(text_config)]
    except (KeyError, AttributeError):
        return None


def load_text_only_model(source: str, **kwargs):
    """The language model alone, for a caller that only ever proves text.

    A multimodal checkpoint loads its text config into a causal LM, which skips
    the vision tower entirely: less memory, and a checkpoint whose vision config
    this transformers cannot read (Qwen3.8) still loads. Text checkpoints load
    as usual. Not for GRAIL, whose hidden states stay on the full model.

    The recurrent state of a gated delta rule layer stays in the compute dtype
    unless ``FP32_RECURRENT_STATE_ENV`` is set (``honour_recurrent_state_dtype``).
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    if "torch_dtype" in kwargs and "dtype" not in kwargs:
        kwargs["dtype"] = kwargs.pop("torch_dtype")
    config = AutoConfig.from_pretrained(source, **_config_kwargs(kwargs))
    text_config = getattr(config, "text_config", None)
    state = honour_recurrent_state_dtype if fp32_recurrent_state_enabled() else (lambda model: model)
    if text_config is None:
        return state(load_text_generation_model(source, **kwargs))
    if kwargs.get("attn_implementation") == "flash_attention_2" and (
            max_head_dim(text_config) > FLASH_ATTN_MAX_HEAD_DIM
            or not getattr(_causal_lm_class(text_config), "_supports_flash_attn", True)):
        # FlashAttention 2 refuses heads over 256 (Gemma 4's global layers: 512), and some models have none
        # (Qwen4): the kernel torch ships instead.
        kwargs["attn_implementation"] = "sdpa"
    fixed = FIXED_EXPERTS_IMPLEMENTATION.get(getattr(config, "model_type", None))
    if fixed is not None and "experts_implementation" not in kwargs:
        kwargs["experts_implementation"] = fixed
    if getattr(config, "model_type", None) in TEXT_WEIGHTS_UNDER_LANGUAGE_MODEL and "key_mapping" not in kwargs:
        # Gemma 4 keeps its text weights under model.language_model.*, which its causal LM does not map itself:
        # loaded as is, every layer would stay at its random init.
        kwargs["key_mapping"] = {r"^model\.language_model\.": "model."}
    return state(mark_logit_softcap(AutoModelForCausalLM.from_pretrained(source, config=text_config, **kwargs)))


def load_text_generation_model(source: str, **kwargs):
    """Load the model class used for text-only generation/training/proofs.

    `Qwen/Qwen3.5-2B` (and 4B) is packaged as a conditional image-text-to-text
    model, even for text-only use. Legacy Qwen3 checkpoints remain CausalLM.
    """
    from transformers import AutoConfig

    if "torch_dtype" in kwargs and "dtype" not in kwargs:
        kwargs["dtype"] = kwargs.pop("torch_dtype")
    config = AutoConfig.from_pretrained(source, **_config_kwargs(kwargs))
    auto_cls = auto_model_class_for_config(config)
    return mark_logit_softcap(auto_cls.from_pretrained(source, **kwargs))


def turn_end_token_id(tokenizer, declared_stops: Iterable[int] = ()) -> int | None:
    """The token a chat-rendered completion ends on: the tokenizer's eos, unless the chat template closes an
    assistant turn with another special token that the model's ``generation_config.json`` also declares a stop
    (``declared_stops``). Gemma 4: eos ``<eos>`` (1), turns end on ``<turn|>`` (106) and generation_config
    lists both; a job stopping on 1 alone would run every sample past its answer to the token cap."""
    eos = getattr(tokenizer, "eos_token_id", None)
    stops = {int(t) for t in declared_stops}
    if not stops or not getattr(tokenizer, "chat_template", None):
        return eos
    marker = "RELIQUARY_TURN_END_PROBE"
    try:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": "x"}, {"role": "assistant", "content": marker}], tokenize=False)
    except Exception:  # noqa: BLE001 - a template that cannot render this keeps the eos
        return eos
    at = text.rfind(marker) if isinstance(text, str) else -1
    if at < 0:
        return eos
    tail = tokenizer.encode(text[at + len(marker):], add_special_tokens=False)
    tail = list(getattr(tail, "ids", tail))
    if tail and tail[0] in stops and tail[0] in set(getattr(tokenizer, "all_special_ids", ()) or ()):
        return int(tail[0])
    return eos


def remote_code_compat_dir(directory) -> str | None:
    """A checkpoint whose own tokenizer is remote code (Qwen4) ships a plain one with its chat template in
    ``tokenizer-compat/``: that folder, or None."""
    compat = Path(directory) / "tokenizer-compat"
    return str(compat) if (compat / "tokenizer.json").is_file() else None


def load_tokenizer(source: str, **kwargs):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    ensure_tokenizer_padding(tokenizer)
    return tokenizer


def save_tokenizer(tokenizer: Any, directory) -> Any:
    """Reject untrusted template filenames before the pinned runtime writes them.

    Transformers 5.10+ includes the CVE-2026-9856 fix. Keep this boundary as
    defense in depth for every tokenizer save in Reliquary.
    """
    templates = getattr(tokenizer, "chat_template", None)
    if isinstance(templates, dict):
        destination = Path(directory).resolve()
        template_dir = destination / "additional_chat_templates"
        for name in templates:
            if (not isinstance(name, str) or not name or name in {".", ".."}
                    or "/" in name or "\\" in name or ":" in name or "\0" in name
                    or (template_dir / f"{name}.jinja").resolve().parent != template_dir):
                raise ValueError("invalid tokenizer chat template filename")
    return tokenizer.save_pretrained(directory)


def ensure_tokenizer_padding(tokenizer: Any) -> Any:
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token_id = getattr(tokenizer, "eos_token_id", None)
    return tokenizer


def _iter_token_ids(value: Any) -> Iterable[int]:
    if value is None or _is_mock_like(value):
        return []
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, (str, bytes)):
        return []
    try:
        iterator = iter(value)
    except TypeError:
        return []
    ids: list[int] = []
    for item in iterator:
        if item is None or _is_mock_like(item):
            continue
        try:
            ids.append(int(item))
        except (TypeError, ValueError):
            continue
    return ids


def resolve_eos_token_ids(model: Any = None, tokenizer: Any = None) -> set[int]:
    """Return the full EOS set from model and tokenizer metadata.

    Qwen3.5 exposes `<|endoftext|>` through model generation config while its
    chat tokenizer uses `<|im_end|>`. Termination, p_stop, and generation must
    treat both as valid stops.
    """
    eos: set[int] = set()

    if model is not None and not _is_mock_like(model):
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None and not _is_mock_like(gen_cfg):
            eos.update(_iter_token_ids(getattr(gen_cfg, "eos_token_id", None)))

        config = getattr(model, "config", None)
        if config is not None and not _is_mock_like(config):
            eos.update(_iter_token_ids(getattr(config, "eos_token_id", None)))
            text_config = getattr(config, "text_config", None)
            if text_config is not None and not _is_mock_like(text_config):
                eos.update(_iter_token_ids(getattr(text_config, "eos_token_id", None)))

    if tokenizer is not None:
        eos.update(_iter_token_ids(getattr(tokenizer, "eos_token_id", None)))

    return eos


def first_eos_index(tokens: list[int], eos_ids: set[int]) -> int | None:
    for idx, token in enumerate(tokens):
        if int(token) in eos_ids:
            return idx
    return None


def think_close_token_ids(tokenizer) -> list[int]:
    """Atomic ``</think>`` token id(s) for this tokenizer. Raises if it cannot
    resolve an atomic id — we never fall back to a split encoding, which the BFT
    carve-out relies on being atomic."""
    tid = tokenizer.convert_tokens_to_ids("</think>")
    if tid is None or (isinstance(tid, int) and tid < 0):
        raise ValueError("tokenizer has no atomic </think> token")
    return [int(tid)]


def force_close_token_ids(tokenizer) -> list[int]:
    """Token ids of ``BFT_FORCE_TEMPLATE``: the atomic </think> id followed by
    the encoded answer preamble (no special tokens added to the tail)."""
    from reliquary.constants import BFT_FORCE_TEMPLATE

    close_ids = think_close_token_ids(tokenizer)
    tail = BFT_FORCE_TEMPLATE[len("</think>"):]
    tail_ids = list(tokenizer.encode(tail, add_special_tokens=False))
    return close_ids + [int(t) for t in tail_ids]


def has_think_close(tokens: list[int], think_close_ids: set[int]) -> bool:
    """True iff any token is an atomic </think> id."""
    return any(int(t) in think_close_ids for t in tokens)


def load_checkpoint_state(model, state) -> None:
    """Load a published checkpoint's ``state`` into ``model`` (the audit model follows every published version).

    A checkpoint is saved as HF saves it: a tied head is not in it (``lm_head.weight`` of a model with
    ``tie_word_embeddings``) and it may carry weights the class itself ignores on load (``mtp.*``, Qwen3.5's
    multi-token prediction). Only those two differences are allowed; any other missing or extra weight raises.
    """
    import re
    from collections.abc import Mapping

    import torch

    config = getattr(model, "config", None)
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    declared = getattr(model, "_tied_weights_keys", None) or ()
    tied = set(declared) if getattr(text, "tie_word_embeddings", False) else set()
    # A tied head saved anyway must equal its embeddings: loading it would overwrite them (one shared tensor).
    targets = declared if isinstance(declared, Mapping) else {}
    for key in tied & set(state):
        target = targets.get(key) or next((k for k in state if k.endswith("embed_tokens.weight")), None)
        if target not in state or not torch.equal(state[key], state[target]):
            raise RuntimeError(f"checkpoint state mismatch: tied {key} differs from {target}")
    ignored = [re.compile(p) for p in getattr(model, "_keys_to_ignore_on_load_unexpected", None) or ()]
    result = model.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if k not in tied]
    unexpected = [k for k in result.unexpected_keys if not any(p.search(k) for p in ignored)]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint state mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    if hasattr(model, "tie_weights"):
        model.tie_weights()
