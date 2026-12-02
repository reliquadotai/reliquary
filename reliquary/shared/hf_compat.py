"""HuggingFace model compatibility helpers."""

from typing import Any

from transformers import PretrainedConfig, PreTrainedModel


def bind_transformers_names() -> None:
    """Resolve on the calling thread the transformers names this code first uses on other threads.

    transformers binds a name the first time it is read, importing its submodules then. Two threads that
    each read a first name at the same time (a tokenizer loading on a worker thread while another thread
    imports this module) take those import locks in opposite orders; Python breaks the deadlock by handing
    one of them a module that is still initialising, and its import fails (``cannot import name
    'PretrainedConfig' from 'transformers'``). The same import succeeds when tried again. A process that
    loads tokenizers on worker threads calls this once, before it starts any thread."""
    from transformers import AutoTokenizer  # noqa: F401  (this module's import binds the two others)


def resolve_hidden_size(model: PreTrainedModel) -> int:
    """Return model hidden size across HF variants (Gemma/Qwen/etc.)."""
    cfg = getattr(model, "config", None)

    for attr in ("hidden_size", "d_model", "n_embd", "embed_dim", "hidden_dim"):
        try:
            if cfg is not None and hasattr(cfg, attr):
                val = getattr(cfg, attr)
                if isinstance(val, int) and val > 0:
                    return val
        except Exception:
            pass

    try:
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
            val = text_cfg.hidden_size
            if isinstance(val, int) and val > 0:
                return val
    except Exception:
        pass

    try:
        if hasattr(model, "get_input_embeddings") and callable(model.get_input_embeddings):
            emb = model.get_input_embeddings()
            weight = getattr(emb, "weight", None)
            if weight is not None and hasattr(weight, "shape") and len(weight.shape) == 2:
                return int(weight.shape[1])
    except Exception:
        pass

    raise AttributeError("Could not determine model hidden size from config or embeddings")


def resolve_vocab_size(model_config: PretrainedConfig | Any) -> int | None:
    """Return vocab size if present in config (direct or nested)."""
    try:
        for attr in ("vocab_size", "n_vocab", "vocabulary_size"):
            if hasattr(model_config, attr):
                val = getattr(model_config, attr)
                if isinstance(val, int) and val > 0:
                    return val

        text_cfg = getattr(model_config, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "vocab_size"):
            val = text_cfg.vocab_size
            if isinstance(val, int) and val > 0:
                return val
    except Exception:
        pass

    return None


def resolve_max_context_length(model_config: PretrainedConfig | Any) -> int:
    """Return best-effort max context length with common fallbacks."""
    candidates = (
        "max_position_embeddings",
        "max_seq_len",
        "n_positions",
        "seq_length",
        "max_sequence_length",
        "model_max_length",
    )

    for name in candidates:
        try:
            if hasattr(model_config, name):
                val = getattr(model_config, name)
                if isinstance(val, int) and val > 0:
                    return val
        except Exception:
            pass

    try:
        text_cfg = getattr(model_config, "text_config", None)
        if text_cfg is not None:
            for name in candidates:
                if hasattr(text_cfg, name):
                    val = getattr(text_cfg, name)
                    if isinstance(val, int) and val > 0:
                        return val
    except Exception:
        pass

    return 16384
