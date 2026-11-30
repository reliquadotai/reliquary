"""The token weight table (docs/design/2026-11-29-base-task-design.md section 8).

A weighted token is an output token times the weight of the checkpoint its job pins. The weight is the measured
H100-seconds per output token of that checkpoint (``scripts/token_weight_bench.py``) over the same for the
reference, Qwen3.8-27B FP8 (= 1.0), rounded to 0.05. A checkpoint not measured yet gets the formula fallback:
active parameters / 27e9, rounded to 0.05, read from its config and logged.

The table is its own registry object, ``reliquary/tasks/token_weights.json`` (``task_registry_store``), beside
``registry.json`` so that no task writer, old or new, can drop or rewind it::

    {"schema": "reliquary/token-weights/v1", "version": 3, "reference": "Qwen/Qwen3.8-27B-FP8@<sha>",
     "weights": {"<repo>@<40-hex commit sha>": 1.0, ...}}

``version`` counts the table's changes and only goes up, so a split can say which table it used. A revision is a
full commit sha: a branch name could resolve to different configs on different validators.

The weight setter reads this table only (no Hub read, no formula). So that an unmeasured checkpoint is still paid,
the admin writes its formula fallback here when it creates an order on it (``with_fallback``), listed under an
optional ``"fallback"`` key until a measure replaces it.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

logger = logging.getLogger(__name__)

TOKEN_WEIGHTS_SCHEMA = "reliquary/token-weights/v1"
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
WEIGHT_STEP = 0.05
# Qwen3.8-27B: the reference's weight is 1.0 by definition, and the fallback scales from its size.
REFERENCE_ACTIVE_PARAMETERS = 27e9

ConfigReader = Callable[[str, str], Mapping[str, Any]]


def _error(message: str) -> Exception:
    from reliquary.shared.task_registry import RegistryError

    return RegistryError(message)


@dataclass(frozen=True)
class TokenWeights:
    version: int = 0
    reference: str | None = None
    weights: Mapping[str, float] = field(default_factory=dict)
    # Checkpoints whose weight is the formula fallback, not a measure.
    fallback: frozenset[str] = frozenset()

    def __post_init__(self):
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))
        object.__setattr__(self, "fallback", frozenset(self.fallback))

    @property
    def empty(self) -> bool:
        return self.version == 0 and self.reference is None and not self.weights


def checkpoint_key(repo: str, revision: str) -> str:
    """``repo@revision`` (a 40-hex commit sha): the checkpoint a job pins, as the table names it."""
    return f"{repo}@{revision}"


def split_checkpoint(key: str) -> tuple[str, str]:
    repo, sep, revision = key.rpartition("@") if isinstance(key, str) else ("", "", "")
    if not sep or not repo or "@" in repo or not _COMMIT_SHA.fullmatch(revision):
        raise _error(f"token weight checkpoint must be repo@<40-hex commit sha>, got {key!r}")
    return repo, revision


def round_weight(value: float) -> float:
    """To the nearest 0.05, with a floor of 0.05 (a choice, not in the spec): a model under about 0.7B active
    parameters would otherwise round to 0, and its tokens would count for nothing."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"a token weight comes from a positive finite ratio, got {value!r}")
    steps = max(1, round(value / WEIGHT_STEP))
    return round(steps * WEIGHT_STEP, 2)


def _is_rounded(value: float) -> bool:
    return abs(value / WEIGHT_STEP - round(value / WEIGHT_STEP)) < 1e-9


def validate_token_weights(table: TokenWeights) -> None:
    if isinstance(table.version, bool) or not isinstance(table.version, int) or table.version < 0:
        raise _error(f"token_weights version must be a non-negative integer, got {table.version!r}")
    for key, weight in table.weights.items():
        split_checkpoint(key)
        if (isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight)
                or weight <= 0 or not _is_rounded(weight)):
            raise _error(f"token weight of {key!r} must be a positive multiple of {WEIGHT_STEP}, got {weight!r}")
    for key in table.fallback:
        if key not in table.weights or key == table.reference:
            raise _error(f"token weight fallback {key!r} must be a weighed checkpoint other than the reference")
    if set(table.weights) - table.fallback and table.reference is None:
        raise _error("token_weights names no reference checkpoint")
    if table.reference is not None:
        split_checkpoint(table.reference)
        if table.weights.get(table.reference) != 1.0:
            raise _error(f"token_weights reference {table.reference!r} must weigh 1.0")


def parse_token_weights(raw: bytes) -> TokenWeights:
    """The ``token_weights.json`` object, checked."""
    try:
        document = json.loads(raw)
    except ValueError as exc:
        raise _error(f"token weight table is not JSON: {exc}") from exc
    keys = {"schema", "version", "reference", "weights"}
    if (not isinstance(document, dict) or set(document) - {"fallback"} != keys
            or document["schema"] != TOKEN_WEIGHTS_SCHEMA or not isinstance(document["weights"], Mapping)
            or not isinstance(document.get("fallback", []), list)
            or not all(isinstance(key, str) for key in document.get("fallback", []))):
        raise _error("token weight table has an unsupported shape")
    table = TokenWeights(version=document["version"], reference=document["reference"], weights=document["weights"],
                         fallback=frozenset(document.get("fallback", [])))
    validate_token_weights(table)
    return table


def render_token_weights(table: TokenWeights) -> bytes:
    validate_token_weights(table)
    document = {"schema": TOKEN_WEIGHTS_SCHEMA, "version": table.version, "reference": table.reference,
                "weights": dict(table.weights)}
    if table.fallback:
        document["fallback"] = sorted(table.fallback)
    return json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def with_weight(table: TokenWeights, checkpoint: str, weight: float, *, reference: bool = False) -> TokenWeights:
    """The table with ``checkpoint`` measured at ``weight`` (rounded), one version up. ``reference=True`` makes it
    the reference, which weighs 1.0; the reference itself is never re-weighted."""
    split_checkpoint(checkpoint)
    if reference:
        if table.reference not in (None, checkpoint):
            raise _error(f"token_weights already has reference {table.reference!r}")
        weight = 1.0
    elif checkpoint == table.reference:
        raise _error(f"{checkpoint!r} is the reference and weighs 1.0")
    updated = TokenWeights(version=table.version + 1, reference=checkpoint if reference else table.reference,
                           weights={**table.weights, checkpoint: round_weight(weight)},
                           fallback=table.fallback - {checkpoint})
    validate_token_weights(updated)
    return updated


def active_parameters(config: Mapping[str, Any]) -> int:
    """Parameters one output token runs through, estimated from a Hugging Face config: attention and MLP per layer
    (a MoE's routed experts per token, its shared experts and router), embeddings and an untied head. A multimodal
    config is read through its ``text_config``.

    Choices: the embeddings count (once if tied, plus the head if untied), as model cards count parameters, so
    the 27e9 reference matches Qwen3.8-27B's own figure. Every attention layer is counted at full-attention shape
    (hybrid linear-attention layers are approximate), and DeepSeek's leading dense layers are not told apart."""
    c = config.get("text_config") or config
    try:
        h, layers, vocab = int(c["hidden_size"]), int(c["num_hidden_layers"]), int(c["vocab_size"])
        heads = int(c["num_attention_heads"])
        kv_heads = int(c.get("num_key_value_heads") or heads)
        head_dim = int(c.get("head_dim") or h // heads)
        attention = 2 * h * heads * head_dim + 2 * h * kv_heads * head_dim
        experts = c.get("num_experts") or c.get("num_local_experts") or c.get("n_routed_experts")
        if experts:
            expert_size = int(c.get("moe_intermediate_size") or c["intermediate_size"])
            mlp = 3 * h * expert_size * int(c["num_experts_per_tok"]) + h * int(experts)
            mlp += 3 * h * int(c.get("shared_expert_intermediate_size") or 0)
            mlp += 3 * h * expert_size * int(c.get("n_shared_experts") or 0)
        else:
            mlp = 3 * h * int(c["intermediate_size"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"config does not give an active parameter count: {exc!r}") from exc
    embeddings = vocab * h * (1 if c.get("tie_word_embeddings", config.get("tie_word_embeddings")) else 2)
    return layers * (attention + mlp) + embeddings


def hub_config(repo: str, revision: str) -> Mapping[str, Any]:
    """A checkpoint's ``config.json`` at its pinned revision, from the Hub (cached locally by huggingface_hub)."""
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(repo, "config.json", revision=revision), encoding="utf-8") as handle:
        return json.load(handle)


def fallback_weight(checkpoint: str, *, read_config: ConfigReader = hub_config) -> float:
    repo, revision = split_checkpoint(checkpoint)
    params = active_parameters(read_config(repo, revision))
    return round_weight(params / REFERENCE_ACTIVE_PARAMETERS)


def with_fallback(table: TokenWeights, checkpoint: str, *, read_config: ConfigReader = hub_config) -> TokenWeights:
    """The table with ``checkpoint``'s formula fallback, flagged, one version up; the table itself when it already
    weighs that checkpoint. Raises if the fallback cannot be computed."""
    if checkpoint in table.weights:
        return table
    weight = fallback_weight(checkpoint, read_config=read_config)
    updated = TokenWeights(version=table.version + 1, reference=table.reference,
                           weights={**table.weights, checkpoint: weight}, fallback=table.fallback | {checkpoint})
    validate_token_weights(updated)
    return updated


def token_weight(table: TokenWeights, checkpoint: str, *, read_config: ConfigReader = hub_config) -> float:
    """The weight of one output token of ``checkpoint``: measured if the table has it, else the fallback, logged.
    Raises if the fallback cannot be computed; a split uses ``resolve_weights``."""
    measured = table.weights.get(checkpoint)
    if measured is not None:
        return measured
    weight = fallback_weight(checkpoint, read_config=read_config)
    logger.warning("token weight of %s not measured (table v%d): fallback %.2f from its active parameters",
                   checkpoint, table.version, weight)
    return weight


def resolve_weights(table: TokenWeights, checkpoints: Iterable[str], *,
                    read_config: ConfigReader = hub_config) -> dict[str, float]:
    """The weight of each checkpoint a split counts, each config read and logged once. Never raises: a checkpoint
    whose weight cannot be had (not repo@sha, config unreadable or without a parameter count) is left out, so
    its tokens are excluded from the split, and logged."""
    weights: dict[str, float] = {}
    for checkpoint in sorted(set(checkpoints)):
        try:
            weights[checkpoint] = token_weight(table, checkpoint, read_config=read_config)
        except Exception as exc:  # noqa: BLE001 -- a split must not stop on one checkpoint
            logger.error("token weight of %s unavailable (table v%d): its tokens are excluded from the split: %r",
                         checkpoint, table.version, exc)
    return weights
