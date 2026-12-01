"""The token weight table (docs/design/2026-11-29-base-task-design.md section 8).

A weighted token is an output token times the weight of the checkpoint its job pins. The weight is the measured
H100-seconds per output token of that checkpoint (``scripts/token_weight_bench.py``) over the same for the
reference, Qwen3.8-27B FP8 (= 1.0), rounded to 0.05. A checkpoint not measured yet gets the formula fallback
(active parameters / 27e9, rounded to 0.05, capped at 1.0), written into the table by the admin side
(``admin.token_weight_fallback``).

The table is its own registry object, ``reliquary/tasks/token_weights.json`` (``task_registry_store``), beside
``registry.json`` so that no task writer, old or new, can drop or rewind it::

    {"schema": "reliquary/token-weights/v1", "version": 3, "reference": "Qwen/Qwen3.8-27B-FP8@<sha>",
     "weights": {"<repo>@<40-hex commit sha>": 1.0, ...}}

``version`` counts the table's changes and only goes up, so a split can say which table it used. A revision is a
full commit sha: a branch name could resolve to different configs on different validators.

This module is pure: it reads no file and no Hub, so the consensus side (weight setter, settlers) can import it.
They read this table only. So that an unmeasured checkpoint is still paid, the admin writes its formula fallback
here when it creates an order on it (``with_fallback``), listed under an optional ``"fallback"`` key until a
measure replaces it. A checkpoint whose class gets no fallback is listed under ``"needs_measure"`` with no weight:
its tokens count once the bench measures it.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

TOKEN_WEIGHTS_SCHEMA = "reliquary/token-weights/v1"
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
WEIGHT_STEP = 0.05
# Qwen3.8-27B: the reference's weight is 1.0 by definition, and the fallback scales from its size.
REFERENCE_ACTIVE_PARAMETERS = 27e9
# No fallback weighs more than the reference until a measure says so.
FALLBACK_CAP = 1.0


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
    # Checkpoints with no weight that the bench must measure (no fallback for their class): their tokens do
    # not count until then.
    needs_measure: frozenset[str] = frozenset()

    def __post_init__(self):
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))
        object.__setattr__(self, "fallback", frozenset(self.fallback))
        object.__setattr__(self, "needs_measure", frozenset(self.needs_measure))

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
    for key in table.needs_measure:
        split_checkpoint(key)
        if key in table.weights:
            raise _error(f"token weight needs_measure {key!r} must have no weight")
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
    lists = ("fallback", "needs_measure")
    if (not isinstance(document, dict) or set(document) - set(lists) != keys
            or document["schema"] != TOKEN_WEIGHTS_SCHEMA or not isinstance(document["weights"], Mapping)
            or not all(isinstance(document.get(name, []), list) for name in lists)
            or not all(isinstance(key, str) for name in lists for key in document.get(name, []))):
        raise _error("token weight table has an unsupported shape")
    table = TokenWeights(version=document["version"], reference=document["reference"], weights=document["weights"],
                         fallback=frozenset(document.get("fallback", [])),
                         needs_measure=frozenset(document.get("needs_measure", [])))
    validate_token_weights(table)
    return table


def render_token_weights(table: TokenWeights) -> bytes:
    validate_token_weights(table)
    document = {"schema": TOKEN_WEIGHTS_SCHEMA, "version": table.version, "reference": table.reference,
                "weights": dict(table.weights)}
    if table.fallback:
        document["fallback"] = sorted(table.fallback)
    if table.needs_measure:
        document["needs_measure"] = sorted(table.needs_measure)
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
                           fallback=table.fallback - {checkpoint}, needs_measure=table.needs_measure - {checkpoint})
    validate_token_weights(updated)
    return updated


def with_fallback(table: TokenWeights, checkpoint: str, weight: float | None) -> TokenWeights:
    """The table with ``checkpoint`` at its formula fallback ``weight`` (``admin.token_weight_fallback``), flagged,
    one version up; with ``weight`` None (no fallback for its class), listed ``needs_measure`` with no weight.
    The table itself when it already weighs or lists that checkpoint. A fallback never weighs more than
    ``FALLBACK_CAP``."""
    split_checkpoint(checkpoint)
    if checkpoint in table.weights or checkpoint in table.needs_measure:
        return table
    if weight is None:
        updated = TokenWeights(version=table.version + 1, reference=table.reference, weights=table.weights,
                               fallback=table.fallback, needs_measure=table.needs_measure | {checkpoint})
    else:
        if not weight <= FALLBACK_CAP:
            raise _error(f"a fallback weighs at most {FALLBACK_CAP}, got {weight!r}")
        updated = TokenWeights(version=table.version + 1, reference=table.reference,
                               weights={**table.weights, checkpoint: round_weight(weight)},
                               fallback=table.fallback | {checkpoint}, needs_measure=table.needs_measure)
    validate_token_weights(updated)
    return updated
