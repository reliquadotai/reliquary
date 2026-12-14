"""One registry of model families, read by every task type."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from reliquary.constants import MOE_ARCHITECTURES, SUPPORTED_ARCHITECTURES, architecture_of

Task = Literal["batch", "eval", "agentic", "rl_tinker", "rl_full"]
State = Literal["open", "early_access", "closed"]
TASKS: tuple[Task, ...] = ("batch", "eval", "agentic", "rl_tinker", "rl_full")
SCHEMA = "reliquary/models/v1"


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
class TinkerSpec:
    gpu_families: tuple[str, ...]
    tp: int
    max_lora_rank: int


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
    tinker: TinkerSpec | None


def validate(families: Sequence[Family]) -> None:
    seen_ids: set[str] = set()
    seen_shapes: dict[tuple[str, int, int], str] = {}
    seen_repos: dict[str, str] = {}
    for f in families:
        if f.id in seen_ids:
            raise ValueError(f"{f.id}: duplicate id")
        seen_ids.add(f.id)
        key = (f.architecture, f.shape.hidden_size, f.shape.num_layers)
        if key in seen_shapes:
            raise ValueError(f"{f.id}: shape {key} already used by {seen_shapes[key]}")
        seen_shapes[key] = f.id
        if f.architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(f"{f.id}: architecture {f.architecture} not in SUPPORTED_ARCHITECTURES")
        for b in f.bases:
            if b.repo in seen_repos and seen_repos[b.repo] != f.id:
                raise ValueError(f"{f.id}: repo {b.repo} already listed by {seen_repos[b.repo]}")
            seen_repos[b.repo] = f.id
        for task, state in f.tasks.items():
            if task not in TASKS:
                raise ValueError(f"{f.id}: unknown task {task}")
            if state not in ("open", "early_access", "closed"):
                raise ValueError(f"{f.id}: invalid state {state!r} for {task}")
        for task in TASKS:
            if task not in f.tasks:
                raise ValueError(f"{f.id}: no state for task {task}")
        st = f.tasks
        if f.shape.experts and f.architecture not in MOE_ARCHITECTURES and any(
            s != "closed" for s in st.values()
        ):
            raise ValueError(f"{f.id}: experts on a non-MoE architecture with a task not closed")
        if st["agentic"] == "open" and not f.renderer:
            raise ValueError(f"{f.id}: agentic open without renderer")
        if st["rl_tinker"] == "open" and f.tinker is None:
            raise ValueError(f"{f.id}: rl_tinker open without tinker block")
        if st["rl_full"] != "closed" and not f.rl_fit:
            raise ValueError(f"{f.id}: rl_full not closed without rl_fit")
        if any(st[t] != "closed" for t in ("rl_tinker", "rl_full")) and any(
            b.miles_model_type is None for b in f.bases
        ):
            raise ValueError(f"{f.id}: rl task not closed with a base lacking miles_model_type")


def _load() -> tuple[Family, ...]:
    from reliquary.models.families import FAMILIES as raw

    validate(raw)
    return tuple(raw)


FAMILIES: tuple[Family, ...] = _load()


def family_by_id(id: str) -> Family | None:
    return next((f for f in FAMILIES if f.id == id), None)


def family_for_shape(architecture: str, hidden_size: int, num_layers: int) -> Family | None:
    return next(
        (
            f
            for f in FAMILIES
            if (f.architecture, f.shape.hidden_size, f.shape.num_layers)
            == (architecture, hidden_size, num_layers)
        ),
        None,
    )


def family_for_repo(repo: str) -> Family | None:
    return next((f for f in FAMILIES if any(b.repo == repo for b in f.bases)), None)


def shape_of(config: Mapping) -> tuple[str, int, int] | None:
    arch = architecture_of(dict(config))
    text = config.get("text_config") or {}
    hidden = text.get("hidden_size", config.get("hidden_size"))
    layers = text.get("num_hidden_layers", config.get("num_hidden_layers"))
    if arch is None or hidden is None or layers is None:
        return None
    return arch, int(hidden), int(layers)


def to_document() -> dict:
    return {
        "schema": SCHEMA,
        "families": [
            {
                "id": f.id,
                "label": f.label,
                "architecture": f.architecture,
                "shape": {
                    "hidden_size": f.shape.hidden_size,
                    "num_layers": f.shape.num_layers,
                    "experts": f.shape.experts,
                },
                "params_b": {"total": f.params_b_total, "active": f.params_b_active},
                "bases": [
                    {"repo": b.repo, "revision": b.revision, "miles_model_type": b.miles_model_type}
                    for b in f.bases
                ],
                "tasks": dict(f.tasks),
                "renderer": f.renderer,
                "rl_fit": [
                    {
                        "gpu": r.gpu,
                        "gpu_count": r.gpu_count,
                        "tp": r.tp,
                        "max_context": r.max_context,
                        "tokens_per_hour": r.tokens_per_hour,
                        "measured": r.measured,
                    }
                    for r in f.rl_fit
                ],
                "tinker": None
                if f.tinker is None
                else {
                    "gpu_families": list(f.tinker.gpu_families),
                    "tp": f.tinker.tp,
                    "max_lora_rank": f.tinker.max_lora_rank,
                },
            }
            for f in FAMILIES
        ],
    }
