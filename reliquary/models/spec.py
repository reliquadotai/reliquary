"""The registry's plain data types: no import of reliquary.constants, so protocol.profiles can read the families."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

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
