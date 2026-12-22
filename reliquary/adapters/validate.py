"""Validate an uploaded PEFT LoRA adapter against a base family before it is served."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch
from safetensors import safe_open

from reliquary.lora.apply import UNSUPPORTED, VL_TEXT
from reliquary.lora.synthetic import PREFIX
from reliquary.models.spec import Family

MAX_BYTES = 2 * 1024**3
_KEY = re.compile(r"^(?P<mod>.+)\.lora_(?P<ab>[AB])\.weight$")


class AdapterRefused(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class ValidAdapter:
    rank: int
    alpha: float
    modules: tuple[str, ...]
    targets: tuple[str, ...]


def read_config(adapter_dir: Path) -> dict:
    """The adapter's config, refusing anything that is not a plain LoRA."""
    path = Path(adapter_dir) / "adapter_config.json"
    try:
        cfg = json.loads(path.read_text())
    except (OSError, ValueError):
        raise AdapterRefused("not a LoRA adapter") from None
    if not isinstance(cfg, dict) or str(cfg.get("peft_type", "")).upper() != "LORA":
        raise AdapterRefused("not a LoRA adapter")
    for key in UNSUPPORTED:
        if cfg.get(key):
            raise AdapterRefused(f"unsupported option: {key}")
    return cfg


def weights_path(adapter_dir: Path) -> Path:
    adapter_dir = Path(adapter_dir)
    path = adapter_dir / "adapter_model.safetensors"
    if not path.is_file():
        if (adapter_dir / "adapter_model.bin").exists():
            raise AdapterRefused("pickle weights refused")
        raise AdapterRefused("not a LoRA adapter")
    if path.stat().st_size > MAX_BYTES:
        raise AdapterRefused("too large")
    return path


def peft_key(key: str) -> str:
    """The PEFT name of an adapter tensor: the trainer's sampler export leaves the ``base_model.model.`` prefix out."""
    return PREFIX + key if key.startswith("model.") else key


def _base_name(module: str, base_shapes: Mapping[str, tuple[int, int]]) -> str | None:
    if module in base_shapes:
        return module
    if module.startswith(VL_TEXT[0]):
        alt = VL_TEXT[1] + module[len(VL_TEXT[0]):]
        return alt if alt in base_shapes else None
    alt = VL_TEXT[0] + module[len(VL_TEXT[1]):] if module.startswith(VL_TEXT[1]) else None
    return alt if alt in base_shapes else None


def validate_adapter(adapter_dir: Path, *, family: Family, base_shapes: Mapping[str, tuple[int, int]]) -> ValidAdapter:
    adapter_dir = Path(adapter_dir)
    allowed = family.lora.allowed_targets if family.lora else ()
    if not allowed:
        raise AdapterRefused("family not served")
    cfg = read_config(adapter_dir)
    path = weights_path(adapter_dir)
    try:
        rank, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
    except (KeyError, TypeError, ValueError):
        raise AdapterRefused("not a LoRA adapter") from None
    if rank <= 0:
        raise AdapterRefused("not a LoRA adapter")
    if rank > family.lora.max_lora_rank:
        raise AdapterRefused(f"rank {rank} over {family.lora.max_lora_rank}")

    shapes: dict[str, dict[str, tuple[int, ...]]] = {}
    try:
        with safe_open(str(path), framework="pt") as f:
            names = [peft_key(k) for k in f.keys()]
            if len(set(names)) != len(names):
                raise AdapterRefused("duplicate tensor names")
            for raw, key in zip(f.keys(), names):
                m = _KEY.match(key)
                if not key.startswith(PREFIX) or not m:
                    raise AdapterRefused("not a LoRA adapter")
                module = m["mod"][len(PREFIX):]
                shapes.setdefault(module, {})[m["ab"]] = tuple(f.get_slice(raw).get_shape())
    except AdapterRefused:
        raise
    except Exception:
        raise AdapterRefused("not a LoRA adapter") from None
    if not shapes:
        raise AdapterRefused("not a LoRA adapter")

    targets: set[str] = set()
    for module in sorted(shapes):
        suffix = next((t for t in allowed if module.endswith("." + t)), None)
        if suffix is None:
            raise AdapterRefused(f"module not allowed: {module}")
        base = _base_name(module, base_shapes)
        if base is None:
            raise AdapterRefused(f"unknown module: {module}")
        pair = shapes[module]
        out, inp = base_shapes[base]
        if pair.get("A") != (rank, inp) or pair.get("B") != (out, rank):
            raise AdapterRefused(f"shape mismatch: {module}")
        targets.add(suffix)

    with safe_open(str(path), framework="pt") as f:
        for key in f.keys():
            if not torch.isfinite(f.get_tensor(key).float()).all():
                raise AdapterRefused("non-finite weights")
    return ValidAdapter(rank, alpha, tuple(sorted(shapes)), tuple(sorted(targets)))
