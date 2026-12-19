"""Synthetic PEFT LoRA adapters shaped on a checkpoint's own linear weights, for GPU checks of the LoRA path
(engine, audit) without a trained adapter. Shapes come from the safetensors headers: no tensor is loaded."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PREFIX = "base_model.model."
NOT_SERVED = ("mtp.", "model.visual.")      # draft head and vision tower: outside the served text model


def linear_weights(model_dir: Path) -> dict[str, tuple[int, int]]:
    """Every 2-D ``.weight`` of the checkpoint: module name -> (out, in)."""
    model_dir = Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    files = (sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists()
             else [p.name for p in sorted(model_dir.glob("*.safetensors"))])
    shapes: dict[str, tuple[int, int]] = {}
    for name in files:
        with safe_open(str(model_dir / name), framework="pt") as f:
            for key in f.keys():
                shape = f.get_slice(key).get_shape()
                if key.endswith(".weight") and len(shape) == 2:
                    shapes[key[: -len(".weight")]] = (int(shape[0]), int(shape[1]))
    return shapes


def build_adapter(shapes: dict[str, tuple[int, int]], targets: tuple[str, ...], rank: int, seed: int,
                  b_std: float) -> dict[str, torch.Tensor]:
    """A (rank, in) and B (out, rank) for each text-model module whose name ends with a target; bf16, seeded."""
    g = torch.Generator().manual_seed(seed)
    out: dict[str, torch.Tensor] = {}
    for module in sorted(shapes):
        if not module.endswith(targets) or module.startswith(NOT_SERVED):
            continue
        o, i = shapes[module]
        a = torch.randn(rank, i, generator=g) / math.sqrt(i)
        b = torch.randn(o, rank, generator=g) * b_std
        out[f"{PREFIX}{module}.lora_A.weight"] = a.to(torch.bfloat16)
        out[f"{PREFIX}{module}.lora_B.weight"] = b.to(torch.bfloat16)
    return out


def write_adapter(out_dir: Path, tensors: dict[str, torch.Tensor], *, rank: int, alpha: int,
                  targets: tuple[str, ...], base_model: str) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    config = {"peft_type": "LORA", "r": rank, "lora_alpha": alpha, "target_modules": list(targets),
              "base_model_name_or_path": base_model, "lora_dropout": 0.0, "bias": "none",
              "task_type": "CAUSAL_LM"}
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=1))
