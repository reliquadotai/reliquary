"""Apply a PEFT LoRA adapter to an HF model with forward hooks, unmerged, as vLLM's LoRA kernels compute it:
B pre-scaled by ``alpha / r`` in the model dtype, ``x @ A.T @ B.T`` accumulated in fp32, one rounding when added
to the base output. The auditor uses it to recompute a miner's draw on an adapter without rewriting the base
weights. Configs it cannot reproduce (rsLoRA, DoRA, per-module ranks, saved modules, embedding LoRA) are refused."""
from __future__ import annotations

import json
from collections.abc import Callable, Container
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

PREFIX = "base_model.model."
VL_TEXT = ("model.language_model.", "model.")      # a text layer in the whole checkpoint, in its text model alone
UNSUPPORTED = ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "modules_to_save")


def base_name(module: str, modules: Container[str]) -> str | None:
    """An adapter's ``module`` as ``modules`` names it, else None: an adapter and a loaded base each name a text layer
    as the whole checkpoint does or as its text model alone."""
    if module in modules:
        return module
    for here, there in (VL_TEXT, VL_TEXT[::-1]):
        if module.startswith(here):
            other = there + module[len(here):]
            return other if other in modules else None
    return None


def attach_lora(model: nn.Module, adapter_dir: Path) -> Callable[[], None]:
    """Hook the adapter's modules; returns a function that removes the hooks. KeyError names the first adapter
    module the model does not have, ValueError an unsupported config (nothing is hooked then)."""
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    for key in UNSUPPORTED:
        if cfg.get(key):
            raise ValueError(f"adapter config {key} is not supported")
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))
    odd = [k for k in tensors if not (k.startswith(PREFIX) and k.endswith((".lora_A.weight", ".lora_B.weight")))]
    if odd:
        raise ValueError(f"unsupported adapter tensor: {odd[0]}")
    modules = dict(model.named_modules())
    pairs: list[tuple[nn.Module, torch.Tensor, torch.Tensor]] = []
    for key in sorted(tensors):
        if not key.endswith(".lora_A.weight"):
            continue
        module = key[len(PREFIX):-len(".lora_A.weight")]
        name = base_name(module, modules)
        if name is None:
            raise KeyError(f"adapter module not in the model: {module}")
        w = modules[name].weight
        a = tensors[key].to(device=w.device, dtype=w.dtype).float()
        b = tensors[key.replace(".lora_A.", ".lora_B.")].to(device=w.device, dtype=w.dtype).float() * scale
        pairs.append((modules[name], a, b.to(w.dtype).float()))
    handles = []
    for target, a, b in pairs:
        def hook(_m, inputs, output, a=a, b=b):
            return (output.float() + (inputs[0].float() @ a.T) @ b.T).to(output.dtype)
        handles.append(target.register_forward_hook(hook))

    def detach() -> None:
        for h in handles:
            h.remove()
    return detach
