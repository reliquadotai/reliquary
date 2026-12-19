"""Write K synthetic LoRA adapters shaped on a checkpoint, one per seed, for GPU checks of the LoRA path.

    python scripts/make_test_lora.py /data/models/bf16 /data/adapters \
        --targets self_attn.q_proj self_attn.k_proj self_attn.v_proj self_attn.o_proj --count 8

Writes OUT_DIR/a<seed>/ (adapter_config.json + adapter_model.safetensors) for seeds 1..K and prints the
number of modules each adapter covers. ``--list`` prints the checkpoint's 2-D weight names and shapes instead.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from reliquary.lora.synthetic import build_adapter, linear_weights, write_adapter


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("out_dir", type=Path, nargs="?")
    ap.add_argument("--targets", nargs="+", default=["self_attn.q_proj", "self_attn.k_proj",
                                                     "self_attn.v_proj", "self_attn.o_proj"])
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--b-std", type=float, default=0.02)
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    shapes = linear_weights(a.model_dir)
    if a.list:
        for name, shape in sorted(shapes.items()):
            print(name, *shape)
        return 0
    if a.out_dir is None:
        ap.error("out_dir is required unless --list")
    targets = tuple(a.targets)
    for seed in range(1, a.count + 1):
        tensors = build_adapter(shapes, targets, a.rank, seed, a.b_std)
        if not tensors:
            ap.error(f"no module ends with any of {targets}")
        write_adapter(a.out_dir / f"a{seed}", tensors, rank=a.rank, alpha=a.alpha, targets=targets,
                      base_model=a.base_model)
        print(json.dumps({"adapter": f"a{seed}", "modules": len(tensors) // 2}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
