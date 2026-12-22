"""A base model's linear-weight shapes, read from its safetensors headers (no weights downloaded)."""
from __future__ import annotations

import functools


@functools.lru_cache(maxsize=8)
def hub_base_shapes(repo: str, revision: str) -> dict[str, tuple[int, int]]:
    """Module name -> (out, in) for every 2-D ``.weight`` of the pinned base, as ``lora.synthetic.linear_weights``."""
    from huggingface_hub import HfApi

    meta = HfApi().get_safetensors_metadata(repo, revision=revision)
    shapes: dict[str, tuple[int, int]] = {}
    for file in meta.files_metadata.values():
        for key, info in file.tensors.items():
            if key.endswith(".weight") and len(info.shape) == 2:
                shapes[key[: -len(".weight")]] = (int(info.shape[0]), int(info.shape[1]))
    return shapes
