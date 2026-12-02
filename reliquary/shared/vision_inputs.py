"""The vision inputs of a rollout whose tokens hold image placeholders, as a verifier's forward pass takes them.

The images are the episode's own, read from its signed records (``reliquary_harness.images.split_images`` of each
observation, in order), never what a miner says it showed: the processor of the checkpoint turns them into pixel
values and grids, and ``mm_token_type_ids`` marks the placeholder positions for the model's multimodal positions.
Measured on Qwen3.5-0.8B: a forward pass with these inputs matches the vLLM engine's logprobs to bf16 noise
(max 0.16 over 40 tokens), and is 4.2 off without them.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def vision_inputs(tokens: Sequence[int], images: Sequence[str], processor: Any, image_pad_id: int,
                  *, device: Any = None) -> dict[str, Any]:
    """``pixel_values``, ``image_grid_thw`` and ``mm_token_type_ids`` for ``tokens`` (one row) and ``images``
    (data URIs, in prompt order). ValueError when the placeholders are not the images' own count."""
    import torch

    from reliquary_harness.images import decode_image

    if not images:
        raise ValueError("a rollout with vision inputs has images")
    out = processor.image_processor(images=[decode_image(uri) for uri in images], return_tensors="pt")
    merge = int(processor.image_processor.merge_size)
    expected = int(sum(int(g.prod()) // (merge * merge) for g in out["image_grid_thw"]))
    row = torch.tensor([list(tokens)], dtype=torch.long)
    if int((row == image_pad_id).sum()) != expected:
        raise ValueError(f"the rollout holds {int((row == image_pad_id).sum())} image placeholders, its images "
                         f"{expected}")
    inputs = {"pixel_values": out["pixel_values"], "image_grid_thw": out["image_grid_thw"],
              "mm_token_type_ids": (row == image_pad_id).long()}
    return {k: v.to(device) for k, v in inputs.items()} if device is not None else inputs


__all__ = ["vision_inputs"]
