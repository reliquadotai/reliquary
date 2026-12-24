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


def signed_images(calls, renderer, prompt: str | None = None, *, turns: int | None = None) -> list[str]:
    """The images of an episode, in prompt order: its task prompt's (``prompt``, the frozen task's own text,
    ``reliquary_harness.images.prompt_images``), then its signed call records' (``split_images`` of each output).
    Empty for a harness that shows no images. A native@1 episode's (``NativeTurnRenderer``, built from its record 0):
    its first message's images, then each rendered call record's signed ``images`` (``native.episode_images``). A call
    of the last of its ``turns`` model turns (``max_turns``, ``context_length``, ``episode_closed`` stops) is signed but
    never rendered: its images are not the episode's."""
    if not getattr(renderer, "_images", False):
        return []
    from reliquary_harness.native import NativeTurnRenderer, episode_images

    if isinstance(renderer, NativeTurnRenderer):
        if turns is None:
            raise ValueError("a native episode's images need its model turn count")
        bodies = [call.to_dict() if hasattr(call, "to_dict") else call for call in calls]
        bodies = [body for body in bodies if int(body["turn"]) < int(turns) - 1]
        return episode_images(renderer.env_spec, bodies, renderer.family)
    from reliquary_harness.images import prompt_images, split_images

    first = prompt_images(renderer.spec.user_prompt(prompt))[1] if prompt else []
    mcp = bool(getattr(renderer, "_mcp_images", False))  # openenv-mcp-vl@2: an MCP tool's ImageContent too
    return first + [uri for call in calls for uri in split_images(call.output, mcp)[1]]


def _vision_of(model: Any):
    """The checkpoint's image processor (as ``processor.image_processor``) and image placeholder id, loaded once per
    model. The image processor is transformers' own class (no remote code, Qwen4's included) and the id comes from
    the checkpoint's plain tokenizer (Qwen4: ``tokenizer-compat/``)."""
    cached = getattr(model, "_reliquary_vision", None)
    if cached is None:
        from types import SimpleNamespace

        from transformers import AutoImageProcessor, AutoTokenizer

        from reliquary.shared.modeling import remote_code_compat_dir

        source = model.config._name_or_path
        tokenizer = AutoTokenizer.from_pretrained(remote_code_compat_dir(source) or source)
        pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        if not isinstance(pad, int) or pad == tokenizer.unk_token_id:
            raise ValueError(f"{source}: its tokenizer has no <|image_pad|>")
        cached = (SimpleNamespace(image_processor=AutoImageProcessor.from_pretrained(source)), int(pad))
        model._reliquary_vision = cached
    return cached


def commit_vision(commit: dict, model: Any, *, device: Any = None) -> dict[str, Any] | None:
    """The vision inputs a rollout's forward pass takes: from the signed images admission attached (``images``),
    None for a text rollout."""
    images = commit.get("images")
    if not images:
        return None
    processor, pad = _vision_of(model)
    return vision_inputs(commit["tokens"], images, processor, pad, device=device)


__all__ = ["commit_vision", "signed_images", "vision_inputs"]
