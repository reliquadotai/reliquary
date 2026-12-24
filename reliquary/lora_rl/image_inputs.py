"""An episode prompt that shows images, as a Tinker model input: its text between one ``ImageChunk`` per image
placeholder run, in prompt order. The gateway writes the pad id back into each run and sends the images to the
miners, so the tokens and pixels it trains on are the ones the miners sampled."""
from __future__ import annotations

import base64
import binascii
import io

# Tinker's ImageChunk formats; another format (WebP) goes as PNG of the same pixels
CHUNK_FORMATS = {"png": "png", "jpeg": "jpeg", "jpg": "jpeg"}


def image_chunk_part(uri: str) -> tuple[bytes, str]:
    """A data URI image -> (bytes, ImageChunk format)."""
    header, sep, payload = str(uri).partition(",")
    if not sep or not header.startswith("data:image/") or not header.endswith(";base64"):
        raise ValueError("an episode image is a base64 data URI")
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"an episode image is not base64: {exc}") from None
    kind = header[len("data:image/"):-len(";base64")].lower()
    if kind in CHUNK_FORMATS:
        return data, CHUNK_FORMATS[kind]
    from PIL import Image

    image = Image.open(io.BytesIO(data))
    image.load()
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue(), "png"


def model_input_parts(ids, images, pad: int | None) -> list[tuple[str, object]]:
    """``[("text", tokens) | ("image", (bytes, format, run length))]``; one image per pad run."""
    ids = [int(t) for t in ids]
    if not images:
        return [("text", ids)]
    if pad is None:
        raise ValueError("a prompt with images needs the renderer's image pad id")
    parts, text, k, i = [], [], 0, 0
    while i < len(ids):
        if ids[i] != pad:
            text.append(ids[i])
            i += 1
            continue
        start = i
        while i < len(ids) and ids[i] == pad:
            i += 1
        if k >= len(images):
            raise ValueError(f"the prompt has more image runs than its {len(images)} images")
        if text:
            parts.append(("text", text))
            text = []
        data, fmt = image_chunk_part(images[k])
        parts.append(("image", (data, fmt, i - start)))
        k += 1
    if k != len(images):
        raise ValueError(f"the prompt has {k} image runs for {len(images)} images")
    if text:
        parts.append(("text", text))
    return parts


def episode_model_input(ids, images=(), pad: int | None = None):
    """``tinker.ModelInput`` of a prompt: plain tokens, or text and image chunks."""
    from tinker import types

    if not images:
        return types.ModelInput.from_ints([int(t) for t in ids])
    chunks = []
    for kind, value in model_input_parts(ids, images, pad):
        if kind == "text":
            chunks.append(types.EncodedTextChunk(tokens=value))
        else:
            data, fmt, length = value
            chunks.append(types.ImageChunk(data=data, format=fmt, expected_tokens=length))
    return types.ModelInput(chunks=chunks)


def prompt_key(model_input) -> tuple:
    """A hashable key of a model input: text tokens, and each image's bytes digest and run length."""
    import hashlib

    key = []
    for chunk in model_input.chunks:
        tokens = getattr(chunk, "tokens", None)
        if tokens is not None:
            key.extend(int(t) for t in tokens)
        else:
            key.append(("image", hashlib.sha256(chunk.data).hexdigest(), int(chunk.expected_tokens or 0)))
    return tuple(key)
