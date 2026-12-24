"""An image episode prompt as the managed loop's Tinker model input (text and ImageChunks), and its coalescing key."""
from __future__ import annotations

import base64
import io

import pytest

from reliquary.lora_rl.image_inputs import image_chunk_part, model_input_parts

PAD = 248056


def _uri(fmt="PNG", size=(32, 32), color=(200, 30, 40)):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    kind = {"PNG": "png", "JPEG": "jpeg", "WEBP": "webp"}[fmt]
    return f"data:image/{kind};base64," + base64.b64encode(buf.getvalue()).decode(), buf.getvalue()


def test_each_pad_run_becomes_one_image_part_between_its_text():
    a, a_bytes = _uri()
    b, b_bytes = _uri("JPEG")
    parts = model_input_parts([1, 2, PAD, PAD, PAD, 3, PAD, 4], [a, b], PAD)
    assert parts == [("text", [1, 2]), ("image", (a_bytes, "png", 3)), ("text", [3]),
                     ("image", (b_bytes, "jpeg", 1)), ("text", [4])]
    assert model_input_parts([1, 2], [], None) == [("text", [1, 2])]


def test_runs_and_images_must_agree():
    a, _ = _uri()
    with pytest.raises(ValueError, match="more image runs"):
        model_input_parts([PAD, 1, PAD, 2], [a], PAD)
    with pytest.raises(ValueError, match="1 image runs for 2"):
        model_input_parts([1, PAD, 2], [a, a], PAD)
    with pytest.raises(ValueError, match="pad id"):
        model_input_parts([1, 2], [a], None)


def test_a_webp_image_goes_as_png_of_the_same_pixels():
    from PIL import Image

    uri, _ = _uri("WEBP", color=(10, 90, 200))
    data, fmt = image_chunk_part(uri)
    assert fmt == "png"
    raw = base64.b64decode(uri.split(",", 1)[1])
    assert Image.open(io.BytesIO(data)).convert("RGB").tobytes() == Image.open(io.BytesIO(raw)).convert("RGB").tobytes()
    with pytest.raises(ValueError, match="data URI"):
        image_chunk_part("https://x/a.png")


def test_the_model_input_and_its_key_hold_each_images_digest():
    pytest.importorskip("tinker")
    from reliquary.lora_rl.image_inputs import episode_model_input, prompt_key

    a, _ = _uri()
    b, _ = _uri(color=(1, 2, 3))
    shown = episode_model_input([1, PAD, PAD, 2], [a], PAD)
    assert [c.type for c in shown.chunks] == ["encoded_text", "image", "encoded_text"]
    assert shown.length == 4 and shown.chunks[1].expected_tokens == 2
    assert prompt_key(shown) != prompt_key(episode_model_input([1, PAD, PAD, 2], [b], PAD))
    assert prompt_key(episode_model_input([1, 2])) == (1, 2)
