"""A verifier's vision inputs are the ones the engine was given: rebuilt from the episode's own images."""

import base64
import io
import json
import os

import pytest

QWEN35 = os.environ.get("RELIQUARY_QWEN35_PROCESSOR")


def _uri(color):
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (112, 84), color).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


@pytest.mark.skipif(not QWEN35, reason="set RELIQUARY_QWEN35_PROCESSOR to a Qwen3.5 tokenizer+processor dir")
def test_the_verifier_rebuilds_the_engines_pixels_from_the_signed_images():
    import torch
    from reliquary_harness.qwen import load_turn_renderer
    from reliquary_harness.spec import OPENENV_STEP_VL_V1

    from reliquary.shared.vision_inputs import vision_inputs

    turns = load_turn_renderer(QWEN35, ("step",), spec=OPENENV_STEP_VL_V1)
    tok = turns.renderer._tokenizer
    prompt = turns.initial_ids("look")
    completion = tok.encode("<tool_call>\n<function=step>\n<parameter=a>\n1\n</parameter>\n</function>\n"
                            "</tool_call><|im_end|>", add_special_tokens=False)
    text = json.dumps({"observation": {"left": _uri("red"), "right": _uri("blue")}})
    ids = turns.next_prompt(prompt, completion, [text])
    inputs = vision_inputs(ids, turns.images, turns.renderer._processor, turns.image_pad_id)
    items = turns.multi_modal_data.mm_items["image"]
    engine = torch.cat([torch.as_tensor(i["pixel_values"]) for i in items])
    assert torch.equal(inputs["pixel_values"].float(), engine.float())
    assert int(inputs["mm_token_type_ids"].sum()) == ids.count(turns.image_pad_id)
    with pytest.raises(ValueError, match="placeholders"):
        vision_inputs(ids, turns.images[:1], turns.renderer._processor, turns.image_pad_id)
