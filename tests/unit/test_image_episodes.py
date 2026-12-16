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


class _Call:
    def __init__(self, output):
        self.output = output


class _Renderer:
    def __init__(self, images, mcp=False):
        self._images = images
        self._mcp_images = mcp


def test_signed_images_come_from_the_call_records_in_order_and_only_for_an_image_harness():
    pytest.importorskip("reliquary_harness.images", reason="a sandbox client with image observations")
    from reliquary.shared.vision_inputs import signed_images

    calls = [_Call(json.dumps({"a": _uri("red")})), _Call("no image"),
             _Call(json.dumps({"b": {"type": "image", "data": _uri("blue").split(",", 1)[1], "mime": "image/png"},
                                "c": _uri("green")}))]
    images = signed_images(calls, _Renderer(True))
    assert len(images) == 3 and images[0] == _uri("red") and images[2] == _uri("green")
    assert signed_images(calls, _Renderer(False)) == []


def test_an_mcp_vl_harness_signs_the_images_an_mcp_tool_returns():
    # openenv-mcp-vl@2 shows an MCP ImageContent as an image: the verifier must read the same images back
    pytest.importorskip("reliquary_harness.images", reason="a sandbox client with image observations")
    from reliquary.shared.vision_inputs import signed_images

    image = {"type": "image", "data": _uri("red").split(",", 1)[1], "mimeType": "image/png", "annotations": None}
    calls = [_Call(json.dumps({"content": [{"type": "text", "text": "the canvas"}, image]}))]
    assert signed_images(calls, _Renderer(True, mcp=True)) == [_uri("red")]
    assert signed_images(calls, _Renderer(True)) == []  # openenv-mcp-vl@1 reads it as text, as before


def test_a_text_audit_request_binds_as_before_images_existed():
    from reliquary.eval.protocol import digest
    from reliquary.validator.remote_rl_audit import RlAuditRequest

    base = dict(worker_id="w", version=1, lease_id="l", environment="e", prompt_idx=0, checkpoint=1,
                nonce="ab", prompt_tokens=[1, 2], completions=[[3]], force_spans=[None])
    text = RlAuditRequest(**base)
    assert "images" not in text.bound() and text.group().images is None
    with_images = RlAuditRequest(**base, images=[[_uri("red")]])
    assert with_images.group().images == ((_uri("red"),),)
    assert digest(with_images.bound()) != digest(text.bound())
    with pytest.raises(ValueError):
        RlAuditRequest(**base, images=[[], []])


def test_a_group_packs_its_images_and_a_text_group_packs_as_before():
    import zlib

    from reliquary.validator.rl_buffer import SubmittedGroup

    base = dict(lease_id="l", hotkey="h", environment="e", prompt_idx=0, checkpoint=1, nonce="ab", arrived_at=0.0,
                rewards=(1.0,), truncated=(False,), prompt_tokens=(1,), completions=((2, 3),), force_spans=(None,),
                spans=(((0, 1),),))
    text = SubmittedGroup(**base)
    assert "images" not in json.loads(zlib.decompress(text.pack())) and SubmittedGroup.unpack(text.pack()) == text
    seen = SubmittedGroup(**base, images=((_uri("red"),),))
    assert SubmittedGroup.unpack(seen.pack()) == seen


def test_a_rollout_with_images_trains_in_a_micro_batch_of_its_own():
    from reliquary.validator.training import _pack_by_token_budget

    bins = _pack_by_token_budget([10, 10, 10, 10], 40, frozenset({1}))
    assert [1] in bins and sorted(i for b in bins for i in b) == [0, 1, 2, 3]
    assert all(len(b) == 1 for b in bins if 1 in b)


def test_the_async_trainer_carries_a_groups_images_onto_its_rollouts():
    from reliquary.trainer.async_trainer import training_group
    from reliquary.validator.rl_buffer import SubmittedGroup

    group = SubmittedGroup(lease_id="l", hotkey="h", environment="e", prompt_idx=0, checkpoint=1, nonce="ab",
                           arrived_at=0.0, rewards=(1.0, 0.0), truncated=(False, False), prompt_tokens=(1,),
                           completions=((2, 3), (4, 5)), force_spans=(None, None), spans=(((0, 1),), ((0, 1),)),
                           images=((_uri("red"),), ()))
    rollouts = training_group(group, slot0=0, index=0, uniforms=[[0.5], [0.5]]).rollouts
    assert rollouts[0].commit["images"] == [_uri("red")] and "images" not in rollouts[1].commit


class _Spec:
    @staticmethod
    def user_prompt(text):
        return text


def test_an_episodes_images_start_with_its_task_prompts():
    pytest.importorskip("reliquary_harness.images", reason="a sandbox client with image observations")
    from reliquary.shared.vision_inputs import signed_images

    renderer = _Renderer(True)
    renderer.spec = _Spec()
    prompt = 'Do it.\nInitial observation:\n{"screen":"' + _uri("red") + '"}'
    assert signed_images([_Call(json.dumps({"a": _uri("blue")}))], renderer, prompt) == [_uri("red"), _uri("blue")]


QWEN35_TOKENIZER = os.environ.get("RELIQUARY_TEST_QWEN35_TOKENIZER")


@pytest.mark.skipif(not QWEN35_TOKENIZER, reason="set RELIQUARY_TEST_QWEN35_TOKENIZER to a Qwen3.5 tokenizer+processor dir")
def test_a_native_episodes_signed_images_are_its_first_messages_then_its_call_records():
    from reliquary.environment.agentic_swe import NATIVE_DIGESTS, turn_renderer_for
    from reliquary.shared.vision_inputs import signed_images

    spec = {"format": "reliquary-env/1", "instructions": "", "functions": [
        {"name": "look", "description": "Look.", "parameters": {"type": "object", "properties": {}}}],
        "first_message": [{"type": "image", "data": _uri("red")}, {"type": "text", "text": "Draw it."}],
        "modalities": ["image", "text"]}
    # Each call's images are its signed `images`, never searched for in its output text.
    calls = [{"turn": 0, "output": json.dumps({"a": _uri("green")}), "images": [_uri("blue")]},
             {"turn": 1, "output": "x", "images": [_uri("red")]}]
    vision = turn_renderer_for({"id": "native", "version": "1", "digest": NATIVE_DIGESTS["qwen35"]}, ("functions",),
                               QWEN35_TOKENIZER, {"env_spec": spec})
    assert signed_images(calls, vision, turns=3) == [_uri("red"), _uri("blue"), _uri("red")]
    # The last turn's calls are never rendered (a limit stop): their images are not the episode's.
    assert signed_images(calls, vision, turns=2) == [_uri("red"), _uri("blue")]
    text = turn_renderer_for({"id": "native", "version": "1", "digest": NATIVE_DIGESTS["qwen38"]}, ("functions",),
                             QWEN35_TOKENIZER, {"env_spec": spec})
    assert signed_images(calls, text, turns=3) == []
