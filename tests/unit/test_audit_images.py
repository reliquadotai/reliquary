"""The audit side of image episodes: the wire item, the vision inputs from Qwen4's image processor, the forward of a
sequence with images through the whole multimodal model (text through its language model alone)."""
from __future__ import annotations

import base64
import io
import os
from types import SimpleNamespace

import pytest
import torch

from reliquary.shared.modeling import VISION_AUDIT_MARK
from reliquary.validator import corpus_audit
from reliquary.validator.corpus_audit_protocol import AuditItem


def _png(width=512, height=512, color=(200, 30, 40)):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_an_item_carries_data_uri_images_only():
    item = {"tokens": [1, 2, 3], "prompt_len": 1, "proofs": [], "draw": None}
    assert AuditItem.model_validate({**item, "images": ["data:image/png;base64,AA"]}).images == [
        "data:image/png;base64,AA"]
    assert AuditItem.model_validate(item).images is None
    for bad in (["https://x/a.png"], []):
        with pytest.raises(ValueError):
            AuditItem.model_validate({**item, "images": bad})


class _Out:
    def __init__(self, hidden):
        self.last_hidden_state = hidden


class _Part(torch.nn.Module):
    """A decoder that records its call and returns position-coded hidden states."""

    def __init__(self, name, calls):
        super().__init__()
        self.name, self.calls = name, calls
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, use_cache=False, **kw):
        self.calls.append((self.name, sorted(kw)))
        n = input_ids.shape[1]
        return _Out(torch.arange(n, dtype=torch.float32)[None, :, None].expand(input_ids.shape[0], n, 4))


class _VisionModel(torch.nn.Module):
    def __init__(self, calls):
        super().__init__()
        self.model = _Part("multimodal", calls)
        self.model.language_model = _Part("language", calls)
        self.embed = torch.nn.Embedding(100, 4)
        setattr(self, VISION_AUDIT_MARK, True)

    def get_input_embeddings(self):
        return self.embed


def test_a_vision_models_text_goes_through_its_language_model_and_an_image_sequence_through_the_whole():
    calls = []
    model = _VisionModel(calls)
    [rows] = corpus_audit.batch_completion_hidden_states(model, [([1, 2, 3, 4], 2)])
    assert calls == [("language", ["attention_mask"])] and rows[:, 0].tolist() == [1.0, 2.0]
    calls.clear()
    inputs = {"pixel_values": torch.zeros(4, 3), "image_grid_thw": torch.tensor([[1, 2, 2]])}
    with corpus_audit.vision(inputs):
        [rows] = corpus_audit.batch_completion_hidden_states(model, [([1, 2, 3, 4], 2)])
        with pytest.raises(ValueError, match="alone"):
            corpus_audit.batch_completion_hidden_states(model, [([1, 2, 3], 1), ([1, 2, 3], 1)])
    assert calls == [("multimodal", ["attention_mask", "image_grid_thw", "pixel_values"])]
    assert rows[:, 0].tolist() == [1.0, 2.0]
    calls.clear()
    corpus_audit.batch_completion_hidden_states(model, [([1, 2, 3], 1)])
    assert calls == [("language", ["attention_mask"])], "the vision inputs end with their block"


CHECKPOINT = os.environ.get("RELIQUARY_TEST_QWEN4_CHECKPOINT")


@pytest.mark.skipif(not CHECKPOINT, reason="set RELIQUARY_TEST_QWEN4_CHECKPOINT (preprocessor_config.json, "
                                           "tokenizer-compat/)")
def test_qwen4s_vision_inputs_come_from_its_own_image_processor_and_plain_tokenizer():
    from reliquary.shared.vision_inputs import commit_vision

    model = SimpleNamespace(config=SimpleNamespace(_name_or_path=CHECKPOINT))
    pad = 248056
    tokens = [9] + [pad] * 256 + [8] + [pad] * 96 + [7, 6]
    out = commit_vision({"tokens": tokens, "images": [_png(), _png(256, 384)]}, model)
    assert out["image_grid_thw"].tolist() == [[1, 32, 32], [1, 24, 16]]
    assert out["pixel_values"].shape[0] == 32 * 32 + 24 * 16
    assert int(out["mm_token_type_ids"].sum()) == 256 + 96 and out["mm_token_type_ids"].shape == (1, len(tokens))
    with pytest.raises(ValueError, match="placeholders"):
        commit_vision({"tokens": tokens, "images": [_png()]}, model)
