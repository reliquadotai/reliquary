"""A PEFT adapter applied to an HF model with forward hooks, unmerged (LoRA market phase 0)."""
from __future__ import annotations

import copy
import json

import pytest
import torch
from torch import nn

from reliquary.lora.apply import attach_lora
from safetensors.torch import save_file

from reliquary.lora.synthetic import write_adapter

R, ALPHA = 2, 4


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.up = nn.Linear(4, 6, bias=False)
        self.model.down = nn.Linear(6, 4, bias=False)

    def forward(self, x):
        return self.model.down(torch.relu(self.model.up(x)))


def _adapter(tmp_path, modules=("model.up",)):
    g = torch.Generator().manual_seed(0)
    dims = {"model.up": (6, 4), "model.down": (4, 6), "model.nowhere": (4, 4)}
    t = {}
    for m in modules:
        o, i = dims[m]
        t[f"base_model.model.{m}.lora_A.weight"] = torch.randn(R, i, generator=g)
        t[f"base_model.model.{m}.lora_B.weight"] = torch.randn(o, R, generator=g)
    write_adapter(tmp_path / "a", t, rank=R, alpha=ALPHA, targets=modules, base_model="tiny")
    return tmp_path / "a", t


def _model():
    torch.manual_seed(1)
    return Tiny().float()


def test_attached_output_equals_merged_weights(tmp_path):
    path, t = _adapter(tmp_path)
    model, merged = _model(), None
    merged = copy.deepcopy(model)
    a, b = t["base_model.model.model.up.lora_A.weight"], t["base_model.model.model.up.lora_B.weight"]
    with torch.no_grad():
        merged.model.up.weight += (ALPHA / R) * b @ a
    x = torch.randn(3, 4)
    attach_lora(model, path)
    torch.testing.assert_close(model(x), merged(x), atol=1e-5, rtol=1e-5)


def test_detach_restores_the_base_output(tmp_path):
    path, _ = _adapter(tmp_path)
    model = _model()
    x = torch.randn(3, 4)
    base = model(x)
    detach = attach_lora(model, path)
    assert not torch.allclose(model(x), base)
    detach()
    torch.testing.assert_close(model(x), base)


def test_unknown_module_raises_naming_it(tmp_path):
    path, _ = _adapter(tmp_path, modules=("model.up", "model.nowhere"))
    with pytest.raises(KeyError, match="model.nowhere"):
        attach_lora(_model(), path)


def test_untargeted_modules_are_untouched(tmp_path):
    path, _ = _adapter(tmp_path)
    model = _model()
    h = torch.randn(3, 6)
    before = model.model.down(h)
    attach_lora(model, path)
    torch.testing.assert_close(model.model.down(h), before)


def test_checkpoint_language_model_prefix_maps_to_the_text_model(tmp_path):
    # the checkpoint (and so the adapter) says model.language_model.X, the HF text model says model.X
    g = torch.Generator().manual_seed(0)
    t = {"base_model.model.model.language_model.up.lora_A.weight": torch.randn(R, 4, generator=g),
         "base_model.model.model.language_model.up.lora_B.weight": torch.randn(6, R, generator=g)}
    write_adapter(tmp_path / "a", t, rank=R, alpha=ALPHA, targets=("up",), base_model="tiny")
    model = _model()
    h = torch.randn(3, 4)
    before = model.model.up(h)
    attach_lora(model, tmp_path / "a")
    assert not torch.allclose(model.model.up(h), before)


def test_the_text_model_prefix_maps_to_a_checkpoint_loaded_with_its_vision_tower(tmp_path):
    # the other way round: the adapter says model.X, the whole checkpoint holds model.language_model.X
    path, _ = _adapter(tmp_path)
    text, whole = _model(), nn.Module()
    whole.model = nn.Module()
    whole.model.language_model = text.model
    h = torch.randn(3, 4)
    before = text.model.up(h)
    detach = attach_lora(whole, path)
    assert not torch.allclose(text.model.up(h), before)
    detach()
    torch.testing.assert_close(text.model.up(h), before)


def test_bf16_delta_is_fp32_with_one_rounding(tmp_path):
    # vLLM: B pre-scaled in the model dtype, shrink and expand accumulated in fp32, one rounding on the add
    path, t = _adapter(tmp_path)
    model = _model().to(torch.bfloat16)
    x = torch.randn(3, 4).to(torch.bfloat16)
    a = t["base_model.model.model.up.lora_A.weight"].to(torch.bfloat16).float()
    b = (t["base_model.model.model.up.lora_B.weight"].to(torch.bfloat16).float() * (ALPHA / R)).to(torch.bfloat16)
    want = (model.model.up(x).float() + (x.float() @ a.T) @ b.float().T).to(torch.bfloat16)
    attach_lora(model, path)
    assert torch.equal(model.model.up(x), want)


@pytest.mark.parametrize("extra", [{"use_rslora": True}, {"use_dora": True}, {"rank_pattern": {"up": 4}},
                                   {"alpha_pattern": {"up": 8}}, {"modules_to_save": ["lm_head"]}])
def test_unsupported_config_is_refused(tmp_path, extra):
    path, _ = _adapter(tmp_path)
    cfg = json.loads((path / "adapter_config.json").read_text())
    (path / "adapter_config.json").write_text(json.dumps({**cfg, **extra}))
    with pytest.raises(ValueError, match=next(iter(extra))):
        attach_lora(_model(), path)


def test_embedding_lora_is_refused(tmp_path):
    path, t = _adapter(tmp_path)
    save_file({**t, "base_model.model.model.emb.lora_embedding_A": torch.zeros(2, 4)},
              str(path / "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="lora_embedding"):
        attach_lora(_model(), path)
