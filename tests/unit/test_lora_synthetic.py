"""Synthetic PEFT adapters shaped on a checkpoint's own weights (LoRA market phase 0)."""
from __future__ import annotations

import json

import torch
from safetensors.torch import load_file, save_file

from reliquary.lora.synthetic import build_adapter, linear_weights, write_adapter

LAYERS = 2


def _checkpoint(tmp_path):
    """Two shards: per layer a q_proj (8 x 4), an o_proj (4 x 8) and a 1-D norm."""
    shards = {"model-00001-of-00002.safetensors": {}, "model-00002-of-00002.safetensors": {}}
    names = list(shards)
    for i in range(LAYERS):
        shard = shards[names[i % 2]]
        shard[f"model.layers.{i}.self_attn.q_proj.weight"] = torch.zeros(8, 4)
        shard[f"model.layers.{i}.self_attn.o_proj.weight"] = torch.zeros(4, 8)
        shard[f"model.layers.{i}.input_layernorm.weight"] = torch.zeros(4)
    weight_map = {}
    for name, tensors in shards.items():
        save_file(tensors, str(tmp_path / name))
        weight_map.update({k: name for k in tensors})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return tmp_path


def test_linear_weights_reads_shapes_from_headers(tmp_path):
    shapes = linear_weights(_checkpoint(tmp_path))
    assert shapes["model.layers.0.self_attn.q_proj"] == (8, 4)
    assert shapes["model.layers.1.self_attn.o_proj"] == (4, 8)
    assert not any("layernorm" in k for k in shapes)
    assert len(shapes) == 2 * LAYERS


def test_adapter_keys_follow_the_checkpoint_weights(tmp_path):
    t = build_adapter(linear_weights(_checkpoint(tmp_path)), ("self_attn.q_proj",), rank=2, seed=1, b_std=0.02)
    assert sorted(t) == sorted(f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_{x}.weight"
                               for i in range(LAYERS) for x in "AB")


def test_adapter_shapes_match_weight_shapes(tmp_path):
    t = build_adapter(linear_weights(_checkpoint(tmp_path)), ("self_attn.o_proj",), rank=2, seed=1, b_std=0.02)
    assert t["base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight"].shape == (2, 8)
    assert t["base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight"].shape == (4, 2)


def test_same_seed_same_adapter(tmp_path):
    shapes = linear_weights(_checkpoint(tmp_path))
    a = build_adapter(shapes, ("self_attn.q_proj",), rank=2, seed=7, b_std=0.02)
    b = build_adapter(shapes, ("self_attn.q_proj",), rank=2, seed=7, b_std=0.02)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_other_seed_other_adapter(tmp_path):
    shapes = linear_weights(_checkpoint(tmp_path))
    a = build_adapter(shapes, ("self_attn.q_proj",), rank=2, seed=7, b_std=0.02)
    b = build_adapter(shapes, ("self_attn.q_proj",), rank=2, seed=8, b_std=0.02)
    assert any(not torch.equal(a[k], b[k]) for k in a)


def test_b_is_nonzero_and_small(tmp_path):
    t = build_adapter(linear_weights(_checkpoint(tmp_path)), ("self_attn.q_proj",), rank=2, seed=1, b_std=0.02)
    for k, v in t.items():
        if k.endswith("lora_B.weight"):
            assert 0 < v.float().abs().max() < 10 * 0.02


def test_write_adapter_round_trips(tmp_path):
    t = build_adapter(linear_weights(_checkpoint(tmp_path)), ("self_attn.q_proj",), rank=2, seed=1, b_std=0.02)
    out = tmp_path / "a1"
    write_adapter(out, t, rank=2, alpha=4, targets=("self_attn.q_proj",), base_model="Qwen/Qwen4-35B-A3B")
    cfg = json.loads((out / "adapter_config.json").read_text())
    assert cfg["r"] == 2 and cfg["lora_alpha"] == 4 and cfg["peft_type"] == "LORA"
    assert cfg["target_modules"] == ["self_attn.q_proj"]
    assert cfg["base_model_name_or_path"] == "Qwen/Qwen4-35B-A3B"
    back = load_file(str(out / "adapter_model.safetensors"))
    assert all(torch.equal(back[k], t[k]) for k in t)


def test_adapter_skips_mtp_and_vision_modules():
    shapes = {"model.language_model.layers.0.self_attn.q_proj": (8, 4), "mtp.layers.0.self_attn.q_proj": (8, 4),
              "model.visual.blocks.0.self_attn.q_proj": (8, 4)}
    keys = build_adapter(shapes, ("self_attn.q_proj",), rank=2, seed=1, b_std=0.02)
    assert {k.split(".lora_")[0] for k in keys} == {"base_model.model.model.language_model.layers.0.self_attn.q_proj"}
