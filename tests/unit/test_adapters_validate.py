import json

import pytest
import torch
from safetensors.torch import save_file

from reliquary.adapters.validate import AdapterRefused, validate_adapter
from reliquary.lora.synthetic import build_adapter, write_adapter
from reliquary.models.registry import family_by_id as get_family

L = "model.language_model.layers.0."
SHAPES = {
    L + "self_attn.q_proj": (16, 8),
    L + "linear_attn.out_proj": (8, 12),
    L + "shared_expert.up_proj": (10, 8),
    L + "mlp_hyper_connection.input_mix_weight_up": (4, 8),
}
TARGETS = ("self_attn.q_proj", "linear_attn.out_proj", "shared_expert.up_proj")


@pytest.fixture
def family():
    return get_family("qwen4-35b-a3b")


def make(tmp_path, *, targets=TARGETS, rank=4, shapes=SHAPES, name="a"):
    d = tmp_path / name
    write_adapter(d, build_adapter(shapes, targets, rank, 1, 0.1), rank=rank, alpha=8, targets=targets,
                  base_model="x")
    return d


def refused(d, family, shapes=SHAPES):
    with pytest.raises(AdapterRefused) as e:
        validate_adapter(d, family=family, base_shapes=shapes)
    return e.value.reason


def test_valid_qwen4_adapter_passes(tmp_path, family):
    v = validate_adapter(make(tmp_path), family=family, base_shapes=SHAPES)
    assert (v.rank, v.alpha) == (4, 8.0)
    assert v.targets == tuple(sorted(TARGETS))
    assert len(v.modules) == 3


def test_vl_prefix_mapping(tmp_path, family):
    shapes = {k.replace("model.language_model.", "model."): v for k, v in SHAPES.items()}
    assert validate_adapter(make(tmp_path), family=family, base_shapes=shapes).rank == 4


def test_refuses_a_layer_under_both_its_names(tmp_path, family):
    whole = build_adapter(SHAPES, TARGETS, 4, 1, 0.1)
    text = {k.replace("model.language_model.", "model."): v.clone() for k, v in whole.items()}
    write_adapter(tmp_path / "text", text, rank=4, alpha=8, targets=TARGETS, base_model="x")
    write_adapter(tmp_path / "both", {**whole, **text}, rank=4, alpha=8, targets=TARGETS, base_model="x")
    assert validate_adapter(tmp_path / "text", family=family, base_shapes=SHAPES).rank == 4
    assert refused(tmp_path / "both", family) == "duplicate tensor names"


def test_refuses_disallowed_target_naming_it(tmp_path, family):
    d = make(tmp_path, targets=TARGETS + ("input_mix_weight_up",))
    assert refused(d, family) == f"module not allowed: {L}mlp_hyper_connection.input_mix_weight_up"


def test_refuses_rank_over_max(tmp_path, family):
    assert refused(make(tmp_path, rank=33, shapes={L + "self_attn.q_proj": (16, 64)}, targets=TARGETS[:1]),
                   family) == "rank 33 over 32"


@pytest.mark.parametrize("key", ["use_dora", "use_rslora"])
def test_refuses_dora_and_rslora(tmp_path, family, key):
    d = make(tmp_path)
    cfg = json.loads((d / "adapter_config.json").read_text())
    cfg[key] = True
    (d / "adapter_config.json").write_text(json.dumps(cfg))
    assert refused(d, family) == f"unsupported option: {key}"


def test_refuses_shape_mismatch(tmp_path, family):
    d = make(tmp_path, shapes={**SHAPES, L + "self_attn.q_proj": (16, 9)})
    assert refused(d, family) == f"shape mismatch: {L}self_attn.q_proj"


def test_refuses_unknown_module(tmp_path, family):
    d = make(tmp_path, shapes={**SHAPES, "model.language_model.layers.1.self_attn.q_proj": (16, 8)})
    assert refused(d, family) == "unknown module: model.language_model.layers.1.self_attn.q_proj"


def test_refuses_pickle_only_adapter(tmp_path, family):
    d = make(tmp_path)
    (d / "adapter_model.safetensors").rename(d / "adapter_model.bin")
    assert refused(d, family) == "pickle weights refused"


def test_refuses_not_a_lora(tmp_path, family):
    d = tmp_path / "empty"
    d.mkdir()
    assert refused(d, family) == "not a LoRA adapter"


def test_refuses_nan(tmp_path, family):
    d = make(tmp_path)
    t = {k: v.clone() for k, v in __import__("safetensors.torch", fromlist=["x"]).load_file(
        str(d / "adapter_model.safetensors")).items()}
    next(iter(t.values()))[0, 0] = float("nan")
    save_file(t, str(d / "adapter_model.safetensors"))
    assert refused(d, family) == "non-finite weights"


def test_refuses_too_large(tmp_path, family, monkeypatch):
    import reliquary.adapters.validate as v

    monkeypatch.setattr(v, "MAX_BYTES", 10)
    assert refused(make(tmp_path), family) == "too large"


def test_refuses_family_without_targets(tmp_path):
    with pytest.raises(AdapterRefused):
        validate_adapter(make(tmp_path), family=get_family("qwen3-30b-a3b"), base_shapes=SHAPES)
