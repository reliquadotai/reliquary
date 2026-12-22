import os

import pytest
from safetensors.torch import load

from reliquary.adapters.normalize import normalize_adapter
from reliquary.adapters.validate import AdapterRefused
from reliquary.lora.synthetic import build_adapter, write_adapter
from reliquary.models.registry import family_by_id as get_family

import io
import tarfile

SHAPES = {"model.language_model.layers.0.self_attn.q_proj": (16, 8)}


def make(tmp_path, name="a"):
    d = tmp_path / name
    write_adapter(d, build_adapter(SHAPES, ("self_attn.q_proj",), 4, 1, 0.1), rank=4, alpha=8,
                  targets=("self_attn.q_proj",), base_model="x")
    return d


def test_normalize_is_deterministic_and_bf16(tmp_path):
    fam = get_family("qwen4-35b-a3b")
    d1, d2 = make(tmp_path, "a"), make(tmp_path, "b")
    os.utime(d2 / "adapter_config.json", (1, 1))
    (b1, h1), (b2, h2) = normalize_adapter(d1, family=fam), normalize_adapter(d2, family=fam)
    assert b1 == b2 and h1 == h2 and len(h1) == 64
    with tarfile.open(fileobj=io.BytesIO(b1)) as tar:
        names = tar.getnames()
        assert names == ["adapter_config.json", "adapter_model.safetensors"]
        assert all(m.mtime == 0 for m in tar.getmembers())
        tensors = load(tar.extractfile("adapter_model.safetensors").read())
    assert tensors and all(t.dtype.is_floating_point and str(t.dtype) == "torch.bfloat16" for t in tensors.values())


def test_normalize_refuses_unserved_family(tmp_path):
    with pytest.raises(AdapterRefused) as e:
        normalize_adapter(make(tmp_path), family=get_family("qwen3-30b-a3b"))
    assert e.value.reason == "family not served"


def test_trainer_export_without_peft_prefix_normalizes_to_the_same_bytes(tmp_path):
    from safetensors.torch import load_file, save_file

    from reliquary.adapters.validate import validate_adapter

    fam = get_family("qwen4-35b-a3b")
    peft, bare = make(tmp_path, "peft"), make(tmp_path, "bare")
    path = bare / "adapter_model.safetensors"
    save_file({k.removeprefix("base_model.model."): t for k, t in load_file(str(path)).items()}, str(path))
    assert validate_adapter(bare, family=fam, base_shapes=SHAPES) == validate_adapter(peft, family=fam, base_shapes=SHAPES)
    assert normalize_adapter(bare, family=fam) == normalize_adapter(peft, family=fam)


def test_a_tensor_named_both_ways_is_refused(tmp_path):
    from safetensors.torch import load_file, save_file

    from reliquary.adapters.validate import validate_adapter

    d = make(tmp_path)
    path = d / "adapter_model.safetensors"
    tensors = load_file(str(path))
    save_file({**tensors, **{k.removeprefix("base_model.model."): t.clone() for k, t in tensors.items()}}, str(path))
    with pytest.raises(AdapterRefused) as e:
        validate_adapter(d, family=get_family("qwen4-35b-a3b"), base_shapes=SHAPES)
    assert e.value.reason == "duplicate tensor names"
