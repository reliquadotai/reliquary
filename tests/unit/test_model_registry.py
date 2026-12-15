import json
from dataclasses import replace

import pytest

from reliquary.models import registry as r


def test_launch_families_task_states():
    nine, big = r.family_by_id("qwen3.5-9b"), r.family_by_id("qwen3.8-27b")
    assert dict(nine.tasks) == {"batch": "open", "eval": "open", "agentic": "open",
                                "rl_lora": "open", "rl_full": "early_access"}
    assert dict(big.tasks) == {"batch": "open", "eval": "open", "agentic": "open",
                               "rl_lora": "early_access", "rl_full": "early_access"}


def test_every_other_family_is_early_access_only():
    for f in r.FAMILIES:
        if f.id not in ("qwen3.5-9b", "qwen3.8-27b"):
            assert set(f.tasks.values()) <= {"early_access", "closed"}


def test_shape_lookup_finds_a_fine_tune():
    cfg = {"architectures": ["Qwen3_5ForConditionalGeneration"],
           "text_config": {"hidden_size": 4096, "num_hidden_layers": 32}}
    assert r.family_for_shape(*r.shape_of(cfg)).id == "qwen3.5-9b"


def test_27b_family_lists_its_base():
    assert r.family_for_repo("Qwen/Qwen3.8-27B").id == "qwen3.8-27b"
    assert r.family_for_repo("qwen/qwen3.8-27b") is None


def _closed(f, **kw):
    return replace(f, tasks={t: "closed" for t in r.TASKS}, **kw)


def _with(f, **tasks):
    return replace(f, tasks={**{t: "closed" for t in r.TASKS}, **tasks})


def test_validation_accepts_shipped_families():
    r.validate(r.FAMILIES)


def test_validation_rejects_duplicate_shape():
    f = r.family_by_id("qwen3.5-9b")
    with pytest.raises(ValueError):
        r.validate([f, replace(f, id="other")])


def test_validation_rejects_agentic_open_without_renderer():
    f = _with(r.family_by_id("qwen3.5-9b"), agentic="open")
    with pytest.raises(ValueError):
        r.validate([replace(f, renderer=None)])


def test_validation_rejects_rl_lora_open_without_lora():
    f = _with(r.family_by_id("qwen3.5-9b"), rl_lora="open")
    with pytest.raises(ValueError, match="rl_lora not closed without lora block"):
        r.validate([replace(f, lora=None)])


def test_validation_rejects_rl_full_without_rl_fit():
    f = _with(r.family_by_id("qwen3.5-9b"), rl_full="early_access")
    with pytest.raises(ValueError):
        r.validate([replace(f, rl_fit=())])


def test_validation_rejects_rl_without_miles_type():
    f = r.family_by_id("qwen3.5-9b")
    bad = replace(f.bases[0], miles_model_type=None)
    with pytest.raises(ValueError, match="miles_model_type"):
        r.validate([replace(f, bases=(bad,))])


def test_validation_rejects_unsupported_architecture():
    f = _with(r.family_by_id("qwen3.5-9b"), batch="open")
    with pytest.raises(ValueError):
        r.validate([replace(f, architecture="NopeForCausalLM")])


def test_validation_rejects_experts_on_non_moe_architecture():
    f = r.family_by_id("qwen3-8b")
    with pytest.raises(ValueError):
        r.validate([replace(f, shape=replace(f.shape, experts=8))])


def test_to_document_shape():
    doc = r.to_document()
    assert doc["schema"] == "reliquary/models/v1"
    assert len(doc["families"]) == len(r.FAMILIES)
    d = next(x for x in doc["families"] if x["id"] == "qwen3.8-27b")
    assert d["shape"] == {"hidden_size": 5120, "num_layers": 64, "experts": None}
    assert d["params_b"] == {"total": 27, "active": 27}
    assert d["bases"][0]["miles_model_type"] == "qwen3.8-27B"
    assert d["rl_fit"][0]["measured"] is True
    assert d["lora"] == {"gpu_families": ["H200", "B200"], "tp": 2, "max_lora_rank": 32,
                         "renderer_thinking": "qwen3_8_xhigh_reasoning",
                         "renderer_no_thinking": "qwen3_8_disable_thinking"}
    nine = next(x for x in doc["families"] if x["id"] == "qwen3.5-9b")["lora"]
    assert (nine["renderer_thinking"], nine["renderer_no_thinking"]) == ("qwen3_5", "qwen3_5_disable_thinking")
    eight = next(x for x in doc["families"] if x["id"] == "qwen3-8b")["lora"]
    assert (eight["renderer_thinking"], eight["renderer_no_thinking"]) == ("qwen3", "qwen3_disable_thinking")
    assert next(x for x in doc["families"] if x["id"] == "qwen3-30b-a3b")["lora"] is None


def test_validation_rejects_unknown_state():
    f = r.family_by_id("qwen3.5-9b")
    with pytest.raises(ValueError, match="state"):
        r.validate([replace(f, tasks={**f.tasks, "batch": "beta"})])


def test_validation_rejects_unknown_task_key():
    f = r.family_by_id("qwen3.5-9b")
    with pytest.raises(ValueError, match="unknown task"):
        r.validate([replace(f, tasks={**f.tasks, "dance": "open"})])


def test_validation_rejects_repo_in_two_families():
    f = r.family_by_id("qwen3.5-9b")
    g = r.family_by_id("qwen3-8b")
    with pytest.raises(ValueError, match="repo"):
        r.validate([f, replace(g, bases=f.bases)])


def test_validation_rejects_agentic_early_access_without_renderer():
    f = _with(r.family_by_id("qwen3.5-9b"), agentic="early_access")
    with pytest.raises(ValueError, match="renderer"):
        r.validate([replace(f, renderer=None)])


def test_validation_rejects_rl_lora_early_access_without_lora():
    f = _with(r.family_by_id("qwen3.5-9b"), rl_lora="early_access")
    with pytest.raises(ValueError, match="rl_lora not closed without lora block"):
        r.validate([replace(f, lora=None)])


def test_document_has_no_tinker_word():
    assert "tinker" not in json.dumps(r.to_document()).lower()


def _null_paths(value, path=""):
    if value is None:
        return {path}
    if isinstance(value, dict):
        return set().union(*(_null_paths(v, f"{path}.{k}".lstrip(".")) for k, v in value.items()), set())
    if isinstance(value, list):
        return set().union(*(_null_paths(v, f"{path}[]") for v in value), set())
    return set()


def test_document_nullable_fields_are_the_platform_contract():
    # The platform parses these nulls (reliquary-platform scripts/fixtures/models-v1.json, regenerated with
    # `PYTHONPATH=. python -c "import json; from reliquary.models.registry import to_document;
    # print(json.dumps(to_document(), indent=1, sort_keys=True))"`). A new nullable field is a contract change.
    nulls = set().union(*(_null_paths(f) for f in r.to_document()["families"]))
    assert nulls == {"shape.experts", "renderer", "bases[].miles_model_type", "lora"}
