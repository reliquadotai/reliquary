"""The formula fallback of an unmeasured checkpoint (admin side, ruling R33): only a known dense class gets one,
weighed from the parameter count of its safetensors headers (tensor shapes), never from a number the uploader
writes; any other class is listed needs_measure with no weight; an unreadable header writes nothing."""
from __future__ import annotations

import json

import pytest

from reliquary.admin.token_weight_fallback import estimate_fallback, hub_parameter_count
from tests.unit.test_token_weights import DENSE_27B, MOE_A3B

SHA = "a" * 40
# Qwen3-0.6B's shape.
Q06 = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 1024, "num_hidden_layers": 28,
       "vocab_size": 151_936, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
       "intermediate_size": 3072, "tie_word_embeddings": True, "torch_dtype": "bfloat16"}
Q06_PARAMETERS = 596_049_920
BIG = {"hidden_size": 16_384, "num_hidden_layers": 120, "intermediate_size": 53_248, "num_attention_heads": 128}


def _estimate(config, parameters=Q06_PARAMETERS):
    def count(repo, revision):
        if isinstance(parameters, Exception):
            raise parameters
        return parameters
    return estimate_fallback(f"Org/Model@{SHA}", read_config=lambda r, v: config, count_parameters=count)


def test_a_dense_class_is_weighed_from_its_header_count_and_config_keys_change_nothing():
    plain = _estimate(Q06)
    assert plain.weight == 0.05 and plain.parameters == Q06_PARAMETERS and not plain.needs_measure
    crafted = {**Q06, **BIG, "num_experts": 512, "num_experts_per_tok": 512, "n_shared_experts": 64,
               "moe_intermediate_size": 3072, "text_config": {**Q06, **BIG},
               "quantization_config": {"quant_method": "awq", "bits": 1}}
    assert _estimate(crafted) == plain
    assert _estimate(DENSE_27B, 27_300_000_000).weight == 1.0
    assert _estimate(Q06, 8_100_000_000).weight == 0.3
    # Capped at 1.0.
    assert _estimate(Q06, 10**12).weight == 1.0


@pytest.mark.parametrize("config", [
    MOE_A3B,
    {"architectures": ["Qwen3MoeForCausalLM"], "num_experts": 128, "num_experts_per_tok": 8,
     "n_shared_experts": 64},
    {"architectures": ["Qwen3_5ForConditionalGeneration"]},            # a wrapper
    {"architectures": ["SomethingNewForCausalLM"]},                   # unknown
    {"model_type": "qwen3"},                                          # no class named
])
def test_any_other_class_gets_no_weight_and_needs_a_measure(config):
    def no_count(repo, revision):
        raise AssertionError("no header read for a class without a fallback")

    found = estimate_fallback(f"Org/Model@{SHA}", read_config=lambda r, v: config, count_parameters=no_count)
    assert found.weight is None and found.needs_measure


def test_a_crafted_index_total_size_has_no_effect(monkeypatch, tmp_path):
    import huggingface_hub

    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {"total_size": 10**15}, "weight_map": {}}))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(index))

    class _Api:
        def get_safetensors_metadata(self, repo, revision=None):
            assert revision == SHA
            return type("M", (), {"parameter_count": {"BF16": Q06_PARAMETERS - 1_000, "F32": 1_000}})()

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    assert hub_parameter_count("Org/Model", SHA) == Q06_PARAMETERS
    assert _estimate(Q06, hub_parameter_count("Org/Model", SHA)).weight == 0.05


def test_unreadable_headers_write_nothing():
    for bad in (OSError("hub down"), 0, None):
        with pytest.raises((OSError, ValueError)):
            _estimate(Q06, bad)


@pytest.mark.asyncio
async def test_an_unreadable_header_leaves_the_table_unwritten(monkeypatch):
    from reliquary.admin.token_weight_fallback import hub_estimate
    from reliquary.infrastructure import task_registry_store as store
    from tests.unit.test_corpus_job_store import _FakeMultiObjectR2

    r2 = _FakeMultiObjectR2()
    monkeypatch.setattr(store, "get_s3_client", lambda **kw: r2)

    def unreadable(repo, revision):
        raise OSError("headers unreachable")

    with pytest.raises(OSError):
        await store.ensure_token_weight(f"Org/Model@{SHA}", estimate=hub_estimate(lambda r, v: Q06, unreadable))
    assert store.TOKEN_WEIGHTS_OBJECT_KEY not in r2.objects


def test_the_cli_writes_a_fallback_once_and_lists_a_moe_class(monkeypatch):
    from typer.testing import CliRunner

    from reliquary.admin import token_weight_fallback as fallback
    from reliquary.cli.main import app
    from reliquary.infrastructure import task_registry_store as store
    from reliquary.shared.token_weights import parse_token_weights
    from tests.unit.test_corpus_job_store import _FakeMultiObjectR2

    r2 = _FakeMultiObjectR2()
    monkeypatch.setattr(store, "get_s3_client", lambda **kw: r2)
    reads = []
    configs = {"Org/Big": {**Q06, **BIG}, "Org/Moe": MOE_A3B}
    monkeypatch.setattr(fallback, "hub_config", lambda repo, revision: reads.append(repo) or configs[repo])
    monkeypatch.setattr(fallback, "hub_parameter_count", lambda repo, revision: 10**12)
    big, moe = f"Org/Big@{SHA}", f"Org/Moe@{SHA}"
    result = CliRunner().invoke(app, ["token-weights", "set-fallback", big])
    assert result.exit_code == 0, result.output
    assert "weight 1.00 (table v1, fallback)" in result.output
    # Already weighed: nothing read, nothing written.
    again = CliRunner().invoke(app, ["token-weights", "set-fallback", big])
    assert again.exit_code == 0 and reads == ["Org/Big"]
    listed = CliRunner().invoke(app, ["token-weights", "set-fallback", moe])
    assert listed.exit_code == 0 and "needs_measure" in listed.output
    table = parse_token_weights(r2.objects[store.TOKEN_WEIGHTS_OBJECT_KEY][0])
    assert dict(table.weights) == {big: 1.0} and table.needs_measure == {moe} and table.version == 2
    refused = CliRunner().invoke(app, ["token-weights", "set-fallback", "Org/Big@main"])
    assert refused.exit_code != 0
