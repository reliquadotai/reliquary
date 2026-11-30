"""The formula fallback of an unmeasured checkpoint (admin side): a config is untrusted, so only the fields its
class's loader reads count, the estimate is bounded by the weights' own total parameters, and it is capped at 1.0,
flagged needs_measure above it."""
from __future__ import annotations

import pytest

from reliquary.admin.token_weight_fallback import (
    active_parameters,
    bytes_per_parameter,
    estimate_fallback,
)
from tests.unit.test_token_weights import DENSE_27B, MOE_A3B

SHA = "a" * 40
# Qwen3-0.6B's shape: about 0.6e9 parameters, 0.05 of the reference after the floor.
Q06 = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 1024, "num_hidden_layers": 28,
       "vocab_size": 151_936, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
       "intermediate_size": 3072, "tie_word_embeddings": True, "torch_dtype": "bfloat16"}
# Its weights: about 0.6e9 bf16 parameters.
Q06_BYTES = 1_503_300_328
BIG = {"hidden_size": 16_384, "num_hidden_layers": 120, "intermediate_size": 53_248, "num_attention_heads": 128}


def _estimate(config, size=10**13):
    return estimate_fallback(f"Org/Model@{SHA}", read_config=lambda r, v: config, read_total_size=lambda r, v: size)


def test_a_dense_class_ignores_expert_keys():
    crafted = {**Q06, "num_experts": 512, "num_experts_per_tok": 512, "moe_intermediate_size": 3072}
    assert active_parameters(crafted) == active_parameters(Q06)
    assert _estimate(crafted, Q06_BYTES).weight == 0.05


def test_a_class_that_is_no_multimodal_wrapper_ignores_its_text_config():
    crafted = {**Q06, "text_config": {**Q06, **BIG}}
    assert active_parameters(crafted) == active_parameters(Q06)
    assert _estimate(crafted, Q06_BYTES).weight == 0.05


def test_a_wrapper_reads_its_text_config_and_a_moe_class_its_experts():
    assert 2.5e9 < active_parameters(MOE_A3B) < 3.5e9
    assert 26.5e9 < active_parameters(DENSE_27B) < 27.5e9
    # The same text config under a dense wrapper counts its dense MLP (6144 wide), not 8 of its 768-wide experts.
    dense_wrapper = {**MOE_A3B, "architectures": ["Qwen3_5ForConditionalGeneration"]}
    h, layers = 2048, 48
    assert active_parameters(dense_wrapper) - active_parameters(MOE_A3B) == \
        layers * (3 * h * 6144 - 3 * h * 768 * 8 - h * 128)
    # No class named: the model type decides.
    assert active_parameters({**MOE_A3B, "architectures": None, "model_type": "qwen3_5_moe"}) == \
        active_parameters(MOE_A3B)
    assert active_parameters({**Q06, "architectures": None, "num_experts": 512, "num_experts_per_tok": 512}) == \
        active_parameters(Q06)
    with pytest.raises(ValueError):
        active_parameters({"hidden_size": 1})


def test_the_weights_total_size_bounds_the_estimate():
    # A config claiming a huge model on 0.6e9 parameters of weights: bounded by them.
    crafted = {**Q06, **BIG}
    assert active_parameters(crafted) > 27e9
    fallback = _estimate(crafted, Q06_BYTES)
    assert fallback.weight == 0.05 and fallback.needs_measure is False
    assert fallback.total == Q06_BYTES // 2
    # FP8 weights count one byte a parameter, so the same bytes bound twice the parameters.
    assert bytes_per_parameter({**Q06, "quantization_config": {"quant_method": "fp8"}}) == 1
    assert bytes_per_parameter({**Q06, "quantization_config": {"quant_method": "awq", "bits": 4}}) == 0.5
    assert bytes_per_parameter({**Q06, "quantization_config": {"quant_method": "mystery"}}) == 0.5
    assert bytes_per_parameter({"torch_dtype": "float32"}) == 4
    assert bytes_per_parameter({}) == 1
    with pytest.raises(ValueError):
        _estimate(Q06, 0)


def test_an_estimate_above_the_cap_is_the_cap_flagged_needs_measure():
    big = {**Q06, **BIG}
    fallback = _estimate(big)
    assert fallback.weight == 1.0 and fallback.needs_measure is True
    dense = _estimate(DENSE_27B)
    assert dense.weight == 1.0 and dense.needs_measure is False
    moe = _estimate(MOE_A3B)
    assert moe.weight == 0.1 and moe.needs_measure is False


def test_the_cli_writes_a_capped_fallback_once(monkeypatch):
    from typer.testing import CliRunner

    from reliquary.admin import token_weight_fallback as fallback
    from reliquary.cli.main import app
    from reliquary.infrastructure import task_registry_store as store
    from reliquary.shared.token_weights import parse_token_weights
    from tests.unit.test_corpus_job_store import _FakeMultiObjectR2

    r2 = _FakeMultiObjectR2()
    monkeypatch.setattr(store, "get_s3_client", lambda **kw: r2)
    reads = []
    monkeypatch.setattr(fallback, "hub_config", lambda repo, revision: reads.append(repo) or {**Q06, **BIG})
    monkeypatch.setattr(fallback, "hub_total_size", lambda repo, revision: 10**13)
    checkpoint = f"Org/Big@{SHA}"
    result = CliRunner().invoke(app, ["token-weights", "set-fallback", checkpoint])
    assert result.exit_code == 0, result.output
    assert "weight 1.00 (table v1, fallback, needs_measure)" in result.output
    table = parse_token_weights(r2.objects[store.TOKEN_WEIGHTS_OBJECT_KEY][0])
    assert dict(table.weights) == {checkpoint: 1.0} and table.needs_measure == {checkpoint}
    # Already weighed: nothing read, nothing written.
    again = CliRunner().invoke(app, ["token-weights", "set-fallback", checkpoint])
    assert again.exit_code == 0 and reads == ["Org/Big"]
    assert parse_token_weights(r2.objects[store.TOKEN_WEIGHTS_OBJECT_KEY][0]).version == 1
    refused = CliRunner().invoke(app, ["token-weights", "set-fallback", "Org/Big@main"])
    assert refused.exit_code != 0
