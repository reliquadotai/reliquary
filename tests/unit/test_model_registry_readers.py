"""The hand lists Catalyst used to keep are now read from the model registry."""
from reliquary.corpus.arrival import BYTES_PER_PARAM, guessed_weight_bytes
from reliquary.eval.episode_jobs import EPISODE_RENDERER_FAMILIES
from reliquary.protocol.profiles import PROFILES
from reliquary.tinker_market.task import TINKER_BASE_MODELS, TINKER_MODEL_TYPES
from reliquary.trainer.miles_gateway import DEFAULT_TP_BY_MODEL_TYPE, MILES_MODEL_TYPES, miles_model_type
from reliquary.validator.eval_control import prior_audit_tokens_per_second


def test_tinker_models_come_from_the_registry():
    # Qwen3-8B closed 2026-12-17; Qwen4 open for LoRA RL 2026-12-19
    assert TINKER_BASE_MODELS == {"Qwen/Qwen3.5-9B", "Qwen/Qwen3.8-27B", "Qwen/Qwen4-35B-A3B"}
    assert TINKER_MODEL_TYPES["Qwen/Qwen3.8-27B"] == "qwen3.8-27B"


def test_miles_types_and_tp_come_from_the_registry():
    assert miles_model_type("Qwen/Qwen3.8-27B") == "qwen3.8-27B"
    assert DEFAULT_TP_BY_MODEL_TYPE["qwen3.8-27B"] == 8
    assert DEFAULT_TP_BY_MODEL_TYPE["qwen3-8B"] == 1          # no rl_fit: the Tinker tp
    assert MILES_MODEL_TYPES["qwen3.6-35b-a3b"] == "qwen3.5-35B-A3B"
    assert "qwen3.5-35B-A3B" not in DEFAULT_TP_BY_MODEL_TYPE   # no RL fit: DEFAULT_TP


def test_renderers_come_from_the_registry():
    assert EPISODE_RENDERER_FAMILIES["Qwen3_5ForConditionalGeneration"] == "renderers:qwen38@"
    assert EPISODE_RENDERER_FAMILIES["Qwen3_5ForCausalLM"] == "renderers:qwen38@"
    assert EPISODE_RENDERER_FAMILIES["Qwen3_5MoeForConditionalGeneration"] == "renderers:qwen38@"
    assert "Qwen3ForCausalLM" not in EPISODE_RENDERER_FAMILIES


def test_sizes_come_from_the_registry_then_the_name():
    assert guessed_weight_bytes("Qwen/Qwen3.5-35B-A3B") == 35e9 * BYTES_PER_PARAM   # the name reads 3B
    assert guessed_weight_bytes("someone/finetune-7B") == 7e9 * BYTES_PER_PARAM
    assert prior_audit_tokens_per_second("Qwen/Qwen3.5-35B-A3B") == 50_000.0 / 35
    assert prior_audit_tokens_per_second("someone/finetune-7B") == 50_000.0 / 7


def test_profiles_keep_their_model_and_revision():
    for pid, model, rev in [
        ("qwen38-27b-reliquary-suite-v10-gumbel-dev1", "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"),
        ("qwen35-4b-reliquary-suite-v10-gumbel-dev1", "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
        ("qwen35-9b-reliquary-suite-v10-gumbel-dev1", "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
    ]:
        assert (PROFILES[pid].model_id, PROFILES[pid].model_revision) == (model, rev)
