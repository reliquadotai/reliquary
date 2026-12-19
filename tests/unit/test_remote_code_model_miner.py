"""A checkpoint whose own tokenizer and processor are remote code (Qwen4) runs in the miner without that code:
vLLM takes token ids only (no tokenizer, no multimodal input) and the stop ids come from its plain
``tokenizer-compat`` tokenizer."""
from __future__ import annotations

import json

from reliquary.miner.vllm_generation import VLLMRolloutGenerator
from tests.unit.test_cpu_tokenizer_compat import _plain_tokenizer


def _remote_code_model(root):
    _plain_tokenizer(root / "tokenizer-compat")
    (root / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "Qwen4Tokenizer", "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}}))
    (root / "tokenization_qwen4.py").write_text("raise RuntimeError('remote code must not run')\n")
    (root / "generation_config.json").write_text(json.dumps({"eos_token_id": [1]}))
    return root


def test_the_engine_of_a_remote_code_model_takes_token_ids_only(tmp_path):
    root = _remote_code_model(tmp_path / "m")
    generator = VLLMRolloutGenerator(str(root), engine=object(), lm_head_fp32=False)
    assert generator._settings["skip_tokenizer_init"] is True
    assert generator._settings["limit_mm_per_prompt"] == {"image": 0, "video": 0}


def test_a_plain_model_keeps_its_tokenizer_in_the_engine(tmp_path):
    _plain_tokenizer(tmp_path / "m")
    generator = VLLMRolloutGenerator(str(tmp_path / "m"), engine=object(), lm_head_fp32=False)
    assert "skip_tokenizer_init" not in generator._settings


def test_the_stop_ids_of_a_remote_code_model_come_from_its_compat_tokenizer(tmp_path):
    from reliquary.cli.main import _model_eos_ids

    assert _model_eos_ids(_remote_code_model(tmp_path / "m")) == [1]
