"""A text model whose causal LM has no FlashAttention 2 (Qwen4 in transformers 5.27) loads with the kernel torch
ships (sdpa), the attention its audit was calibrated on; the others keep what was asked."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from reliquary.shared import modeling


class _TextConfig:
    num_attention_heads, hidden_size, head_dim = 4, 64, 16


@pytest.mark.parametrize("supports,expected", [(False, "sdpa"), (True, "flash_attention_2")])
def test_flash_attention_falls_back_where_the_model_has_none(monkeypatch, supports, expected):
    import transformers

    text = _TextConfig()
    config = SimpleNamespace(text_config=text, model_type="qwen4_moe_test")
    seen = {}

    class _CausalLM:
        _supports_flash_attn = supports

        @classmethod
        def from_pretrained(cls, source, **kw):
            seen.update(kw)
            return SimpleNamespace(config=SimpleNamespace())

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", staticmethod(lambda *a, **kw: config))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        staticmethod(lambda source, **kw: _CausalLM.from_pretrained(source, **kw)))
    monkeypatch.setattr(modeling, "_causal_lm_class", lambda text_config: _CausalLM, raising=False)
    monkeypatch.setattr(modeling, "mark_logit_softcap", lambda model: model)
    modeling.load_text_only_model("/m", attn_implementation="flash_attention_2")
    assert seen["attn_implementation"] == expected
