"""A model whose own tokenizer is remote code (Qwen4) ships a plain one under ``tokenizer-compat/``: the CPU
tokenizer (admin intake, model facts, the market's decoder) loads that one, with its chat template."""
from __future__ import annotations

import json

from reliquary.validator.eval_control import _cpu_tokenizer

TEMPLATE = ("{%- for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{%- endfor %}"
            "{%- if add_generation_prompt %}<|im_start|>assistant\n<think>"
            "{%- if enable_thinking is defined and not enable_thinking %}</think>{%- endif %}{%- endif %}")


def _plain_tokenizer(directory):
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<|im_start|>": 0, "<|im_end|>": 1, "<think>": 2, "</think>": 3, "user": 4, "assistant": 5,
             "hello": 6, "\n": 7, "[UNK]": 8}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>", "<think>", "</think>"])
    directory.mkdir(parents=True)
    tok.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<|im_end|>"}))
    (directory / "chat_template.jinja").write_text(TEMPLATE)


def test_a_remote_code_tokenizer_with_a_compat_folder_loads_the_compat_one(tmp_path):
    root = tmp_path / "model"
    _plain_tokenizer(root / "tokenizer-compat")
    (root / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "Qwen4Tokenizer", "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}}))
    (root / "tokenization_qwen4.py").write_text("raise RuntimeError('remote code must not run')\n")

    tokenizer = _cpu_tokenizer(str(root), "org/model", "a" * 40)

    text = tokenizer.apply_chat_template([{"role": "user", "content": "hello"}], add_generation_prompt=True,
                                         tokenize=False, enable_thinking=False)
    assert text.endswith("<|im_start|>assistant\n<think></think>")
    assert tokenizer.convert_tokens_to_ids("<|im_end|>") == 1


def test_a_plain_tokenizer_without_a_compat_folder_loads_as_before(tmp_path):
    _plain_tokenizer(tmp_path / "model")
    tokenizer = _cpu_tokenizer(str(tmp_path / "model"), "org/model", "a" * 40)
    assert tokenizer.convert_tokens_to_ids("hello") == 6
