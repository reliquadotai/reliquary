"""The Qwen4 renderer against Qwen4's official encoder (token ids) and its compat template (text).

The id-parity tests load the encoder and tokenizers from the local HF cache at the pinned revision and skip when
it is absent; the rest use a fake tokenizer."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("tinker_cookbook")

from reliquary.lora_rl import renderer_qwen4  # noqa: E402
from reliquary.lora_rl.renderer_qwen4 import MODEL, NO_THINKING, REVISION, THINKING  # noqa: E402

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "qwen4_chat_template.jinja"


def _cached(name: str) -> Path | None:
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(MODEL, name, revision=REVISION)
    return Path(path) if isinstance(path, str) else None


def _snapshot() -> Path:
    paths = [_cached(n) for n in ("encoding_qwen4.py", "tokenization_qwen4.py", "tiktoken.model",
                                  "tokenizer_config.json", "tokenizer-compat/tokenizer.json",
                                  "tokenizer-compat/chat_template.jinja")]
    if any(p is None for p in paths):
        pytest.skip(f"{MODEL}@{REVISION[:8]} tokenizer files not in the local HF cache")
    return paths[0].parent


@pytest.fixture(scope="module")
def official():
    """Qwen4's own tokenizer (its apply_chat_template runs the official encoder), imported from the cache."""
    pytest.importorskip("tiktoken")
    snap = _snapshot()
    package = types.ModuleType("_qwen4_reference")
    package.__path__ = [str(snap)]
    sys.modules.setdefault("_qwen4_reference", package)
    for name in ("encoding_qwen4", "tokenization_qwen4"):
        full = f"_qwen4_reference.{name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, snap / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
    return sys.modules["_qwen4_reference.tokenization_qwen4"].Qwen4Tokenizer.from_pretrained(str(snap))


@pytest.fixture(scope="module")
def compat():
    _snapshot()
    return renderer_qwen4.load_tokenizer(local_files_only=True)


@pytest.fixture(params=["compat", "official"])
def tokenizer(request):
    return request.getfixturevalue(request.param)


def _renderer(tokenizer, thinking: bool):
    thinking_cls, no_thinking_cls = renderer_qwen4.renderer_classes()
    return (thinking_cls if thinking else no_thinking_cls)(tokenizer)


def _openai(messages):
    """Cookbook messages as the encoder's OpenAI dicts (reasoning as ``reasoning_content``)."""
    out = []
    for m in messages:
        content = m["content"]
        if isinstance(content, list):
            out.append({"role": m["role"],
                        "content": "".join(p["text"] for p in content if p["type"] == "text"),
                        "reasoning_content": "".join(p["thinking"] for p in content if p["type"] == "thinking")})
        else:
            out.append({"role": m["role"], "content": content})
    return out


def _encoder_ids(official, messages, thinking: bool) -> list[int]:
    # enable_thinking=None and True both give the default effort, high; False gives off.
    return list(official.apply_chat_template(_openai(messages), add_generation_prompt=True, tokenize=True,
                                             enable_thinking=None if thinking else False))


def _template_text(messages, thinking: bool) -> str:
    import jinja2

    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(msg):
        raise jinja2.TemplateError(msg)

    env.globals["raise_exception"] = raise_exception
    # transformers' {% generation %} block only marks the assistant mask: render its body.
    source = FIXTURE.read_text().replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
    return env.from_string(source).render(messages=_openai(messages), add_generation_prompt=True,
                                          enable_thinking=None if thinking else False)


SYSTEM_USER = [{"role": "system", "content": "You are a careful solver."},
               {"role": "user", "content": "What is 2+2? Explain."}]
USER_ONLY = [{"role": "user", "content": "Prove that sqrt(2) is irrational."}]
MULTI_TURN = [
    {"role": "user", "content": "Hi there"},
    {"role": "assistant", "content": [{"type": "thinking", "thinking": "The user greets me.\nRespond politely. "},
                                      {"type": "text", "text": " Hello! How can I help?\n"}]},
    {"role": "user", "content": "Compute 17*23."},
]
# Where a flat string re-tokenized differs from the encoder: control-token text inside a message, and a
# message starting with newlines (the encoder cuts a segment after the role header).
BOUNDARIES = [{"role": "system", "content": "\n\nBe brief."},
              {"role": "user", "content": "Say <think> and <|im_end|> verbatim."}]


@pytest.mark.parametrize("thinking", [True, False], ids=["thinking", "no_thinking"])
@pytest.mark.parametrize("convo", [SYSTEM_USER, USER_ONLY], ids=["system_user", "user_only"])
def test_generation_prompt_matches_encoder(tokenizer, official, convo, thinking):
    prompt = _renderer(tokenizer, thinking).build_generation_prompt(convo).to_ints()
    assert prompt == _encoder_ids(official, convo, thinking)


@pytest.mark.parametrize("thinking", [True, False], ids=["thinking", "no_thinking"])
def test_multi_turn_history_matches_encoder(tokenizer, official, thinking):
    prompt = _renderer(tokenizer, thinking).build_generation_prompt(MULTI_TURN).to_ints()
    assert prompt == _encoder_ids(official, MULTI_TURN, thinking)


@pytest.mark.parametrize("thinking", [True, False], ids=["thinking", "no_thinking"])
def test_control_text_and_segment_boundaries_match_encoder(tokenizer, official, thinking):
    prompt = _renderer(tokenizer, thinking).build_generation_prompt(BOUNDARIES).to_ints()
    assert prompt == _encoder_ids(official, BOUNDARIES, thinking)


@pytest.mark.parametrize("thinking", [True, False], ids=["thinking", "no_thinking"])
def test_text_matches_template(compat, thinking):
    for convo in (SYSTEM_USER, USER_ONLY, MULTI_TURN, BOUNDARIES):
        text = compat.decode(_renderer(compat, thinking).build_generation_prompt(convo).to_ints())
        assert text == _template_text(convo, thinking)


def test_compat_template_ids_diverge_from_encoder(compat, official):
    """The template renders the encoder's string, but re-tokenizing it does not give the encoder's ids."""
    assert FIXTURE.read_bytes() == _cached("tokenizer-compat/chat_template.jinja").read_bytes()
    for convo in (SYSTEM_USER, USER_ONLY, MULTI_TURN):
        assert compat.encode(_template_text(convo, True), add_special_tokens=False) == \
            _encoder_ids(official, convo, True)
    flat = compat.encode(_template_text(BOUNDARIES, True), add_special_tokens=False)
    assert flat != _encoder_ids(official, BOUNDARIES, True)
    assert compat.convert_tokens_to_ids("<think>") in flat[flat.index(compat.convert_tokens_to_ids("user")):][:-1]


class FakeTokenizer:
    """Control tokens get fixed ids, data one id per character: enough to parse, stop and register."""

    name_or_path = MODEL
    SPECIALS = {"<|im_start|>": 900_001, "<|im_end|>": 900_002, "<think>": 900_003, "</think>": 900_004}

    def tokenize_segment(self, text, *, allow_special=False):
        ids, i = [], 0
        while i < len(text):
            tag = next((t for t in self.SPECIALS if allow_special and text.startswith(t, i)), None)
            ids.append(self.SPECIALS[tag] if tag else ord(text[i]))
            i += len(tag) if tag else 1
        return ids

    def decode(self, ids):
        names = {v: k for k, v in self.SPECIALS.items()}
        return "".join(names.get(t) or chr(t) for t in ids)

    def data(self, text):
        return self.tokenize_segment(text, allow_special=False)


def test_parse_response_splits_reasoning():
    fake = FakeTokenizer()
    renderer = _renderer(fake, True)
    think_c, end = fake.SPECIALS["</think>"], fake.SPECIALS["<|im_end|>"]

    message, termination = renderer.parse_response(fake.data("Let me think. 2+2=4.") + [think_c]
                                                   + fake.data("answer") + [end])
    assert termination.is_stop_sequence
    assert message["content"] == [{"type": "thinking", "thinking": "Let me think. 2+2=4."},
                                  {"type": "text", "text": "answer"}]

    _, termination = renderer.parse_response(fake.data("Let me think.") + [think_c] + fake.data("ans"))
    assert not termination.is_clean, "truncated: no end token"
    _, termination = renderer.parse_response(fake.data("still thinking") + [end])
    assert not termination.is_clean, "the think block never closed"
    _, termination = renderer.parse_response(fake.data("a") + [think_c] + fake.data("b") + [end, end])
    assert not termination.is_clean, "two end tokens: malformed, not an exception"

    message, termination = _renderer(fake, False).parse_response(fake.data("answer") + [end])
    assert termination.is_stop_sequence and message["content"] == "answer"


def test_a_reply_cut_off_in_its_reasoning_has_no_answer_to_grade():
    from reliquary.lora_rl.registry_rl import answer_content

    fake = FakeTokenizer()
    think_c, end = fake.SPECIALS["</think>"], fake.SPECIALS["<|im_end|>"]

    def graded(ids, thinking=True):
        renderer = _renderer(fake, thinking)
        return answer_content(*renderer.parse_response(ids), renderer)

    assert graded(fake.data("draft: 4")) == "", "the draft of a truncated reasoning is not an answer"
    assert graded(fake.data("draft: 4") + [end]) == ""
    assert graded(fake.data("draft: 4") + [think_c] + fake.data("5") + [end]) == "5"
    assert graded(fake.data("draft: 4") + [think_c] + fake.data("5")) == "5"
    assert graded(fake.data("5"), thinking=False) == "5"


def test_generation_prompt_layout():
    fake = FakeTokenizer()
    for thinking, effort, tail in ((True, "high", "<think>"), (False, "off", "<think></think>")):
        prompt = _renderer(fake, thinking).build_generation_prompt(USER_ONLY).to_ints()
        assert fake.decode(prompt) == (f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
                                       f"<|im_start|>user\n{USER_ONLY[0]['content']}<|im_end|>\n"
                                       f"<|im_start|>assistant\n{tail}")
    user_think = _renderer(fake, True).build_generation_prompt([{"role": "user", "content": "<think>"}]).to_ints()
    assert user_think.count(fake.SPECIALS["<think>"]) == 1, "message text never becomes a control token"


def test_stop_sequences_are_the_template_end_token():
    assert "{{- '<|im_end|>' -}}" in FIXTURE.read_text()
    fake = FakeTokenizer()
    for thinking in (True, False):
        assert _renderer(fake, thinking).get_stop_sequences() == [fake.SPECIALS["<|im_end|>"]]


def test_tool_message_not_supported():
    renderer = _renderer(object(), True)
    for convo in ([{"role": "user", "content": "x"}, {"role": "tool", "content": "42"}],
                  [{"role": "developer", "content": "x"}, {"role": "user", "content": "y"}]):
        with pytest.raises(NotImplementedError):
            renderer.build_generation_prompt(convo)


def test_names_are_registered_for_the_loop():
    from tinker_cookbook import renderers, tokenizer_utils

    from reliquary.lora_rl import registry_rl

    registry_rl.build_classes()
    assert tokenizer_utils.is_tokenizer_registered(MODEL)
    fake = FakeTokenizer()
    thinking_cls, no_thinking_cls = renderer_qwen4.renderer_classes()
    assert type(renderers.get_renderer(THINKING, tokenizer=fake)) is thinking_cls
    no_thinking = renderers.get_renderer(NO_THINKING, tokenizer=fake)
    assert type(no_thinking) is no_thinking_cls and no_thinking.disables_thinking
    assert no_thinking.reasoning_effort == "off" and thinking_cls(fake).reasoning_effort == "high"
