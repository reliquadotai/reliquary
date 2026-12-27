"""Intake helpers of a base market: bases, prompt rendering, deadline."""
import json

from reliquary.base_market import intake


class _Tok:
    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize, enable_thinking):
        assert add_generation_prompt and not tokenize
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + f"<a{int(enable_thinking)}>"

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [ord(c) for c in text]


def test_market_bases_parse_like_the_supervisor():
    assert intake.market_bases({"RELIQUARY_BASE_MARKETS": " a/b , c/d,,"}) == {"a/b", "c/d"}
    assert intake.market_bases({}) == set()


def test_render_rows_turns_messages_into_ids():
    rows = [{"problem_id": "p0", "messages": [{"role": "user", "content": "hi"}]},
            {"problem_id": "p1", "prompt_token_ids": [1, 2, 3]}]
    out = intake.render_rows(rows, tokenizer=_Tok(), thinking=True)
    assert out[0] == {"problem_id": "p0", "prompt_token_ids": [ord(c) for c in "<user>hi<a1>"]}
    assert out[1] is rows[1]
    assert intake.render_rows(rows[:1], tokenizer=_Tok(), thinking=False)[0]["prompt_token_ids"][-3:] == [
        ord("a"), ord("0"), ord(">")]


def test_deadline_from_signals_and_default():
    signals = {"queued_units": 5.0, "fleet_units_s": 100.0,
               "committed": {"t1": {"remaining_units": 300.0, "deadline_at": 9}, "t2": {"remaining_units": 100.0}}}
    assert intake.deadline_for(200.0, signals, now=1000.0) == 1000.0 + 900.0, "a small order"
    assert intake.deadline_for(59_600.0, signals, now=1000.0) == 1000.0 + 3 * 60_000.0 / 100.0
    assert intake.deadline_for(10.0, {"fleet_units_s": 0, "committed": {}}, now=0.0) == 900.0
    assert intake.deadline_for(10.0, None, now=5.0) == 5.0 + 86400
    assert intake.deadline_for(10.0, None, now=5.0, default_s=7) == 12.0


def _opener(docs):
    import io

    def opener(url, timeout):
        doc = docs[url.removeprefix("http://front")]
        if isinstance(doc, Exception):
            raise doc
        return io.BytesIO(json.dumps(doc).encode())

    return opener


ENV = {"RELIQUARY_RL_FRONT_URL": "http://front/"}


def test_fetch_signals_finds_a_task_of_the_base_then_reads_its_market():
    tasks = [{"task_id": "x", "model": {"id": "other", "revision": "r"}},
             {"task_id": "t 1", "model": {"id": "base", "revision": "r"}}]
    opener = _opener({"/rl/tasks": tasks, "/rl/t%201/market": {"fleet_units_s": 3.0}})
    assert intake.fetch_signals(ENV, "base", "r", opener=opener) == {"fleet_units_s": 3.0}


def test_fetch_signals_is_none_unset_unlisted_or_failing(monkeypatch):
    assert intake.fetch_signals({}, "base", "r") is None
    listed = _opener({"/rl/tasks": [{"task_id": "x", "model": {"id": "base", "revision": "other"}}]})
    warnings = []
    monkeypatch.setattr(intake.logger, "warning", lambda *a, **k: warnings.append(a))
    assert intake.fetch_signals(ENV, "base", "r", opener=listed) is None
    assert intake.fetch_signals(ENV, "base", "r", opener=_opener({"/rl/tasks": OSError("down")})) is None
    assert len(warnings) == 2
