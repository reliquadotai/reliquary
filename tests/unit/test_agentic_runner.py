"""`agentic.runner.EpisodeRunner`: the loop, its gateway and its renderer faked; only `generate` is injected."""

from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace

import pytest

pytest.importorskip("reliquary_harness.loop")
pytest.importorskip("reliquary_harness.engine")

from reliquary.agentic.runner import EpisodeRunner, StopEpisode, turn_from_tokens  # noqa: E402
from reliquary_harness.engine import Turn  # noqa: E402


class FakeRenderer:
    def initial_ids(self, prompt):
        return [1, 2]

    def next_prompt(self, prompt_ids, completion_ids, observations):
        return list(prompt_ids) + list(completion_ids) + [9]

    def tool_calls(self, completion_ids, prompt_ids):
        return [("bash", '{"cmd": "ls"}')] if completion_ids and completion_ids[0] == 7 else []


class FakeEpisode:
    id = "ep1"
    record0 = {"body": {"tools_version": "v", "tools": ["bash"], "budgets": {"wall_s": 600}}}

    def __init__(self):
        self.finished = False

    async def finish(self):
        self.finished = True
        return SimpleNamespace(record={"kind": "final"}, state=b"s")

    async def transcript(self):
        return {"transcript": {"records": []}}


class FakeClient:
    def __init__(self):
        self.episode = FakeEpisode()
        self.opened = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def open(self, token):
        self.opened = token
        return self.episode


class FakeRouter:
    def __init__(self, episode, offered=None, *, content=False):
        self.offered, self.content = offered, content
        self.records, self.refusals, self.final = [], [], None

    async def answer(self, turn, calls, call_id):
        self.refusals.append((turn, 0, "not_offered"))
        return "refused"


@pytest.fixture(autouse=True)
def fake_sandbox(monkeypatch):
    """The sandbox client is not installed everywhere: stand in for the two names the runner reads."""
    for name, attrs in (("reliquary_sandbox", {}),
                        ("reliquary_sandbox.observation", {"require_tools_version": lambda version: None}),
                        ("reliquary_sandbox.tool_routing", {"ToolRouter": FakeRouter})):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)


async def _factory(body):
    return FakeRenderer(), tuple(body["tools"]), False


def test_runner_plays_with_injected_generate():
    client, seen, traces = FakeClient(), [], []
    scripted = iter([[7], [7], [8]])

    async def generate(prompt_ids, bridged_from):
        seen.append((list(prompt_ids), bridged_from))
        completion = next(scripted)
        return turn_from_tokens(FakeRenderer(), prompt_ids, completion, "stop")

    runner = EpisodeRunner(renderer_factory=_factory, episode_client=client, max_turns=5)
    result = asyncio.run(runner.run(token={"t": 1}, prompt="go", generate=generate, on_trace=traces.append))
    assert client.opened == {"t": 1} and client.episode.finished
    assert result.stop == "agent_completed" and len(result.turns) == 3
    assert result.trace.stop_condition == "agent_completed" and traces == [result.trace]
    assert result.refusals == ((0, 0, "not_offered"), (1, 0, "not_offered"))
    assert result.final == {"kind": "final"} and result.state == b"s" and result.error is None
    assert len(seen) == 3 and seen[0] == ([1, 2], None)


def test_generate_can_end_the_episode_and_a_failure_is_an_error_still_finished():
    client = FakeClient()

    async def stops(prompt_ids, bridged_from):
        raise StopEpisode("format_error")

    result = asyncio.run(EpisodeRunner(renderer_factory=_factory, episode_client=client, max_turns=5)
                         .run(token={}, prompt="go", generate=stops))
    assert result.stop == "format_error" and result.error is None and result.turns == ()

    client = FakeClient()

    async def breaks(prompt_ids, bridged_from):
        raise RuntimeError("engine down")

    result = asyncio.run(EpisodeRunner(renderer_factory=_factory, episode_client=client, max_turns=5)
                         .run(token={}, prompt="go", generate=breaks))
    assert result.error == "RuntimeError: engine down" and client.episode.finished and result.stop is None


def test_turn_from_tokens_parses_calls():
    turn = turn_from_tokens(FakeRenderer(), [1, 2], [7, 8], "length")
    assert isinstance(turn, Turn)
    assert turn.calls == (("call_0", "bash", '{"cmd": "ls"}'),)
    assert turn.finish_reason == "length" and turn.prompt_ids == (1, 2) and turn.completion_ids == (7, 8)
    assert turn_from_tokens(FakeRenderer(), [1], [5], "stop").calls == ()
