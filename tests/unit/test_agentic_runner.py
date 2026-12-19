"""`agentic.runner.EpisodeRunner`: the loop, its gateway and its renderer faked; only `generate` is injected."""

from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace

import pytest

pytest.importorskip("reliquary_harness.loop")
pytest.importorskip("reliquary_harness.engine")

from reliquary.agentic import runner as runner_module  # noqa: E402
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


def test_miner_wrapper_keeps_its_public_surface():
    from reliquary.miner import harness_episode as miner

    assert miner.FINISH_MARGIN_S == runner_module.FINISH_MARGIN_S == 60.0
    assert miner.CANCELLED_FINISH_TIMEOUT_S == runner_module.CANCELLED_FINISH_TIMEOUT_S
    assert {"HarnessEpisodeRunner", "HarnessEpisodeResult", "validator_calls"} <= set(miner.__all__)
    turn = Turn((1,), (7,), (), "stop")
    assert miner.validator_calls(SimpleNamespace(spec=None), turn) is turn
    mcp = SimpleNamespace(spec=SimpleNamespace(actions={"mode": "mcp"}), tool_calls=FakeRenderer().tool_calls)
    assert miner.validator_calls(mcp, turn).calls == (("call_0", "bash", '{"cmd": "ls"}'),)


def test_miner_wrapper_unchanged(monkeypatch):
    """The miner's runner plays through the shared one, its engine as the model and its format stop intact."""
    from reliquary.miner import harness_episode as miner

    client = FakeClient()
    ec = types.ModuleType("reliquary_sandbox.episode_client")
    ec.EpisodeClient = lambda url: client
    monkeypatch.setitem(sys.modules, "reliquary_sandbox.episode_client", ec)
    for name, attrs in (("reliquary_sandbox.attest", {}),
                        ("reliquary_sandbox.attest.records", {"FUNCTIONS_TOOLS_VERSION": "reliquary-tools/3"})):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    swe = types.ModuleType("reliquary.environment.agentic_swe")      # needs the pinned harness
    swe.is_native_pin = lambda pin: False
    monkeypatch.setitem(sys.modules, "reliquary.environment.agentic_swe", swe)
    sessions = []

    class Engine:
        def __init__(self, renderer, *, client, model, sampling):
            self.renderer = renderer

        async def turn(self, prompt_ids, *, session_id, bridged_from):
            sessions.append(session_id)
            return turn_from_tokens(self.renderer, prompt_ids, [8], "stop")

    monkeypatch.setattr("reliquary_harness.engine.GenerateEngine", Engine)

    async def run():
        runner = miner.HarnessEpisodeRunner(
            gateway_url="u", model="m", renderer_dir="d", generate_url="g",
            sampling=SimpleNamespace(temperature=1.0, top_p=1.0), max_tokens=8, max_turns=3,
            client=object(), load_renderer=lambda directory, tools: FakeRenderer())
        traces = []
        return await runner.run(token={}, prompt="go", on_trace=traces.append), traces

    result, traces = asyncio.run(run())
    assert isinstance(result, miner.HarnessEpisodeResult) and result.error is None
    assert result.trace.stop_condition == "agent_completed" and traces == [result.trace]
    assert sessions == [result.trace.id]
