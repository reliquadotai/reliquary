"""openenv-step@2: an OpenEnv version's eval job carries its action schema (``episode.action_schema``), which the
step tool shows as its parameters on every side (``agentic_swe.job_turn_renderer``)."""

from __future__ import annotations

import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from reliquary.corpus.job import JobError, _parse_episode
from reliquary.environment import agentic_swe

SHA = "2f605377ff39f45c4426e45a65053cca28cdbc742f90e2e47940cf15aad3cd38"
ACTION = {"additionalProperties": False, "type": "object", "title": "CallToolAction", "required": ["tool_name"],
          "properties": {"tool_name": {"type": "string"}, "arguments": {"type": "object"}}}
# The episode of a 2026-12-13 designworld eval (order 8afe29bb), as its job pinned it.
V1 = {
    "env": {"package": "customer", "version": SHA, "split": f"reliquary-catalog/designworld-tools-rl@{SHA}",
            "num_images": 1},
    "harness": "bash", "renderer": "renderers:qwen38@0.1.11", "verifiers": "b2e4e8157783b2c0dffc7821044c87f29f1c3ccf",
    "max_turns": 48, "max_tokens_per_turn": 16384, "max_total_tokens": 60000, "replay_fraction_failed": 0.0,
    "execution": "signed_sandbox",
    "sandbox": {"env": "customer", "env_package": "reliquary-sandbox-gateway==0.1.0+g47ccb140c1dde6d9",
                "tools": ["step"], "sandbox_commit": "ea5654fe57a8a02294454102d5ca60ac7d1ae986",
                "budgets": {"max_calls": 192, "per_call_timeout_s": 600, "cpu_s": 7200, "wall_s": 7200,
                            "memory_bytes": 4294967296, "pids": 1024, "disk_bytes": 10737418240}},
    "harness_spec": {"id": "openenv-step", "version": "1",
                     "digest": "76236db5a4c12a9425ef244c5405efd17686a8bddf3f323cd24e54da03f9a9ea"},
    "customer": {"env_id": f"customer:reliquary-catalog/designworld-tools-rl@{SHA}", "tasks_sha256": SHA,
                 "image": None},
    "limit_cut_fails": True,
}


def v2(**changes):
    episode = copy.deepcopy(V1)
    episode["harness_spec"] = {"id": "openenv-step", "version": "2", "digest": "a" * 64}
    episode["action_schema"] = ACTION
    episode.update(changes)
    return episode


def _sha(contract) -> str:
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def test_a_v2_episode_carries_its_action_schema_and_round_trips():
    episode = _parse_episode(v2(), eval_job=True)
    assert episode.action_schema == ACTION
    assert _parse_episode(episode.to_contract(), eval_job=True) == episode
    assert episode.to_contract()["action_schema"] == ACTION


def test_a_v1_episode_hashes_as_before():
    episode = _parse_episode(copy.deepcopy(V1), eval_job=True)
    assert episode.action_schema is None and "action_schema" not in episode.to_contract()
    assert _sha(episode.to_contract()) == _sha(V1)


@pytest.mark.parametrize("episode, match", [
    (v2(action_schema=None), "action_schema"),
    ({k: v for k, v in v2().items() if k != "action_schema"}, "action_schema"),
    (v2(action_schema={"type": "string"}), "action_schema"),
    (v2(action_schema={"type": "object", "properties": {"x": {"type": "string", "description": "y" * 70_000}}}),
     "action_schema"),
    ({**copy.deepcopy(V1), "action_schema": ACTION}, "action_schema"),
])
def test_an_action_schema_is_required_by_step_v2_and_only_there(episode, match):
    with pytest.raises(JobError, match=match):
        _parse_episode(episode, eval_job=True)


def test_every_side_renders_a_v2_job_with_its_action_schema(monkeypatch):
    seen = {}

    def fake_load(checkpoint_dir, tools=("bash", "edit"), *, spec=None, variant=0, tool_parameters=None):
        seen.update(tools=tools, spec=spec, tool_parameters=tool_parameters)
        return "renderer"

    monkeypatch.setattr(agentic_swe, "load_turn_renderer", fake_load)
    monkeypatch.setattr(agentic_swe, "job_harness", lambda job: "spec")
    job = SimpleNamespace(episode=_parse_episode(v2(), eval_job=True))
    assert agentic_swe.job_turn_renderer(job, "/ckpt") == "renderer"
    assert seen == {"tools": ("step",), "spec": "spec", "tool_parameters": ACTION}
    seen.clear()
    agentic_swe.job_turn_renderer(SimpleNamespace(episode=_parse_episode(copy.deepcopy(V1), eval_job=True)), "/c")
    assert seen["tool_parameters"] is None


MCP_TOOLS = [{"name": "view_reference", "description": "Show the target.",
              "inputSchema": {"type": "object", "properties": {}}},
             {"name": "add_text", "description": "Add text.",
              "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}]


def mcp(**changes):
    episode = {k: v for k, v in copy.deepcopy(V1).items()}
    episode["harness_spec"] = {"id": "openenv-mcp", "version": "1", "digest": "b" * 64}
    episode["mcp_tools"] = MCP_TOOLS
    episode.update(changes)
    return episode


def test_an_mcp_episode_carries_the_envs_tools_and_renders_with_them(monkeypatch):
    episode = _parse_episode(mcp(), eval_job=True)
    assert list(episode.mcp_tools) == MCP_TOOLS and episode.action_schema is None
    assert _parse_episode(episode.to_contract(), eval_job=True) == episode
    seen = {}

    def fake_load(checkpoint_dir, tools=("bash", "edit"), *, spec=None, variant=0, tool_parameters=None):
        seen["tool_parameters"] = tool_parameters
        return "renderer"

    monkeypatch.setattr(agentic_swe, "load_turn_renderer", fake_load)
    monkeypatch.setattr(agentic_swe, "job_harness", lambda job: "spec")
    agentic_swe.job_turn_renderer(SimpleNamespace(episode=episode), "/ckpt")
    assert seen["tool_parameters"] == MCP_TOOLS


@pytest.mark.parametrize("episode", [
    mcp(mcp_tools=None),
    {k: v for k, v in mcp().items() if k != "mcp_tools"},
    mcp(mcp_tools=[]),
    mcp(mcp_tools=[{"name": "x"}]),
    {**copy.deepcopy(V1), "mcp_tools": MCP_TOOLS},
    {**v2(), "mcp_tools": MCP_TOOLS},
])
def test_mcp_tools_are_required_by_openenv_mcp_and_only_there(episode):
    with pytest.raises(JobError, match="mcp_tools"):
        _parse_episode(episode, eval_job=True)


@pytest.mark.parametrize("episode, expected", [(mcp(), MCP_TOOLS), (v2(), ACTION), (copy.deepcopy(V1), None)])
def test_the_miners_episode_loop_renders_with_the_jobs_tools(monkeypatch, episode, expected):
    # The miner plays a signed episode through its own runner (HarnessEpisodeRunner), not job_turn_renderer: it
    # must show the same tools, or an openenv-step@2 / openenv-mcp renderer refuses to build.
    import asyncio

    pytest.importorskip("reliquary_sandbox.attest")
    from reliquary.miner.signed_episode import SignedSweEpisodeRunner

    seen = {}

    def fake_load(checkpoint_dir, tools=("bash", "edit"), *, spec=None, variant=0, tool_parameters=None):
        seen.update(tools=tools, tool_parameters=tool_parameters)
        return "renderer"

    monkeypatch.setattr(agentic_swe, "load_turn_renderer", fake_load)
    sessions = SimpleNamespace(validator_hotkey="5CqTdCcXCC7kv1Nwq2sCeJUNVqxbBPXjMAUXrbhRJtrUiyPP", prefix="/corpus")
    signed = SignedSweEpisodeRunner(
        job=SimpleNamespace(episode=_parse_episode(episode, eval_job=True)),
        hotkey="5CT5jwBEAhveEjgiSCQbkaKcKcUyF3VJ8qNXM9rXsuQyn3Kd", sign_binding=lambda b: "s", sessions=sessions,
        model_name="m", renderer_model_dir="/ck", generate_url="http://127.0.0.1:1",
        sampling=SimpleNamespace(temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=8, min_new_tokens=0),
        source=object(), harness="spec")
    episode_runner = signed._default_runner("http://gateway")
    assert asyncio.run(episode_runner._renderer(("step",))) == "renderer"
    assert seen == {"tools": ("step",), "tool_parameters": expected}


def test_the_miners_loop_sends_an_mcp_call_as_the_validator_reads_it():
    # reliquary-harness's engine keeps the env tool's name (`turn_calls`: "view_reference"), which the gateway does
    # not offer; the validator reads the turn with `tool_calls`, each call wrapped as the env's step action.
    from reliquary_harness.engine import Turn

    from reliquary.miner.harness_episode import validator_calls

    wrapped = json.dumps({"type": "call_tool", "tool_name": "view_reference", "arguments": {}})

    class Renderer:
        def __init__(self, mode):
            self.spec = SimpleNamespace(actions={"mode": mode})

        def tool_calls(self, completion_ids, prompt_ids=None):
            assert (tuple(completion_ids), tuple(prompt_ids)) == ((7, 8), (1, 2))
            return [("step", wrapped)]

    turn = Turn((1, 2), (7, 8), (("call_x", "view_reference", "{}"),), "stop")
    assert validator_calls(Renderer("mcp"), turn).calls == (("call_0", "step", wrapped),)
    assert validator_calls(Renderer("tool-calls"), turn) is turn


def functions(**changes):
    episode = {k: v for k, v in copy.deepcopy(V1).items()}
    episode["sandbox"]["tools"] = ["functions"]
    episode["harness_spec"] = {"id": "native", "version": "1", "digest": agentic_swe.NATIVE_DIGESTS["qwen38"]}
    episode.update(changes)
    return episode


def test_a_functions_episode_carries_neither_action_schema_nor_mcp_tools():
    episode = _parse_episode(functions(), eval_job=True)
    assert episode.sandbox.tools == ("functions",)
    assert episode.action_schema is None and episode.mcp_tools is None
    contract = episode.to_contract()
    assert "action_schema" not in contract and "mcp_tools" not in contract
    assert _parse_episode(contract, eval_job=True) == episode
    with pytest.raises(JobError, match="action_schema"):
        _parse_episode(functions(action_schema=ACTION), eval_job=True)
    with pytest.raises(JobError, match="mcp_tools"):
        _parse_episode(functions(mcp_tools=MCP_TOOLS), eval_job=True)
    with pytest.raises(JobError, match="functions"):
        _parse_episode({k: v for k, v in functions().items() if k != "harness_spec"}, eval_job=True)
