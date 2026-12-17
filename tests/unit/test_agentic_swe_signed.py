"""What a signed-sandbox job renders: the job's tools, verifiers' system prompt for
them, the env's sandbox prompt with no network notice, and the one pinned parser."""

import asyncio
import os
from types import SimpleNamespace

import pytest

from reliquary.corpus.job import parse_job
from reliquary.environment import agentic_swe, bridged_swe
from reliquary.environment.agentic_swe import (
    BASH_HARNESS_TOOLS, BASH_SENTENCE, BASH_SYSTEM_PROMPT, EDIT_SENTENCE, SignedSweSource,
    harness_system_prompt, harness_tools, pinned_tool_calls,
)
from reliquary.eval.rows import RowMap
from tests.unit.test_corpus_job_episode import _manifest
from tests.unit.test_corpus_job_signed_sandbox import ENV_PACKAGE, signed_episode

TOKENIZER = os.environ.get("RELIQUARY_QWEN38_TOKENIZER")


def test_the_system_prompt_follows_the_tools():
    assert harness_system_prompt(("bash",)) == BASH_SENTENCE
    assert harness_system_prompt(("bash", "edit")) == BASH_SYSTEM_PROMPT == \
        BASH_SENTENCE + " " + EDIT_SENTENCE
    assert harness_tools(("bash",)) == BASH_HARNESS_TOOLS[:1]
    assert harness_tools(("bash", "edit")) == BASH_HARNESS_TOOLS
    assert harness_tools(["edit", "bash"]) == harness_tools(("bash", "edit", "bash")) == BASH_HARNESS_TOOLS
    assert harness_system_prompt(["edit", "bash"]) == BASH_SYSTEM_PROMPT
    for refused in (("edit",), ("bash", "python"), (), ("bash", "edit", "search")):
        with pytest.raises(ValueError):
            harness_tools(refused)


def test_the_sentences_are_verifiers_own():
    harness = pytest.importorskip("verifiers.v1.harnesses.bash.harness")
    assert BASH_SENTENCE == harness.BASH_SYSTEM_PROMPT
    assert EDIT_SENTENCE == harness.EDIT_SYSTEM_PROMPT


def test_the_pinned_parser_is_verifiers_filter():
    pytest.importorskip("renderers")
    train = pytest.importorskip("verifiers.v1.clients.train")
    from renderers.base import ParsedToolCall, ToolCallParseStatus as S

    calls = [
        ParsedToolCall(raw="", name="bash", arguments={"command": "ls"}, token_span=(0, 1), status=S.OK),
        ParsedToolCall(raw="", token_span=(1, 2), status=S.MALFORMED_STRUCTURE),
        ParsedToolCall(raw="", name="bash", arguments={"command": "é"}, token_span=(2, 3),
                       status=S.INVALID_JSON),
        ParsedToolCall(raw="", name="python", arguments={}, token_span=(3, 4), status=S.UNKNOWN_TOOL),
        ParsedToolCall(raw="", name="edit", arguments='{"path": 1}', token_span=(4, 5), status=S.OK),
        ParsedToolCall(raw="", name="", arguments={}, token_span=(5, 6), status=S.MISSING_NAME),
    ]
    response = train.response_from_generate({"tool_calls": calls}, "model")
    expected = [(call.name, call.arguments) for call in response.message.tool_calls]
    assert pinned_tool_calls(calls, S.UNKNOWN_TOOL) == expected
    assert [name for name, _ in expected] == ["bash", "bash", "edit"]


class _RecordingRouter:
    """`ToolRouter.answer`'s seat: records the calls the bridge hands the router."""

    def __init__(self):
        self.seen = []

    async def answer(self, turn, calls, call_id):
        self.seen.append([(name, arguments) for _, name, arguments in calls])
        return "ok"


def _router_input(parsed_calls) -> list[tuple[str, str]]:
    """The miner's real path from the inference server's parsed calls to the router:
    verifiers' train client (`response_from_generate`, then `serialize_completion` for
    the bash program's SDK), the program's next request (`model_dump` of the parsed
    message, one tool message per call) parsed by the chat dialect, then the bridge's
    `route_request`. The trace path (the Response's own message) must agree."""
    train = pytest.importorskip("verifiers.v1.clients.train")
    bridge = pytest.importorskip("reliquary_sandbox_verifiers.task")
    from openai.types.chat import ChatCompletion
    from verifiers.v1.dialects.chat import ChatDialect
    from verifiers.v1.types import Request, ToolMessage, UserMessage

    response = train.response_from_generate({"tool_calls": parsed_calls}, "model")
    calls = response.message.tool_calls or []
    trace = Request(messages=[UserMessage(content="x"), response.message,
                              *[ToolMessage(tool_call_id=c.id, content="", name=c.name)
                                for c in calls]])
    raw = train.serialize_completion(response, "model")
    message = ChatCompletion.model_validate(raw).choices[0].message.model_dump(exclude_none=True)
    wire = ChatDialect().parse_request({"messages": [
        {"role": "user", "content": "x"}, message,
        *[{"role": "tool", "tool_call_id": c["id"], "content": "", "name": c["function"]["name"]}
          for c in message.get("tool_calls") or []]]})
    seen = []
    for request in (trace, wire):
        router = _RecordingRouter()
        asyncio.run(bridge.route_request(router, request))
        seen.append(router.seen[0] if router.seen else [])
    assert seen[0] == seen[1]
    return seen[0]


def test_the_router_receives_what_the_pinned_parser_returns():
    pytest.importorskip("renderers")
    pytest.importorskip("verifiers.v1.clients.train")
    pytest.importorskip("reliquary_sandbox_verifiers.task")
    from renderers.base import ParsedToolCall, ToolCallParseStatus as S

    calls = [
        ParsedToolCall(raw="", name="bash", arguments={"command": "ls"}, token_span=(0, 1), status=S.OK),
        ParsedToolCall(raw="", token_span=(1, 2), status=S.UNCLOSED_BLOCK),
        ParsedToolCall(raw="", name="bash", arguments='{"command": ', token_span=(2, 3),
                       status=S.INVALID_JSON),
        ParsedToolCall(raw="", name="python", arguments={}, token_span=(3, 4), status=S.UNKNOWN_TOOL),
        ParsedToolCall(raw="", name="edit", arguments={"path": 1, "old_str": [1], "new_str": None},
                       token_span=(4, 5), status=S.OK),
        ParsedToolCall(raw="", name="", arguments={}, token_span=(5, 6), status=S.MISSING_NAME),
        ParsedToolCall(raw="", name="bash", arguments=None, token_span=(6, 7), status=S.OK),
    ]
    expected = pinned_tool_calls(calls, S.UNKNOWN_TOOL)
    assert _router_input(calls) == expected
    assert [name for name, _ in expected] == ["bash", "bash", "edit", "bash"]
    assert expected[-1] == ("bash", "{}")


def _call(function, params):
    body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in params)
    return f"<tool_call>\n<function={function}>\n{body}</function>\n</tool_call>"


# Completions whose calls a real model can emit: valid, a tool the job does not offer,
# no name, a name outside the harness, a non-string (coerced) argument, an unclosed and
# a malformed block, and several calls in one turn.
_COMPLETIONS = {
    "bash": _call("bash", [("command", "ls")]),
    "edit": _call("edit", [("path", "a.py"), ("old_str", "x"), ("new_str", "y")]),
    "no name": _call("", [("command", "ls")]),
    "unknown tool": _call("python", [("code", "1")]),
    "non-string arguments": _call("edit", [("path", "1"), ("old_str", "[1, 2]"), ("new_str", "null")]),
    "extra parameter": _call("bash", [("command", "ls"), ("timeout", "5")]),
    "unclosed": "<tool_call>\n<function=bash>\n<parameter=command>\nls\n",
    "json style": '<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>',
    "several": (_call("bash", [("command", "ls")]) + "\n" + _call("", [])
                + "\n" + _call("edit", [("path", "p"), ("old_str", "1"), ("new_str", "2")])),
}


@pytest.mark.skipif(not TOKENIZER, reason="set RELIQUARY_QWEN38_TOKENIZER")
@pytest.mark.parametrize("tools", [("bash",), ("bash", "edit")])
def test_the_validator_parses_real_completions_as_the_miner_routes_them(tools):
    """The validator's `QwenTurnRenderer.tool_calls` against the miner's path for the
    same tokens: the train client parses with the program's tools as verifiers' chat
    dialect carries them to the wire, then the bridge routes."""
    pytest.importorskip("renderers")
    train = pytest.importorskip("verifiers.v1.clients.train")
    program = pytest.importorskip("verifiers.v1.harnesses.bash.program")
    from verifiers.v1.dialects.chat import parse_tools

    validator = agentic_swe.load_turn_renderer(TOKENIZER, tools=tools)
    offered = [program.BASH_TOOL] + ([program.EDIT_TOOL] if "edit" in tools else [])
    wire_tools = [train.tool_to_wire(tool) for tool in parse_tools(offered)]
    miner = validator._r
    for case, text in _COMPLETIONS.items():
        ids = validator._tokenizer.encode("<think>\nx\n</think>\n\n" + text + "<|im_end|>",
                                          add_special_tokens=False)
        parsed = miner.parse_response(ids, tools=wire_tools)
        assert validator.tool_calls(ids) == _router_input(parsed.tool_calls), (tools, case)


_DEEP = "[" * 10_000 + "]" * 10_000


@pytest.mark.skipif(not TOKENIZER, reason="set RELIQUARY_QWEN38_TOKENIZER")
def test_a_parameter_nested_10k_deep_is_refused_not_raised():
    """The pinned parser's JSON coercion of an unschema'd parameter recurses: the
    validator refuses the trajectory (`bad_turns`) instead of crashing the intake."""
    pytest.importorskip("renderers")
    from reliquary.corpus.trajectory_parse import TrajectoryRefused, parse_trajectory

    r = agentic_swe.load_turn_renderer(TOKENIZER, tools=("bash",))
    prompt = r.initial_ids("Fix it.")
    opened = "<think>" in r._tokenizer.decode(prompt[-4:], skip_special_tokens=False)
    text = (("" if opened else "<think>\n") + "x\n</think>\n\n"
            + _call("bash", [("command", "ls"), ("timeout", _DEEP)]) + "<|im_end|>")
    completion = r._tokenizer.encode(text, add_special_tokens=False)
    for parse in (r.tool_calls, r.assistant_message):
        with pytest.raises(TrajectoryRefused) as caught:
            parse(completion)
        assert caught.value.reason == "bad_turns"
    with pytest.raises(TrajectoryRefused) as caught:
        parse_trajectory(r, prompt_ids=prompt, tokens=completion, spans=[(0, len(completion))],
                         stop="max_turns", max_turns=1)
    assert caught.value.reason == "bad_turns"


class _StubRenderer:
    def __init__(self):
        self._tokenizer = SimpleNamespace(all_special_tokens=[], added_tokens_decoder={})
        self.rendered = []

    def get_stop_token_ids(self):
        return [1, 2]

    def _token_id(self, name):
        return {"<tool_response>": 3, "</tool_response>": 4, "<|im_start|>": 5,
                "<think>": 6, "</think>": 7, "<|im_end|>": 8}[name]

    def render(self, messages, tools, add_generation_prompt):
        self.rendered.append((messages, tools))
        return SimpleNamespace(token_ids=[9])

    def parse_response(self, ids, tools):
        raise self.raises


@pytest.mark.parametrize("error", [RecursionError("maximum recursion depth exceeded"),
                                   ValueError("bad"), KeyError("name")])
def test_any_parser_failure_becomes_a_bad_turns_refusal(error):
    pytest.importorskip("renderers")
    from reliquary.corpus.trajectory_parse import TrajectoryRefused

    stub = _StubRenderer()
    stub.raises = error
    renderer = agentic_swe.QwenTurnRenderer(stub)
    for parse in (renderer.tool_calls, renderer.assistant_message):
        with pytest.raises(TrajectoryRefused) as caught:
            parse([1, 2])
        assert caught.value.reason == "bad_turns"
        assert caught.value.detail["error"] == type(error).__name__


def test_a_refusal_from_the_parser_passes_unchanged():
    pytest.importorskip("renderers")
    from reliquary.corpus.trajectory_parse import TrajectoryRefused

    stub = _StubRenderer()
    stub.raises = TrajectoryRefused("bad_stop", {"why": "stub"})
    with pytest.raises(TrajectoryRefused) as caught:
        agentic_swe.QwenTurnRenderer(stub).tool_calls([1])
    assert caught.value is stub.raises


def test_a_bash_only_renderer_renders_bash_only():
    pytest.importorskip("renderers")
    stub = _StubRenderer()
    agentic_swe.QwenTurnRenderer(stub, tools=("bash",)).initial_ids("Fix it.")
    messages, tools = stub.rendered[0]
    assert messages[0] == {"role": "system", "content": BASH_SENTENCE}
    assert messages[1] == {"role": "user", "content": "Fix it."}
    assert tools == [dict(BASH_HARNESS_TOOLS[0])]


def test_the_default_renderer_is_unchanged():
    pytest.importorskip("renderers")
    stub = _StubRenderer()
    agentic_swe.QwenTurnRenderer(stub).initial_ids("Fix it.")
    messages, tools = stub.rendered[0]
    assert messages[0]["content"] == BASH_SYSTEM_PROMPT and len(tools) == 2


def test_a_signed_source_serves_the_sandbox_prompt_without_the_notice():
    asked = []

    def prompt_of(split, index):
        asked.append((split, index))
        return f"task {index}"

    rows = {3: SimpleNamespace(instance_id="repo__x.3")}
    rows_asked = []

    def row_of(split, index):
        rows_asked.append((split, index))
        return None, rows[index]

    source = SignedSweSource(RowMap.identity("train", 0, 100), prompt_of=prompt_of, row_of=row_of)
    assert source.prompt(3) == "task 3" and source.prompt(3) == "task 3"
    assert asked == [("train", 3)]                      # cached
    assert agentic_swe.PINNED_NETWORK_NOTICE not in source.prompt(3)
    assert source.instance_id(3) == "repo__x.3"
    assert source.task_for(3).prompt == "task 3" and source.split == "train"
    assert source.task_for(3).id == "repo__x.3" and rows_asked == [("train", 3)]  # cached


def _no_sandbox_install(monkeypatch):
    """CI installs `.[dev]` only: reliquary_sandbox is absent, so its presence is faked."""
    monkeypatch.setattr("reliquary.sandbox.require_sandbox", lambda: None)


def test_sandbox_support_refuses_what_this_process_cannot_serve(monkeypatch):
    job = parse_job(_manifest(episode=signed_episode()))
    replay = parse_job(_manifest())
    assert "not a signed_sandbox" in agentic_swe.sandbox_support_refusal(replay.episode)
    _no_sandbox_install(monkeypatch)
    monkeypatch.setattr("reliquary.sandbox.sandbox_commit_refusal",
                        lambda pinned: f"the job pins reliquary-sandbox {pinned}")
    assert "the job pins" in agentic_swe.sandbox_support_refusal(job.episode)
    monkeypatch.setattr("reliquary.sandbox.sandbox_commit_refusal", lambda pinned: None)
    monkeypatch.setattr(agentic_swe.importlib.metadata, "version", lambda name: "9.9")
    assert "reliquary-swe==9.9 is installed" in agentic_swe.sandbox_support_refusal(job.episode)


def test_sandbox_support_compares_the_code_digest_record_0_carries(monkeypatch):
    """The gateway writes `name==version+g<sha16 of the installed code>` into record 0:
    the same version with other code is refused, the exact identity is served."""
    job = parse_job(_manifest(episode=signed_episode()))
    version = ENV_PACKAGE.split("==", 1)[1].split("+g", 1)[0]
    _no_sandbox_install(monkeypatch)
    monkeypatch.setattr("reliquary.sandbox.sandbox_commit_refusal", lambda pinned: None)
    monkeypatch.setattr(agentic_swe.importlib.metadata, "version", lambda name: version)
    monkeypatch.setattr(agentic_swe.importlib, "import_module", lambda name: None)
    monkeypatch.setattr(agentic_swe, "installed_env_package",
                        lambda package: f"{package}=={version}+gffffffffffffffff")
    refusal = agentic_swe.sandbox_support_refusal(job.episode)
    assert "+gffffffffffffffff is installed" in refusal and ENV_PACKAGE in refusal
    monkeypatch.setattr(agentic_swe, "installed_env_package", lambda package: ENV_PACKAGE)
    monkeypatch.setattr(bridged_swe, "bridged_env", lambda: object())
    assert agentic_swe.sandbox_support_refusal(job.episode) is None


def test_an_env_sandbox_module_that_fails_to_import_is_reported(monkeypatch):
    job = parse_job(_manifest(episode=signed_episode()))
    version = ENV_PACKAGE.split("==", 1)[1].split("+g", 1)[0]
    _no_sandbox_install(monkeypatch)
    monkeypatch.setattr("reliquary.sandbox.sandbox_commit_refusal", lambda pinned: None)
    monkeypatch.setattr(agentic_swe.importlib.metadata, "version", lambda name: version)

    real_import = agentic_swe.importlib.import_module

    def import_module(name, *args, **kwargs):
        # Only the env's sandbox module fails: the harness loads its own modules through import_module too.
        if name.split(".", 1)[0] == "reliquary_swe":
            raise RuntimeError("verifiers is not the pinned commit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(agentic_swe.importlib, "import_module", import_module)
    refusal = agentic_swe.sandbox_support_refusal(job.episode)
    assert "reliquary_swe cannot be imported (RuntimeError: verifiers is not the pinned" \
        in refusal


def test_a_job_at_another_image_count_than_the_bridge_serves_is_refused(monkeypatch):
    import dataclasses

    job = parse_job(_manifest(episode=signed_episode()))
    episode = dataclasses.replace(job.episode,
                                  env=dataclasses.replace(job.episode.env, num_images=10))
    _no_sandbox_install(monkeypatch)
    assert "default 20 images" in agentic_swe.sandbox_support_refusal(episode)


def test_the_verifiers_bridge_is_checked_for_every_process(monkeypatch):
    job = parse_job(_manifest(episode=signed_episode()))
    version = ENV_PACKAGE.split("==", 1)[1].split("+g", 1)[0]
    _no_sandbox_install(monkeypatch)
    monkeypatch.setattr("reliquary.sandbox.sandbox_commit_refusal", lambda pinned: None)
    monkeypatch.setattr(agentic_swe.importlib.metadata, "version", lambda name: version)
    monkeypatch.setattr(agentic_swe, "installed_env_package", lambda package: ENV_PACKAGE)

    def import_module(name):
        if name == "reliquary_sandbox_verifiers":
            raise RuntimeError("verifiers is not the pinned commit")

    monkeypatch.setattr(agentic_swe.importlib, "import_module", import_module)
    refusal = agentic_swe.sandbox_support_refusal(job.episode, need_bridge=False)
    assert refusal == "the verifiers bridge cannot load: verifiers is not the pinned commit"


def _installed_reliquary_swe(tmp_path, monkeypatch, version="0.3.0"):
    """A real installed `reliquary-swe` distribution (dist-info + RECORD) on sys.path, so
    the identity is computed by the sandbox's own registry over its files."""
    import importlib
    import sys

    root = tmp_path / "site"
    (root / "reliquary_swe").mkdir(parents=True)
    (root / "reliquary_swe" / "__init__.py").write_text("VALUE = 1\n")
    info = root / f"reliquary_swe-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: reliquary-swe\nVersion: {version}\n")
    (info / "top_level.txt").write_text("reliquary_swe\n")
    (info / "RECORD").write_text(f"reliquary_swe/__init__.py,,\nreliquary_swe-{version}.dist-info/RECORD,,\n")
    for name in [m for m in sys.modules if m == "reliquary_swe" or m.startswith("reliquary_swe.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(root))
    importlib.invalidate_caches()


def test_a_job_pinning_the_bridged_identity_parses_is_served_and_placed(tmp_path, monkeypatch):
    """The identity the code computes for the installed package (no stand-in) is one a
    job can pin: parse_job accepts it, sandbox_support_refusal serves it, and the fleet
    places a session on a machine reporting it."""
    pytest.importorskip("reliquary_sandbox_service.episodes")
    from reliquary import sandbox
    from reliquary.sandbox.fleet import Fleet, Placement
    from tests.unit.sandbox_fixtures import (
        ADDRESS, BUDGETS, ENV, IMAGE, MACHINE, NOW, capacity_report, machine_document, signer,
    )
    from tests.unit.test_corpus_job_signed_sandbox import sandbox_spec

    _installed_reliquary_swe(tmp_path, monkeypatch)
    identity = agentic_swe.installed_env_package("reliquary-swe")
    assert identity.startswith("reliquary-swe==0.3.0+g") and identity.endswith(".vfb2")
    job = parse_job(_manifest(episode=signed_episode(sandbox=sandbox_spec(
        env_package=identity, sandbox_commit=sandbox.SANDBOX_COMMIT))))
    assert job.episode.sandbox.env_package == identity
    monkeypatch.setattr("reliquary.sandbox.sandbox_commit_refusal", lambda pinned: None)
    # Building the bridged env needs the real taskset; the identity above does not.
    monkeypatch.setattr(bridged_swe, "bridged_env", lambda: object())
    assert agentic_swe.sandbox_support_refusal(job.episode) is None

    machine = signer(tmp_path, "m", "k1")

    async def read_documents():
        return [machine_document(machine)]

    async def fetch(address):
        return capacity_report(machine, at=NOW, env_packages={ENV: identity})

    fleet = Fleet(read_documents=read_documents, fetch_report=fetch, clock=lambda: NOW)
    asyncio.run(fleet.refresh_directory())
    asyncio.run(fleet.poll_once())
    assert fleet.pick(image=IMAGE, env=ENV, env_package=job.episode.sandbox.env_package,
                      budgets=BUDGETS, validity_s=4500, now=NOW) == Placement(MACHINE, ADDRESS)


def test_an_install_the_bridge_cannot_serve_is_refused(monkeypatch):
    """An editable reliquary-swe has an identity, but the bridge serves packaged tasksets
    only: refused here, not at the first prompt."""
    job = parse_job(_manifest(episode=signed_episode()))
    version = ENV_PACKAGE.split("==", 1)[1].split("+g", 1)[0]
    _no_sandbox_install(monkeypatch)
    monkeypatch.setattr("reliquary.sandbox.sandbox_commit_refusal", lambda pinned: None)
    monkeypatch.setattr(agentic_swe.importlib.metadata, "version", lambda name: version)
    monkeypatch.setattr(agentic_swe.importlib, "import_module", lambda name: None)
    monkeypatch.setattr(agentic_swe, "installed_env_package", lambda package: ENV_PACKAGE)

    def unpackaged():
        raise ValueError("reliquary-swe is unpackaged")

    monkeypatch.setattr(bridged_swe, "bridged_env", unpackaged)
    refusal = agentic_swe.sandbox_support_refusal(job.episode)
    assert refusal == ("the bridge cannot serve the installed reliquary-swe "
                       "(ValueError: reliquary-swe is unpackaged)")


@pytest.mark.skipif(not TOKENIZER, reason="RELIQUARY_QWEN38_TOKENIZER unset")
def test_a_turn_reasoning_after_a_think_the_prompt_opened_is_canonical():
    """A thinking template (Teutonic's) opens <think> in the generation prompt: the turn starts inside the
    reasoning. Its honest spans re-render to themselves; markup spelled inside the reasoning still does not."""
    pytest.importorskip("renderers")
    r = agentic_swe.load_turn_renderer(TOKENIZER, tools=("bash",))
    prompt = r.initial_ids("Fix it.")
    opened = "<think>" in r._tokenizer.decode(prompt[-4:], skip_special_tokens=False)
    head = "" if opened else "<think>\n"

    def canonical(text):
        return r.span_is_canonical(prompt, r._tokenizer.encode(head + text, add_special_tokens=False))

    assert canonical("Look first.\n</think>\n\n" + _call("bash", [("command", "ls")]) + "<|im_end|>")
    assert canonical("Done thinking.\n</think>\n\nFixed.<|im_end|>")
    assert not canonical("I spell </think> here.\n</think>\n\nFixed.<|im_end|>")
