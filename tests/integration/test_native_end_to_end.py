"""native@1 end to end on four env kinds, miner to validator, over a real local gateway.

Real: reliquary-sandbox's gateway (`local_gateway`: routes, manager, /3 open with the signed env spec, the
function routes, image signing, grading); its customer version loader and OpenEnv task
(`reliquary_sandbox_verifiers.customer:sandbox_task` -> `task_from_openenv`, the env spec built by the gateway);
the OpenEnv bridge (`openenv_bridge.py`, run as a process: `serve` over the env server's /ws, `call` per tool
call); the miner's loop (`HarnessEpisodeRunner`) and the validator's lease check (`LeaseEpisodeChecker`).

Fakes: the boxes are `FakeBoxes` (in memory) for the SWE env; for the OpenEnv envs, the commands the task runs
in its box (the env server, the bridge, each step) run as processes on this host (`HostBoxes`). The env servers
are toy servers speaking OpenEnv's /ws protocol (openenv-core is not needed): a counter with an action schema,
an MCP calculator, and a designworld-shaped MCP env whose `view_reference` answers an MCP ImageContent. The
model is a scripted engine answering tokenized completions (`FakeEngine`).

Each case: the miner plays the env under native@1 (Qwen3.8 for text, Qwen3.5 for images) through a /3 token,
the validator re-renders it token for token from the signed transcript, and the reward is the gateway's grading
of the same calls. The legacy case: a job pinned to `openenv-step@1` at a previous digest plays the same OpenEnv
version (a /2 session) and validates on this build."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import textwrap
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("renderers")
pytest.importorskip("websockets")
pytest.importorskip("reliquary_sandbox_service.episodes.testing")

from reliquary_sandbox_service.episodes import testing  # noqa: E402
from reliquary_sandbox_service.episodes.local_gateway import local_gateway, serve_app  # noqa: E402
from reliquary_sandbox_service.task_runtime import ExecResult  # noqa: E402
from reliquary_sandbox_verifiers import customer_openenv as co  # noqa: E402

from tests.unit import harness_episode_parity as parity  # noqa: E402

pytestmark = pytest.mark.slow

QWEN38 = os.environ.get("RELIQUARY_QWEN38_TOKENIZER")
QWEN35 = os.environ.get("RELIQUARY_TEST_QWEN35_TOKENIZER")


def _has(directory):
    return bool(directory) and os.path.isfile(os.path.join(directory, "tokenizer.json"))


needs_tokenizers = pytest.mark.skipif(not (_has(QWEN38) and _has(QWEN35)),
                                      reason="set RELIQUARY_QWEN38_TOKENIZER and RELIQUARY_TEST_QWEN35_TOKENIZER")
LEASE_ID, PROMPT_IDX, CHECKPOINT, HOTKEY = "lease-native-e2e", 0, 5, "5NativeE2E"
LEASE = SimpleNamespace(lease_id=LEASE_ID, prompt_idx=PROMPT_IDX, hotkey=HOTKEY, checkpoint=CHECKPOINT, nonce="cd")
CUSTOMER_ENV = "customer"
SWE_ENV = "swe"
ENV_IMAGE = "registry.reliqua.ai/envs/toy@sha256:" + "c" * 64


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _png(color: str) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (56, 56), color).save(out, format="PNG")
    return out.getvalue()


REFERENCE_PNG = _png("red")
REFERENCE_URI = "data:image/png;base64," + base64.b64encode(REFERENCE_PNG).decode()

# -- the toy env servers (OpenEnv's /ws protocol: reset / step / state, answered as observations) -------------

TOY_ENV = textwrap.dedent('''
    import asyncio, base64, json, os, sys
    from websockets.asyncio.server import serve

    KIND, PORT = sys.argv[1], int(sys.argv[2])
    HERE = os.path.dirname(os.path.abspath(__file__))


    def text(value):
        return {"content": [{"type": "text", "text": str(value)}], "structured_content": None, "is_error": False}


    class Counter:
        def reset(self, seed=0, **_):
            self.total = int(seed)
            return {"observation": {"total": self.total}, "reward": None, "done": False}

        def step(self, action):
            if set(action) != {"amount"}:
                raise ValueError("an action is {amount}")
            self.total += int(action["amount"])          # pydantic's lax int, as an OpenEnv Action
            return {"observation": {"total": self.total}, "reward": 0.5 if self.total == 10 else 0.0,
                    "done": self.total >= 10}


    class Mcp:
        def reset(self, **_):
            self.drawn = None
            return {"observation": {"tools": KIND}, "reward": None, "done": False}

        def step(self, action):
            if action.get("type") != "call_tool":
                raise ValueError("an MCP env takes call_tool actions")
            name, args = action["tool_name"], action.get("arguments") or {}
            reward, done = 0.0, False
            if KIND == "calc" and name == "add":
                result = text(int(args["a"]) + int(args["b"]))
            elif KIND == "calc" and name == "submit":
                reward, done, result = (1.0 if int(args["answer"]) == 42 else 0.0), True, text("submitted")
            elif KIND == "design" and name == "view_reference":
                with open(os.path.join(HERE, "reference.png"), "rb") as f:
                    data = base64.b64encode(f.read()).decode()
                result = {"content": [{"type": "image", "data": data, "mimeType": "image/png"},
                                      {"type": "text", "text": "the reference design"}],
                          "structured_content": None, "is_error": False}
            elif KIND == "design" and name == "draw":
                self.drawn = (args["shape"], args["color"])
                result = text(f"drew a {args['color']} {args['shape']}")
            elif KIND == "design" and name == "submit":
                reward, done = (0.75 if self.drawn == ("square", "red") else 0.0), True
                result = text("submitted")
            else:
                raise ValueError(f"no tool {name}")
            return {"observation": {"tool_name": name, "result": result, "error": None}, "reward": reward,
                    "done": done}


    async def episode(ws):
        env = Counter() if KIND == "counter" else Mcp()
        async for raw in ws:
            message = json.loads(raw)
            try:
                if message["type"] == "reset":
                    answer = {"type": "observation", "data": env.reset(**(message.get("data") or {}))}
                elif message["type"] == "step":
                    answer = {"type": "observation", "data": env.step(message.get("data") or {})}
                else:
                    answer = {"type": "state", "data": {}}
            except (ValueError, KeyError, TypeError) as exc:
                answer = {"type": "error", "data": {"code": "VALIDATION_ERROR", "message": str(exc)}}
            await ws.send(json.dumps(answer))


    async def main():
        async with serve(episode, "127.0.0.1", PORT):
            await asyncio.Future()

    asyncio.run(main())
''')

ADD_SCHEMA = {"title": "Add", "type": "object", "properties": {"amount": {"type": "integer"}},
              "required": ["amount"]}
CALC_TOOLS = [
    {"name": "add", "description": "Add two integers.",
     "inputSchema": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                     "required": ["a", "b"]}},
    {"name": "submit", "description": "Submit the answer.",
     "inputSchema": {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}},
]
DESIGN_TOOLS = [
    {"name": "view_reference", "description": "Show the reference design.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "draw", "description": "Draw one shape on the canvas.",
     "inputSchema": {"type": "object", "properties": {"shape": {"type": "string"}, "color": {"type": "string"}},
                     "required": ["shape", "color"]}},
    {"name": "submit", "description": "Submit the canvas.", "inputSchema": {"type": "object", "properties": {}}},
]
SWE_PROMPT = "Write 42 to /work/answer.txt."
SWE_DECLARED = {"messages": [{"role": "user", "content": SWE_PROMPT}]}


def swe_task(split: str, index: int):
    """The gateway's fake SWE env (bash + edit, graded by its `check`), with the env spec the gateway builds."""
    from reliquary_sandbox_verifiers.customer import _with_env_spec

    return _with_env_spec(testing.fake_sandbox_task(split, index), SWE_DECLARED, f"swe {split}/{index}")


@dataclass
class Case:
    name: str
    family: str                          # native@1's family (its digest's); "legacy" for openenv-step@1
    env: str
    kind: str | None                     # the toy env server; None for the SWE env
    turns: list[str]
    reward: float
    calls: list[str]
    declared: dict = field(default_factory=dict)
    images: list[str] = field(default_factory=list)


def _call(name, **params):
    return parity._call(name, **{k: str(v) for k, v in params.items()})


CASES = [
    Case("swe", "qwen38", SWE_ENV, None, [
        parity._turn("Write a draft, then fix it.", _call("bash", command="write /work/answer.txt 41"),
                     _call("edit", path="/work/answer.txt", old_str="41", new_str="42")),
        parity._turn("Check it.", _call("bash", command="cat /work/answer.txt")),
        parity._turn("Done.", content="The answer is written."),
    ], 1.0, ["bash", "edit", "bash"]),
    Case("openenv-step", "qwen38", CUSTOMER_ENV, "counter", [
        parity._turn("Add three.", _call("step", amount=3)),
        parity._turn("Three more reaches ten.", _call("step", amount=3)),
        parity._turn("Done.", content="The counter is at ten."),
    ], 0.5, ["step", "step"],
        declared={"reset": {"seed": 4}, "observation": {"total": 4}, "aggregate": "sum",
                  "action_schema": ADD_SCHEMA, "messages": [{"role": "user", "content": "Bring the counter to 10."}]}),
    Case("mcp-text", "qwen38", CUSTOMER_ENV, "calc", [
        parity._turn("Add them.", _call("add", a=17, b=25)),
        parity._turn("Submit.", _call("submit", answer=42)),
        parity._turn("Done.", content="Submitted 42."),
    ], 1.0, ["add", "submit"],
        declared={"reset": {}, "observation": {"tools": "calc"}, "aggregate": "sum", "mcp_tools": CALC_TOOLS,
                  "messages": [{"role": "user", "content": "Compute 17 + 25 with the tools, then submit it."}]}),
    Case("mcp-image", "qwen35", CUSTOMER_ENV, "design", [
        parity._turn("Look at the reference first.", _call("view_reference")),
        parity._turn("A red square.", _call("draw", shape="square", color="red"), _call("submit")),
        parity._turn("Done.", content="Submitted the design."),
    ], 0.75, ["view_reference", "draw", "submit"],
        declared={"reset": {}, "observation": {"tools": "design"}, "aggregate": "last", "mcp_tools": DESIGN_TOOLS,
                  "messages": [{"role": "user", "content": "Recreate the reference design on the canvas."}]},
        images=[REFERENCE_URI]),
]
LEGACY = Case("legacy-openenv-step@1", "legacy", CUSTOMER_ENV, "counter", [
    parity._turn("Add three.", _call("step", amount=3)),
    parity._turn("Three more reaches ten.", _call("step", amount=3)),
    parity._turn("Done.", content="The counter is at ten."),
], 0.5, ["step", "step"], declared=CASES[1].declared)


# -- the boxes: in memory, except what an OpenEnv task runs (env server, bridge, steps): host processes -------

class HostBoxes(testing.FakeBoxes):
    """`FakeBoxes` whose files under `root` are this host's, and whose `sh` / `python3` commands (the OpenEnv
    task's prepare, its bridge, each step's `step_command`) run as host processes."""

    def __init__(self, images, root: Path) -> None:
        super().__init__(images)
        self.root = str(root)
        self.path = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")

    def _mine(self, path) -> bool:
        return str(path) == self.root or str(path).startswith(self.root + "/")

    def _host(self, argv, *, timeout_s, output_limit, env):
        done = subprocess.run(argv, capture_output=True, timeout=timeout_s, stdin=subprocess.DEVNULL,
                              env={"PATH": self.path, "HOME": os.environ.get("HOME", "/tmp"), **(env or {})})
        cut = len(done.stdout) + len(done.stderr) > output_limit
        return ExecResult(done.stdout[:output_limit], done.stderr[:output_limit], done.returncode, False, cut)

    def exec(self, box_id, argv, *, timeout_s, output_limit, stdin=None, env=None, workdir=None, user=None):
        if argv[:1] in (["sh"], ["python3"]) or (argv[:2] == ["mkdir", "-p"] and self._mine(argv[-1])):
            self._box(box_id)
            self.exec_log.append((box_id, list(argv), workdir, user))
            return self._host(argv, timeout_s=timeout_s, output_limit=output_limit, env=env)
        return super().exec(box_id, argv, timeout_s=timeout_s, output_limit=output_limit, stdin=stdin, env=env,
                            workdir=workdir, user=user)

    def bash(self, box_id, call_id, command, *, timeout_s, output_limit, env, workdir, user):
        if command.startswith("python3 -I "):
            self._box(box_id)
            return self._host(["sh", "-c", command], timeout_s=timeout_s, output_limit=output_limit, env=env)
        return super().bash(box_id, call_id, command, timeout_s=timeout_s, output_limit=output_limit, env=env,
                            workdir=workdir, user=user)

    def make_dirs(self, box_id, path, *, user=None, timeout_s=None):
        if self._mine(path):
            self._box(box_id)
            os.makedirs(path, exist_ok=True)
        return super().make_dirs(box_id, path, user=user, timeout_s=timeout_s)

    def write_file(self, box_id, path, data, *, user=None, timeout_s=None):
        if not self._mine(path):
            return super().write_file(box_id, path, data, user=user, timeout_s=timeout_s)
        self._box(box_id)
        Path(path).write_bytes(bytes(data))

    def read_file(self, box_id, path, max_bytes, *, user=None, timeout_s=None):
        if not self._mine(path):
            return super().read_file(box_id, path, max_bytes, user=user, timeout_s=timeout_s)
        self._box(box_id)
        data = Path(path).read_bytes()
        if len(data) > max_bytes:
            raise ValueError(path)
        return data


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _customer_version(root: Path, declared: dict) -> str:
    """A qualified OpenEnv version of one task under `root` (the layout the subnet's qualification writes); its
    split."""
    body = _canonical(declared) + b"\n"
    sha = hashlib.sha256(body).hexdigest()
    folder = root / "toy-account" / "toy-env" / sha
    folder.mkdir(parents=True)
    (folder / "tasks.jsonl").write_bytes(body)
    (folder / "record.json").write_text(json.dumps({
        "status": "qualified", "kind": "agentic", "format": "openenv", "account": "toy-account",
        "name": "toy-env", "sha256": sha, "prompt_set": {"sha256": sha}}))
    return f"toy-account/toy-env@{sha}"


def _declaration(case: Case, workdir: Path) -> dict:
    port = _port()
    extra = {k: v for k, v in case.declared.items() if k != "observation"}
    body = {"format": "openenv", "key": case.kind, "index": 0, "image": ENV_IMAGE, "workdir": str(workdir),
            "command": [sys.executable, str(workdir / "toy_env.py"), case.kind, str(port)], "port": port,
            "observation_sha256": hashlib.sha256(_canonical(case.declared["observation"])).hexdigest(), **extra}
    return {**body, "content_sha256": hashlib.sha256(_canonical(body)).hexdigest()}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """`build(case)`: (env, split, image, declared) of the case's env, an OpenEnv one as a qualified customer
    version, its bridge's files under the case's own folder. Every host process started there is killed after."""
    root = tmp_path / "box"
    bridge = root / "b"
    root.mkdir()
    assert len(str(bridge / "bridge.sock")) < 100, "a unix socket path must stay short"
    monkeypatch.setattr(co, "BRIDGE_DIR", str(bridge))
    monkeypatch.setattr(co, "BRIDGE", str(bridge / "bridge.py"))
    monkeypatch.setattr(co, "SOCKET", str(bridge / "bridge.sock"))
    monkeypatch.setattr(co, "TRAJECTORY", str(bridge / "trajectory.jsonl"))
    (root / "toy_env.py").write_text(TOY_ENV)
    (root / "reference.png").write_bytes(REFERENCE_PNG)
    versions = tmp_path / "versions"
    monkeypatch.setenv("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR", str(versions))

    def build(case: Case):
        if case.kind is None:
            return SWE_ENV, "train", testing.FAKE_IMAGE, None
        declared = _declaration(case, root)
        return CUSTOMER_ENV, _customer_version(versions, declared), ENV_IMAGE, declared

    yield SimpleNamespace(root=root, bridge=bridge, versions=versions, build=build)
    subprocess.run(["pkill", "-f", str(root)], check=False)


@contextmanager
def gateway(world):
    """`testing.fake_gateway`, over `HostBoxes`, serving the SWE env and the customer versions."""
    workdir = world.root.parent / "gw"
    workdir.mkdir()
    helper = workdir / "busybox"
    helper.write_bytes(b"not really busybox")
    boxes = HostBoxes([testing.FAKE_IMAGE, ENV_IMAGE], world.root)
    envs = {SWE_ENV: "tests.integration.test_native_end_to_end:swe_task",
            CUSTOMER_ENV: "reliquary_sandbox_verifiers.customer:sandbox_task"}
    with local_gateway(workdir / "gateway", envs=envs, images=[testing.FAKE_IMAGE], task_runtime=boxes,
                       episode_customer_dir=world.versions, episode_allow_unquoted_disk=True,
                       episode_helper_busybox=helper,
                       episode_helper_busybox_sha256=hashlib.sha256(helper.read_bytes()).hexdigest()) as served:
        yield served, boxes


# -- the two sides ----------------------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def sent(monkeypatch):
    """What the miner hands the engine with each prompt: the renderer's images (data URIs, in prompt order).
    Encoding them is vLLM's (not installed here): the fake engine reads ids."""
    import renderers.client
    from reliquary_harness import engine

    seen = SimpleNamespace(images=[])
    turn = engine.GenerateEngine.turn

    async def spy(self, prompt_ids, **kwargs):
        seen.images.append(list(getattr(self._renderer, "images", None) or []))
        return await turn(self, prompt_ids, **kwargs)

    monkeypatch.setattr(engine.GenerateEngine, "turn", spy)
    monkeypatch.setattr(renderers.client, "_build_qwen_vl_features",
                        lambda mm_data, **_: {"images": len(mm_data.mm_items.get("image") or [])})
    return seen


def _pin(case: Case) -> dict:
    from reliquary.environment.agentic_swe import NATIVE_DIGESTS, PREVIOUS_HARNESS_DIGESTS

    if case.family == "legacy":
        return {"id": "openenv-step", "version": "1", "digest": PREVIOUS_HARNESS_DIGESTS["openenv-step@1"][0]}
    return {"id": "native", "version": "1", "digest": NATIVE_DIGESTS[case.family]}


def _tokenizer_dir(case: Case) -> str:
    return QWEN35 if case.family == "qwen35" else QWEN38


def _tools(case: Case) -> tuple[str, ...]:
    from reliquary.environment.agentic_swe import FUNCTIONS_TOOLS

    return ("step",) if case.family == "legacy" else FUNCTIONS_TOOLS


def _renderers(case: Case):
    """What every side builds for the job: `job_turn_renderer` of a job pinned to the case's harness."""
    from reliquary.environment.agentic_swe import harness_pin_refusal, job_turn_renderer

    pin = _pin(case)
    assert harness_pin_refusal(pin, variants=False) is None
    job = SimpleNamespace(episode=SimpleNamespace(harness_spec=pin, sandbox=SimpleNamespace(tools=_tools(case))))
    return job_turn_renderer(job, _tokenizer_dir(case))


def _token(served, case: Case, env: str, split: str, image: str) -> dict:
    from reliquary_sandbox.attest import SessionClaims, issue_session_token

    from reliquary.protocol.service_episode import rl_lease_engagement
    from reliquary.sandbox.sessions import session_tools_version

    now = int(time.time())
    claims = SessionClaims(session_id=uuid.uuid4().hex, hotkey=HOTKEY, engagement=rl_lease_engagement(LEASE_ID, 0),
                           env=env, split=split, index=PROMPT_IDX, image=image, checkpoint=f"k{CHECKPOINT}",
                           machine_id=served.settings.machine_id, issued_at=now, expires_at=now + 3600,
                           budgets=parity._budgets(), tools_version=session_tools_version(_tools(case)))
    return issue_session_token(claims, served.validator)


def _keys(served):
    from reliquary_sandbox.attest import Ed25519TokenVerifier, MachineKey, StaticDirectory

    directory = StaticDirectory([MachineKey(served.settings.machine_id, served.machine.key_id,
                                            served.machine.public_key_b64, 0)])
    return directory, Ed25519TokenVerifier({served.validator.key_id: served.validator.public_key_b64})


def _prompt(case: Case, declared) -> str | None:
    """The task prompt a legacy job's episode starts from (a native one starts from record 0)."""
    return declared["messages"][0]["content"] if case.family == "legacy" else None


def _play(case: Case, world):
    """One episode through the miner's runner against the gateway: (result, engine, keys, task, trajectory)."""
    from reliquary.environment.agentic_swe import harness_of, is_native_renderer
    from reliquary.miner.harness_episode import HarnessEpisodeRunner

    pin, renderers = _pin(case), _renderers(case)
    engine = parity.FakeEngine(parity._tokenizer(_tokenizer_dir(case)), case.turns, renderers.stop_ids, 1 << 20)
    env, split, image, declared = world.build(case)

    async def run():
        with gateway(world) as (served, _), serve_app(engine.app) as engine_url:
            async with HarnessEpisodeRunner(
                    gateway_url=served.url, model=parity.MODEL, renderer_dir=_tokenizer_dir(case),
                    generate_url=engine_url, sampling=SimpleNamespace(temperature=1.0, top_p=1.0), max_tokens=256,
                    max_turns=6, spec=None if is_native_renderer(renderers) else harness_of(pin), pin=pin) as runner:
                result = await runner.run(token=_token(served, case, env, split, image),
                                          prompt=_prompt(case, declared))
            trajectory = Path(co.TRAJECTORY).read_bytes() if declared is not None else None
            return result, _keys(served), trajectory

    result, keys, trajectory = asyncio.run(run())
    task = SimpleNamespace(env=env, split=split, declared=declared)
    return result, engine, keys, task, trajectory


def _rollout(result, engine):
    """The rollout the miner submits: its completion after the prompt, the model spans, the transcript."""
    prompt = engine.requests[0]["token_ids"]
    full = engine.requests[-1]["token_ids"] + engine.completions[-1]
    spans = []
    for request, completion in zip(engine.requests, engine.completions):
        start = len(request["token_ids"]) - len(prompt)
        spans.append((start, start + len(completion)))
    episode = {"transcript": result.transcript, "stop": result.trace.stop_condition}
    return prompt, SimpleNamespace(episode=episode, force_span=None, tokens=full[len(prompt):], spans=spans)


def _checker(case: Case, task, transcript, keys):
    """The validator's lease check of the case's env policy, built from its own renderer of the job."""
    from reliquary.validator.rl_episode import LeaseEpisodeChecker

    body = transcript["records"][0]["body"]
    pin = _pin(case)
    policy = SimpleNamespace(environment=task.env, sandbox_env=task.env, split=task.split,
                             env_package=body["env_package"], tools=_tools(case), max_turns=6,
                             max_tokens_per_turn=256, max_episode_tokens=1 << 16, harness_pin=lambda: pin)
    source = SimpleNamespace(prompt=lambda index: _prompt(case, task.declared) or pytest.fail(
        "a native episode's prompt is its record 0's"))
    directory, verifier = keys
    return LeaseEpisodeChecker(policy=policy, renderer=_renderers(case), source=source,
                               directory=lambda now: directory, token_verifier=verifier)


def _tampered(rollout):
    """The rollout with one token of its first observation (between the first two model spans) changed."""
    at = (rollout.spans[0][1] + rollout.spans[1][0]) // 2
    tokens = list(rollout.tokens)
    tokens[at] = tokens[at] + 1
    return SimpleNamespace(**{**vars(rollout), "tokens": tokens})


def _check_episode(case: Case, world, sent):
    from reliquary_sandbox.attest.records import FUNCTIONS_TOOLS_VERSION

    result, engine, keys, task, trajectory = _play(case, world)
    assert result.error is None and result.trace.stop_condition == "agent_completed", result.error
    records = [record["body"] for record in result.transcript["records"]]
    native = case.family != "legacy"
    assert (records[0]["tools_version"] == FUNCTIONS_TOOLS_VERSION) == native
    if native:
        assert records[0]["env_spec"]["functions"], records[0]
    calls = [body for body in records if body["kind"] == "call"]
    assert [body["tool"] for body in calls] == case.calls and not result.refusals
    assert all(body["exit_code"] == 0 for body in calls), calls

    # The gateway's grading of the calls: the final record's reward, the toy env's by construction, and for an
    # OpenEnv env what its trajectory (written by the bridge, step by step) aggregates to.
    final = result.final["body"]
    assert final["status"] == "graded" and float(final["reward"]) == case.reward, final
    if trajectory is not None:
        assert co.reward_of(trajectory, task.declared["aggregate"]).reward == case.reward

    # The validator: transcript verified, prompt and every turn re-rendered token for token, the reward signed.
    prompt, rollout = _rollout(result, engine)
    checker = _checker(case, task, result.transcript, keys)
    graded = checker.grade(LEASE, [rollout], received=time.time())
    assert graded.reject is None, graded
    assert list(graded.prompt_tokens) == prompt
    assert graded.rewards == (case.reward,)
    # The re-render compares: one observation token changed is refused at the parse.
    assert checker.grade(LEASE, [_tampered(rollout)], received=time.time()).reject == "episode_parse"

    if case.images:
        # The image is signed apart in its call record, and the validator's images are what the miner sent.
        looked = next(body for body in calls if body["tool"] == "view_reference")
        assert looked["images"] == case.images and REFERENCE_URI.split(",", 1)[1] not in looked["output"]
        assert all(body["images"] == [] for body in calls if body is not looked)
        assert graded.images == (tuple(case.images),)
        assert sent.images == [[], case.images, case.images] and sent.images[-1] == list(graded.images[0])
        from reliquary.environment.agentic_swe import NativeRenderers

        pad = NativeRenderers(_pin(case), _tokenizer_dir(case)).image_pad_id
        assert pad is not None and pad in rollout.tokens
    else:
        assert graded.images is None and all(not body.get("images") for body in calls)
    return result


@needs_tokenizers
@pytest.mark.parametrize("case", CASES, ids=[case.name for case in CASES])
def test_a_native_episode_plays_and_validates_end_to_end(case, world, sent):
    _check_episode(case, world, sent)


@needs_tokenizers
def test_a_job_pinned_to_openenv_step_v1_at_a_previous_digest_plays_and_validates(world, sent):
    from reliquary.environment.agentic_swe import HARNESS_DIGESTS

    assert _pin(LEGACY)["digest"] != HARNESS_DIGESTS["openenv-step@1"]
    result = _check_episode(LEGACY, world, sent)
    body = result.transcript["records"][0]["body"]
    assert body["tools"] == ["step"] and "env_spec" not in body
