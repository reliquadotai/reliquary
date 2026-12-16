"""native@1 on every side: the miner plays an episode from record 0's signed env spec, and the validator
re-renders it from the same record 0, token for token (Qwen3.5, a vision family)."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import io
import json
import os
import time
import uuid
from types import SimpleNamespace

import pytest

pytest.importorskip("renderers")
pytest.importorskip("reliquary_sandbox_service.episodes.testing")

from reliquary_sandbox_service.episodes import testing  # noqa: E402
from reliquary_sandbox_service.episodes.local_gateway import serve_app  # noqa: E402

from tests.unit import harness_episode_parity as parity  # noqa: E402

QWEN35 = os.environ.get("RELIQUARY_TEST_QWEN35_TOKENIZER")
needs_qwen35 = pytest.mark.skipif(not QWEN35 or not os.path.isfile(os.path.join(QWEN35 or "", "tokenizer.json")),
                                  reason="set RELIQUARY_TEST_QWEN35_TOKENIZER to a Qwen3.5 tokenizer+processor dir")
LEASE_ID, PROMPT_IDX, CHECKPOINT, HOTKEY = "lease-native-1", 2, 3, "5NativeHotkey"


@pytest.fixture(autouse=True)
def sent(monkeypatch):
    """What the miner hands the engine with each prompt: the renderer's images (data URIs, in prompt order) and the
    image items of the multimodal payload. Encoding them is vLLM's (not installed here): the fake engine reads ids."""
    import renderers.client
    from reliquary_harness import engine

    seen = SimpleNamespace(images=[], items=[])
    turn = engine.GenerateEngine.turn

    async def spy(self, prompt_ids, **kwargs):
        seen.images.append(list(self._renderer.images) if getattr(self._renderer, "images", None) else [])
        return await turn(self, prompt_ids, **kwargs)

    def features(mm_data, **_):
        seen.items.append(len(mm_data.mm_items.get("image") or []))
        return {"images": seen.items[-1]}

    monkeypatch.setattr(engine.GenerateEngine, "turn", spy)
    monkeypatch.setattr(renderers.client, "_build_qwen_vl_features", features)
    return seen


def _uri(color: str) -> str:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (56, 56), color).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


RED, BLUE = _uri("red"), _uri("blue")
FUNCTIONS = [
    {"name": "bash", "description": "Run a shell command.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "look", "description": "Show the reference.", "parameters": {"type": "object", "properties": {}}},
]
ENV_SPEC = {"format": "reliquary-env/1", "instructions": "Draw what the reference shows.", "functions": FUNCTIONS,
            "first_message": [{"type": "text", "text": "Recreate this:"}, {"type": "image", "data": RED}],
            "modalities": ["image", "text"]}
ROUTES = {"bash": "exec", "look": "mcp"}
LOOK_ANSWER = {"observation": {"content": [{"type": "image", "data": BLUE.split(",", 1)[1], "mimeType": "image/png"},
                                           {"type": "text", "text": "the reference"}]}}
TURNS = [
    parity._turn("Look, then write.", parity._call("look"), parity._call("bash", command="echo hi"),
                 parity._call("edit", path="/work/a", old_str="a", new_str="b")),
    parity._turn("Done.", content="It is drawn."),
]


def native_task(split: str, index: int):
    """The fake env, as a reliquary-tools/3 task: its env spec and each function's route."""
    return dataclasses.replace(testing.fake_sandbox_task(split, index), env_spec=ENV_SPEC, function_routes=ROUTES)


def _pin(family: str = "qwen35") -> dict:
    from reliquary.environment.agentic_swe import NATIVE_DIGESTS

    return {"id": "native", "version": "1", "digest": NATIVE_DIGESTS[family]}


def _token(gateway, index: int) -> dict:
    from reliquary_sandbox.attest import SessionClaims, issue_session_token

    from reliquary.protocol.service_episode import rl_lease_engagement

    now = int(time.time())
    claims = SessionClaims(session_id=uuid.uuid4().hex, hotkey=HOTKEY, engagement=rl_lease_engagement(LEASE_ID, index),
                           env="native-env", split="train", index=PROMPT_IDX, image=testing.FAKE_IMAGE,
                           checkpoint=f"k{CHECKPOINT}", machine_id=gateway.settings.machine_id, issued_at=now,
                           expires_at=now + 3600, budgets=parity._budgets(), tools_version="reliquary-tools/3")
    return issue_session_token(claims, gateway.validator)


def _keys(gateway):
    from reliquary_sandbox.attest import Ed25519TokenVerifier, MachineKey, StaticDirectory

    directory = StaticDirectory([MachineKey(gateway.settings.machine_id, gateway.machine.key_id,
                                            gateway.machine.public_key_b64, 0)])
    return directory, Ed25519TokenVerifier({gateway.validator.key_id: gateway.validator.public_key_b64})


def _answer_look(boxes):
    plain = boxes.bash

    def bash(box_id, call_id, command, **kwargs):
        if not command.startswith("python3 -I "):
            return plain(box_id, call_id, command, **kwargs)
        out = json.dumps(LOOK_ANSWER).encode()
        return SimpleNamespace(stdout=out[:kwargs["output_limit"]], stderr=b"", exit_code=0,
                               truncated=len(out) > kwargs["output_limit"], timed_out=False)

    boxes.bash = bash


def _play(tmp_path, *, pin=None, renderers=None, turns=TURNS, max_turns=4):
    """One native episode through the miner's runner; (result, engine, keys)."""
    from reliquary.environment.agentic_swe import NativeRenderers
    from reliquary.miner.harness_episode import HarnessEpisodeRunner

    pin = pin or _pin()
    stops = NativeRenderers(pin, QWEN35).stop_ids
    engine = parity.FakeEngine(parity._tokenizer(QWEN35), turns, stops, 1 << 20)

    async def run():
        envs = {"native-env": "tests.unit.test_native_episodes:native_task"}
        with testing.fake_gateway(tmp_path, envs=envs) as (gateway, boxes), serve_app(engine.app) as engine_url:
            _answer_look(boxes)
            async with HarnessEpisodeRunner(gateway_url=gateway.url, model=parity.MODEL, renderer_dir=QWEN35,
                                            generate_url=engine_url,
                                            sampling=SimpleNamespace(temperature=1.0, top_p=1.0), max_tokens=256,
                                            max_turns=max_turns, spec=renderers, pin=pin) as runner:
                result = await runner.run(token=_token(gateway, 0), prompt="unused: the env spec's first message")
            return result, _keys(gateway)

    result, keys = asyncio.run(run())
    return result, engine, keys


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


def _checker(transcript, keys, max_turns=4):
    from reliquary.environment.agentic_swe import NativeRenderers
    from reliquary.validator.rl_episode import LeaseEpisodeChecker

    body = transcript["records"][0]["body"]
    policy = SimpleNamespace(environment="native-env", sandbox_env="native-env", split="train",
                             env_package=body["env_package"], tools=("functions",), max_turns=max_turns,
                             max_tokens_per_turn=256, max_episode_tokens=1 << 16, harness_pin=_pin)
    source = SimpleNamespace(prompt=lambda index: pytest.fail("a native episode's prompt is its record 0's"))
    directory, verifier = keys
    return LeaseEpisodeChecker(policy=policy, renderer=NativeRenderers(_pin(), QWEN35), source=source,
                               directory=lambda now: directory, token_verifier=verifier)


LEASE = SimpleNamespace(lease_id=LEASE_ID, prompt_idx=PROMPT_IDX, hotkey=HOTKEY, checkpoint=CHECKPOINT, nonce="ab")


@needs_qwen35
def test_the_miner_plays_a_native_episode_from_record_zeros_env_spec(tmp_path):
    from reliquary_harness.native import NATIVE_SENTENCE

    from reliquary.environment.agentic_swe import turn_renderer_for

    result, engine, _ = _play(tmp_path)
    assert result.error is None and result.trace.stop_condition == "agent_completed"
    records = [record["body"] for record in result.transcript["records"]]
    assert records[0]["tools_version"] == "reliquary-tools/3" and records[0]["env_spec"] == ENV_SPEC
    # Sent under the names the model wrote; `edit` is not one of the env's functions: refused, never sent.
    assert [(body["turn"], body["k"], body["tool"]) for body in records if body["kind"] == "call"] == \
        [(0, 0, "look"), (0, 1, "bash")]
    assert [(turn, j) for turn, j, _ in result.refusals] == [(0, 2)]
    # The first prompt is the env spec's, in the family's template, with the env's functions.
    renderer = turn_renderer_for(_pin(), ("functions",), QWEN35, records[0])
    assert engine.requests[0]["token_ids"] == renderer.initial_ids(None)
    text = parity._tokenizer(QWEN35).decode(engine.requests[0]["token_ids"])
    assert NATIVE_SENTENCE in text and '"look"' in text and "Recreate this:" in text


@needs_qwen35
def test_the_validator_rerenders_a_native_episode_token_for_token(tmp_path):
    result, engine, keys = _play(tmp_path)
    prompt, rollout = _rollout(result, engine)
    graded = _checker(result.transcript, keys).grade(LEASE, [rollout], received=time.time())
    assert graded.reject is None, graded
    assert list(graded.prompt_tokens) == prompt
    assert graded.rewards == (float(result.final["body"]["reward"]),)
    # The observations compared are `render_content` of the signed records: the call's image is in the tokens.
    from reliquary.environment.agentic_swe import NativeRenderers

    pad = NativeRenderers(_pin(), QWEN35).image_pad_id
    assert pad is not None and pad in rollout.tokens


@needs_qwen35
def test_a_turn_rendered_with_other_functions_is_refused(tmp_path, monkeypatch):
    import reliquary.miner.harness_episode as harness_episode
    from reliquary.environment.agentic_swe import NativeRenderers
    from reliquary.miner.episode_commit import episode_refusal

    # A miner that shows the model other functions than record 0 signs (here `edit` too): its `edit` call is sent,
    # where the validator, reading record 0, refuses it unsent.
    tampered = {**ENV_SPEC, "functions": [*FUNCTIONS, {"name": "edit", "description": "Edit a file.",
                                                       "parameters": {"type": "object", "properties": {}}}]}
    monkeypatch.setattr(harness_episode, "native_env_spec", lambda body: tampered)
    result, engine, keys = _play(tmp_path)
    assert result.error is None and not result.refusals
    assert result.transcript["records"][0]["body"]["env_spec"] == ENV_SPEC
    prompt, rollout = _rollout(result, engine)
    graded = _checker(result.transcript, keys).grade(LEASE, [rollout], received=time.time())
    # The gateway signed a call to a function record 0 does not offer: the transcript itself is refused.
    assert graded.reject == "episode_transcript"
    # Where the miner submits its prompt tokens, they are not the validator's render of record 0.
    policy = _checker(result.transcript, keys).policy
    why = episode_refusal(policy=policy, renderer=NativeRenderers(_pin(), QWEN35), prompt="unused",
                          tokens=[*prompt, *rollout.tokens],
                          spans=[(len(prompt) + s, len(prompt) + e) for s, e in rollout.spans],
                          stop=_admitted("agent_completed"), transcript=result.transcript, lease=True)
    assert why is not None and why.startswith("episode_prompt")


def _admitted(stop: str):
    from reliquary.miner.episode_commit import AdmittedStop

    return AdmittedStop(stop)


@needs_qwen35
def test_a_native_episodes_images_are_its_first_message_and_call_images(tmp_path, sent):
    result, engine, keys = _play(tmp_path)
    _, rollout = _rollout(result, engine)
    graded = _checker(result.transcript, keys).grade(LEASE, [rollout], received=time.time())
    assert graded.reject is None and graded.images == ((RED, BLUE),)
    # What the miner sent the engine with its last prompt is, in order, what the validator signs.
    assert sent.images == [[RED], [RED, BLUE]] and sent.images[-1] == list(graded.images[0])
    assert sent.items == [1, 2]
    calls = [record["body"] for record in result.transcript["records"] if record["body"]["kind"] == "call"]
    assert calls[0]["images"] == [BLUE] and calls[1]["images"] == []


@needs_qwen35
def test_an_unrendered_last_turns_images_are_not_the_episodes(tmp_path, sent):
    from transformers import AutoProcessor

    from reliquary.environment.agentic_swe import NativeRenderers
    from reliquary.shared.vision_inputs import vision_inputs

    # Two turns, each looking: the episode ends on max_turns, the second look's image is signed but never rendered.
    turns = [parity._turn("Look.", parity._call("look")), parity._turn("Again.", parity._call("look"))]
    result, engine, keys = _play(tmp_path, turns=turns, max_turns=2)
    assert result.trace.stop_condition == "max_turns"
    calls = [r["body"] for r in result.transcript["records"] if r["body"]["kind"] == "call"]
    assert [c["images"] for c in calls] == [[BLUE], [BLUE]]
    prompt, rollout = _rollout(result, engine)
    graded = _checker(result.transcript, keys, max_turns=2).grade(LEASE, [rollout], received=time.time())
    assert graded.reject is None and graded.images == ((RED, BLUE),)
    assert sent.images[-1] == list(graded.images[0])
    # The proof's forward pass: one image per placeholder run, none left over.
    pad = NativeRenderers(_pin(), QWEN35).image_pad_id
    inputs = vision_inputs([*prompt, *rollout.tokens], list(graded.images[0]), AutoProcessor.from_pretrained(QWEN35), pad)
    assert int(inputs["mm_token_type_ids"].sum()) == [*prompt, *rollout.tokens].count(pad)


@needs_qwen35
def test_a_text_family_pin_shows_the_images_as_placeholders(tmp_path):
    from reliquary_harness.native import IMAGE_NOT_READ

    from reliquary.environment.agentic_swe import NativeRenderers, turn_renderer_for

    # The family is the pinned digest's, never the checkpoint's: the qwen38 template over the Qwen3.5 tokenizer.
    body = {"env_spec": ENV_SPEC}
    renderer = turn_renderer_for(_pin("qwen38"), ("functions",), QWEN35, body)
    assert renderer.family.name == "qwen38" and not renderer.family.vision
    assert IMAGE_NOT_READ in parity._tokenizer(QWEN35).decode(renderer.initial_ids(None))
    assert NativeRenderers(_pin("qwen38"), QWEN35).image_pad_id is None


@needs_qwen35
def test_a_native_renderer_needs_a_record_zero_with_a_valid_env_spec():
    from reliquary.environment.agentic_swe import turn_renderer_for

    with pytest.raises(ValueError, match="record 0"):
        turn_renderer_for(_pin(), ("functions",), QWEN35, None)
    with pytest.raises(ValueError, match="env spec"):
        turn_renderer_for(_pin(), ("functions",), QWEN35, {"env_spec": None})
    with pytest.raises(ValueError):
        turn_renderer_for(_pin(), ("functions",), QWEN35, {"env_spec": {**ENV_SPEC, "modalities": ["text"]}})
    with pytest.raises(ValueError, match="serves"):
        turn_renderer_for({**_pin(), "digest": "0" * 64}, ("functions",), QWEN35, {"env_spec": ENV_SPEC})


def test_a_legacy_episode_renders_as_before(monkeypatch):
    from reliquary.environment import agentic_swe

    seen = []
    monkeypatch.setattr(agentic_swe, "load_turn_renderer", lambda *args, **kwargs: seen.append((args, kwargs)) or "r")
    assert agentic_swe.turn_renderer_for(None, ("bash", "edit"), "/ckpt", None) == "r"
    step = {"id": "openenv-step", "version": "2", "digest": agentic_swe.HARNESS_DIGESTS["openenv-step@2"]}
    assert agentic_swe.turn_renderer_for(step, ("step",), "/ckpt", {"tools": ["step"]}, tool_parameters={"a": 1},
                                         variant=0) == "r"
    assert seen == [(("/ckpt",), {"tools": ("bash", "edit"), "spec": agentic_swe.HARNESS, "variant": 0,
                                  "tool_parameters": None}),
                    (("/ckpt",), {"tools": ("step",), "spec": agentic_swe.get_spec("openenv-step", "2"),
                                  "variant": 0, "tool_parameters": {"a": 1}})]
    # Every per-job or per-policy builder hands a legacy pin's renderer out unchanged.
    assert agentic_swe.episode_renderer("r", {"tools": ["bash"]}) == "r"


@needs_qwen35
def test_a_legacy_episode_renders_byte_identically_through_turn_renderer_for():
    from reliquary.environment.agentic_swe import load_turn_renderer, turn_renderer_for

    old = load_turn_renderer(QWEN35, tools=("bash", "edit"))
    new = turn_renderer_for(None, ("bash", "edit"), QWEN35, None)
    assert type(new) is type(old) and new.initial_ids("Fix it.") == old.initial_ids("Fix it.")
