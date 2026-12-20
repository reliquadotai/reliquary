"""native@1 on every side: the miner plays an episode from record 0's signed env spec, and the validator
re-renders it from the same record 0, token for token (Qwen3.5, a vision family)."""

from __future__ import annotations

import base64
import io
import os
import time
import uuid
from types import SimpleNamespace

import pytest

pytest.importorskip("renderers")
pytest.importorskip("reliquary_sandbox_service.episodes.testing")

from reliquary_sandbox_service.episodes import testing  # noqa: E402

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


def _pin(family: str = "qwen35") -> dict:
    from reliquary.environment.agentic_swe import NATIVE_DIGESTS

    return {"id": "native", "version": "1", "digest": NATIVE_DIGESTS[family]}


def _token(gateway, index: int, *, engagement=None, checkpoint=f"k{CHECKPOINT}", env="native-env") -> dict:
    from reliquary_sandbox.attest import SessionClaims, issue_session_token

    from reliquary.protocol.service_episode import rl_lease_engagement

    now = int(time.time())
    claims = SessionClaims(session_id=uuid.uuid4().hex, hotkey=HOTKEY,
                           engagement=engagement or rl_lease_engagement(LEASE_ID, index),
                           env=env, split="train", index=PROMPT_IDX, image=testing.FAKE_IMAGE,
                           checkpoint=checkpoint, machine_id=gateway.settings.machine_id, issued_at=now,
                           expires_at=now + 3600, budgets=parity._budgets(), tools_version="reliquary-tools/3")
    return issue_session_token(claims, gateway.validator)


def _keys(gateway):
    from reliquary_sandbox.attest import Ed25519TokenVerifier, MachineKey, StaticDirectory

    directory = StaticDirectory([MachineKey(gateway.settings.machine_id, gateway.machine.key_id,
                                            gateway.machine.public_key_b64, 0)])
    return directory, Ed25519TokenVerifier({gateway.validator.key_id: gateway.validator.public_key_b64})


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


# -- the paths beside the RL lease: eval/batch intake, the miner's precheck, delivery, the window admission ----------

CHUNK = 32


def _proofs(length: int) -> list[str]:
    from reliquary.protocol.toploc import span_chunk_count

    return ["A" * 200] * span_chunk_count(length, CHUNK)


def _state(result) -> str:
    return (result.state or b"").decode("utf-8")


def test_a_policy_reads_images_when_one_of_its_harnesses_shows_them():
    from reliquary.environment.agentic_swe import policy_reads_images

    def policy(*pins):
        return SimpleNamespace(harness_choices=lambda: tuple((pin, 1) for pin in pins))

    vl = {"id": "openenv-mcp-vl", "version": "2", "digest": "d"}
    text = {"id": "openenv-mcp", "version": "1", "digest": "d"}
    assert policy_reads_images(policy(_pin("qwen35")))
    assert not policy_reads_images(policy(_pin("qwen38")))
    assert policy_reads_images(policy(vl)) and not policy_reads_images(policy(text))
    assert policy_reads_images(policy(text, vl)) and not policy_reads_images(policy(None))
