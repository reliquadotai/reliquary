"""The miner of suite episode corpus jobs, on telecom v2, over a scripted turn
core (no GPU): the real runner, engine, trajectory, intake replay, grader and
export. Needs the `reliquary-telecom-solo` 0.2.0a1 wheel (reliquary-environments
c72f918); the end-to-end test also needs a Qwen3.5 tokenizer."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from reliquary.corpus.job import parse_job
from reliquary.corpus.suite_episode import TokenizerCodec, episode_seed, replay_stop
from reliquary.environment.agentic.chatml import ChatMLEpisodeRenderer
from reliquary.environment.agentic.types import AssistantAction
from reliquary.environment.registry import ENVIRONMENT_SPECS
from reliquary.miner.suite_episode import suite_support_refusal
from tests.unit.test_corpus_service import _r2_client, fake_r2  # noqa: F401  (fixtures)

ENV = "reliquary_telecom_solo_v2"
MANIFEST_SHA = ENVIRONMENT_SPECS[ENV].environment_manifest_sha256
RENDERER = "reliquary-chatml-tools-v1"
CHUNK = 32
PROOF = "A" * 200
QWEN35_TOKENIZER = Path(os.environ.get(
    "RELIQUARY_TEST_QWEN35_TOKENIZER", "/home/ubuntu/bench-rl-throughput/dryrun/tiny-qwen35"))


# A byte tokenizer whose ChatML markers are one token each, as in Qwen's.
_SPECIALS = {"<|im_start|>": 256, "<|im_end|>": 257, "<|endoftext|>": 258}
IM_END = 257


class ByteTokenizer:
    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            for marker, token in _SPECIALS.items():
                if text.startswith(marker, i):
                    ids.append(token)
                    i += len(marker)
                    break
            else:
                ids.extend(text[i].encode("utf-8"))
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens=False, **_):
        names = {v: k for k, v in _SPECIALS.items()}
        out, pending = [], bytearray()
        for token in ids:
            if token in names:
                out.append(pending.decode("utf-8", errors="replace"))
                pending = bytearray()
                out.append(names[token])
            else:
                pending.append(token)
        out.append(pending.decode("utf-8", errors="replace"))
        return "".join(out)


CODEC = TokenizerCodec(ByteTokenizer())


def _telecom_or_skip():
    """The wheel at v2's manifest (verified, never imported unverified: the
    loader refuses a module imported behind its back)."""
    refusal = suite_support_refusal(_job())
    if refusal:
        pytest.skip(f"reliquary-telecom-solo 0.2.0a1 not usable: {refusal}")


def _episode(**overrides):
    episode = {"env": {"package": "reliquary-suite", "name": ENV, "version": MANIFEST_SHA,
                       "split": "train"},
               "harness": "suite", "renderer": RENDERER, "max_turns": 8,
               "max_tokens_per_turn": 3072, "max_total_tokens": 60000}
    episode.update(overrides)
    return episode


def _manifest(**overrides):
    episode = overrides.pop("episode", {})
    raw = {"schema": "reliquary/corpus-job/v1", "job_id": "telecom-v2-sft",
           "checkpoint_repo": "Org/Model", "checkpoint_revision": "rev1",
           "checkpoint_sha256": "c" * 64, "prompt_source": ENV, "prompt_count": 100,
           "renderer_id": RENDERER, "eos_token_id": 248046,
           "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_new_tokens": 2,
                        "max_new_tokens": 3072, "n": 1},
           "slots_per_prompt": 2, "filter": None, "prompt_order": "free",
           "deadline_round": None, "episode": _episode(**episode)}
    raw.update(overrides)
    return raw


def _job(**overrides):
    return parse_job(_manifest(**overrides))


def test_support_refuses_another_manifest_an_unknown_env_and_v1():
    _telecom_or_skip()
    pinned = _job(episode={"env": {"package": "reliquary-suite", "name": ENV,
                                   "version": "f" * 64, "split": "train"}})
    assert "manifest" in suite_support_refusal(pinned)
    unknown = _job(prompt_source="no_such_env", episode={"env": {
        "package": "reliquary-suite", "name": "no_such_env", "version": MANIFEST_SHA,
        "split": "train"}})
    assert "no_such_env" in suite_support_refusal(unknown)
    # Telecom v1 is a corpus source no more: its pin is not the installed wheel.
    v1 = ENVIRONMENT_SPECS["reliquary_telecom_solo_v1"].environment_manifest_sha256
    old = _job(prompt_source="reliquary_telecom_solo_v1", episode={"env": {
        "package": "reliquary-suite", "name": "reliquary_telecom_solo_v1", "version": v1,
        "split": "train"}})
    assert suite_support_refusal(old) is not None


def test_the_stop_is_the_replays():
    def trace(reason):
        return type("Trace", (), {"termination_reason": reason})()

    assert replay_stop(trace("turn_limit")) == "max_turns"
    for reason in ("finished", "too_many_errors", "invalid_action"):
        assert replay_stop(trace(reason)) == "agent_completed"


def test_the_seed_is_the_job_and_prompt_digest():
    digest = hashlib.sha256(b"telecom-v2-sft:7").hexdigest()
    assert episode_seed("telecom-v2-sft", 7) == int(digest[:16], 16)


# -- episodes over the scripted engine -------------------------------------------


def _text(action, *, end="<|im_end|>", turn=0) -> str:
    return ChatMLEpisodeRenderer.action_text(
        action, reasoning=f"Step {turn}: I will act on what I know.") + end


def _call(tool, **kw):
    return _text(AssistantAction(kind="tool", tool=tool, arguments={}), **kw)


class Client:
    def __init__(self, post=None):
        self.bodies, self._post = [], post

    def submit(self, body):
        self.bodies.append(body)
        return self._post(body) if self._post else {"reason": "accepted", "accepted": True}


# -- end to end: jobs create, mine, intake, grade, export --sft -------------------


GOLDEN_INDEX = 83


def _golden(index=GOLDEN_INDEX):
    from importlib import resources

    text = resources.files("reliquary_telecom_solo").joinpath("goldens/reference.jsonl").read_text()
    for line in text.splitlines():
        row = json.loads(line)
        if row["split"] == "train" and row["index"] == index:
            return [AssistantAction(kind="tool", tool=a["tool"], arguments=a["arguments"])
                    for a in row["actions"]], row
    raise LookupError(index)


class _Records:
    """What the route writes, the audit verdicts (passed: the proofs here are
    scripted, the audit is not under test), the grades the grader writes."""

    def __init__(self):
        self.written, self.verdicts, self.grades = {}, {}, {}

    async def write_submission(self, job_id, submission_id, record):
        self.written[submission_id] = record
        self.verdicts[submission_id] = {"passed": True}
        return True

    async def read_submission(self, job_id, sid):
        return self.written.get(sid)

    async def list_submission_ids(self, job_id):
        return list(self.written)

    async def list_verdict_ids(self, job_id):
        return list(self.verdicts)

    async def read_verdict(self, job_id, sid):
        return self.verdicts.get(sid)

    async def list_voided_ids(self, job_id):
        return []

    async def read_regrade(self, job_id, sid):
        return None

    async def read_grade(self, job_id, sid):
        return self.grades.get(sid)

    async def write_grade(self, job_id, sid, document):
        self.grades[sid] = document

    async def list_grade_ids(self, job_id):
        return list(self.grades)
