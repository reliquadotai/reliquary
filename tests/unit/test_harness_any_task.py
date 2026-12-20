"""A harness on any task: a corpus or eval job pins it in `episode.harness_spec`, an RL window or lease env
in `episode.harness`, and the miner, the validator and the export all play it. Only a harness with
surface variants stays an RL lease's (no other task has a validator seed to draw one from), and the
legacy Docker replay plays the compatibility harness only."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from reliquary_harness.spec import BASH_SURFACE_V1, BASH_VF_B2E4E81, MINI_SWE_V2

from reliquary.corpus.job import parse_job
from reliquary.environment import agentic_swe
from tests.unit.test_corpus_job_episode import _episode, _manifest
from tests.unit.test_corpus_job_signed_sandbox import signed_episode
from tests.unit.harness_tokenizers import TOKENIZERS


def _pin(spec):
    return {"id": spec.id, "version": spec.version, "digest": spec.digest}


MINI_MANIFEST = _manifest(job_id="swe-agentic-mini-v1", prompt_count=3,
                          episode=signed_episode(harness_spec=_pin(MINI_SWE_V2)))
MINI_JOB = parse_job(MINI_MANIFEST)


def test_a_corpus_or_eval_job_plays_any_harness_without_variants():
    assert agentic_swe.harness_pin_refusal(_pin(MINI_SWE_V2), variants=False) is None
    assert agentic_swe.job_harness(MINI_JOB) is MINI_SWE_V2
    assert agentic_swe.job_harness(parse_job(_manifest(episode=signed_episode()))) is BASH_VF_B2E4E81
    surface = agentic_swe.harness_pin_refusal(_pin(BASH_SURFACE_V1), variants=False)
    assert "an RL lease's, not a corpus job's" in surface


def test_a_replay_job_plays_the_compatibility_harness_only():
    replay = parse_job(_manifest(episode=_episode(harness_spec=_pin(MINI_SWE_V2))))
    refusal = agentic_swe.episode_support_refusal(replay.episode, need_verifiers=False)
    assert refusal == "a replay (non signed_sandbox) job plays bash-vf-b2e4e81@1 only, not mini-swe@2"


def test_jobs_create_pins_the_harness_its_signed_episode_plays():
    from reliquary.cli.main import with_job_harness

    episode = signed_episode()
    pinned = with_job_harness(episode, "mini-swe@2")
    assert pinned["harness_spec"] == _pin(MINI_SWE_V2) and "harness_spec" not in episode
    assert parse_job(_manifest(episode=pinned)).episode.harness_spec == _pin(MINI_SWE_V2)
    assert with_job_harness(episode, None) is episode
    for bad, value, why in [(episode, "mini-swe", "id@version"), (episode, "bash-surface@1", "RL lease"),
                            (episode, "openhands@1", "unknown harness"), (_episode(), "mini-swe@2", "signed_sandbox")]:
        with pytest.raises(ValueError, match=why):
            with_job_harness(bad, value)


def _policy(spec):
    return SimpleNamespace(environment="swe_v1", tools=("bash", "edit"),
                           harness_pin=lambda: None if spec is None else _pin(spec))


needs_tokenizer = pytest.mark.skipif(not TOKENIZERS, reason="set RELIQUARY_QWEN38_TOKENIZER")


@needs_tokenizer
def test_the_window_validator_renders_in_the_orders_harness():
    from reliquary.validator.service import ValidationService

    tokenizer = SimpleNamespace(name_or_path=next(iter(TOKENIZERS.values())))
    renderer = ValidationService._default_episode_renderer(SimpleNamespace(tokenizer=tokenizer),
                                                           _policy(MINI_SWE_V2))
    assert renderer.spec is MINI_SWE_V2 and [t["function"]["name"] for t in renderer.tools] == ["bash"]


# -- a mini-swe eval/corpus job end to end ----------------------------------------------------------------

e2e = pytest.importorskip("tests.unit.test_signed_episode_e2e")
from reliquary_harness import mini  # noqa: E402

from tests.unit import harness_episode_parity as parity  # noqa: E402

gateway, r2 = e2e.gateway, e2e.r2      # the signed e2e's fixtures  # noqa: F811
_r2_client, fake_r2 = e2e._r2_client, e2e.fake_r2  # noqa: F811


SCRIPT = [
    parity._turn("Write it.", parity._call("bash", command="write /work/answer.txt 42"), content="THOUGHT: write the answer."),
    parity._turn("Hmm.", content="I think it is written."),
    parity._turn("Done.", parity._call("bash", command=mini.SUBMIT + " && cat patch.txt"), content="THOUGHT: submit."),
]
