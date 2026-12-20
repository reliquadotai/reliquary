"""Forced-draw suite episodes (an order on a suite set): the miner draws every turn of an episode on one
binding, submits however the episode ends (a ``context_length`` cut included), and the validator's intake and
grader check a cut as the RL lease path does."""
from __future__ import annotations

import asyncio


from reliquary.corpus.job import parse_job
from tests.unit.test_suite_episode_miner import CODEC, GOLDEN_INDEX, _manifest, _telecom_or_skip
from tests.unit.test_corpus_service import _r2_client, fake_r2  # noqa: F401  (fixtures)


def _drawn_manifest(**episode):
    raw = _manifest(episode=episode, prompt_start=GOLDEN_INDEX, prompt_count=1, seed=11)
    raw["sampling"] = {**raw["sampling"], "draw": "gumbel_max"}
    return raw


def _drawn_job(**episode):
    return parse_job(_drawn_manifest(**episode))


def test_a_drawn_suite_job_parses():
    job = _drawn_job()
    assert job.episode.is_suite and job.sampling.draw == "gumbel_max" and job.seed == 11
    assert parse_job(job.to_contract()) == job


def test_replay_kwargs_name_the_budget_only_for_a_drawn_job():
    from reliquary.corpus.suite_episode import suite_source
    from reliquary.validator.suite_intake import job_suite_stops, replay_kwargs

    _telecom_or_skip()
    drawn = _drawn_job()
    free = parse_job(_manifest(prompt_start=GOLDEN_INDEX, prompt_count=1))
    for job, budget in ((drawn, drawn.episode.max_total_tokens), (free, None)):
        kwargs = replay_kwargs(job, suite_source(job.episode), prompt_index=GOLDEN_INDEX, prompt_ids=[1],
                               tokens=[2], spans=[(0, 1)], stop="agent_completed")
        assert kwargs.get("max_episode_tokens") == budget
    assert "context_length" in job_suite_stops(drawn)
    assert "context_length" not in job_suite_stops(free)


def _route(job, manifest, fake_r2, *, records):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from reliquary.corpus.suite_episode import suite_source
    from reliquary.infrastructure import corpus_job_store as job_store
    from reliquary.validator.corpus_service import build_corpus_router
    from reliquary.validator.suite_intake import InlineSuiteReplayer, SuiteEpisodeIntake
    from tests.unit.test_corpus_service import _CountingStore
    from tests.unit.test_suite_episode_miner import ByteTokenizer

    asyncio.run(job_store.write_job(manifest, None, **fake_r2))
    source = suite_source(job.episode)
    replayer = InlineSuiteReplayer(encode=CODEC.encode, decode=CODEC.decode)
    app = FastAPI()
    app.include_router(build_corpus_router(
        job_id=job.job_id, store=_CountingStore(fake_r2), tokenizer=ByteTokenizer(), renderer=None,
        verify_signature=lambda request: True, records=records, on_accepted=lambda sid: None,
        proof_chunk_tokens=None, job=job, episode_intake=SuiteEpisodeIntake(
            job=job, source=source, tokenizer=ByteTokenizer(), vocab_size=None, chunk_tokens=32,
            replayer=replayer)))
    return TestClient(app), source, replayer


def test_a_free_suite_job_still_refuses_a_cut(fake_r2):
    from reliquary.validator.suite_intake import SuiteEpisodeIntake

    _telecom_or_skip()
    free = parse_job(_manifest(prompt_start=GOLDEN_INDEX, prompt_count=1))
    intake = SuiteEpisodeIntake.__new__(SuiteEpisodeIntake)
    intake._job = free
    trajectory = type("T", (), {"transcript": None, "final_diff": "", "stop": "context_length"})()
    request = type("R", (), {"trajectory": trajectory, "completions": [], "prompt_index": GOLDEN_INDEX})()
    refusal = SuiteEpisodeIntake.check(intake, request)
    assert refusal.reason == "bad_stop", refusal
