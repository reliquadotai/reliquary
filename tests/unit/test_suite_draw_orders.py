"""Forced-draw suite episodes (an order on a suite set): the miner draws every turn of an episode on one
binding, submits however the episode ends (a ``context_length`` cut included), and the validator's intake and
grader check a cut as the RL lease path does."""
from __future__ import annotations

import asyncio


from reliquary.corpus.job import parse_job
from tests.unit.test_suite_episode_miner import CODEC, GOLDEN_INDEX, _manifest  # noqa: E402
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
