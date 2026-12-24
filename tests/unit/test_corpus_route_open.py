"""`GET .../open`: which of a job's prompts still have a slot, as one bit per
source row. A read like the cursor: no signature, no write, any prompt order."""

from __future__ import annotations

import asyncio

from fastapi import FastAPI
from fastapi.testclient import TestClient

from reliquary.corpus.job import parse_job
from reliquary.infrastructure import corpus_job_store as job_store
from reliquary.validator import corpus_service
from tests.unit.test_corpus_service import (  # noqa: F401  (fixtures)
    _Tokenizer,
    _manifest,
    _r2_client,
    fake_r2,
    seeded_job,
)

JOB = "open-v1"


def _declare(fake_r2, job_id=JOB, **overrides):
    raw = _manifest()
    raw.update(job_id=job_id, prompt_order="free", prompt_count=20, slots_per_prompt=2)
    raw.update(overrides)
    asyncio.run(job_store.write_job(raw, None, **fake_r2))
    return parse_job(raw)


def _seed(fake_r2, slots, job_id=JOB):
    snapshot = {
        "schema": "reliquary/corpus-ledgers/v2",
        "slots": {str(k): v for k, v in slots.items()},
        "cursors": {}, "seen_pending": [], "seen_segments": [],
    }
    _, etag = asyncio.run(job_store.read_ledgers(job_id, **fake_r2))
    asyncio.run(job_store.write_ledgers(job_id, snapshot, etag, **fake_r2))


def _router(seeded_job, job_id=JOB):
    return corpus_service.build_corpus_router(
        job_id=job_id, store=seeded_job.store, tokenizer=_Tokenizer(),
        renderer=seeded_job.renderer, prompt_job_for=seeded_job.prompt_job_for,
        verify_signature=lambda request: True,
    )


def _client(router):
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_an_unknown_job_is_a_404(seeded_job):
    response = _client(_router(seeded_job, "never-declared")).get("/corpus/open")
    assert (response.status_code, response.json()["detail"]) == (404, "corpus_job_unknown")


def test_the_read_writes_nothing_and_is_cacheable_for_seconds(fake_r2, seeded_job):
    _declare(fake_r2)
    _seed(fake_r2, {0: 2})
    before = seeded_job.ledger_writes()
    response = _client(_router(seeded_job)).get("/corpus/open")
    assert response.headers["cache-control"] == "public, max-age=5"
    assert seeded_job.ledger_writes() == before


def test_the_answer_is_served_from_memory_within_its_few_seconds(fake_r2, seeded_job, monkeypatch):
    _declare(fake_r2)
    _seed(fake_r2, {0: 2})
    now = [1000.0]
    monkeypatch.setattr(corpus_service, "_open_clock", lambda: now[0])
    client = _client(_router(seeded_job))
    first = client.get("/corpus/open").json()
    reads = []
    read_ledgers, read_job = seeded_job.store.read_ledgers, seeded_job.store.read_job
    seeded_job.store.read_ledgers = lambda job_id: reads.append("ledgers") or read_ledgers(job_id)
    seeded_job.store.read_job = lambda job_id: reads.append("job") or read_job(job_id)
    _seed(fake_r2, {0: 2, 1: 2})
    # Within the window: the same answer, and the bucket is not read at all.
    assert client.get("/corpus/open").json() == first
    assert reads == []
    now[0] += corpus_service.OPEN_CACHE_SECONDS + 0.1
    later = client.get("/corpus/open").json()
    assert later["open_count"] == 18 and later["as_of"] >= first["as_of"]


def test_a_source_too_large_for_a_bitmap_is_refused_by_name(fake_r2, seeded_job, monkeypatch):
    _declare(fake_r2)
    monkeypatch.setattr(corpus_service, "OPEN_MAX_PROMPTS", 19)
    response = _client(_router(seeded_job)).get("/corpus/open")
    assert (response.status_code, response.json()["detail"]) == (409, "corpus_job_open_too_large")


def test_a_retired_job_answers_410(fake_r2, seeded_job):
    _declare(fake_r2)
    routes = corpus_service.CorpusJobRoutes({JOB: _router(seeded_job)})
    routes.retire(JOB)
    app = FastAPI()
    app.include_router(corpus_service.build_corpus_jobs_router(routes, legacy=True))
    client = TestClient(app)
    for path in (f"/corpus/jobs/{JOB}/open", "/corpus/open"):
        response = client.get(path)
        assert (response.status_code, response.json()["detail"]) == (410, "job_retired")


def test_a_paused_job_still_answers(fake_r2, seeded_job):
    _declare(fake_r2)
    routes = corpus_service.CorpusJobRoutes({JOB: _router(seeded_job)})
    routes.set_admission(JOB, "paused")
    app = FastAPI()
    app.include_router(corpus_service.build_corpus_jobs_router(routes, legacy=True))
    assert JOB in routes.paused
    assert TestClient(app).get(f"/corpus/jobs/{JOB}/open").json()["open_count"] == 20
