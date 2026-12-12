"""A bridged eval job's task prompts are rendered by its order control (``GET /corpus/jobs/{id}/episode-prompts``),
so a miner needs no copy of the env package; the sealed set's instance ids still check what it is sent, and a control
that does not serve them leaves the miner on its own install, as before."""

from __future__ import annotations

import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from reliquary.customer_env import frozen
from reliquary.environment import agentic_swe
from tests.unit.test_signed_bridged_eval import INDICES, SPLIT, _eval_job, bridged  # noqa: F401 - fixture


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    from reliquary.validator import eval_control

    monkeypatch.setattr(agentic_swe, "_SERVED", {})
    monkeypatch.setattr(eval_control, "_EPISODE_PROMPTS", {})


def _control_body(job):
    from reliquary.validator.eval_control import episode_prompts_response

    response = asyncio.run(episode_prompts_response(job))
    assert response.status_code == 200
    assert response.headers[frozen.TASKS_HEADER] == hashlib.sha256(response.body).hexdigest()
    return response.body


@pytest.mark.usefixtures("bridged")
def test_the_control_renders_each_rows_prompt_from_its_install(monkeypatch):
    job = _eval_job(monkeypatch)
    lines = [json.loads(line) for line in _control_body(job).splitlines()]
    assert lines == [{"split": SPLIT, "index": i, "prompt": f"tmax prompt {i}", "instance_id": f"tmax-{i}"}
                     for i in INDICES]


def test_a_job_that_is_not_bridged_has_no_episode_prompts():
    from reliquary.validator.eval_control import episode_prompts_response

    with pytest.raises(HTTPException) as refused:
        asyncio.run(episode_prompts_response(SimpleNamespace(job_id="j", episode=None)))
    assert refused.value.status_code == 404


def _serve(monkeypatch, body: bytes, status: int = 200):
    asked = []

    def get(url, params):
        asked.append(url)
        return SimpleNamespace(status_code=status, content=body,
                               headers={frozen.TASKS_HEADER: hashlib.sha256(body).hexdigest()})

    real = frozen.job_prompts_reader
    monkeypatch.setattr(frozen, "job_prompts_reader",
                        lambda job_id: real(job_id, base_url="http://control", get=get))
    return asked


@pytest.mark.usefixtures("bridged")
def test_a_miner_reads_the_controls_prompts_and_never_its_install(monkeypatch):
    job = _eval_job(monkeypatch)
    body = _control_body(job)
    asked = _serve(monkeypatch, body)
    monkeypatch.setattr(agentic_swe, "_bridged_sources", lambda *a: pytest.fail("the env package was read"))
    source = agentic_swe.job_signed_source(job)
    assert [source.prompt(row) for row in range(len(INDICES))] == [f"tmax prompt {i}" for i in INDICES]
    assert source.instance_id(1) == f"tmax-{INDICES[1]}"
    assert asked == [f"http://control/corpus/jobs/{job.job_id}/episode-prompts"]


@pytest.mark.usefixtures("bridged")
def test_a_prompt_the_sealed_set_does_not_name_is_refused(monkeypatch):
    job = _eval_job(monkeypatch)
    lines = [json.loads(line) for line in _control_body(job).splitlines()]
    lines[0]["instance_id"] = "someone-else"
    _serve(monkeypatch, b"".join(json.dumps(x).encode() + b"\n" for x in lines))
    monkeypatch.setattr(agentic_swe, "_bridged_sources", lambda *a: pytest.fail("the env package was read"))
    with pytest.raises(ValueError):
        agentic_swe.job_signed_source(job)


@pytest.mark.usefixtures("bridged")
def test_a_control_without_the_route_leaves_the_miner_on_its_install(monkeypatch):
    job = _eval_job(monkeypatch)
    _serve(monkeypatch, b"", status=404)
    assert agentic_swe.job_prompt_service(job) is None
    source = agentic_swe.job_signed_source(job)
    assert source.prompt(0) == f"tmax prompt {INDICES[0]}"         # the fake install, as before
