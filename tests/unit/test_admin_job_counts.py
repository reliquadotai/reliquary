"""The admin answers a large job's status within its callers' wait: one count per job at a time, outliving
the request, and the last counts once COUNTS_WAIT_SECONDS have passed."""

from __future__ import annotations

import asyncio
import time

import pytest

from reliquary.admin import service
from reliquary.validator import corpus_job_status
from tests.unit.test_admin_eval_jobs import admin  # noqa: F401
from tests.unit.test_jobs_cli import registry  # noqa: F401
from tests.unit.test_order_pinned import _order, pins  # noqa: F401

JOB = "order-eval-p1"


def _counts(verdicts, drained=False):
    return {"submissions": 10, "verdicts": verdicts, "unaudited": 10 - verdicts, "settled": verdicts,
            "unsettled": 0, "pending_records": 0, "pending_window": None, "last_window": None,
            "drained": drained, "final": drained}


@pytest.fixture
def counts(monkeypatch):
    """The stored counts the admin reads: ``answer``, after ``delay`` seconds; ``calls`` counted."""
    state = {"answer": _counts(4), "delay": 0.0, "calls": 0}

    async def stored(records, job_id, **kwargs):
        state["calls"] += 1
        answer = dict(state["answer"])
        await asyncio.sleep(state["delay"])
        return answer

    monkeypatch.setattr(corpus_job_status, "stored_job_counts", stored)
    monkeypatch.setattr(service, "COUNTS_WAIT_SECONDS", 0.2)
    return state


def _status(admin):  # noqa: F811
    reply = admin("GET", f"/admin/v1/jobs/{JOB}/status")
    assert reply.status_code == 200, reply.text
    return reply.json()


def test_a_slow_count_answers_the_last_counts_and_lands_for_the_next_call(admin, pins, counts):  # noqa: F811
    assert admin("POST", "/admin/v1/jobs", _order()).status_code == 201
    assert _status(admin)["verdicts"] == 4                    # quick: read now
    counts["answer"], counts["delay"] = _counts(9), 1.0
    assert _status(admin)["verdicts"] == 4                    # slow: the last counts, the count goes on
    counts["delay"] = 0.0
    calls = counts["calls"]
    time.sleep(1.2)
    assert _status(admin)["verdicts"] == 9                    # the count that went on, or a new one
    assert counts["calls"] >= calls


def test_the_counts_say_when_they_were_taken(admin, pins, counts):  # noqa: F811
    """A caller that must act on fresh counts (the platform, before it ends a full job that stands still)
    compares two times of the admin's own clock: ``asked_at``, when its request arrived, and ``counted_at``,
    when the counts it is served began. The last counts, served once the wait has passed, keep their own time."""
    assert admin("POST", "/admin/v1/jobs", _order()).status_code == 201
    before = time.time()
    first = _status(admin)
    assert before <= first["asked_at"] <= first["counted_at"] <= time.time()   # counted for this request
    counts["answer"], counts["delay"] = _counts(9), 1.0
    stale = _status(admin)                                    # slow: the last counts, with their own time
    assert (stale["verdicts"], stale["counted_at"]) == (4, first["counted_at"])
    assert stale["counted_at"] < stale["asked_at"]            # they began before this request arrived
    counts["delay"] = 0.0
    time.sleep(1.2)
    later = _status(admin)                                    # the count the slow request started, or a new one
    assert later["verdicts"] == 9 and later["counted_at"] >= stale["asked_at"]


def test_a_retire_can_require_the_ledger_the_caller_counted(admin, pins, counts, monkeypatch):  # noqa: F811
    """``if_ledger_etag``: the task is retired only while the job's ledger is the one behind the caller's
    counts. A ledger written since (an admission, a slot reopened) answers 409 and retires nothing."""
    from reliquary.infrastructure import corpus_job_store as job_store

    assert admin("POST", "/admin/v1/jobs", _order()).status_code == 201
    ledger = {"etag": '"e1"'}

    async def read_ledgers(job_id, **kw):
        assert job_id == JOB
        return {}, ledger["etag"]

    monkeypatch.setattr(job_store, "read_ledgers", read_ledgers)
    route = f"/admin/v1/tasks/{JOB}/retire"
    ledger["etag"] = '"e2"'                                    # the ledger moved after the caller's counts
    moved = admin("POST", route, {"retired_at": None, "if_ledger_etag": '"e1"'})
    assert (moved.status_code, moved.json()["detail"]) == (409, "ledger_moved")
    assert _status(admin)["tasks"][0]["status"] == "active"
    assert admin("POST", route, {"if_ledger_etag": ""}).status_code == 422
    kept = admin("POST", route, {"retired_at": None, "if_ledger_etag": '"e2"'})
    assert (kept.status_code, kept.json()["status"]) == (200, "retired")
    # Retired already: the answer of the first retire, whatever the ledger is by now.
    again = admin("POST", route, {"retired_at": None, "if_ledger_etag": '"e1"'})
    assert (again.status_code, again.json()["retired_at"]) == (200, kept.json()["retired_at"])


def test_a_ledger_that_cannot_be_read_retires_nothing(admin, pins, counts, monkeypatch):  # noqa: F811
    from reliquary.infrastructure import corpus_job_store as job_store

    assert admin("POST", "/admin/v1/jobs", _order()).status_code == 201

    async def unreadable(job_id, **kw):
        raise OSError("the bucket did not answer")

    monkeypatch.setattr(job_store, "read_ledgers", unreadable)
    route = f"/admin/v1/tasks/{JOB}/retire"
    assert admin("POST", route, {"if_ledger_etag": '"e1"'}).status_code == 503
    assert _status(admin)["tasks"][0]["status"] == "active"
    assert admin("POST", route, {"retired_at": None}).status_code == 200   # without the condition: as before


def test_a_first_slow_count_is_awaited(admin, pins, counts):  # noqa: F811
    assert admin("POST", "/admin/v1/jobs", _order()).status_code == 201
    counts["answer"], counts["delay"] = _counts(7), 0.5
    assert _status(admin)["verdicts"] == 7


def test_a_drained_job_is_not_listed_again_once_retired(admin, pins, counts):  # noqa: F811
    assert admin("POST", "/admin/v1/jobs", _order()).status_code == 201
    assert admin("POST", f"/admin/v1/tasks/{JOB}/retire", {"retired_at": None}).status_code == 200
    counts["answer"] = _counts(10, drained=True)
    assert _status(admin)["drained"] is True
    calls = counts["calls"]
    assert _status(admin)["final"] is True
    assert counts["calls"] == calls


def test_a_quiet_job_still_admitting_is_counted_again(admin, pins, counts):  # noqa: F811
    """2026-11-12: an open order quiet through a 12 h network cut was kept drained and final at 544 records
    while it went on to 7,543. Its counts are read again until its tasks are retired."""
    assert admin("POST", "/admin/v1/jobs", _order()).status_code == 201
    counts["answer"] = _counts(4, drained=True)                # every record so far settled: quiet
    assert _status(admin)["verdicts"] == 4
    counts["answer"] = {**_counts(9, drained=True), "submissions": 12}
    status = _status(admin)
    assert status["verdicts"] == 9 and status["submissions"] == 12
    assert admin("POST", f"/admin/v1/tasks/{JOB}/retire", {"retired_at": None}).status_code == 200
    calls = counts["calls"]
    assert _status(admin)["final"] is True and counts["calls"] == calls + 1
    assert _status(admin)["final"] is True and counts["calls"] == calls + 1   # retired and drained: kept
