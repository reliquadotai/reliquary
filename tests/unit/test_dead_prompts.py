"""A signed episode order's prompts no miner can complete (``sandbox.dead_prompts``)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from reliquary.sandbox import dead_prompts as dp
from reliquary.infrastructure.sandbox_store import (
    SESSION_ABORTED as ABORTED,
    SESSION_CLOSED as CLOSED,
    SESSION_LAPSED as LAPSED,
    SESSION_LIVE as LIVE,
    SESSION_SUBMITTED as SUBMITTED,
    SESSION_VOIDED as VOIDED,
)

JOB = "order-eval-1"


def rec(prompt, hotkey, state, job=JOB, status=None):
    return SimpleNamespace(job_id=job, prompt_index=prompt, hotkey=hotkey, state=state, closed_status=status)


def failing(prompt, n, hotkeys, state=CLOSED, status="withdrawn"):
    return [rec(prompt, hotkeys[i % len(hotkeys)], state, status=status) for i in range(n)]


def test_a_prompt_failed_by_two_hotkeys_enough_times_is_dead():
    records = failing(3, dp.DEAD_FAILURES, ["5A", "5B"])
    assert dp.dead_prompts(records, JOB) == {3}


def test_one_hotkey_alone_never_kills_a_prompt():
    records = failing(3, 4 * dp.DEAD_FAILURES, ["5A"])
    assert dp.dead_prompts(records, JOB) == set()


def test_too_few_failures_leave_the_prompt_open():
    records = failing(3, dp.DEAD_FAILURES - 1, ["5A", "5B"])
    assert dp.dead_prompts(records, JOB) == set()


def test_one_submission_keeps_the_prompt_alive():
    records = failing(3, 3 * dp.DEAD_FAILURES, ["5A", "5B"]) + [rec(3, "5C", SUBMITTED, status="graded")]
    assert dp.dead_prompts(records, JOB) == set()


def test_box_failures_aborts_and_lapses_count_voided_and_live_do_not():
    records = (failing(1, 2, ["5A", "5B"], status="box_failed") + failing(1, 2, ["5A", "5B"], state=ABORTED)
               + failing(1, 2, ["5A", "5B"], state=LAPSED))
    assert dp.dead_prompts(records, JOB) == {1}
    other = failing(2, 10, ["5A", "5B"], state=VOIDED) + failing(2, 10, ["5A", "5B"], state=LIVE)
    assert dp.dead_prompts(other, JOB) == set()


def test_other_jobs_and_unindexed_records_are_ignored():
    records = failing(3, dp.DEAD_FAILURES, ["5A", "5B"]) + [rec(None, "5A", CLOSED)]
    assert dp.dead_prompts(records, "order-eval-2") == set()
    assert dp.dead_prompts(records, JOB) == {3}


def test_exhaust_writes_each_new_dead_prompt_once(monkeypatch):
    written = []

    async def fake_exhaust(store, job, slots):
        written.append(sorted(slots))
        return len(slots)

    monkeypatch.setattr(dp, "exhaust_draw_slots", fake_exhaust)
    monkeypatch.setattr(dp, "slot_count", lambda job: 2)
    job = SimpleNamespace(job_id=JOB)
    done: set[int] = set()
    records = failing(3, dp.DEAD_FAILURES, ["5A", "5B"])
    assert asyncio.run(dp.exhaust_dead_prompts(object(), job, records, done)) == [3]
    assert asyncio.run(dp.exhaust_dead_prompts(object(), job, records, done)) == []
    assert written == [[(3, 0), (3, 1)]]
    assert done == {3}


def test_a_failed_write_is_retried_on_the_next_pass(monkeypatch):
    calls = []

    async def flaky(store, job, slots):
        calls.append(slots)
        if len(calls) == 1:
            raise RuntimeError("ledger race")
        return len(slots)

    monkeypatch.setattr(dp, "exhaust_draw_slots", flaky)
    monkeypatch.setattr(dp, "slot_count", lambda job: 1)
    job = SimpleNamespace(job_id=JOB)
    done: set[int] = set()
    records = failing(3, dp.DEAD_FAILURES, ["5A", "5B"])
    assert asyncio.run(dp.exhaust_dead_prompts(object(), job, records, done)) == []
    assert asyncio.run(dp.exhaust_dead_prompts(object(), job, records, done)) == [3]
    assert len(calls) == 2
