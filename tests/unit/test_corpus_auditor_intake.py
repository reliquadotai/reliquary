"""Eager intake: a record's metadata is read when it arrives, not when a judge pass reaches it."""

import asyncio

from reliquary.validator import corpus_auditor
from tests.unit.test_corpus_audit import _tiny
from tests.unit.test_corpus_auditor import _auditor, _Records


class _MetaRecords(_Records):
    def __init__(self, submissions, *, fail=()):
        super().__init__(submissions)
        self.meta_reads, self.full_reads, self.fail = [], 0, set(fail)

    async def read_submission(self, job_id, sid):
        self.full_reads += 1
        return await super().read_submission(job_id, sid)

    async def read_submission_meta(self, job_id, sid):
        self.meta_reads.append(sid)
        if sid in self.fail:
            raise ConnectionError("store hiccup")
        record = self.submissions.get(sid)
        return None if record is None else {k: record[k] for k in ("hotkey", "received_at", "token_count")}


def _sid(i):
    return f"{i:064x}"


def _submissions(n):
    return {_sid(i): {"hotkey": f"5Hot{i % 3}", "received_at": 1_790_000_000.0 + i, "token_count": 10}
            for i in range(n)}


async def _intake(auditor, enqueue):
    task = asyncio.create_task(auditor._intake_forever())
    try:
        await asyncio.sleep(0)
        enqueue()
        for _ in range(50):
            await asyncio.sleep(0)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_enqueued_records_are_known_before_any_pass():
    records = _MetaRecords(_submissions(3000))
    auditor = _auditor(_tiny(0), records)

    asyncio.run(_intake(auditor, lambda: [auditor.enqueue(sid) for sid in records.submissions]))

    assert set(auditor._meta) == set(records.submissions)
    assert sum(auditor.pending_count(f"5Hot{k}") for k in range(3)) == 3000
    assert auditor._meta[_sid(7)] == ("5Hot1", 1_790_000_007.0, 10)
    # Tail reads only, each once; the whole records are left to the audits.
    assert sorted(records.meta_reads) == sorted(records.submissions) and records.full_reads == 0
    assert not auditor._intake


def test_judged_and_known_records_are_not_read_again():
    records = _MetaRecords(_submissions(4))
    auditor = _auditor(_tiny(0), records)
    auditor._mark_judged(_sid(0))
    auditor._remember(_sid(1), records.submissions[_sid(1)])

    asyncio.run(_intake(auditor, lambda: [auditor.enqueue(sid, live=False) for sid in records.submissions]))

    assert sorted(records.meta_reads) == [_sid(2), _sid(3)]


def test_a_failed_read_is_left_to_its_pass():
    records = _MetaRecords(_submissions(2), fail={_sid(0)})
    auditor = _auditor(_tiny(0), records)

    asyncio.run(_intake(auditor, lambda: [auditor.enqueue(sid) for sid in records.submissions]))

    assert _sid(0) in auditor._unreadable and _sid(0) not in auditor._meta
    assert _sid(1) in auditor._meta
    # Still scheduled: its pass reads it.
    assert _sid(0) in auditor._queued


def test_a_store_without_tail_reads_keeps_the_pass_reads():
    records = _Records(_submissions(2))
    auditor = _auditor(_tiny(0), records)
    asyncio.run(_intake(auditor, lambda: [auditor.enqueue(sid) for sid in records.submissions]))
    assert auditor._meta == {}


def test_intake_reads_are_not_counted_in_a_pass(monkeypatch):
    records = _MetaRecords(_submissions(5))
    auditor = _auditor(_tiny(0), records)
    asyncio.run(_intake(auditor, lambda: [auditor.enqueue(sid) for sid in records.submissions]))
    assert "read" not in auditor._phase


def test_eager_intake_can_be_turned_off(monkeypatch):
    monkeypatch.setattr(corpus_auditor, "EAGER_INTAKE", False)
    records = _MetaRecords(_submissions(2))
    auditor = _auditor(_tiny(0), records)
    started = []
    monkeypatch.setattr(auditor, "_intake_forever", lambda: started.append(1))

    async def go():
        task = asyncio.create_task(auditor.run())
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())
    assert started == []
