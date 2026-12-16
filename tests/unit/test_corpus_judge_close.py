"""Close release: once the front says the job takes no more records, a record waiting out its hold is paid as soon
as every record of its operator in the job is decided, instead of at receipt + hold + accept slack."""

import asyncio
from types import SimpleNamespace

from reliquary.validator import corpus_auditor
from reliquary.validator.corpus_auditor import ACCEPT_SLACK_SECONDS
from tests.unit.test_corpus_judge import (
    HK, HOLD, SAMPLED, T0, _Beacon, _Clock, _ids, _judge, _rec, _Records, _States,
)

NOW = T0 + 60  # mid-hold: without the close every undrawn record waits


def _steady(seed=0, hotkey=HK, received_at=T0 + 5):
    # Undrawn records already received: they keep the hotkey above 1/q per hold (no slow-hotkey audit).
    return {sid: _rec(seed, received_at=received_at, hotkey=hotkey) for sid in _ids(False, 2, start=5000)}


def _closed(as_of=NOW - 1, open_=()):
    return {"as_of": as_of, "open": list(open_)}


def _slack_judge(records, states, clock, **kwargs):
    # The production slack: the close must not wait for it either.
    return _judge(records, states, clock, beacon=_Beacon(), accept_slack_seconds=ACCEPT_SLACK_SECONDS, **kwargs)


def _unaudited_pass(verdict):
    return (verdict["passed"], verdict["audited"]) == (True, False)


def test_without_the_close_an_undrawn_record_waits_out_its_hold():
    x = _ids(False, 1)[0]
    records = _Records({x: _rec(0), **_steady()})
    auditor = _slack_judge(records, _States({HK: SAMPLED}), _Clock(NOW))
    asyncio.run(auditor.judge_many([x]))
    assert x not in records.verdicts


def test_a_closed_job_pays_an_undrawn_record_at_once():
    x = _ids(False, 1)[0]
    steady = _steady()
    records = _Records({x: _rec(0), **steady})
    auditor = _slack_judge(records, _States({HK: SAMPLED}), _Clock(NOW))
    for sid in steady:
        auditor.enqueue(sid)
    auditor.note_closed(_closed())
    asyncio.run(auditor.judge_many([x]))
    assert _unaudited_pass(records.verdicts[x])
    # Its undrawn siblings were decided with it and paid in the same pass.
    assert all(_unaudited_pass(records.verdicts[sid]) for sid in steady)


def test_a_failing_drawn_record_of_the_operator_past_the_hold_still_catches_it():
    # Outside X's hold, so the hold alone would never wait for it: the close waits for every record of X's operator.
    x = _ids(False, 1)[0]
    y = _ids(True, 1)[0]
    # X and its other records honest, Y a cheat: only Y's failure can forfeit X.
    records = _Records({x: _rec(0), y: _rec(1, received_at=T0 + HOLD + 50),
                        **_steady(received_at=T0 + HOLD + 40)})
    auditor = _slack_judge(records, _States({HK: SAMPLED}), _Clock(T0 + HOLD + 60))
    auditor.enqueue(y)
    auditor._schedule(y, T0 + 10 * HOLD)       # known, not yet due: only X's pass can decide it first
    auditor.note_closed(_closed(as_of=T0 + HOLD + 59))
    asyncio.run(auditor.judge_many([x]))
    assert records.verdicts[y]["passed"] is False
    assert not _unaudited_pass(records.verdicts.get(x, {"passed": None, "audited": None}))


def test_an_honest_drawn_record_of_the_operator_lets_it_pass_in_the_same_pass():
    x = _ids(False, 1)[0]
    y = _ids(True, 1)[0]
    records = _Records({x: _rec(0), y: _rec(0, received_at=T0 + 10), **_steady()})
    auditor = _slack_judge(records, _States({HK: SAMPLED}), _Clock(NOW))
    auditor.enqueue(y)
    auditor.note_closed(_closed())
    asyncio.run(auditor.judge_many([x]))
    assert (records.verdicts[y]["passed"], records.verdicts[y]["audited"]) == (True, True)
    assert _unaudited_pass(records.verdicts[x])


def test_an_open_twin_keeps_its_operator_on_the_hold_only():
    other = "5Other"
    x = _ids(False, 1)[0]
    z = _ids(False, 1, start=7000)[0]
    steady_other = {sid: _rec(0, received_at=T0 + 5, hotkey=other) for sid in _ids(False, 2, start=9000)}
    records = _Records({x: _rec(0), z: _rec(0, hotkey=other), **_steady(), **steady_other})
    auditor = _slack_judge(records, _States({HK: SAMPLED, other: SAMPLED}), _Clock(NOW))
    auditor.note_closed(_closed(open_=[HK]))
    asyncio.run(auditor.judge_many([x, z]))
    assert x not in records.verdicts
    assert _unaudited_pass(records.verdicts[z])


def test_the_close_waits_for_the_feed_to_pass_its_instant():
    x = _ids(False, 1)[0]
    records = _Records({x: _rec(0), **_steady()})
    covered = [NOW - 5]
    auditor = _slack_judge(records, _States({HK: SAMPLED}), _Clock(NOW), arrivals_covered=lambda: covered[0])
    auditor.note_closed(_closed(as_of=NOW - 1))
    asyncio.run(auditor.judge_many([x]))
    assert x not in records.verdicts
    covered[0] = NOW
    asyncio.run(auditor.judge_many([x]))
    assert _unaudited_pass(records.verdicts[x])


def test_a_failure_after_the_close_ends_it_until_the_front_closes_again():
    x = _ids(False, 1)[0]
    records = _Records({x: _rec(0), **_steady()})
    clock = _Clock(NOW)
    auditor = _slack_judge(records, _States({HK: SAMPLED}), clock)
    auditor.note_closed(_closed(as_of=NOW - 40))
    auditor._failure_seen_at = NOW - 35  # a slot reopened after the front's instant
    asyncio.run(auditor.judge_many([x]))
    assert x not in records.verdicts
    # Said again, but so soon after the reopening write that the front may not have seen it yet.
    auditor.note_closed(_closed(as_of=NOW - 10))
    asyncio.run(auditor.judge_many([x]))
    assert x not in records.verdicts
    auditor._reopen_backlog = {"a-failure-not-in-the-ledger-yet"}
    auditor.note_closed(_closed(as_of=NOW - 1))
    asyncio.run(auditor.judge_many([x]))
    assert x not in records.verdicts
    auditor._reopen_backlog = set()
    asyncio.run(auditor.judge_many([x]))
    assert _unaudited_pass(records.verdicts[x])


def test_an_escalated_failure_is_seen_by_the_close():
    auditor = _slack_judge(_Records({}), _States({HK: SAMPLED}), _Clock(NOW))
    asyncio.run(auditor._escalate({}, NOW))
    assert auditor._failure_seen_at == -float("inf")
    asyncio.run(auditor._escalate({HK: [_ids(True, 1)[0]]}, NOW))
    assert auditor._failure_seen_at == NOW


def test_closing_reschedules_the_waiting_records_now():
    x = _ids(False, 1)[0]
    records = _Records({x: _rec(0), **_steady()})
    auditor = _slack_judge(records, _States({HK: SAMPLED}), _Clock(NOW))
    auditor.enqueue(x)
    asyncio.run(auditor.judge_many([x]))
    auditor._schedule(x, NOW + 900)            # waiting out its hold
    auditor.note_closed(_closed())
    assert auditor._due[x] == NOW


def test_reopening_or_the_switch_off_brings_the_hold_back(monkeypatch):
    x = _ids(False, 1)[0]
    records = _Records({x: _rec(0), **_steady()})
    auditor = _slack_judge(records, _States({HK: SAMPLED}), _Clock(NOW))
    auditor.note_closed(_closed())
    auditor.note_closed(None)
    asyncio.run(auditor.judge_many([x]))
    assert x not in records.verdicts
    monkeypatch.setattr(corpus_auditor, "CLOSE_RELEASE", False)
    auditor.note_closed(_closed())
    asyncio.run(auditor.judge_many([x]))
    assert x not in records.verdicts


# -- the front's close ---------------------------------------------------------------------------


class _Routes:
    def __init__(self, router, pending=(False, False)):
        self.routers = {"job": router}
        self._pending = list(pending)

    def admission_pending(self, job_id):
        return self._pending.pop(0) if self._pending else False


def _router(filled, total, twins=()):
    async def ledger_state(job):
        return job, SimpleNamespace(slots=SimpleNamespace(filled=filled, total=total))

    return SimpleNamespace(ledger_state=ledger_state, open_twin_hotkeys=lambda: set(twins))


def _close(routes):
    from reliquary.validator.eval_control import intake_closed

    return asyncio.run(intake_closed(routes, "job", SimpleNamespace(job=object())))


def test_the_front_closes_a_full_job_with_nothing_in_flight():
    closed = _close(_Routes(_router(8, 8, twins={"b", "a"})))
    assert closed["open"] == ["a", "b"] and isinstance(closed["as_of"], float)


def test_the_front_does_not_close_a_job_with_a_free_slot_or_a_write_in_flight():
    assert _close(_Routes(_router(7, 8))) is None
    assert _close(_Routes(_router(8, 8), pending=(True,))) is None
    # A write that began while the ledger was read.
    assert _close(_Routes(_router(8, 8), pending=(False, True))) is None
    assert _close(SimpleNamespace(routers={}, admission_pending=lambda job_id: False)) is None


def test_the_front_sends_each_orders_close_with_its_sync(tmp_path):
    from reliquary.validator.order_judge import OrderJudgeFront

    clock = SimpleNamespace(t=100.0)
    front = OrderJudgeFront(dispatcher=SimpleNamespace(forget_job=lambda job_id: None), run_dir=tmp_path / "run", spawn=False,
                            clock=lambda: clock.t)
    calls = []

    async def closed():
        calls.append(clock.t)
        return {"as_of": 1.0, "open": []}

    w = SimpleNamespace(intake_closed=closed, entry=SimpleNamespace(task_id="t"), cap=0.1)
    front._jobs["job"] = w
    front._wire_docs["job"] = (w.entry, "sha", {})
    front._latest = {}
    asyncio.run(front._refresh_closed())
    asyncio.run(front._refresh_closed())       # throttled
    assert calls == [100.0]
    assert front._wanted("job", w, {"job": "sha"})["closed"] == {"as_of": 1.0, "open": []}
    front.forget("job")
    assert "job" not in front._closed


def test_the_judge_hands_the_close_to_the_served_orders_auditor():
    from reliquary.validator.order_judge_process import OrderJudgeHost

    host = OrderJudgeHost(records=None, store=None, client=None, feed=None)
    seen = []
    entry = SimpleNamespace(status="retired", job_id="job")
    host.entries["job"] = ("sha", entry)
    host.served["job"] = SimpleNamespace(auditor=SimpleNamespace(note_closed=seen.append), entry=entry,
                                         job=SimpleNamespace(job_id="job"), cap=0.1)
    host._operators_version = "none"
    host.apply({"jobs": {"job": {"sha": "sha", "cap": 0.1, "closed": {"as_of": 5.0, "open": []}}}})
    host.apply({"jobs": {"job": {"sha": "sha", "cap": 0.1, "closed": None}}})
    assert seen == [{"as_of": 5.0, "open": []}, None]
