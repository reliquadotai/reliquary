"""A contract order's residual debts, taken by the ledger from the leaver's pay on the same task that was not yet
announceable when the task closed, at most half of what the hotkey earned on it."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone

import pytest

from reliquary.infrastructure import corpus_closing_store as closing_store
from reliquary.ledger import obligations as ob
from reliquary.ledger import sources
from reliquary.validator import corpus_periods as cp

TASK = "order-gen-contract1"
OTHER = "order-gen-other0001"
HK = "5Leaver"
# Work ending on 11-27, 11-28 and 11-29 (each at 00:45 UTC): due 11-29, 11-30 and 12-01 at 12:00 UTC.
P0, P1, P2 = 23_827, 23_847, 23_867
S = 100.5e-9                    # one period's pool share: 100 rao at one alpha per period
RATES = ob.RatePolicy(mode=ob.RATE_FIXED, alpha_per_period=1.0)
RAILS = {TASK: P0 - 10, OTHER: P0 - 10}


def _utc(text: str) -> float:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


D = _utc("2026-11-29T12:00:00")
CLOSED = _utc("2026-11-29T11:30:00")     # after P2 settled (00:55); D is announceable, D + 1 day is not


def _ref(work, rewards, *, task=TASK, entry=None, settled_at=None, price=None, rate=None):
    doc = {"schema": "reliquary/corpus-period/v1", "task_id": task, "job_id": task,
           "mechanism": "corpus-generation", "work_period": work, "rewards_by_hotkey": dict(rewards), "cap": 0.06}
    if price is not None:
        doc.update(max_price_per_token=price, budget=0.06)
    return ob.ArchiveRef(task_id=task, work_period=work, entry_period=work + 1 if entry is None else entry,
                         document=doc, settled_at=cp.period_end(work) + 600 if settled_at is None else settled_at)


def _three(task=TASK, hotkey=HK):
    return [_ref(P0, {hotkey: S}, task=task), _ref(P1, {hotkey: S}, task=task), _ref(P2, {hotkey: S}, task=task)]


def _closing(debt, *, task=TASK, closed_at=CLOSED, hotkey=HK):
    return {task: ob.Closing(task_id=task, closed_at=closed_at, residual={hotkey: debt})}


def _ledger(refs, **kwargs):
    kwargs.setdefault("rates", RATES)
    kwargs.setdefault("rails", RAILS)
    return ob.build_ledger(refs, **kwargs)


def _by_work(ledger, task=TASK, hotkey=HK):
    return {o.work_period: o for o in ledger.obligations if o.task_id == task and o.hotkey == hotkey}


def _kinds(ledger, kind):
    return [a for a in ledger.anomalies if a["kind"] == kind]


def test_the_fixture_is_what_the_tests_assume():
    plain = _by_work(_ledger(_three()))
    assert [plain[p].amount_rao for p in (P0, P1, P2)] == [100, 100, 100]
    assert [plain[p].due_at for p in (P0, P1, P2)] == [D, D + ob.DAY_SECONDS, D + 2 * ob.DAY_SECONDS]
    assert plain[P0].due_at - ob.OFFSET_LEAD_SECONDS <= CLOSED < plain[P1].due_at - ob.OFFSET_LEAD_SECONDS
    assert all(o.gross_rao is None and o.offset_rao == 0 for o in plain.values())
    assert ob.MAX_TASK_SHARE == 0.5 and ob.OFFSET_LEAD_SECONDS == 3_600


def test_offset_lead_covers_the_approved_announcement_lead():
    from reliquary.ledger.cli import APPROVED_TERMS

    # Nothing an execution announces before it is due may be offset: the lead plus an hour's margin.
    assert APPROVED_TERMS["announce_lead_hours"] * 3600 + 3600 <= ob.OFFSET_LEAD_SECONDS


def test_offset_takes_the_residual_from_the_last_unannounced_obligations():
    ledger = _ledger(_three(), closings=_closing(0.4 * 3 * S))   # 120.6 rao
    got = _by_work(ledger)
    # D is untouched, D + 1 fully offset (dropped), D + 2 gives the rest.
    assert got[P0].amount_rao == 100 and got[P0].offset_rao == 0 and got[P0].gross_rao is None
    assert P1 not in got
    assert (got[P2].gross_rao, got[P2].offset_rao, got[P2].amount_rao) == (100, 20, 80)
    (offset,) = _kinds(ledger, "contract_offset")
    assert offset == {"kind": "contract_offset", "task_id": TASK, "hotkey": HK, "obligations": 2,
                      "offset_rao": 120, "dropped": 1}
    assert _kinds(ledger, "contract_offset_short") == []
    as_dict = got[P2].to_dict()
    assert as_dict["gross_rao"] == 100 and as_dict["offset_rao"] == 20 and as_dict["amount_rao"] == 80
    # Every offset obligation is kept in ``offsets``, the dropped one with nothing left.
    assert [(o.work_period, o.gross_rao, o.offset_rao, o.amount_rao) for o in ledger.offsets] == [
        (P1, 100, 100, 0), (P2, 100, 20, 80)]
    assert ledger.offsets[1] == got[P2]


def test_offset_capped_at_half_of_what_the_hotkey_earned_on_the_task():
    ledger = _ledger(_three(), closings=_closing(10 * 3 * S))
    got = _by_work(ledger)
    taken = sum(o.offset_rao for o in got.values()) + 100       # P1 dropped after a 100 rao offset
    assert P1 not in got and got[P2].offset_rao == 50
    assert taken == ob.amount_rao(ob.MAX_TASK_SHARE * 3 * S, 1.0) == 150
    (short,) = _kinds(ledger, "contract_offset_short")
    assert short["task_id"] == TASK and short["hotkey"] == HK
    assert short["taken_rao"] == 150 and short["debt_rao"] == ob.amount_rao(10 * 3 * S, 1.0)


def test_fully_offset_obligation_is_dropped():
    refs = [_ref(P0, {HK: 4 * S}), _ref(P1, {HK: S}), _ref(P2, {HK: S})]
    ledger = _ledger(refs, closings=_closing(200.2e-9))   # 200 rao: exactly the two open obligations
    got = _by_work(ledger)
    assert set(got) == {P0}
    assert _kinds(ledger, "contract_offset")[0]["dropped"] == 2
    assert _kinds(ledger, "contract_offset_short") == []


def test_archives_settled_after_closing_do_not_raise_the_budget():
    late = _ref(P2 + 1, {HK: 50 * S}, settled_at=CLOSED + 3600)
    before = _by_work(_ledger(_three(), closings=_closing(10 * 3 * S)))
    after = _by_work(_ledger(_three() + [late], closings=_closing(10 * 3 * S)))
    assert after[P2] == before[P2] and after[P2].offset_rao == 50
    assert after[P2 + 1].offset_rao == 0 and after[P2 + 1].gross_rao is None


def test_an_archive_settled_after_closing_is_offset_after_those_written_before_it():
    # A late part of earlier work falls due on the same pass as P2, whose batch is already announced:
    # P2's net must not move, so the late one is offset after it.
    late = _ref(P1 + 1, {HK: S}, settled_at=_utc("2026-11-30T13:00:00"))
    before = _by_work(_ledger(_three(), closings=_closing(10 * 3 * S)))
    after = _by_work(_ledger(_three() + [late], closings=_closing(10 * 3 * S)))
    assert after[P1 + 1].due_at == after[P2].due_at and after[P1 + 1].work_period < after[P2].work_period
    assert after[P2] == before[P2]
    assert after[P1 + 1].offset_rao == 0


def test_obligations_announceable_before_closing_are_never_offset():
    closed = D + 2 * ob.DAY_SECONDS - ob.OFFSET_LEAD_SECONDS      # even the last one is announceable
    ledger = _ledger(_three(), closings=_closing(S, closed_at=closed))
    assert all(o.offset_rao == 0 and o.amount_rao == 100 for o in ledger.obligations)
    assert _kinds(ledger, "contract_offset") == []
    (short,) = _kinds(ledger, "contract_offset_short")
    assert short["taken_rao"] == 0 and short["debt_rao"] == 100


def test_native_rail_obligations_are_not_offset():
    # Work before the task's first collector period stays whole, and counts in no budget.
    ledger = _ledger(_three(), closings=_closing(10 * 3 * S), rails={TASK: P2})
    got = _by_work(ledger)
    assert got[P1].amount_rao == 100 and got[P1].offset_rao == 0
    assert got[P2].offset_rao == ob.amount_rao(ob.MAX_TASK_SHARE * S, 1.0) == 50
    # A task with no collector rail, or no rails given: nothing taken.
    for rails in ({}, None):
        ledger = _ledger(_three(), closings=_closing(10 * 3 * S), rails=rails)
        assert all(o.offset_rao == 0 and o.amount_rao == 100 for o in ledger.obligations)
        assert _kinds(ledger, "contract_offset") == []


def test_other_tasks_of_the_same_hotkey_are_untouched():
    refs = _three() + _three(task=OTHER)
    ledger = _ledger(refs, closings=_closing(10 * 3 * S))
    other = _by_work(ledger, task=OTHER)
    assert all(o.amount_rao == 100 and o.offset_rao == 0 and o.gross_rao is None for o in other.values())
    assert _by_work(ledger)[P2].offset_rao == 50
    # Other hotkeys of the same task too.
    mixed = [_ref(p, {HK: S, "5Stayer": S}) for p in (P0, P1, P2)]
    stayer = _by_work(_ledger(mixed, closings=_closing(10 * 3 * S)), hotkey="5Stayer")
    assert all(o.amount_rao == 100 and o.offset_rao == 0 for o in stayer.values())


def test_no_closings_leaves_the_ledger_byte_identical():
    refs = _three() + _three(task=OTHER, hotkey="5Other")
    plain = ob.build_ledger(refs, rates=RATES)
    for kwargs in ({"closings": {}}, {"closings": None, "rails": RAILS}, {"closings": {}, "rails": RAILS}):
        again = ob.build_ledger(refs, rates=RATES, **kwargs)
        assert [o.to_dict() for o in again.obligations] == [o.to_dict() for o in plain.obligations]
        assert again.anomalies == plain.anomalies and again.shares == plain.shares


def test_a_zero_debt_or_an_unknown_hotkey_takes_nothing():
    ledger = _ledger(_three(), closings={TASK: ob.Closing(TASK, CLOSED, {HK: 0.0, "5Ghost": S})})
    assert all(o.offset_rao == 0 for o in ledger.obligations)
    (short,) = _kinds(ledger, "contract_offset_short")
    assert short["hotkey"] == "5Ghost" and short["taken_rao"] == 0 and short["debt_rao"] is None


def test_order_budget_caps_before_the_offset():
    # The order budget leaves P2 at 60 rao: the offset works on what is owed after the cap.
    ledger = _ledger(_three(), closings=_closing(10 * 3 * S), order_budgets_rao={TASK: 260})
    got = _by_work(ledger)
    assert P1 not in got
    assert got[P2].gross_rao == 60 and got[P2].offset_rao == 50 and got[P2].amount_rao == 10


def test_obligations_at_different_rates_are_each_offset_at_their_own():
    low = ob.Ceiling(miner_alpha_per_period=1.0, max_price_pool_share_per_token=1e-8, set_at=1.0)
    high = ob.Ceiling(miner_alpha_per_period=2.0, max_price_pool_share_per_token=2e-8, set_at=2.0)
    refs = [_ref(P0, {HK: S}, price=1e-8), _ref(P1, {HK: S}, price=1e-8), _ref(P2, {HK: S}, price=2e-8)]
    ledger = ob.build_ledger(refs, ceilings={TASK: [low, high]}, rails=RAILS, closings=_closing(10 * 3 * S))
    got = _by_work(ledger)
    # Budget 150.75e-9 share: P1 takes 100 rao (100e-9 share at rate 1), P2 the remaining 50.75e-9 at rate 2.
    assert P1 not in got
    assert got[P2].gross_rao == 201 and got[P2].offset_rao == 101 and got[P2].amount_rao == 100
    (short,) = _kinds(ledger, "contract_offset_short")
    assert short["taken_rao"] == 201


# -- reading closing documents ----------------------------------------------------------------------------------


def _document(task, residual, **extra):
    return {"schema": closing_store.CLOSING_SCHEMA, "task_id": task, "job_id": task, "pricing": "contract",
            "unit": "pool_share", "residual_debts_by_hotkey": residual, **extra}


def _end(folder, task):
    (folder / task).mkdir(parents=True, exist_ok=True)
    return folder / task / "end.json"


def test_a_directory_reads_closings_and_skips_malformed_ones(tmp_path, caplog):
    folder = tmp_path / "closings"
    _end(folder, TASK).write_text(json.dumps(_document(TASK, {HK: 1.5e-7})))
    os.utime(_end(folder, TASK), (1234.0, 1234.0))
    _end(folder, "order-bad-schema").write_text(json.dumps({**_document("order-bad-schema", {HK: 1e-7}),
                                                            "schema": "reliquary/corpus-closing/v0"}))
    _end(folder, "order-bad-map").write_text(json.dumps(_document("order-bad-map", {HK: "lots"})))
    _end(folder, "order-negative").write_text(json.dumps(_document("order-negative", {HK: -1.0})))
    _end(folder, "order-bad-json").write_text('{"schema": "reliquary/corpus-clos')
    wanted = [TASK, "order-bad-schema", "order-bad-map", "order-negative", "order-bad-json", "order-absent"]
    with caplog.at_level("WARNING", logger=sources.logger.name):
        got = asyncio.run(sources.DirectoryArchives(tmp_path).closings(wanted))
    assert got.found == {TASK: ob.Closing(task_id=TASK, closed_at=1234.0, residual={HK: 1.5e-7})}
    # Read but not usable: no offset is taken, and the task is named, never a reason to stop.
    assert got.unreadable == ("order-bad-json", "order-bad-map", "order-bad-schema", "order-negative")
    assert all(task in caplog.text for task in got.unreadable)
    # The closings folder is no task of period archives.
    assert asyncio.run(sources.DirectoryArchives(tmp_path).refs(work_from=0)) == []


def test_the_bucket_reads_closings_with_its_own_client(monkeypatch):
    seen = {}

    def store(guard=None, **kwargs):
        seen["kwargs"] = kwargs

        class Store:
            async def read(self, task_id, doc_id):
                assert doc_id == "end"
                return None if task_id == "order-absent" else (_document(task_id, {HK: 2e-7}), 99.0)

        return Store()

    monkeypatch.setattr(closing_store, "R2ClosingStore", store)
    got = asyncio.run(sources.BucketArchives(bucket_name="b").closings([TASK, "order-absent"]))
    assert got.found == {TASK: ob.Closing(task_id=TASK, closed_at=99.0, residual={HK: 2e-7})}
    assert got.unreadable == () and seen["kwargs"] == {"bucket_name": "b"}


def test_a_bucket_that_cannot_be_read_still_raises(monkeypatch):
    class Store:
        async def read(self, task_id, doc_id):
            raise ConnectionError("bucket unreachable")

    monkeypatch.setattr(closing_store, "R2ClosingStore", lambda guard=None, **kwargs: Store())
    with pytest.raises(ConnectionError):
        asyncio.run(sources.BucketArchives(bucket_name="b").closings([TASK]))


def test_a_closing_of_another_task_is_skipped(tmp_path):
    _end(tmp_path / "closings", TASK).write_text(json.dumps(_document(OTHER, {HK: 1e-7})))
    assert asyncio.run(sources.DirectoryArchives(tmp_path).closings([TASK])) == sources.ClosingsRead({}, (TASK,))


@pytest.mark.parametrize("residual", [{HK: float("nan")}, {HK: True}, {"": 1e-7}, [1e-7]])
def test_a_residual_that_is_not_a_map_of_finite_shares_is_skipped(tmp_path, residual):
    _end(tmp_path / "closings", TASK).write_text(json.dumps(_document(TASK, residual)))
    assert asyncio.run(sources.DirectoryArchives(tmp_path).closings([TASK])) == sources.ClosingsRead({}, (TASK,))
