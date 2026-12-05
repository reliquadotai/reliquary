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


def _doc(debt, *, task=TASK, closed_at=CLOSED, hotkey=HK, doc_id="end"):
    return ob.Closing(task_id=task, doc_id=doc_id, closed_at=closed_at, residual={hotkey: debt})


def _closing(debt, *, task=TASK, closed_at=CLOSED, hotkey=HK):
    return {task: (_doc(debt, task=task, closed_at=closed_at, hotkey=hotkey),)}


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
    assert offset == {"kind": "contract_offset", "task_id": TASK, "doc_id": "end", "hotkey": HK,
                      "obligations": 2, "offset_rao": 120, "dropped": 1}
    assert _kinds(ledger, "contract_offset_short") == []
    as_dict = got[P2].to_dict()
    assert as_dict["gross_rao"] == 100 and as_dict["offset_rao"] == 20 and as_dict["amount_rao"] == 80
    # Every offset obligation is kept in ``offsets``, the dropped one with nothing left.
    assert [(o.work_period, o.gross_rao, o.offset_rao, o.amount_rao) for o in ledger.offsets] == [
        (P1, 100, 100, 0), (P2, 100, 20, 80)]
    assert ledger.offsets[1] == got[P2]
    assert {o.offset_doc_id for o in ledger.offsets} == {"end"} and got[P0].offset_doc_id is None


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
    ledger = _ledger(_three(), closings={TASK: (ob.Closing(TASK, "end", CLOSED, {HK: 0.0, "5Ghost": S}),)})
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


def test_two_documents_share_one_cumulative_cap():
    # Two claim notices of the same leaver, each alone under the cap: together at most half of what it earned.
    first, second = _doc(S, doc_id="claim-1"), _doc(10 * 3 * S, closed_at=CLOSED + 60, doc_id="claim-2")
    ledger = _ledger(_three(), closings={TASK: (second, first)})       # applied by close time, not as given
    got = _by_work(ledger)
    # claim-1 takes P1 whole (100 rao); claim-2 what is left of the cap (150 - 100), from P2.
    assert P1 not in got and (got[P2].gross_rao, got[P2].offset_rao, got[P2].amount_rao) == (100, 50, 50)
    assert sum(o.offset_rao for o in ledger.offsets) == ob.amount_rao(ob.MAX_TASK_SHARE * 3 * S, 1.0) == 150
    assert [(o.work_period, o.offset_doc_id) for o in ledger.offsets] == [(P1, "claim-1"), (P2, "claim-2")]
    by_doc = {a["doc_id"]: a for a in _kinds(ledger, "contract_offset")}
    assert by_doc["claim-1"]["offset_rao"] == 100 and by_doc["claim-2"]["offset_rao"] == 50
    (short,) = _kinds(ledger, "contract_offset_short")
    assert short["doc_id"] == "claim-2" and short["taken_rao"] == 50


def test_a_later_document_never_recuts_an_obligation():
    # The claim cut P1 in part: the end document takes only from what no document has cut.
    claim, end = _doc(0.4 * S, doc_id="claim-1"), _doc(10 * 3 * S, closed_at=CLOSED + 60)
    ledger = _ledger(_three(), closings={TASK: (claim, end)})
    got = _by_work(ledger)
    assert (got[P1].gross_rao, got[P1].offset_rao, got[P1].amount_rao, got[P1].offset_doc_id) == (
        100, 40, 60, "claim-1")
    assert P2 not in got
    assert [(o.work_period, o.offset_rao, o.offset_doc_id) for o in ledger.offsets] == [
        (P1, 40, "claim-1"), (P2, 100, "end")]
    (short,) = _kinds(ledger, "contract_offset_short")
    assert short["doc_id"] == "end" and short["taken_rao"] == 100
    # A document closed once P1 is announceable takes from P2 alone, within what the claim left of the cap.
    late = _doc(10 * 3 * S, closed_at=D + ob.DAY_SECONDS - ob.OFFSET_LEAD_SECONDS, doc_id="claim-2")
    got = _by_work(_ledger(_three(), closings={TASK: (claim, late)}))
    assert got[P1].amount_rao == 60 and P2 not in got


def test_a_single_document_takes_what_the_closing_took():
    one = _ledger(_three(), closings=_closing(10 * 3 * S))
    assert [(o.work_period, o.offset_rao) for o in one.offsets] == [(P1, 100), (P2, 50)]


# -- reading closing documents ----------------------------------------------------------------------------------

NOW = 10_000.0


def _document(task, residual, **extra):
    return {"schema": closing_store.CLOSING_SCHEMA, "task_id": task, "job_id": task, "pricing": "contract",
            "unit": "pool_share", "residual_debts_by_hotkey": residual, **extra}


def _file(folder, task, doc_id="end", at=None):
    (folder / task).mkdir(parents=True, exist_ok=True)
    path = folder / task / f"{doc_id}.json"
    if at is not None:
        path.write_text("{}")
        os.utime(path, (at, at))
    return path


def _read_dir(root, tasks, as_of=NOW):
    return asyncio.run(sources.DirectoryArchives(root).closings(tasks, as_of=as_of))


def test_a_directory_reads_closings_and_skips_malformed_ones(tmp_path, caplog):
    folder = tmp_path / "closings"
    _file(folder, TASK).write_text(json.dumps(_document(TASK, {HK: 1.5e-7})))
    os.utime(_file(folder, TASK), (1234.0, 1234.0))
    _file(folder, "order-bad-schema").write_text(json.dumps({**_document("order-bad-schema", {HK: 1e-7}),
                                                             "schema": "reliquary/corpus-closing/v0"}))
    _file(folder, "order-bad-map").write_text(json.dumps(_document("order-bad-map", {HK: "lots"})))
    _file(folder, "order-negative").write_text(json.dumps(_document("order-negative", {HK: -1.0})))
    _file(folder, "order-bad-json").write_text('{"schema": "reliquary/corpus-clos')
    _file(folder, "order-bad-doc", "claim-9").write_text(json.dumps(_document("order-bad-doc", {}, doc_id="claim-8")))
    for path in folder.glob("order-*/*.json"):
        if path.parent.name != TASK:
            os.utime(path, (2000.0, 2000.0))
    wanted = [TASK, "order-bad-schema", "order-bad-map", "order-negative", "order-bad-json", "order-bad-doc",
              "order-absent"]
    with caplog.at_level("WARNING", logger=sources.logger.name):
        got = _read_dir(tmp_path, wanted)
    assert got.found == {TASK: (ob.Closing(task_id=TASK, doc_id="end", closed_at=1234.0, residual={HK: 1.5e-7}),)}
    # Read but not usable: no offset is taken, and each one's time is kept.
    assert got.unreadable == {task: (2000.0,) for task in ("order-bad-doc", "order-bad-json", "order-bad-map",
                                                            "order-bad-schema", "order-negative")}
    assert all(task in caplog.text for task in got.unreadable)
    # The closings folder is no task of period archives.
    assert asyncio.run(sources.DirectoryArchives(tmp_path).refs(work_from=0)) == []


def test_a_malformed_sidecar_names_its_file(tmp_path):
    path = _file(tmp_path / "closings", TASK, "claim-1")
    path.write_text(json.dumps(_document(TASK, {HK: 1e-7}, doc_id="claim-1")))
    path.with_name(path.name + ".closed_at").write_text("yesterday")
    with pytest.raises(ValueError, match="claim-1.json.closed_at"):
        _read_dir(tmp_path, [TASK])


def test_an_unreadable_end_document_is_known_as_the_end(tmp_path):
    folder = tmp_path / "closings"
    for task, doc_id in ((TASK, "end"), (OTHER, "claim-1")):
        _file(folder, task, doc_id).write_text("{not json")
        os.utime(_file(folder, task, doc_id), (5.0, 5.0))
    got = _read_dir(tmp_path, [TASK, OTHER])
    assert got.unreadable == {TASK: (5.0,), OTHER: (5.0,)} and got.unreadable_end == {TASK}
    assert got.ended() == {TASK}


def test_every_document_of_a_task_is_read_in_close_order(tmp_path):
    folder = tmp_path / "closings"
    for doc_id, at in (("end", 300.0), ("claim-b", 200.0), ("claim-a", 200.0)):
        _file(folder, TASK, doc_id).write_text(json.dumps(_document(TASK, {HK: 1e-7}, doc_id=doc_id)))
        os.utime(_file(folder, TASK, doc_id), (at, at))
    _file(folder, OTHER).write_text(json.dumps(_document(OTHER, {HK: 1e-7})))
    got = _read_dir(tmp_path, [TASK])
    assert [(c.doc_id, c.closed_at) for c in got.found[TASK]] == [("claim-a", 200.0), ("claim-b", 200.0),
                                                                    ("end", 300.0)]
    # Only the tasks asked for.
    assert set(got.found) == {TASK}


def test_directory_mode_reads_the_close_time_from_its_sidecar(tmp_path):
    folder = tmp_path / "closings"
    path = _file(folder, TASK, "claim-1")
    path.write_text(json.dumps(_document(TASK, {HK: 1e-7}, doc_id="claim-1")))
    os.utime(path, (NOW + 500, NOW + 500))           # copied after the run: the sidecar says when it was written
    path.with_name(path.name + ".closed_at").write_text("4321.5\n")
    (closing,) = _read_dir(tmp_path, [TASK]).found[TASK]
    assert closing.closed_at == 4321.5 and closing.doc_id == "claim-1"
    # A body's own time is never read.
    path.write_text(json.dumps(_document(TASK, {HK: 1e-7}, doc_id="claim-1", closed_at=1.0)))
    assert _read_dir(tmp_path, [TASK]).found[TASK][0].closed_at == 4321.5


def test_a_document_written_after_the_run_time_is_ignored(tmp_path, monkeypatch):
    folder = tmp_path / "closings"
    for doc_id, at in (("claim-1", NOW - 1), ("end", NOW + 1)):
        _file(folder, TASK, doc_id).write_text(json.dumps(_document(TASK, {HK: 1e-7}, doc_id=doc_id)))
        os.utime(_file(folder, TASK, doc_id), (at, at))
    _file(folder, OTHER).write_text("{not json")
    os.utime(_file(folder, OTHER), (NOW + 1, NOW + 1))
    got = _read_dir(tmp_path, [TASK, OTHER])
    assert [c.doc_id for c in got.found[TASK]] == ["claim-1"] and got.unreadable == {}
    assert [c.doc_id for c in _read_dir(tmp_path, [TASK], as_of=NOW + 1).found[TASK]] == ["claim-1", "end"]
    # The bucket alike, by each object's listed time.
    client = _bucket(monkeypatch, {
        _key(TASK, "claim-1"): (NOW - 1, _document(TASK, {HK: 1e-7}, doc_id="claim-1")),
        _key(TASK, "end"): (NOW + 1, _document(TASK, {HK: 1e-7}, doc_id="end"))})
    got = asyncio.run(sources.BucketArchives(bucket_name="b").closings([TASK], as_of=NOW))
    assert [c.doc_id for c in got.found[TASK]] == ["claim-1"]
    assert ("get_object", _key(TASK, "end")) not in client.calls


class _ListingClient:
    """An S3 client that lists (in pages) and gets, counting both; anything else fails the test."""

    def __init__(self, objects, *, gone=(), fail=None):
        self.objects, self.gone, self.fail = objects, set(gone), fail
        self.calls = []

    def __getattr__(self, name):
        raise AssertionError(f"the ledger called {name} on the bucket")

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        client = self

        class _Paginator:
            def paginate(self, Bucket, Prefix):
                client.calls.append(("list", Bucket, Prefix))

                async def pages():
                    keys = sorted(k for k in client.objects if k.startswith(Prefix))
                    for start in range(0, len(keys), 2):
                        yield {"Contents": [{"Key": k, "LastModified": datetime.fromtimestamp(
                            client.objects[k][0], tz=timezone.utc)} for k in keys[start:start + 2]]}

                return pages()

        return _Paginator()

    async def get_object(self, Bucket, Key):
        from botocore.exceptions import ClientError

        self.calls.append(("get_object", Key))
        if self.fail is not None:
            raise self.fail
        if Key in self.gone:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        body = self.objects[Key][1]
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()

        class _Body:
            async def read(self, *_):
                return raw

            def close(self):
                pass

        return {"Body": _Body()}


def _key(task, doc_id="end"):
    return f"{closing_store.CLOSINGS_PREFIX}{task}/{doc_id}.json"


def _bucket(monkeypatch, objects, **kwargs):
    from contextlib import asynccontextmanager

    from reliquary.infrastructure import storage

    client = _ListingClient(objects, **kwargs)
    seen = []

    @asynccontextmanager
    async def get_s3_client(**client_kwargs):
        seen.append(client_kwargs)
        yield client

    monkeypatch.setattr(storage, "get_s3_client", get_s3_client)
    client.kwargs = seen
    return client


def test_closings_are_listed_once_and_a_missing_task_needs_no_get(monkeypatch, caplog):
    client = _bucket(monkeypatch, {
        _key(TASK, "claim-1"): (50.0, _document(TASK, {HK: 1e-7}, doc_id="claim-1")),
        _key(TASK): (99.0, _document(TASK, {HK: 2e-7})),
        _key(OTHER): (70.0, _document(OTHER, {HK: 1e-7})),               # not a task asked for
        _key("order-gone", "claim-1"): (60.0, _document("order-gone", {HK: 1e-7})),
        _key("order-bad"): (80.0, b"{not json"),
        f"{closing_store.CLOSINGS_PREFIX}stray.json": (1.0, b""),
        f"{closing_store.CLOSINGS_PREFIX}{TASK}/notes/readme.json": (1.0, b""),
        f"{closing_store.CLOSINGS_PREFIX}{TASK}/readme.txt": (1.0, b"")}, gone={_key("order-gone", "claim-1")})
    with caplog.at_level("INFO", logger=sources.logger.name):
        got = asyncio.run(sources.BucketArchives(bucket_name="b").closings(
            [TASK, "order-absent", "order-gone", "order-bad"], as_of=NOW))
    assert got.found == {TASK: (ob.Closing(task_id=TASK, doc_id="claim-1", closed_at=50.0, residual={HK: 1e-7}),
                                ob.Closing(task_id=TASK, doc_id="end", closed_at=99.0, residual={HK: 2e-7}))}
    assert got.unreadable == {"order-bad": (80.0,)}
    # One listing of the prefix, then one read per listed document of a task asked for: none for a task with no
    # document, nor for one not asked for.
    lists = [c for c in client.calls if c[0] == "list"]
    assert lists == [("list", "b", closing_store.CLOSINGS_PREFIX)]
    assert sorted(c[1] for c in client.calls if c[0] == "get_object") == sorted([
        _key(TASK, "claim-1"), _key(TASK), _key("order-gone", "claim-1"), _key("order-bad")])
    assert all(kwargs == {"bucket_name": "b"} for kwargs in client.kwargs)
    assert "stray.json" in caplog.text
    warned = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("notes/readme.json" in m for m in warned) and any("readme.txt" in m for m in warned)
    assert not any("stray.json" in m for m in warned)


def test_a_bucket_that_cannot_be_read_still_raises(monkeypatch):
    _bucket(monkeypatch, {_key(TASK): (1.0, _document(TASK, {HK: 1e-7}))}, fail=ConnectionError("unreachable"))
    with pytest.raises(ConnectionError):
        asyncio.run(sources.BucketArchives(bucket_name="b").closings([TASK], as_of=NOW))


def test_a_closing_of_another_task_is_skipped(tmp_path):
    _file(tmp_path / "closings", TASK).write_text(json.dumps(_document(OTHER, {HK: 1e-7})))
    os.utime(_file(tmp_path / "closings", TASK), (5.0, 5.0))
    assert _read_dir(tmp_path, [TASK]) == sources.ClosingsRead({}, {TASK: (5.0,)}, frozenset({TASK}))


@pytest.mark.parametrize("residual", [{HK: float("nan")}, {HK: True}, {"": 1e-7}, [1e-7]])
def test_a_residual_that_is_not_a_map_of_finite_shares_is_skipped(tmp_path, residual):
    _file(tmp_path / "closings", TASK).write_text(json.dumps(_document(TASK, residual)))
    os.utime(_file(tmp_path / "closings", TASK), (5.0, 5.0))
    assert _read_dir(tmp_path, [TASK]) == sources.ClosingsRead({}, {TASK: (5.0,)}, frozenset({TASK}))
