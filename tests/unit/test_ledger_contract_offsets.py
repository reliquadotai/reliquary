"""A contract order's residual debts, taken by the ledger from the leaver's pay on the same task, all of it held
until the closing is read, at most half of what the hotkey earned on it in the archives written by then."""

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
# The dates above are those of a two-day lag: the lag is a setting, the one a pass pays at is pinned in
# test_ledger_obligations.
TERMS = ob.PayTerms(lag_days=2)
RAILS = {TASK: P0 - 10, OTHER: P0 - 10}


def _utc(text: str) -> float:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


D = _utc("2026-11-29T12:00:00")
CLOSED = _utc("2026-11-29T11:30:00")     # after P2 settled (00:55), before any of the three is due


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
    kwargs.setdefault("terms", TERMS)
    return ob.build_ledger(refs, **kwargs)


def _by_work(ledger, task=TASK, hotkey=HK):
    return {o.work_period: o for o in ledger.obligations if o.task_id == task and o.hotkey == hotkey}


def _kinds(ledger, kind):
    return [a for a in ledger.anomalies if a["kind"] == kind]


def test_the_fixture_is_what_the_tests_assume():
    plain = _by_work(_ledger(_three()))
    assert [plain[p].amount_rao for p in (P0, P1, P2)] == [100, 100, 100]
    assert [plain[p].due_at for p in (P0, P1, P2)] == [D, D + ob.DAY_SECONDS, D + 2 * ob.DAY_SECONDS]
    assert CLOSED < plain[P0].due_at
    assert all(o.gross_rao is None and o.offset_rao == 0 for o in plain.values())
    assert ob.MAX_TASK_SHARE == 0.5 and not hasattr(ob, "OFFSET_LEAD_SECONDS")


def test_offset_takes_the_residual_from_the_oldest_obligations():
    ledger = _ledger(_three(), closings=_closing(0.4 * 3 * S))   # 120.6 rao
    got = _by_work(ledger)
    # D fully offset (dropped), D + 1 gives the rest, D + 2 is untouched.
    assert P0 not in got
    assert (got[P1].gross_rao, got[P1].offset_rao, got[P1].amount_rao) == (100, 20, 80)
    assert got[P2].amount_rao == 100 and got[P2].offset_rao == 0 and got[P2].gross_rao is None
    (offset,) = _kinds(ledger, "contract_offset")
    assert offset == {"kind": "contract_offset", "task_id": TASK, "hotkey": HK, "obligations": 2,
                      "offset_rao": 120, "dropped": 1}
    assert _kinds(ledger, "contract_offset_short") == []
    as_dict = got[P1].to_dict()
    assert as_dict["gross_rao"] == 100 and as_dict["offset_rao"] == 20 and as_dict["amount_rao"] == 80
    # Every offset obligation is kept in ``offsets``, the dropped one with nothing left.
    assert [(o.work_period, o.gross_rao, o.offset_rao, o.amount_rao) for o in ledger.offsets] == [
        (P0, 100, 100, 0), (P1, 100, 20, 80)]
    assert ledger.offsets[1] == got[P1]


def test_offset_capped_at_half_of_what_the_hotkey_earned_on_the_task():
    ledger = _ledger(_three(), closings=_closing(10 * 3 * S))
    got = _by_work(ledger)
    taken = sum(o.offset_rao for o in got.values()) + 100       # P0 dropped after a 100 rao offset
    assert P0 not in got and got[P1].offset_rao == 50 and got[P2].offset_rao == 0
    assert taken == ob.amount_rao(ob.MAX_TASK_SHARE * 3 * S, 1.0) == 150
    (short,) = _kinds(ledger, "contract_offset_short")
    assert short["task_id"] == TASK and short["hotkey"] == HK
    assert short["taken_rao"] == 150 and short["debt_rao"] == ob.amount_rao(10 * 3 * S, 1.0)


def test_fully_offset_obligation_is_dropped():
    refs = [_ref(P0, {HK: S}), _ref(P1, {HK: S}), _ref(P2, {HK: 4 * S})]
    ledger = _ledger(refs, closings=_closing(200.2e-9))   # 200 rao: exactly the two oldest obligations
    got = _by_work(ledger)
    assert set(got) == {P2} and got[P2].amount_rao == 402
    assert _kinds(ledger, "contract_offset")[0]["dropped"] == 2
    assert _kinds(ledger, "contract_offset_short") == []


def test_archives_settled_after_closing_do_not_raise_the_budget():
    late = _ref(P2 + 1, {HK: 50 * S}, settled_at=CLOSED + 3600)
    before = _by_work(_ledger(_three(), closings=_closing(10 * 3 * S)))
    after = _by_work(_ledger(_three() + [late], closings=_closing(10 * 3 * S)))
    assert after[P1] == before[P1] and after[P1].offset_rao == 50
    assert after[P2 + 1].offset_rao == 0 and after[P2 + 1].gross_rao is None


@pytest.mark.parametrize("written", [CLOSED + 1, _utc("2026-11-30T13:00:00")])
def test_an_archive_written_after_closing_is_never_offset_and_moves_nothing(written):
    # A late part of earlier work, even one that falls due before the others: what was taken from the archives
    # written by the closing was paid on them, and does not move.
    late = _ref(P1 + 1, {HK: S}, settled_at=written)
    before = _by_work(_ledger(_three(), closings=_closing(0.4 * 3 * S)))
    after = _by_work(_ledger(_three() + [late], closings=_closing(0.4 * 3 * S)))
    assert after[P1 + 1].offset_rao == 0 and after[P1 + 1].gross_rao is None and after[P1 + 1].amount_rao == 100
    assert {p: after[p] for p in before} == before


def test_an_archive_written_at_the_closing_time_is_counted():
    exact = [_ref(P0, {HK: S}, settled_at=CLOSED), _ref(P1, {HK: S}), _ref(P2, {HK: S})]
    got = _by_work(_ledger(exact, closings=_closing(0.4 * 3 * S)))
    assert P0 not in got and got[P1].offset_rao == 20


def test_obligations_already_due_at_closing_are_offset_too():
    # The whole order is held until its closing is read, so nothing of it was paid: a debt is taken from the
    # oldest, even when every one of them was due before the closing.
    closed = D + 3 * ob.DAY_SECONDS
    ledger = _ledger(_three(), closings=_closing(S, closed_at=closed))
    got = _by_work(ledger)
    assert all(o.due_at < closed for o in _by_work(_ledger(_three())).values())
    assert P0 not in got and got[P1].amount_rao == 100 and got[P2].amount_rao == 100
    assert _kinds(ledger, "contract_offset")[0]["offset_rao"] == 100
    assert _kinds(ledger, "contract_offset_short") == []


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
    assert _by_work(ledger)[P1].offset_rao == 50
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
    # The order budget leaves P1 at 150 rao of its 201, and nothing of P2: the offset works on what is owed after
    # the cap. Half of the 3 S earned: P0's 100 rao, then 50 of P1's.
    refs = [_ref(P0, {HK: S}), _ref(P1, {HK: 2 * S}), _ref(P2, {HK: S})]
    ledger = _ledger(refs, closings=_closing(10 * 3 * S), order_budgets_rao={TASK: 250})
    got = _by_work(ledger)
    assert P0 not in got and P2 not in got
    assert got[P1].gross_rao == 150 and got[P1].offset_rao == 50 and got[P1].amount_rao == 100


def test_obligations_at_different_rates_are_each_offset_at_their_own():
    low = ob.Ceiling(miner_alpha_per_period=1.0, max_price_pool_share_per_token=1e-8, set_at=1.0)
    high = ob.Ceiling(miner_alpha_per_period=2.0, max_price_pool_share_per_token=2e-8, set_at=2.0)
    refs = [_ref(P0, {HK: S}, price=2e-8), _ref(P1, {HK: S}, price=1e-8), _ref(P2, {HK: S}, price=1e-8)]
    ledger = ob.build_ledger(refs, ceilings={TASK: [low, high]}, rails=RAILS, closings=_closing(10 * 3 * S))
    got = _by_work(ledger)
    # Budget 150.75e-9 share: P0 takes 201 rao (its 100.5e-9 share at rate 2), P1 the remaining 50.25e-9 at
    # rate 1.
    assert P0 not in got
    assert got[P1].gross_rao == 100 and got[P1].offset_rao == 50 and got[P1].amount_rao == 50
    (short,) = _kinds(ledger, "contract_offset_short")
    assert short["taken_rao"] == 251


# -- the whole order held until a valid closing is read -------------------------------------------------------------


def test_a_contract_order_with_no_valid_closing_is_held_and_one_with_one_is_not():
    holds = ob.contract_holds([TASK, OTHER, "order-gen-corrupt"], closings=_closing(S),
                              unreadable=["order-gen-corrupt", "order-gen-not-a-contract"])
    assert holds == {OTHER: ob.CLOSING_MISSING, "order-gen-corrupt": ob.CLOSING_UNREADABLE}
    assert ob.contract_holds([], closings={}, unreadable=[TASK]) == {}


def test_the_ledger_says_which_contract_orders_are_held():
    refs = _three() + _three(task=OTHER)
    ledger = _ledger(refs, closings=_closing(0.4 * 3 * S), contracts=[TASK, OTHER], unreadable=[OTHER])
    assert ledger.contract_holds == {OTHER: ob.CLOSING_UNREADABLE}
    # Held, not changed: the held order's obligations are all listed, whole, for the pass to hold.
    assert all(o.amount_rao == 100 and o.offset_rao == 0 for o in _by_work(ledger, task=OTHER).values())
    assert _ledger(refs).contract_holds == {}


# -- reading closing documents ----------------------------------------------------------------------------------


def _document(task, residual, **extra):
    return {"schema": closing_store.CLOSING_SCHEMA, "task_id": task, "job_id": task, "pricing": "contract",
            "unit": "pool_share", "closed_at": 1234.0, "residual_debts_by_hotkey": residual, **extra}


def _folder(tmp_path, documents):
    folder = tmp_path / "closings"
    folder.mkdir(exist_ok=True)
    for name, body in documents.items():
        (folder / f"{name}.json").write_text(body if isinstance(body, str) else json.dumps(body))
    return folder


def _directory(tmp_path, tasks, **kwargs):
    return asyncio.run(sources.DirectoryArchives(tmp_path).closings(tasks, **kwargs))


def test_a_directory_reads_closings_and_skips_malformed_ones(tmp_path, caplog):
    _folder(tmp_path, {
        TASK: _document(TASK, {HK: 1.5e-7}),
        "order-bad-schema": {**_document("order-bad-schema", {HK: 1e-7}), "schema": "reliquary/corpus-closing/v0"},
        "order-bad-map": _document("order-bad-map", {HK: "lots"}),
        "order-negative": _document("order-negative", {HK: -1.0}),
        "order-bad-json": '{"schema": "reliquary/corpus-clos'})
    wanted = [TASK, "order-bad-schema", "order-bad-map", "order-negative", "order-bad-json", "order-absent"]
    with caplog.at_level("WARNING", logger=sources.logger.name):
        got = _directory(tmp_path, wanted)
    assert got.found == {TASK: ob.Closing(task_id=TASK, closed_at=1234.0, residual={HK: 1.5e-7})}
    # Read but not usable: no offset is taken, the task is named, and only its own pay is held.
    assert got.unreadable == ("order-bad-json", "order-bad-map", "order-bad-schema", "order-negative")
    assert all(task in caplog.text for task in got.unreadable)
    # The closings folder is no task of period archives.
    assert asyncio.run(sources.DirectoryArchives(tmp_path).refs(work_from=0)) == []


def test_a_directory_takes_the_close_time_from_the_document_never_from_the_file(tmp_path):
    folder = _folder(tmp_path, {TASK: _document(TASK, {HK: 1e-7}, closed_at=5000.0)})
    for mtime in (10.0, 9e9):
        os.utime(folder / f"{TASK}.json", (mtime, mtime))
        assert _directory(tmp_path, [TASK]).found[TASK].closed_at == 5000.0
        assert _directory(tmp_path, [TASK], as_of=4999.0) == sources.ClosingsRead({})


@pytest.mark.parametrize("closed_at", [None, "1234", True, float("nan"), float("inf")])
def test_a_directory_closing_without_a_close_time_cannot_be_parsed(tmp_path, closed_at):
    document = _document(TASK, {HK: 1e-7})
    if closed_at is None:
        del document["closed_at"]
    else:
        document["closed_at"] = closed_at
    _folder(tmp_path, {TASK: json.dumps(document, allow_nan=True)})
    assert _directory(tmp_path, [TASK]) == sources.ClosingsRead({}, (TASK,))
    assert _directory(tmp_path, [TASK], as_of=0.0) == sources.ClosingsRead({}, (TASK,))


def test_a_closing_written_after_the_time_read_for_is_not_read_yet(tmp_path):
    _folder(tmp_path, {TASK: _document(TASK, {HK: 1e-7}, closed_at=2000.0)})
    assert _directory(tmp_path, [TASK], as_of=1999.0) == sources.ClosingsRead({})
    assert set(_directory(tmp_path, [TASK], as_of=2000.0).found) == {TASK}
    assert set(_directory(tmp_path, [TASK]).found) == {TASK}


def test_a_closing_of_another_task_is_skipped(tmp_path):
    _folder(tmp_path, {TASK: _document(OTHER, {HK: 1e-7})})
    assert _directory(tmp_path, [TASK]) == sources.ClosingsRead({}, (TASK,))


@pytest.mark.parametrize("residual", [{HK: float("nan")}, {HK: True}, {"": 1e-7}, [1e-7]])
def test_a_residual_that_is_not_a_map_of_finite_shares_is_skipped(tmp_path, residual):
    _folder(tmp_path, {TASK: json.dumps(_document(TASK, residual), allow_nan=True)})
    assert _directory(tmp_path, [TASK]) == sources.ClosingsRead({}, (TASK,))


def test_a_directory_with_no_closings_reads_none(tmp_path):
    assert _directory(tmp_path, [TASK]) == sources.ClosingsRead({})


# -- the bucket: one listing, then each listed closing fetched -----------------------------------------------------


def _client_error(code, status, operation="GetObject"):
    from botocore.exceptions import ClientError

    return ClientError({"Error": {"Code": code, "Message": "names the account"},
                        "ResponseMetadata": {"HTTPStatusCode": status}}, operation)


class _Bucket:
    """The closings prefix as R2 answers one identity: listed objects with their time, bodies, refusals."""

    def __init__(self, objects, *, refused=(), list_refused=False, pages=1):
        self.objects, self.refused, self.list_refused, self.pages = dict(objects), set(refused), list_refused, pages
        self.calls = []

    def __getattr__(self, name):
        raise AssertionError(f"the ledger called {name} on the bucket")

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        bucket = self

        class _Paginator:
            def paginate(self, Bucket, Prefix):
                bucket.calls.append(("list", Prefix))

                async def pages():
                    if bucket.list_refused:
                        raise _client_error("AccessDenied", 403, "ListObjectsV2")
                    keys = sorted(k for k in bucket.objects if k.startswith(Prefix))
                    size = max(1, -(-len(keys) // bucket.pages))
                    for start in range(0, max(len(keys), 1), size):
                        yield {"Contents": [{"Key": k, **({} if bucket.objects[k][0] is None else
                                                          {"LastModified": bucket.objects[k][0]})}
                                            for k in keys[start:start + size]]}

                return pages()

        return _Paginator()

    async def get_object(self, Bucket, Key):
        self.calls.append(("get", Key))
        if Key in self.refused:
            raise _client_error("AccessDenied", 403)
        if Key not in self.objects:
            raise _client_error("NoSuchKey", 404)
        body = self.objects[Key][1]

        class _Body:
            async def read(self, *_):
                return body

            def close(self):
                pass

        return {"Body": _Body()}


def _at(seconds):
    return datetime.fromtimestamp(seconds, tz=timezone.utc)


def _key(task):
    return closing_store.closing_key(task)


def _in_bucket(monkeypatch, objects, **kwargs):
    from contextlib import asynccontextmanager

    from reliquary.infrastructure import storage

    bucket = _Bucket(objects, **kwargs)

    @asynccontextmanager
    async def get_s3_client(**_):
        yield bucket

    monkeypatch.setattr(storage, "get_s3_client", get_s3_client)
    return bucket


def _read_bucket(tasks, **kwargs):
    return asyncio.run(sources.BucketArchives(bucket_name="b").closings(tasks, **kwargs))


def test_the_bucket_lists_the_prefix_once_and_fetches_the_listed_closings_it_needs(monkeypatch):
    bucket = _in_bucket(monkeypatch, {
        _key(TASK): (_at(99.0), json.dumps(_document(TASK, {HK: 2e-7}, closed_at=1.0)).encode()),
        _key(OTHER): (_at(98.0), json.dumps(_document(OTHER, {HK: 2e-7})).encode()),
        "reliquary/corpus-closings/notes/readme.txt": (_at(1.0), b""),
    }, pages=3)
    got = _read_bucket([TASK, "order-absent"])
    # The bucket's object time is when it closed, whatever the document says.
    assert got == sources.ClosingsRead({TASK: ob.Closing(task_id=TASK, closed_at=99.0, residual={HK: 2e-7})})
    assert bucket.calls == [("list", "reliquary/corpus-closings/"), ("get", _key(TASK))]


def test_a_closing_the_bucket_wrote_after_the_time_read_for_is_not_fetched(monkeypatch):
    bucket = _in_bucket(monkeypatch, {_key(TASK): (_at(99.0), json.dumps(_document(TASK, {HK: 2e-7})).encode())})
    assert _read_bucket([TASK], as_of=98.9) == sources.ClosingsRead({})
    assert bucket.calls == [("list", "reliquary/corpus-closings/")]
    assert set(_read_bucket([TASK], as_of=99.0).found) == {TASK}


@pytest.mark.parametrize("as_of", [None, 50.0])
def test_a_listed_closing_with_no_time_cannot_be_parsed_and_is_not_fetched(monkeypatch, as_of):
    bucket = _in_bucket(monkeypatch, {_key(TASK): (None, json.dumps(_document(TASK, {HK: 2e-7})).encode())})
    assert _read_bucket([TASK], as_of=as_of) == sources.ClosingsRead({}, (TASK,))
    assert ("get", _key(TASK)) not in bucket.calls


def test_a_listed_closing_that_is_not_json_cannot_be_parsed(monkeypatch):
    _in_bucket(monkeypatch, {_key(TASK): (_at(5.0), b'{"schema": "reliq')})
    assert _read_bucket([TASK]) == sources.ClosingsRead({}, (TASK,))


def test_a_refused_listing_raises_and_is_never_no_closing(monkeypatch):
    from botocore.exceptions import ClientError

    _in_bucket(monkeypatch, {_key(TASK): (_at(5.0), b"{}")}, list_refused=True)
    with pytest.raises(ClientError) as raised:
        _read_bucket([TASK])
    assert raised.value.response["ResponseMetadata"]["HTTPStatusCode"] == 403


@pytest.mark.parametrize("refused", [True, False])
def test_a_listed_closing_refused_or_gone_raises_and_is_never_no_closing(monkeypatch, refused):
    from botocore.exceptions import ClientError

    bucket = _in_bucket(monkeypatch, {_key(TASK): (_at(5.0), json.dumps(_document(TASK, {HK: 2e-7})).encode())},
                        refused={_key(TASK)} if refused else ())
    if not refused:      # listed, then not found: the listing and the read disagree, nothing is taken as absent

        async def gone(Bucket, Key):
            raise _client_error("NoSuchKey", 404)

        bucket.get_object = gone
    with pytest.raises(ClientError):
        _read_bucket([TASK])


def test_a_bucket_that_cannot_be_reached_raises(monkeypatch):
    from contextlib import asynccontextmanager

    from reliquary.infrastructure import storage

    @asynccontextmanager
    async def unreachable(**_):
        raise ConnectionError("bucket unreachable")
        yield  # pragma: no cover

    monkeypatch.setattr(storage, "get_s3_client", unreachable)
    with pytest.raises(ConnectionError):
        _read_bucket([TASK])


def test_the_listing_and_the_reads_use_the_archives_own_client(monkeypatch):
    from contextlib import asynccontextmanager

    from reliquary.infrastructure import storage

    seen = []
    bucket = _Bucket({_key(task): (_at(5.0), json.dumps(_document(task, {HK: 2e-7})).encode())
                      for task in (TASK, OTHER)})

    @asynccontextmanager
    async def get_s3_client(**kwargs):
        seen.append(kwargs)
        yield bucket

    monkeypatch.setattr(storage, "get_s3_client", get_s3_client)
    assert set(_read_bucket([TASK, OTHER]).found) == {TASK, OTHER}
    # One for the listing, and one that reads every closing, with a connection for each read at once.
    assert seen == [{"bucket_name": "b"},
                    {"bucket_name": "b", "max_pool_connections": sources.ARCHIVE_READ_CONCURRENCY}]


@pytest.mark.parametrize("key, task", [
    ("reliquary/corpus-closings/order-gen-contract1.json", "order-gen-contract1"),
    ("reliquary/corpus-closings/notes/order-gen-contract1.json", None),
    ("reliquary/corpus-closings/order-gen-contract1.json.gz", None),
    ("reliquary/corpus-closings/.json", None),
    ("reliquary/corpus-closings/Not A Task!.json", None),
    ("reliquary/corpus-periods/order-gen-contract1.json", None),
])
def test_only_a_closing_key_names_a_task(key, task):
    assert closing_store.task_of_key(key) == task
