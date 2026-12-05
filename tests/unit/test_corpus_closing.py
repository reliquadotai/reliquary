"""The end document of an ended contract task: its residual debts, written once."""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace

import pytest

from reliquary.infrastructure.corpus_closing_store import (
    CLOSING_SCHEMA, CLOSINGS_PREFIX, DirectoryClosings, closing_key, doc_id_of,
)
from reliquary.validator.corpus_period_settlement import CorpusPeriodSettler
from tests.unit.test_corpus_hot_jobs import _Harness, _hot_entry
from tests.unit.test_corpus_period_settlement import GENESIS, Archives, Records
from tests.unit.test_order_contracts_exits import _debt, _announce, _two_miners


class _Contracts:
    """What the end document reads of a task's contracts."""

    def __init__(self, debt):
        self.debt = dict(debt)

    def end(self):
        pass

    def pending_notices(self):
        return []

    def notice_written(self, doc_id):
        pass

    def debt_by_hotkey(self):
        return dict(self.debt)


def contracts(debt):
    own = _Contracts(debt)
    return lambda rebuild=True: own


def settler(closings, debt, task="order-gen-x"):
    return CorpusPeriodSettler(task_id=task, job_id="job-x", cap=0.1, records=Records(), archives=Archives(),
                               oldest_pending=lambda: None, genesis=lambda: GENESIS, clock=lambda: GENESIS,
                               contracts=None if debt is None else contracts(debt), closings=closings)


def test_closing_key_is_under_its_own_prefix():
    assert closing_key("order-gen-x", "end") == f"{CLOSINGS_PREFIX}order-gen-x/end.json"
    assert closing_key("order-gen-x", "job:5Abc:3") == f"{CLOSINGS_PREFIX}order-gen-x/job:5Abc:3.json"
    assert CLOSINGS_PREFIX != "reliquary/corpus-periods/"
    assert not closing_key("order-gen-x", "end").startswith("reliquary/corpus-periods/")


@pytest.mark.parametrize("doc_id", ["", "..", ".", "a/b", "../end", "end.json/x", " end", "a\\b", None])
def test_a_document_id_must_be_one_safe_path_segment(doc_id):
    with pytest.raises(ValueError):
        doc_id_of(doc_id)
    with pytest.raises(ValueError):
        closing_key("order-gen-x", doc_id)


def test_a_directory_reads_a_sidecar_time_when_present(tmp_path):
    store = DirectoryClosings(tmp_path)
    asyncio.run(store.write_once("order-gen-x", "end", {"a": 1}))
    path = tmp_path / "closings" / "order-gen-x" / "end.json"
    assert asyncio.run(store.read("order-gen-x", "end"))[1] == pytest.approx(path.stat().st_mtime)
    (tmp_path / "closings" / "order-gen-x" / "end.json.closed_at").write_text("1234.5\n")
    assert asyncio.run(store.read("order-gen-x", "end")) == ({"a": 1}, 1234.5)


def test_closing_lists_residual_debts_by_hotkey_in_pool_share(tmp_path):
    store = DirectoryClosings(tmp_path)
    assert asyncio.run(settler(store, {"hkA": 0.002}).write_closing()) is True
    doc, closed_at = asyncio.run(store.read("order-gen-x", "end"))
    assert doc == {"schema": CLOSING_SCHEMA, "task_id": "order-gen-x", "job_id": "job-x", "pricing": "contract",
                   "unit": "pool_share", "kind": "end", "doc_id": "end", "residual_debts_by_hotkey": {"hkA": 0.002}}
    assert closed_at == pytest.approx(os.stat(tmp_path / "closings" / "order-gen-x" / "end.json").st_mtime)
    assert not (tmp_path / "closings" / "order-gen-x.json").exists()


def test_closing_with_no_debt_is_an_empty_mapping(tmp_path):
    store = DirectoryClosings(tmp_path)
    assert asyncio.run(settler(store, {}).write_closing()) is True
    assert asyncio.run(store.read("order-gen-x", "end"))[0]["residual_debts_by_hotkey"] == {}


def test_closing_is_written_once(tmp_path):
    store = DirectoryClosings(tmp_path)
    assert asyncio.run(settler(store, {"hkA": 0.002}).write_closing()) is True
    assert asyncio.run(settler(store, {"hkA": 0.5}).write_closing()) is True
    assert asyncio.run(store.read("order-gen-x", "end"))[0]["residual_debts_by_hotkey"] == {"hkA": 0.002}
    assert asyncio.run(store.write_once("order-gen-x", "end", {"other": 1})) is False


def test_a_task_that_is_not_a_contract_writes_nothing(tmp_path):
    store = DirectoryClosings(tmp_path)
    assert asyncio.run(settler(store, None).write_closing()) is False
    assert asyncio.run(store.read("order-gen-x", "end")) is None


class _FlakyStore(DirectoryClosings):
    def __init__(self, root):
        super().__init__(root)
        self.fail = True

    async def write_once(self, task_id, doc_id, document):
        if self.fail:
            raise RuntimeError("bucket down")
        return await super().write_once(task_id, doc_id, document)


def _drained_contract(h, store, debt):
    entry = _hot_entry(task_id="order-gen-x")
    h.entries = [entry]

    async def go(made=None):
        await h.set.refresh()
        await asyncio.sleep(0)
        h.set.served["job-b"].settler = made if made is not None else settler(store, debt)
        h.entries = [_hot_entry(task_id="order-gen-x", status="retired")]
        await h.set.refresh()
        h.drained["job-b"] = True
        await h.set.refresh()
        await asyncio.sleep(0)
        return h

    return go


def test_unwire_writes_the_closing_before_stopping_the_job(tmp_path):
    store = DirectoryClosings(tmp_path)
    h = _Harness([])
    asyncio.run(_drained_contract(h, store, {"hkA": 0.002})())
    assert "job-b" in h.set.finished and h.set.served == {}
    assert asyncio.run(store.read("order-gen-x", "end"))[0]["residual_debts_by_hotkey"] == {"hkA": 0.002}


def test_unwire_retries_when_the_closing_write_fails(tmp_path):
    store = _FlakyStore(tmp_path)
    h = _Harness([])

    async def go():
        await _drained_contract(h, store, {"hkA": 0.002})()
        assert "job-b" in h.set.served and h.cancelled == []
        store.fail = False
        await h.set.refresh()
        assert "job-b" in h.set.finished
        assert await store.read("order-gen-x", "end") is not None

    asyncio.run(go())


def test_no_closing_for_an_auction_order(tmp_path):
    store = DirectoryClosings(tmp_path)
    h = _Harness([])
    asyncio.run(_drained_contract(h, store, None)())
    assert "job-b" in h.set.finished
    assert asyncio.run(store.read("order-gen-x", "end")) is None


def _end_of(tmp_path, task="order-gen-x"):
    return asyncio.run(DirectoryClosings(tmp_path).read(task, "end"))


def test_the_source_of_a_contract_order_is_its_live_contracts():
    from reliquary.validator.eval_control import _contract_source

    c, _, _, _ = _two_miners()
    entry = SimpleNamespace(params={"pricing": "contract"})
    assert _contract_source(SimpleNamespace(auction=c), entry, "job")() is c
    assert _contract_source(SimpleNamespace(auction=c), SimpleNamespace(params={}), "job") is None


def test_end_document_resolves_open_exit_claims_into_notices_first(tmp_path):
    from reliquary.validator.eval_control import _contract_source

    c, clock, _, _ = _two_miners()
    _announce(c, clock)
    source = _contract_source(SimpleNamespace(auction=c), SimpleNamespace(params={"pricing": "contract"}), "job")
    assert asyncio.run(settler_with(tmp_path, source).write_closing()) is True
    claim_id = c.snapshot()["contracts"][0]["contract_id"]
    claim, _ = asyncio.run(DirectoryClosings(tmp_path).read("order-gen-x", claim_id))
    assert claim["kind"] == "claim" and claim["residual_debts_by_hotkey"]["A"] > 0
    assert _end_of(tmp_path)[0]["residual_debts_by_hotkey"] == {} and c.debt_by_hotkey() == {}


def settler_with(tmp_path, source):
    return CorpusPeriodSettler(task_id="order-gen-x", job_id="job-x", cap=0.1, records=Records(),
                               archives=Archives(), oldest_pending=lambda: None, genesis=lambda: GENESIS,
                               clock=lambda: GENESIS, contracts=source, closings=DirectoryClosings(tmp_path))


def _contract_entry():
    from reliquary.validator import corpus_periods as cp

    return SimpleNamespace(params={"pricing": "contract", "payout_rail": "collector", cp.MAX_PRICE_PARAM: 0.0000005,
                                   cp.MAX_PRICE_EMISSION_PARAM: 100.0})


def _spent_standing(clock):
    from reliquary.corpus.miner_standing import Standing

    standing = Standing(None, clock=clock)
    standing.take_free_abandon("hotkey:A", clock.now)
    return standing


def test_contracts_rebuilt_from_a_saved_state_notice_their_open_claims(tmp_path, monkeypatch):
    from reliquary.corpus.token_auction import state_path_in
    from reliquary.validator.eval_control import _contract_source

    state_dir = tmp_path / "state"
    path = state_path_in(state_dir, "job")
    c, clock, _, _ = _two_miners(held_of=None, state_path=path)
    _announce(c, clock)
    c.save(force=True)
    state = json.loads(path.read_text())
    assert state["claims"] and not state["debt"]
    for row in state["contracts"]:
        row["delivered_value"] = 1.0
    path.write_text(json.dumps(state))
    monkeypatch.setenv("RELIQUARY_AUCTION_STATE_DIR", str(state_dir))
    # The shared standing has used its free abandon, as in the tests that price the debt.
    monkeypatch.setattr("reliquary.corpus.miner_standing.shared_standing",
                        lambda: _spent_standing(clock))
    source = _contract_source(SimpleNamespace(), _contract_entry(), "job")
    assert asyncio.run(settler_with(tmp_path, source).write_closing()) is True
    claim_id = state["contracts"][0]["contract_id"]
    claim, _ = asyncio.run(DirectoryClosings(tmp_path).read("order-gen-x", claim_id))
    assert claim["residual_debts_by_hotkey"]["A"] > 0
    # Marked written in the saved state too.
    assert json.loads(path.read_text())["notices"] == []


def test_a_saved_state_with_pending_notices_is_flushed_before_the_end(tmp_path, monkeypatch):
    from reliquary.corpus.token_auction import state_path_in
    from reliquary.validator.eval_control import _contract_source

    state_dir = tmp_path / "state"
    path = state_path_in(state_dir, "job")
    c, _, _, _ = _two_miners(state_path=path)
    path.write_text(json.dumps({**c.snapshot(), "notices": [{"doc_id": "job:A:1", "hotkey": "A", "share": 0.25}]}))
    monkeypatch.setenv("RELIQUARY_AUCTION_STATE_DIR", str(state_dir))
    source = _contract_source(SimpleNamespace(), _contract_entry(), "job")
    assert asyncio.run(settler_with(tmp_path, source).write_closing()) is True
    claim, _ = asyncio.run(DirectoryClosings(tmp_path).read("order-gen-x", "job:A:1"))
    assert claim["residual_debts_by_hotkey"] == {"A": 0.25}
    assert _end_of(tmp_path) is not None


def test_no_auction_and_no_state_is_a_zero_end_document(tmp_path, monkeypatch):
    from reliquary.validator.eval_control import _contract_source

    entry = _contract_entry()
    monkeypatch.delenv("RELIQUARY_AUCTION_STATE_DIR", raising=False)
    assert _contract_source(SimpleNamespace(), entry, "job")() is None
    assert _contract_source(SimpleNamespace(auction=None), entry, "job")() is None
    monkeypatch.setenv("RELIQUARY_AUCTION_STATE_DIR", str(tmp_path / "state"))
    assert _contract_source(SimpleNamespace(), entry, "job")() is None
    assert asyncio.run(settler_with(tmp_path, _contract_source(SimpleNamespace(), entry, "job"))
                       .write_closing()) is True
    assert _end_of(tmp_path)[0]["residual_debts_by_hotkey"] == {}


def test_an_unreadable_saved_state_raises(tmp_path, monkeypatch):
    from reliquary.validator.eval_control import _contract_source

    (tmp_path / "job.json").write_text("{not json")
    monkeypatch.setenv("RELIQUARY_AUCTION_STATE_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        _contract_source(SimpleNamespace(), _contract_entry(), "job")()


def test_unwire_of_a_contract_job_with_no_auction_writes_a_zero_closing(tmp_path, monkeypatch):
    from reliquary.validator.eval_control import _contract_source

    monkeypatch.delenv("RELIQUARY_AUCTION_STATE_DIR", raising=False)
    store = DirectoryClosings(tmp_path)
    h = _Harness([])
    made = settler_with(tmp_path, _contract_source(SimpleNamespace(), _contract_entry(), "job-b"))
    asyncio.run(_drained_contract(h, store, None)(made))
    assert "job-b" in h.set.finished
    assert _end_of(tmp_path)[0]["residual_debts_by_hotkey"] == {}


def test_a_judged_apart_contract_order_writes_its_closing_from_the_control(tmp_path):
    from reliquary.validator.order_judge import JudgedSettler

    store = DirectoryClosings(tmp_path)
    h = _Harness([])
    asyncio.run(_drained_contract(h, store, None)(
        JudgedSettler(SimpleNamespace(), "job-b", task_id="order-gen-x",
                      contracts=contracts({"hkA": 0.002}), closings=store)))
    assert "job-b" in h.set.finished
    assert _end_of(tmp_path)[0]["residual_debts_by_hotkey"] == {"hkA": 0.002}
