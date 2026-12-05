"""The closing document of an ended contract task: its residual debts, written once."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from reliquary.infrastructure.corpus_closing_store import (
    CLOSING_SCHEMA, CLOSINGS_PREFIX, DirectoryClosings, closing_key,
)
from reliquary.validator.corpus_period_settlement import CorpusPeriodSettler
from tests.unit.test_corpus_hot_jobs import _Harness, _hot_entry
from tests.unit.test_corpus_period_settlement import GENESIS, Archives, Records
from tests.unit.test_order_contracts_exits import _debt, _announce, _two_miners


def settler(closings, residual, task="order-gen-x"):
    return CorpusPeriodSettler(task_id=task, job_id="job-x", cap=0.1, records=Records(), archives=Archives(),
                               oldest_pending=lambda: None, genesis=lambda: GENESIS, clock=lambda: GENESIS,
                               residual=residual, closings=closings)


def test_closing_key_is_under_its_own_prefix():
    assert closing_key("order-gen-x") == f"{CLOSINGS_PREFIX}order-gen-x.json"
    assert CLOSINGS_PREFIX != "reliquary/corpus-periods/"
    assert not closing_key("order-gen-x").startswith("reliquary/corpus-periods/")


def _read(store, task="order-gen-x"):
    """The closing the store holds for ``task``, or None."""
    return json.loads(store._path(task).read_text()) if task in store.listed() else None


def test_closing_lists_residual_debts_by_hotkey_in_pool_share(tmp_path):
    store = DirectoryClosings(tmp_path)
    before = time.time()
    assert asyncio.run(settler(store, lambda: {"hkA": 0.002}).write_closing()) is True
    doc = _read(store)
    closed_at = doc.pop("closed_at")
    assert doc == {"schema": CLOSING_SCHEMA, "task_id": "order-gen-x", "job_id": "job-x", "pricing": "contract",
                   "unit": "pool_share", "residual_debts_by_hotkey": {"hkA": 0.002}}
    # When it was written, kept in the document for a copy outside the bucket, whose files' times prove nothing.
    assert isinstance(closed_at, float) and before <= closed_at <= time.time()


def test_closing_with_no_debt_is_an_empty_mapping(tmp_path):
    store = DirectoryClosings(tmp_path)
    assert asyncio.run(settler(store, lambda: {}).write_closing()) is True
    assert _read(store)["residual_debts_by_hotkey"] == {}


def test_closing_is_written_once(tmp_path):
    store = DirectoryClosings(tmp_path)
    assert asyncio.run(settler(store, lambda: {"hkA": 0.002}).write_closing()) is True
    assert asyncio.run(settler(store, lambda: {"hkA": 0.5}).write_closing()) is True
    assert _read(store)["residual_debts_by_hotkey"] == {"hkA": 0.002}
    assert asyncio.run(store.write_once("order-gen-x", {"other": 1})) is False


def test_a_task_that_is_not_a_contract_writes_nothing(tmp_path):
    store = DirectoryClosings(tmp_path)
    assert asyncio.run(settler(store, None).write_closing()) is False
    assert _read(store) is None


class _FlakyStore(DirectoryClosings):
    def __init__(self, root):
        super().__init__(root)
        self.fail = True

    async def write_once(self, task_id, document):
        if self.fail:
            raise RuntimeError("bucket down")
        return await super().write_once(task_id, document)


def _drained_contract(h, store, residual):
    entry = _hot_entry(task_id="order-gen-x")
    h.entries = [entry]

    async def go(made=None):
        await h.set.refresh()
        await asyncio.sleep(0)
        h.set.served["job-b"].settler = made if made is not None else settler(store, residual)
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
    asyncio.run(_drained_contract(h, store, lambda: {"hkA": 0.002})())
    assert "job-b" in h.set.finished and h.set.served == {}
    assert _read(store)["residual_debts_by_hotkey"] == {"hkA": 0.002}


def test_unwire_retries_when_the_closing_write_fails(tmp_path):
    store = _FlakyStore(tmp_path)
    h = _Harness([])

    async def go():
        await _drained_contract(h, store, lambda: {"hkA": 0.002})()
        assert "job-b" in h.set.served and h.cancelled == []
        store.fail = False
        await h.set.refresh()
        assert "job-b" in h.set.finished
        assert _read(store) is not None

    asyncio.run(go())


def test_no_closing_for_an_auction_order(tmp_path):
    store = DirectoryClosings(tmp_path)
    h = _Harness([])
    asyncio.run(_drained_contract(h, store, None)())
    assert "job-b" in h.set.finished
    assert _read(store) is None


def test_residual_resolves_open_exit_claims_first():
    from reliquary.validator.eval_control import _contract_residual

    c, clock, _, _ = _two_miners()
    _announce(c, clock)
    entry = SimpleNamespace(params={"pricing": "contract"})
    residual = _contract_residual(SimpleNamespace(auction=c), entry, "job")
    got = residual()
    assert got["A"] > 0 and got["A"] == pytest.approx(c.debt_by_hotkey()["A"])
    assert _debt(c, "A") > 0
    assert _contract_residual(SimpleNamespace(auction=c), SimpleNamespace(params={}), "job") is None


def _contract_entry():
    from reliquary.validator import corpus_periods as cp

    return SimpleNamespace(params={"pricing": "contract", cp.MAX_PRICE_PARAM: 0.0000005,
                                   cp.MAX_PRICE_EMISSION_PARAM: 100.0})


def _spent_standing(clock):
    from reliquary.corpus.miner_standing import Standing

    standing = Standing(None, clock=clock)
    standing.take_free_abandon("hotkey:A", clock.now)
    return standing


def test_residual_from_a_saved_state_resolves_its_open_claims(tmp_path, monkeypatch):
    from reliquary.corpus.token_auction import state_path_in
    from reliquary.validator.eval_control import _contract_residual

    path = state_path_in(tmp_path, "job")
    c, clock, _, _ = _two_miners(held_of=None, state_path=path)
    _announce(c, clock)
    c.save(force=True)
    state = json.loads(path.read_text())
    assert state["claims"] and not state["debt"]
    for row in state["contracts"]:
        row["delivered_value"] = 1.0
    path.write_text(json.dumps(state))
    monkeypatch.setenv("RELIQUARY_AUCTION_STATE_DIR", str(tmp_path))
    # The shared standing has used its free abandon, as in the tests that price the debt.
    monkeypatch.setattr("reliquary.corpus.miner_standing.shared_standing",
                        lambda: _spent_standing(clock))
    got = _contract_residual(SimpleNamespace(), _contract_entry(), "job")()
    assert got.get("A", 0) > 0


def test_residual_with_no_auction_and_no_state_is_zero(tmp_path, monkeypatch):
    from reliquary.validator.eval_control import _contract_residual

    entry = _contract_entry()
    monkeypatch.delenv("RELIQUARY_AUCTION_STATE_DIR", raising=False)
    assert _contract_residual(SimpleNamespace(), entry, "job")() == {}
    assert _contract_residual(SimpleNamespace(auction=None), entry, "job")() == {}
    monkeypatch.setenv("RELIQUARY_AUCTION_STATE_DIR", str(tmp_path))
    assert _contract_residual(SimpleNamespace(), entry, "job")() == {}


def test_residual_with_an_unreadable_state_raises(tmp_path, monkeypatch):
    from reliquary.validator.eval_control import _contract_residual

    (tmp_path / "job.json").write_text("{not json")
    monkeypatch.setenv("RELIQUARY_AUCTION_STATE_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        _contract_residual(SimpleNamespace(), _contract_entry(), "job")()


def test_unwire_of_a_contract_job_with_no_auction_writes_a_zero_closing(tmp_path, monkeypatch):
    from reliquary.validator.eval_control import _contract_residual

    monkeypatch.delenv("RELIQUARY_AUCTION_STATE_DIR", raising=False)
    store = DirectoryClosings(tmp_path)
    h = _Harness([])
    residual = _contract_residual(SimpleNamespace(), _contract_entry(), "job-b")
    asyncio.run(_drained_contract(h, store, residual)())
    assert "job-b" in h.set.finished
    assert _read(store)["residual_debts_by_hotkey"] == {}


def test_a_judged_apart_contract_order_writes_its_closing_from_the_control(tmp_path):
    from reliquary.validator.order_judge import JudgedSettler

    store = DirectoryClosings(tmp_path)
    h = _Harness([])
    asyncio.run(_drained_contract(h, store, None)(
        JudgedSettler(SimpleNamespace(), "job-b", task_id="order-gen-x",
                              residual=lambda: {"hkA": 0.002}, closings=store)))
    assert "job-b" in h.set.finished
    assert _read(store)["residual_debts_by_hotkey"] == {"hkA": 0.002}
