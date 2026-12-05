"""The closing document of an ended contract task: its residual debts, written once."""

from __future__ import annotations

import asyncio
import json
import os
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


def test_closing_lists_residual_debts_by_hotkey_in_pool_share(tmp_path):
    store = DirectoryClosings(tmp_path)
    assert asyncio.run(settler(store, lambda: {"hkA": 0.002}).write_closing()) is True
    doc, closed_at = asyncio.run(store.read("order-gen-x"))
    assert doc == {"schema": CLOSING_SCHEMA, "task_id": "order-gen-x", "job_id": "job-x", "pricing": "contract",
                   "unit": "pool_share", "residual_debts_by_hotkey": {"hkA": 0.002}}
    assert closed_at == pytest.approx(os.stat(tmp_path / "closings" / "order-gen-x.json").st_mtime)


def test_closing_with_no_debt_is_an_empty_mapping(tmp_path):
    store = DirectoryClosings(tmp_path)
    assert asyncio.run(settler(store, lambda: {}).write_closing()) is True
    assert asyncio.run(store.read("order-gen-x"))[0]["residual_debts_by_hotkey"] == {}


def test_closing_is_written_once(tmp_path):
    store = DirectoryClosings(tmp_path)
    assert asyncio.run(settler(store, lambda: {"hkA": 0.002}).write_closing()) is True
    assert asyncio.run(settler(store, lambda: {"hkA": 0.5}).write_closing()) is True
    assert asyncio.run(store.read("order-gen-x"))[0]["residual_debts_by_hotkey"] == {"hkA": 0.002}
    assert asyncio.run(store.write_once("order-gen-x", {"other": 1})) is False


def test_a_task_that_is_not_a_contract_writes_nothing(tmp_path):
    store = DirectoryClosings(tmp_path)
    assert asyncio.run(settler(store, None).write_closing()) is False
    assert asyncio.run(store.read("order-gen-x")) is None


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

    async def go():
        await h.set.refresh()
        await asyncio.sleep(0)
        h.set.served["job-b"].settler = settler(store, residual)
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
    assert asyncio.run(store.read("order-gen-x"))[0]["residual_debts_by_hotkey"] == {"hkA": 0.002}


def test_unwire_retries_when_the_closing_write_fails(tmp_path):
    store = _FlakyStore(tmp_path)
    h = _Harness([])

    async def go():
        await _drained_contract(h, store, lambda: {"hkA": 0.002})()
        assert "job-b" in h.set.served and h.cancelled == []
        store.fail = False
        await h.set.refresh()
        assert "job-b" in h.set.finished
        assert await store.read("order-gen-x") is not None

    asyncio.run(go())


def test_no_closing_for_an_auction_order(tmp_path):
    store = DirectoryClosings(tmp_path)
    h = _Harness([])
    asyncio.run(_drained_contract(h, store, None)())
    assert "job-b" in h.set.finished
    assert asyncio.run(store.read("order-gen-x")) is None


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


def test_residual_without_an_in_process_auction_reads_the_saved_state(tmp_path, monkeypatch):
    from reliquary.corpus.order_contracts import residual_from_file
    from reliquary.validator.eval_control import _contract_residual

    path = tmp_path / "job.json"
    path.write_text(json.dumps({"debt": {"hkA": 0.25, "hkB": 0.0}}))
    assert residual_from_file(path) == {"hkA": 0.25}
    assert residual_from_file(tmp_path / "none.json") is None
    monkeypatch.setenv("RELIQUARY_AUCTION_STATE_DIR", str(tmp_path))
    entry = SimpleNamespace(params={"pricing": "contract"})
    assert _contract_residual(SimpleNamespace(), entry, "job")() == {"hkA": 0.25}
