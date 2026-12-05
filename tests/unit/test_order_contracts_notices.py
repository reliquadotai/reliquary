"""A leaver's debt is noticed when its exit claim resolves: one document per claim, apart from the end document."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from tests.unit import contract_helpers

from reliquary.corpus.order_contracts import OrderContracts
from reliquary.infrastructure.corpus_closing_store import CLOSING_SCHEMA, DirectoryClosings
from reliquary.validator.corpus_period_settlement import flush_debt_notices, write_closing_document
from tests.unit.contract_helpers import make_contracts, share
from tests.unit.test_corpus_hot_jobs import _Harness, _hot_entry
from tests.unit.test_order_contracts_exits import _announce, _resolve, _two_miners
from tests.unit.test_order_contracts_free_abandon import _setup

TASK = "order-gen-x"


def _resolved(**kw):
    """A (contracted, its free abandon spent) announced its exit and its claim resolved with a debt."""
    c, clock, standing, _ = _two_miners(**kw)
    _announce(c, clock)
    _resolve(c, clock)
    return c, clock, standing


def _source(c):
    return lambda rebuild=True: c


def test_a_resolved_claim_debt_becomes_a_pending_notice_not_in_task_balance():
    c, _, _ = _resolved()
    claim_id = c.snapshot()["contracts"][0]["contract_id"]
    assert c.debt_by_hotkey() == {}
    (notice,) = c.pending_notices()
    assert notice["doc_id"] == claim_id and notice["hotkey"] == "A" and notice["share"] > 0


def test_a_native_rail_claim_debt_stays_in_the_balance_with_no_notice():
    c, _, _ = _resolved(collector=False)
    assert c.pending_notices() == [] and c.debt_by_hotkey()["A"] > 0


def test_the_miner_view_shows_a_leavers_notice_pending_and_written(tmp_path):
    c, _, _ = _resolved()
    (notice,) = c.pending_notices()
    owed = notice["share"] * c.params.miner_alpha_per_period
    assert c.debt_alpha("A") == pytest.approx(owed) and c.view("A")["debt_alpha"] == pytest.approx(owed)
    c.notice_written(notice["doc_id"])
    assert c.pending_notices() == [] and c.debt_alpha("A") == pytest.approx(owed)
    again = contract_helpers.make_contracts()[0]
    again.restore(c.snapshot())
    assert again.debt_alpha("A") == pytest.approx(owed)


def test_a_waived_claim_writes_no_notice():
    c, clock, _ = _setup()
    _announce(c, clock, "A")
    _resolve(c, clock)
    assert c.pending_notices() == [] and c.debt_alpha("A") == 0


def test_pending_notices_survive_a_restart():
    c, _, _ = _resolved()
    pending = c.pending_notices()
    again, _, _, _ = _two_miners()
    again.restore(c.snapshot())
    assert again.pending_notices() == pending and pending


def test_pending_notices_survive_in_the_state_file(tmp_path):
    from reliquary.corpus.token_auction import state_path_in

    path = state_path_in(tmp_path, "job")
    c, _, _ = _resolved(state_path=path)
    again = make_contracts(slots=6, state_path=path)[0]
    assert again.pending_notices() == c.pending_notices() != []


def test_flush_writes_each_notice_once_and_marks_it(tmp_path):
    c, _, _ = _resolved()
    (notice,) = c.pending_notices()
    store = DirectoryClosings(tmp_path)
    assert asyncio.run(flush_debt_notices(store, _source(c), TASK, "job-x")) is True
    assert c.pending_notices() == []
    doc, _ = asyncio.run(store.read(TASK, notice["doc_id"]))
    assert doc == {"schema": CLOSING_SCHEMA, "task_id": TASK, "job_id": "job-x", "pricing": "contract",
                   "unit": "pool_share", "kind": "claim", "doc_id": notice["doc_id"],
                   "residual_debts_by_hotkey": {"A": notice["share"]}}
    writes = []

    class Counting(DirectoryClosings):
        async def write_once(self, task_id, doc_id, document):
            writes.append(doc_id)
            return await super().write_once(task_id, doc_id, document)

    assert asyncio.run(flush_debt_notices(Counting(tmp_path), _source(c), TASK, "job-x")) is True
    assert writes == []


def test_a_notice_already_written_is_marked_without_a_second_document(tmp_path):
    # Written, then the mark lost (a restart): the next flush finds the object and marks it.
    c, _, _ = _resolved()
    (notice,) = c.pending_notices()
    store = DirectoryClosings(tmp_path)
    asyncio.run(store.write_once(TASK, notice["doc_id"], {"first": True}))
    assert asyncio.run(flush_debt_notices(store, _source(c), TASK, "job-x")) is True
    assert c.pending_notices() == []
    assert asyncio.run(store.read(TASK, notice["doc_id"]))[0] == {"first": True}


class _Down(DirectoryClosings):
    def __init__(self, root):
        super().__init__(root)
        self.fail = True

    async def write_once(self, task_id, doc_id, document):
        if self.fail:
            raise RuntimeError("bucket down")
        return await super().write_once(task_id, doc_id, document)


def test_a_failed_flush_keeps_the_notice_pending(tmp_path):
    c, _, _ = _resolved()
    store = _Down(tmp_path)
    assert asyncio.run(flush_debt_notices(store, _source(c), TASK, "job-x")) is False
    assert len(c.pending_notices()) == 1
    store.fail = False
    assert asyncio.run(flush_debt_notices(store, _source(c), TASK, "job-x")) is True
    assert c.pending_notices() == []


def test_end_document_carries_only_the_remaining_balance(tmp_path):
    c, _, _ = _resolved()
    (notice,) = c.pending_notices()
    c.lease_ended("B", share(0.3), 0.5)                    # a lapse charge: stays in the task's balance
    lapse = c.debt_by_hotkey()["B"]
    assert lapse > 0 and "A" not in c.debt_by_hotkey()
    store = DirectoryClosings(tmp_path)
    assert asyncio.run(write_closing_document(store, _source(c), TASK, "job-x")) is True
    end, _ = asyncio.run(store.read(TASK, "end"))
    assert end["kind"] == "end" and end["doc_id"] == "end"
    assert end["residual_debts_by_hotkey"] == {"B": pytest.approx(lapse)}
    # The claim's debt is in its own notice, written before the end document.
    claim, _ = asyncio.run(store.read(TASK, notice["doc_id"]))
    assert claim["residual_debts_by_hotkey"] == {"A": notice["share"]}


def test_end_document_waits_for_every_notice(tmp_path):
    c, _, _ = _resolved()
    store = _Down(tmp_path)
    with pytest.raises(RuntimeError):
        asyncio.run(write_closing_document(store, _source(c), TASK, "job-x"))
    store.fail = False
    assert asyncio.run(store.read(TASK, "end")) is None
    assert asyncio.run(write_closing_document(store, _source(c), TASK, "job-x")) is True
    assert asyncio.run(store.read(TASK, "end")) is not None and c.pending_notices() == []


def test_a_claim_open_at_the_end_is_noticed_before_the_end_document(tmp_path):
    c, clock, _, _ = _two_miners()
    _announce(c, clock)
    assert c.snapshot()["claims"] and c.pending_notices() == []
    store = DirectoryClosings(tmp_path)
    asyncio.run(write_closing_document(store, _source(c), TASK, "job-x"))
    claim_id = c.snapshot()["contracts"][0]["contract_id"]
    claim, _ = asyncio.run(store.read(TASK, claim_id))
    assert claim["residual_debts_by_hotkey"]["A"] > 0
    assert "A" not in asyncio.run(store.read(TASK, "end"))[0]["residual_debts_by_hotkey"]


def test_the_periodic_flush_never_rebuilds_contracts():
    seen = []

    def source(rebuild=True):
        seen.append(rebuild)
        return None

    assert asyncio.run(flush_debt_notices(None, source, TASK, "job-x")) is True
    assert seen == [False]


def test_the_control_source_gives_the_live_contracts_only_when_not_rebuilding(tmp_path, monkeypatch):
    from reliquary.corpus.token_auction import state_path_in
    from reliquary.validator import corpus_periods as cp
    from reliquary.validator.eval_control import _contract_source

    c, _, _ = _resolved()
    entry = SimpleNamespace(params={"pricing": "contract", cp.MAX_PRICE_PARAM: 0.0000005,
                                    cp.MAX_PRICE_EMISSION_PARAM: 100.0})
    assert _contract_source(SimpleNamespace(auction=c), entry, "job")(rebuild=False) is c
    state_path_in(tmp_path, "job").write_text(json.dumps(c.snapshot()))
    monkeypatch.setenv("RELIQUARY_AUCTION_STATE_DIR", str(tmp_path))
    source = _contract_source(SimpleNamespace(), entry, "job")
    assert source(rebuild=False) is None
    rebuilt = source(rebuild=True)
    assert isinstance(rebuilt, OrderContracts) and rebuilt is not c
    assert rebuilt.pending_notices() == c.pending_notices() != []


def test_the_periodic_flush_stops_at_the_first_failed_write(tmp_path):
    c, _, _ = _resolved()
    c.restore({**c.snapshot(), "notices": [*c.pending_notices(), {"doc_id": "job:Z:9", "hotkey": "Z", "share": 0.1}]})
    assert len(c.pending_notices()) == 2
    tried = []

    class Down(DirectoryClosings):
        async def write_once(self, task_id, doc_id, document):
            tried.append(doc_id)
            raise RuntimeError("bucket down")

    assert asyncio.run(flush_debt_notices(Down(tmp_path), _source(c), TASK, "job-x")) is False
    assert len(tried) == 1 and len(c.pending_notices()) == 2


def _served(h, settler):
    async def go():
        h.entries = [_hot_entry(task_id=TASK)]
        await h.set.refresh()
        await asyncio.sleep(0)
        h.set.served["job-b"].settler = settler
        await h.set.refresh()

    asyncio.run(go())


def test_split_judged_order_flushes_notices_from_the_control(tmp_path):
    from reliquary.validator.order_judge import JudgedSettler

    c, _, _ = _resolved()
    (notice,) = c.pending_notices()
    store = DirectoryClosings(tmp_path)
    h = _Harness([])
    _served(h, JudgedSettler(SimpleNamespace(), "job-b", task_id=TASK, contracts=_source(c), closings=store))
    assert "job-b" in h.set.served and c.pending_notices() == []
    assert asyncio.run(store.read(TASK, notice["doc_id"]))[0]["residual_debts_by_hotkey"] == {"A": notice["share"]}
    assert asyncio.run(store.read(TASK, "end")) is None


def test_a_failing_flush_never_stops_the_refresh(tmp_path):
    from reliquary.validator.order_judge import JudgedSettler

    c, _, _ = _resolved()
    store = _Down(tmp_path)
    h = _Harness([])
    _served(h, JudgedSettler(SimpleNamespace(), "job-b", task_id=TASK, contracts=_source(c), closings=store))
    assert "job-b" in h.set.served and len(c.pending_notices()) == 1
    store.fail = False
    asyncio.run(h.set.refresh())
    assert c.pending_notices() == []


def test_an_rl_claim_debt_stays_in_the_task_balance():
    # RL contracts take a leaver's debt from its later pay on the environment: no notice.
    c, clock, _ = _setup(kind="rl")
    _announce(c, clock, "A")
    _resolve(c, clock)
    assert c.pending_notices() == [] and c.debt_alpha("A") > 0
