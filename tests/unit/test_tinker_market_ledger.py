import argparse
import asyncio
import json

import pytest

from reliquary.infrastructure import corpus_record_store
from reliquary.infrastructure.corpus_job_store import CorpusStoreConflict
from reliquary.tinker_market.__main__ import settle_cap, unmute_logs  # noqa: E402
from reliquary.tinker_market.ledger import LedgerConfig, TinkerLedger, store_id
from reliquary.tinker_market.task import build_tinker_task_entry, tinker_task
from reliquary.validator import corpus_periods as cp

T0 = cp.PERIOD_EPOCH + 1000 * cp.PERIOD_SECONDS + 10.0
PRICE = 1e-6


def _auth(token):
    async def auth(given):
        return given == token

    return auth


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


class Records:
    """The job's record store, in memory: verdicts (create-only), settlement and miners (compare-and-swap)."""

    def __init__(self):
        self.verdicts, self.docs, self.etags = {}, {}, {}

    async def write_verdict(self, job_id, sid, verdict):
        corpus_record_store._key(job_id, "verdicts", sid)        # the real store's id rules (2026-12-11)
        return self.verdicts.setdefault(sid, json.loads(json.dumps(verdict))) == verdict

    async def read_verdict(self, job_id, sid):
        return self.verdicts.get(sid)

    async def list_verdict_ids(self, job_id):
        return sorted(self.verdicts)

    async def _read(self, name):
        return json.loads(json.dumps(self.docs.get(name, {}))), self.etags.get(name)

    async def _write(self, name, state, etag):
        if etag != self.etags.get(name):
            raise CorpusStoreConflict(name)
        self.docs[name] = json.loads(json.dumps(state))
        self.etags[name] = f"e{len(self.etags)}-{len(json.dumps(state))}"
        return self.etags[name]

    async def read_settlement(self, job_id):
        return await self._read("settlement")

    async def write_settlement(self, job_id, state, etag):
        return await self._write("settlement", state, etag)

    async def read_miners(self, job_id):
        return await self._read("miners")

    async def write_miners(self, job_id, state, etag):
        return await self._write("miners", state, etag)


class Archives:
    def __init__(self):
        self.docs = {}

    async def list(self, task_id):
        return [(w, e) for (t, w, e) in self.docs if t == task_id]

    async def read(self, task_id, work, entry):
        return self.docs.get((task_id, work, entry))

    async def write(self, task_id, work, entry, doc):
        self.docs[(task_id, work, entry)] = doc


def _verdict(job, index, miner="5Claimed", admitted=True, paid=True):
    return {"sample_id": f"{job}-{index}", "meta": {"miner": miner, "job_id": job, "index": index}, "tokens": 9,
            "admitted": admitted, "paid": paid}


def test_a_sample_is_paid_once_to_the_miner_that_delivered_it(tmp_path):
    ledger = TinkerLedger(tmp_path / "l.sqlite3", clock=Clock())
    ledger.deliver("j1", "5Real", [100, 40])
    counts, struck = ledger.intake([_verdict("j1", 0), _verdict("j1", 0), _verdict("j1", 1, paid=False),
                                    _verdict("nope", 0)])
    assert counts == {"paid": 1, "unpaid": 1, "refused": 0, "ignored": 2} and struck == []
    records = Records()
    assert asyncio.run(ledger.flush(records, "job")) == 1 and ledger.oldest_unwritten() is None
    [doc] = records.verdicts.values()
    assert doc == {"hotkey": "5Real", "passed": True, "token_count": 100, "samples": 1, "received_at": T0,
                   "source": "tinker"}, "the delivered count, credited to the deliverer, never the one a verdict names"


def test_mostly_refused_samples_strike_once_per_window(tmp_path):
    ledger = TinkerLedger(tmp_path / "l.sqlite3", LedgerConfig(strike_min=10), clock=Clock())
    for i in range(30):
        ledger.deliver(f"j{i}", "5Cheat", [50])
    _, struck = ledger.intake([_verdict(f"j{i}", 0, admitted=i == 0) for i in range(10)])
    assert struck == ["5Cheat"]
    _, struck = ledger.intake([_verdict(f"j{i}", 0, admitted=False) for i in range(10, 19)])
    assert struck == [], "a new strike needs a new window of verdicts"
    _, struck = ledger.intake([_verdict("j19", 0, admitted=False)])
    assert struck == ["5Cheat"]


def test_honest_refusals_never_strike(tmp_path):
    ledger = TinkerLedger(tmp_path / "l.sqlite3", clock=Clock())
    for i in range(200):
        ledger.deliver(f"j{i}", "5Honest", [10])
    _, struck = ledger.intake([_verdict(f"j{i}", 0, admitted=i % 25 != 0) for i in range(200)])   # 4 % refused
    assert struck == []


def _args(tmp_path):
    return argparse.Namespace(vocab_size=1000, lease_s=60.0, state_dir=str(tmp_path), task_id="tinker:qwen3-8b",
                              verdicts="", validator_hotkey="5V", no_verify=True)


class Registered:
    async def reason(self, hotkey):
        return None if hotkey.startswith("5") else "not_registered"

    async def refresh(self):
        return True

    async def refresh_forever(self):
        await asyncio.Event().wait()


def test_the_spend_summary_is_final_by_the_hosted_rule():
    from types import SimpleNamespace

    from reliquary.admin.training import training_spend
    from reliquary.tinker_market.spend import tinker_spend_summary

    work = cp.period_of(T0)
    stopped = T0 + 100
    after = cp.period_end(work) + 600
    summary = tinker_spend_summary(task_id="order-tinker-t", max_price=PRICE, emission=2.0,
                                   state={"period_paid": {str(work): 3 * PRICE}, "period_tokens": {str(work): 3}},
                                   open_periods={}, stopped_at=stopped, settled_through=work, settle_margin_s=420.0,
                                   pending={"open_jobs": 0, "unwritten": 0}, now=after)
    entry = SimpleNamespace(status="retired", params={"training_order": {"usd_per_alpha": 5.0}})
    answer = training_spend(entry, summary, retired_time=stopped)
    assert answer["final"] is True and answer["usd_per_alpha"] == 5.0
    assert summary["periods"][0]["paid_alpha"] == pytest.approx(6 * PRICE)
    busy = {**summary, "pending": {"open_jobs": 1, "unwritten": 0}}
    assert training_spend(entry, busy, retired_time=stopped)["final"] is False


@pytest.mark.parametrize("saves, final", [("running", False), ("pending", False), ("done", True), ("none", True)])
def test_the_bill_waits_for_the_final_save_window(saves, final):
    """A stop near a period boundary can settle the bill inside the final-save window: the supervisor must not
    end the market (and the pod's saves) before the window settles."""
    from types import SimpleNamespace

    from reliquary.admin.training import training_spend
    from reliquary.tinker_market.spend import tinker_spend_summary

    work = cp.period_of(T0)
    stopped = T0 + 100
    summary = tinker_spend_summary(task_id="order-tinker-t", max_price=PRICE, emission=2.0,
                                   state={"period_paid": {str(work): 3 * PRICE}, "period_tokens": {str(work): 3}},
                                   open_periods={}, stopped_at=stopped, settled_through=work, settle_margin_s=420.0,
                                   pending={"open_jobs": 0, "unwritten": 0}, now=cp.period_end(work) + 600,
                                   final_saves=saves)
    assert ("final_saves" in summary["pending"]) is not final
    entry = SimpleNamespace(status="retired", params={"training_order": {"usd_per_alpha": 5.0}})
    assert training_spend(entry, summary, retired_time=stopped)["final"] is final

def test_an_outbox_of_the_first_release_reaches_the_store_under_hex_ids(tmp_path):
    """2026-12-11: ``tinker-<ms>-<hex>`` ids were refused by the store, every flush failed and nothing was paid."""
    ledger = TinkerLedger(tmp_path / "l.sqlite3", clock=Clock())
    ledger.deliver("j1", "5Real", [100])
    ledger.intake([_verdict("j1", 0)])
    with ledger.lock:
        ledger.db.execute("UPDATE outbox SET submission_id='tinker-1796992641070-0123456789ab'")
    records, seen = Records(), []
    assert asyncio.run(ledger.flush(records, "order-tinker-x", lambda sid, doc: seen.append(sid))) == 1
    legacy = store_id("tinker-1796992641070-0123456789ab")
    assert list(records.verdicts) == seen == [legacy] and len(legacy) == 64 and store_id(legacy) == legacy
    ledger.deliver("j2", "5Real", [7])
    ledger.intake([_verdict("j2", 0)])
    asyncio.run(ledger.flush(records, "order-tinker-x"))
    assert len(records.verdicts) == 2 and all(store_id(sid) == sid for sid in records.verdicts)


def test_a_retired_order_settles_its_late_periods_at_the_cap_it_ran_under():
    from dataclasses import replace

    task = tinker_task(build_tinker_task_entry(task_id="order-tinker-t", job_id="order-tinker-t", model_id="Q",
                                               model_revision="m", cap=0.0,
                                               overrides=cp.price_params(1.0, 1.0, 0) | {cp.TAIL_CAP_PARAM: 0.14}))
    assert settle_cap(task) == 0.0, "running: the cap of now"
    assert settle_cap(replace(task, active=False)) == pytest.approx(0.14), "retired (cap 0): its tail cap"
    assert settle_cap(replace(task, active=False, params={})) == 0.0


def test_market_errors_survive_bittensor_muting_every_logger(caplog):
    import logging

    logger = logging.getLogger("reliquary.tinker_market.probe")
    logger.setLevel(logging.CRITICAL)                       # what bittensor's enable_default does on load
    unmute_logs()
    with caplog.at_level(logging.INFO):
        logger.error("upkeep failed")
    assert "upkeep failed" in caplog.text


# ---- LoRA market phase 1: pay at the offer, in work units, per order ------------------------------------------

def test_dropped_but_admitted_sample_is_paid(tmp_path):
    ledger = TinkerLedger(tmp_path / "l.sqlite3", clock=Clock())
    ledger.deliver("j1", "5Real", [100], units=[150.0], order_id="o1", price=2e-9)
    counts, _ = ledger.intake([_verdict("j1", 0, paid=False)], pay_admitted=True)
    assert counts["paid"] == 1


def test_refused_sample_unpaid_even_with_pay_admitted(tmp_path):
    ledger = TinkerLedger(tmp_path / "l.sqlite3", clock=Clock())
    ledger.deliver("j1", "5Real", [100], units=[150.0], order_id="o1", price=2e-9)
    counts, _ = ledger.intake([_verdict("j1", 0, admitted=False)], pay_admitted=True)
    assert counts["paid"] == 0 and counts["refused"] == 1


def test_paid_doc_counts_units_not_tokens(tmp_path):
    ledger = TinkerLedger(tmp_path / "l.sqlite3", clock=Clock())
    ledger.deliver("j1", "5Real", [100, 40], units=[176.0, 40.0], order_id="o1", price=2e-9)
    ledger.intake([_verdict("j1", 0), _verdict("j1", 1)], pay_admitted=True, debit=lambda hk, v: 0.0)
    records = Records()
    asyncio.run(ledger.flush(records, "job", job_of=lambda order: f"job-{order}"))
    [doc] = records.verdicts.values()
    assert doc["token_count"] == 216 and doc["lease_price"] == 2e-9 and doc["samples"] == 2


def test_docs_split_per_order_price_and_flushed_to_each_job(tmp_path):
    ledger = TinkerLedger(tmp_path / "l.sqlite3", clock=Clock())
    ledger.deliver("j1", "5Real", [10], units=[10.0], order_id="o1", price=2e-9)
    ledger.deliver("j2", "5Real", [10], units=[10.0], order_id="o2", price=2e-9)
    ledger.deliver("j3", "5Real", [10], units=[10.0], order_id="o2", price=3e-9)
    ledger.intake([_verdict("j1", 0), _verdict("j2", 0), _verdict("j3", 0)], pay_admitted=True,
                  debit=lambda hk, v: 0.0)
    jobs = []

    class Rec(Records):
        async def write_verdict(self, job_id, sid, doc):
            jobs.append((job_id, doc["lease_price"]))

    asyncio.run(ledger.flush(Rec(), "job", job_of=lambda order: f"job-{order}"))
    assert sorted(jobs) == [("job-o1", 2e-9), ("job-o2", 2e-9), ("job-o2", 3e-9)]


def test_flush_only_order_leaves_the_others(tmp_path):
    ledger = TinkerLedger(tmp_path / "l.sqlite3", clock=Clock())
    ledger.deliver("j1", "5Real", [10], order_id="o1")
    ledger.deliver("j2", "5Real", [10], order_id="o2")
    ledger.intake([_verdict("j1", 0), _verdict("j2", 0)])
    records = Records()
    assert asyncio.run(ledger.flush(records, "job-o1", only_order="o1")) == 1
    assert ledger.unwritten() == 1


def test_oldest_unwritten_per_order(tmp_path):
    clock = Clock()
    ledger = TinkerLedger(tmp_path / "l.sqlite3", clock=clock)
    ledger.deliver("j1", "5Real", [10], order_id="o1")
    ledger.intake([_verdict("j1", 0)])
    assert ledger.oldest_unwritten(order_id="o2") is None and ledger.oldest_unwritten(order_id="o1") is not None


def test_unwritten_per_order(tmp_path):
    ledger = TinkerLedger(tmp_path / "l.sqlite3", clock=Clock())
    ledger.deliver("j1", "5Real", [10], order_id="o1")
    ledger.intake([_verdict("j1", 0)])
    assert ledger.unwritten("o2") == 0 and ledger.unwritten("o1") == ledger.unwritten() == 1


def test_strike_check_seeks_the_last_verdicts(tmp_path):
    """The strike check reads its window, not a miner's whole history (one check per verdict)."""
    ledger = TinkerLedger(tmp_path / "l.sqlite3")
    plan = " ".join(str(r[-1]) for r in ledger.db.execute(
        "EXPLAIN QUERY PLAN SELECT rowid, admitted FROM verdicts WHERE miner=? AND rowid>? "
        "ORDER BY rowid DESC LIMIT ?", ("m", -1, 50)))
    assert "TEMP B-TREE" not in plan and "rowid>?" in plan


def test_written_documents_leave_the_outbox_together_and_a_failed_one_stays(tmp_path):
    """One transaction per document waited for the disk each time, a burst's thousands with the market's loop held."""
    ledger = TinkerLedger(tmp_path / "ledger.sqlite3", clock=Clock())
    ledger.deliver("j", "5A", [1] * 100)
    sids = [f"{k:064x}" for k in range(100)]
    ledger.intake([{"meta": {"job_id": "j", "index": k}, "admitted": True, "paid": True, "submission_id": sid,
                    "doc": {}} for k, sid in enumerate(sids)])

    class Failing(Records):
        broken, writes = {sids[7]}, 0

        async def write_verdict(self, job_id, sid, verdict):
            self.writes += 1
            await asyncio.sleep(0)
            if sid in self.broken:
                raise OSError("bucket")
            return await super().write_verdict(job_id, sid, verdict)

    records, seen, commits = Failing(), [], []
    ledger.db.set_trace_callback(lambda q: commits.append(q) if q == "COMMIT" else None)

    async def two():
        return await asyncio.gather(*(ledger.flush(records, "job", lambda sid, doc: seen.append(sid)) for _ in "ab"),
                                    return_exceptions=True)

    got = asyncio.run(two())
    assert records.writes == 100 and len(seen) == 99, "two flushes at once write a document once"
    assert sorted(map(type, got), key=str) == [OSError, int] and len(commits) <= 5
    assert ledger.unwritten() == 1
    records.broken = set()
    assert asyncio.run(ledger.flush(records, "job")) == 1 and ledger.unwritten() == 0


def test_the_upkeeps_reads_of_the_ledger_use_an_index(tmp_path):
    ledger = TinkerLedger(tmp_path / "ledger.sqlite3", clock=Clock())
    for query in ("DELETE FROM deliveries WHERE at<1", "DELETE FROM verdicts WHERE at<1",
                  "SELECT COUNT(*) FROM deliveries WHERE order_id='o' AND at>=1"):
        plan = " ".join(row[3] for row in ledger.db.execute("EXPLAIN QUERY PLAN " + query))
        assert "SEARCH" in plan and "SCAN" not in plan, (query, plan)
