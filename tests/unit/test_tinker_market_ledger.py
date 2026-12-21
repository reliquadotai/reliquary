import argparse
import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from reliquary.infrastructure import corpus_record_store
from reliquary.infrastructure.corpus_job_store import CorpusStoreConflict
from reliquary.tinker_market.__main__ import Pay, build_market, settle_cap, unmute_logs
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


def test_the_market_pays_through_the_corpus_settler_and_bans_through_the_miners_document(tmp_path, monkeypatch):
    clock = Clock()
    records, archives = Records(), Archives()
    ledger = TinkerLedger(tmp_path / "l.sqlite3", LedgerConfig(strike_min=2), clock=clock)
    task = tinker_task(build_tinker_task_entry(
        task_id="order-tinker-qwen3-8b", job_id="order-tinker-qwen3-8b", model_id="Qwen/Qwen3-8B",
        model_revision="main", cap=0.05, overrides=cp.price_params(PRICE * 1e6 * 1.0, 1.0, 0)
        | {"pricing": "auction"}, audit_params={"audit_ban_after_failures": 3}))
    pay = Pay(task, records=records, archives=archives, oldest_pending=ledger.oldest_unwritten, clock=clock)
    app = build_market(_args(tmp_path), gateway_auth=_auth("t"), pay=pay, registered=Registered(), ledger=ledger)
    gw = {"Authorization": "Bearer t"}
    at = int(time.time())

    def deliver(client, job_id, miner, tokens):
        client.post("/rl/trainer/tinker/jobs", headers=gw, json={
            "job_id": job_id, "prompt_tokens": [1, 2], "num_samples": 1, "max_tokens": 8, "temperature": 1.0,
            "adapter": None, "nonce": "ab" * 16})
        [job] = client.post("/rl/tinker/lease", json={"at": at, "max_jobs": 1, "miner_hotkey": miner}).json()["jobs"]
        reply = client.post("/rl/tinker/submit", json={"miner_hotkey": miner, "at": at, "job_id": job_id, "sequences": [
            {"tokens": list(range(tokens)), "logprobs": [-1.0] * tokens, "stop_reason": "length"}]})
        assert reply.json() == {"ok": True}

    with TestClient(app) as client:
        refused = client.post("/rl/tinker/lease", json={"at": at, "max_jobs": 1, "miner_hotkey": "Xunregistered"})
        assert refused.status_code == 403 and "not_registered" in refused.json()["error"]
        deliver(client, "j1", "5Miner", 3)
        reply = client.post("/rl/trainer/tinker/verdicts", headers=gw, json={"verdicts": [_verdict("j1", 0)]}).json()
        assert reply["paid"] == 1
        view = client.get("/rl/auction").json()
        assert (view["kind"], view["open"], view["model"]["id"]) == ("tinker", True, "Qwen/Qwen3-8B")
        assert view["price_alpha_per_mtoken"] == pytest.approx(1.0), "1e-6 per token at 1 alpha per period"

        asyncio.run(ledger.flush(records, task.job_id, pay.settler.observe))
        clock.t += cp.PERIOD_SECONDS + 600
        assert asyncio.run(pay.settler.settle_once()) == cp.period_of(T0)
        [doc] = archives.docs.values()
        assert doc["rewards_by_hotkey"] == {"5Miner": pytest.approx(3 * PRICE)}, "min(cap, price x tokens)"
        summary = asyncio.run(app.state.spend_summary(clock.t))
        [period] = summary["periods"]
        assert period["settled"] and period["paid_alpha"] == pytest.approx(3 * PRICE)   # emission 1 alpha/period
        assert period["buckets"] == {"tinker": [[pytest.approx(PRICE), 3.0]]} and not summary["stopped"]

        # a cheat: its samples refused, three strikes (audit_policy's ban_after_failures) and it is banned
        for k in range(3):
            for i in range(2):
                deliver(client, f"c{k}{i}", "5Cheat", 4)
            client.post("/rl/trainer/tinker/verdicts", headers=gw,
                        json={"verdicts": [_verdict(f"c{k}{i}", 0, admitted=False) for i in range(2)]})
        banned = client.post("/rl/tinker/lease", json={"at": at, "max_jobs": 1, "miner_hotkey": "5Cheat"})
        assert banned.status_code == 403 and "banned" in banned.json()["error"]


def test_a_retired_order_stops_admitting_and_its_spend_says_when(tmp_path):
    from dataclasses import replace

    clock = Clock()
    ledger = TinkerLedger(tmp_path / "l.sqlite3", clock=clock)
    task = tinker_task(build_tinker_task_entry(task_id="order-tinker-t", job_id="order-tinker-t", model_id="Q",
                                               model_revision="m", cap=0.05,
                                               overrides=cp.price_params(1.0, 1.0, 0) | {"pricing": "auction"}))
    pay = Pay(task, records=Records(), archives=Archives(), oldest_pending=ledger.oldest_unwritten, clock=clock)
    app = build_market(_args(tmp_path), gateway_auth=_auth("t"), pay=pay, registered=Registered(), ledger=ledger)
    lease = {"at": int(time.time()), "max_jobs": 1, "miner_hotkey": "5Miner"}
    with TestClient(app) as client:
        assert client.post("/rl/tinker/lease", json=lease).status_code == 200
        pay.update(replace(task, active=False))
        closed = client.post("/rl/tinker/lease", json=lease)
        assert closed.status_code == 403 and "order closed" in closed.json()["error"]
        assert client.get("/rl/auction").json()["open"] is False, "the list no longer sends miners here"
        assert ledger.stopped_at() == T0
        assert asyncio.run(app.state.spend_summary(clock.t))["stopped_at"] == T0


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


def test_a_lab_market_announces_its_base_model(tmp_path):
    args = _args(tmp_path)
    args.lab_model, args.lab_revision = "Qwen/Qwen3-8B", "r1"
    app = build_market(args, gateway_auth=_auth("t"))
    with TestClient(app) as client:
        assert client.get("/rl/auction").json()["model"] == {"id": "Qwen/Qwen3-8B", "revision": "r1"}
        config = client.get("/rl/trainer/tinker/config", headers={"Authorization": "Bearer t"}).json()
        assert (config["model_id"], config["model_revision"]) == ("Qwen/Qwen3-8B", "r1")


def _stoppable_market(tmp_path, clock, checkpoints=None):
    ledger = TinkerLedger(tmp_path / "l.sqlite3", clock=clock)
    overrides = cp.price_params(1.0, 1.0, 0) | {"pricing": "auction"}
    task = tinker_task(build_tinker_task_entry(task_id="order-tinker-t", job_id="order-tinker-t", model_id="Q",
                                               model_revision="m", cap=0.05, overrides=overrides))
    pay = Pay(task, records=Records(), archives=Archives(), oldest_pending=ledger.oldest_unwritten, clock=clock)
    return build_market(_args(tmp_path), gateway_auth=_auth("t"), pay=pay, registered=Registered(), ledger=ledger,
                        checkpoints=checkpoints), pay, ledger


def test_config_says_stopped_after_the_deadline(tmp_path):
    from dataclasses import replace

    clock = Clock()
    app, pay, _ = _stoppable_market(tmp_path, clock)
    gw = {"Authorization": "Bearer t"}
    with TestClient(app) as client:
        before = client.get("/rl/trainer/tinker/config", headers=gw).json()
        assert before["stopped"] is False and before["stop_reason"] is None
        pay.update(replace(pay.task, admitting=False))          # a pause is not a stop
        paused = client.get("/rl/trainer/tinker/config", headers=gw).json()
        assert paused["stopped"] is False and client.get("/rl/auction").json()["open"] is False
        pay.update(replace(pay.task, admitting=True, deadline_at=clock.t + 10))
        clock.t += 11
        after = client.get("/rl/trainer/tinker/config", headers=gw).json()
        assert after["stopped"] is True and after["stop_reason"] == "deadline"
        assert client.get("/rl/auction").json()["open"] is False


def test_spend_summary_reports_final_saves(tmp_path):
    from reliquary.tinker_market.checkpoints import OrderCheckpoints
    from tests.unit.test_tinker_market_checkpoints import FakeS3

    clock = Clock()
    oc = OrderCheckpoints(FakeS3(), "bkt", "order-1", clock=clock)
    app, pay, _ = _stoppable_market(tmp_path, clock, oc)
    (tmp_path / "b").mkdir()
    bare, _, _ = _stoppable_market(tmp_path / "b", clock)
    assert asyncio.run(app.state.spend_summary(clock.t))["final_saves"] == "running"
    assert asyncio.run(bare.state.spend_summary(clock.t))["final_saves"] == "none"
    from dataclasses import replace

    pay.update(replace(pay.task, active=False))
    asyncio.run(app.state.stop_checkpoints())
    assert oc.index()["stopped_at"] == T0
    summary = asyncio.run(app.state.spend_summary(clock.t))
    assert summary["final_saves"] == "pending"          # nothing saved yet: the gateway's final save may come
    assert summary["pending"]["final_saves"] == 1
    oc.final_done([])
    summary = asyncio.run(app.state.spend_summary(clock.t))
    assert summary["final_saves"] == "none" and "final_saves" not in summary["pending"]
    clock.t += 5
    asyncio.run(app.state.stop_checkpoints())
    assert oc.index()["stopped_at"] == T0, "stopping again keeps the first moment"


def test_a_failing_checkpoint_stop_does_not_hold_back_the_pay_flush(tmp_path, monkeypatch):
    import reliquary.tinker_market.__main__ as market
    from dataclasses import replace

    class Broken:
        calls = 0

        def stop(self, now):
            Broken.calls += 1
            raise RuntimeError("R2 down")

    monkeypatch.setattr(market, "UPKEEP_EVERY_S", 0.01)
    clock = Clock()
    app, pay, ledger = _stoppable_market(tmp_path, clock, Broken())
    pay.update(replace(pay.task, active=False))
    ledger.deliver("j1", "5Real", [10])
    ledger.intake([_verdict("j1", 0)])
    assert ledger.unwritten() > 0
    flushed = False
    with TestClient(app):
        for _ in range(300):
            if ledger.unwritten() == 0 and Broken.calls:
                flushed = True
                break
            time.sleep(0.02)
    assert flushed, "the flush ran although the checkpoint stop raised"


def test_the_lab_counts_as_stopped_once_its_stop_file_exists(tmp_path):
    stop = tmp_path / "STOP"
    args = _args(tmp_path)
    args.lab_model, args.lab_revision, args.lab_stop_file = "Q", "main", str(stop)
    app = build_market(args, gateway_auth=_auth("t"))
    with TestClient(app) as client:
        gw = {"Authorization": "Bearer t"}
        assert client.get("/rl/trainer/tinker/config", headers=gw).json()["stopped"] is False
        stop.touch()
        config = client.get("/rl/trainer/tinker/config", headers=gw).json()
        assert (config["stopped"], config["stop_reason"]) == (True, "lab")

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
