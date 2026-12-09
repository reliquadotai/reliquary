import argparse
import asyncio

import pytest
from fastapi.testclient import TestClient

from reliquary.tinker_market.__main__ import build_market
from reliquary.tinker_market.ledger import ACCRUED, FORFEITED, LedgerConfig, TinkerLedger
from reliquary.validator import corpus_periods as cp

T0 = cp.PERIOD_EPOCH + 1000 * cp.PERIOD_SECONDS + 10.0
PRICE = 1e-6


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


def _ledger(tmp_path, clock, **kw):
    return TinkerLedger(tmp_path / "l.sqlite3", LedgerConfig(task_id="tinker:qwen3-8b", cap=0.05, max_price=PRICE,
                                                             **kw), clock=clock)


def _verdict(job, index, miner="5Claimed", admitted=True, paid=True):
    return {"sample_id": f"{job}-{index}", "meta": {"miner": miner, "job_id": job, "index": index}, "tokens": 9,
            "admitted": admitted, "paid": paid}


def test_a_sample_is_paid_once_to_the_miner_that_delivered_it(tmp_path):
    clock = Clock()
    ledger = _ledger(tmp_path, clock)
    ledger.deliver("j1", "5Real", [100, 40])
    counts = ledger.intake([_verdict("j1", 0), _verdict("j1", 0), _verdict("j1", 1, paid=False),
                            _verdict("nope", 0)])
    assert counts == {"paid": 1, "unpaid": 1, "refused": 0, "ignored": 2}
    assert ledger.balances() == {"5Real": {ACCRUED: {"tokens": 100, "amount": 100 * PRICE}}}, \
        "the delivered token count, credited to the deliverer, never to the miner a verdict names"


class Archives:
    def __init__(self):
        self.docs = {}

    async def read(self, task_id, work, entry):
        return self.docs.get((task_id, work, entry))

    async def write(self, task_id, work, entry, doc):
        self.docs[(task_id, work, entry)] = doc


def test_closed_periods_settle_under_the_cap_and_publish_once(tmp_path):
    clock = Clock()
    ledger = _ledger(tmp_path, clock)
    ledger.deliver("j1", "5A", [30_000_000])
    ledger.deliver("j2", "5B", [10_000_000])
    ledger.intake([_verdict("j1", 0), _verdict("j2", 0)])
    assert ledger.settle() == [], "the period is still open"
    clock.t += cp.PERIOD_SECONDS + 200
    [doc] = ledger.settle()
    work = cp.period_of(T0)
    assert doc["work_period"] == work and doc["entry_period"] == work + 2
    assert doc["scale"] == pytest.approx(0.05 / 40.0)
    assert doc["rewards_by_hotkey"] == pytest.approx({"5A": 0.0375, "5B": 0.0125})
    assert doc["tokens_by_hotkey"] == {"5A": 30_000_000, "5B": 10_000_000}
    assert ledger.settle() == []
    archives = Archives()
    assert asyncio.run(ledger.publish(archives)) == 1
    assert list(archives.docs.values()) == [doc]
    assert asyncio.run(ledger.publish(archives)) == 0


def test_mostly_refused_samples_ban_and_forfeit(tmp_path):
    clock = Clock()
    ledger = _ledger(tmp_path, clock, ban_min=10)
    ledger.deliver("good", "5Cheat", [50])
    ledger.intake([_verdict("good", 0)])
    for i in range(9):
        ledger.deliver(f"bad{i}", "5Cheat", [50])
    ledger.intake([_verdict(f"bad{i}", 0, admitted=False) for i in range(9)])
    assert ledger.banned_until("5Cheat") == T0 + 86_400.0
    assert ledger.balances()["5Cheat"][FORFEITED]["tokens"] == 50


def test_honest_refusals_do_not_ban(tmp_path):
    ledger = _ledger(tmp_path, Clock())
    for i in range(50):
        ledger.deliver(f"j{i}", "5Honest", [10])
    ledger.intake([_verdict(f"j{i}", 0, admitted=i % 25 != 0) for i in range(50)])   # 4 % refused
    assert ledger.banned_until("5Honest") is None


def _args(tmp_path, **kw):
    return argparse.Namespace(vocab_size=1000, lease_s=60.0, state_dir=str(tmp_path), task_id="tinker:qwen3-8b",
                              cap=0.05, max_price=PRICE, verdicts="", validator_hotkey="5V", no_verify=True, **kw)


class Registered:
    async def reason(self, hotkey):
        return None if hotkey.startswith("5") else "not_registered"

    async def refresh(self):
        return True

    async def refresh_forever(self):
        await asyncio.Event().wait()


def test_the_market_admits_registered_miners_and_pays_their_verdicts(tmp_path, monkeypatch):
    monkeypatch.setenv("RELIQUARY_TINKER_MARKET_TOKEN", "t")
    app = build_market(_args(tmp_path), registered=Registered())
    gw = {"Authorization": "Bearer t"}
    with TestClient(app) as client:
        client.post("/tinker/jobs", headers=gw, json={
            "job_id": "j1", "prompt_tokens": [1, 2], "num_samples": 1, "max_tokens": 4, "temperature": 1.0,
            "adapter": None, "nonce": "ab" * 16})
        lease = {"at": int(__import__("time").time()), "max_jobs": 4}
        refused = client.post("/tinker/lease", json=lease | {"miner_hotkey": "Xunregistered"})
        assert refused.status_code == 403 and "not_registered" in refused.json()["error"]
        [job] = client.post("/tinker/lease", json=lease | {"miner_hotkey": "5Miner"}).json()["jobs"]
        sub = client.post("/tinker/submit", json={"miner_hotkey": "5Miner", "at": lease["at"], "job_id": "j1",
                                                  "sequences": [{"tokens": [5, 6, 7], "logprobs": [-1.0] * 3,
                                                                 "stop_reason": "length"}]})
        assert sub.json() == {"ok": True}
        reply = client.post("/tinker/verdicts", headers=gw, json={"verdicts": [_verdict("j1", 0)]}).json()
        assert reply["paid"] == 1
        assert client.get("/tinker/balances").json()["5Miner"][ACCRUED]["tokens"] == 3
        app.state.ledger.ban("5Miner", until=9e12, reason="test")
        banned = client.post("/tinker/lease", json=lease | {"miner_hotkey": "5Miner"})
        assert banned.status_code == 403 and "banned" in banned.json()["error"]
