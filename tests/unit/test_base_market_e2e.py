"""End to end on one per-base market (LoRA market phase 1): two orders, three miners at their own USD offers."""
from __future__ import annotations

import asyncio
import time
from collections import deque
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from reliquary.base_market.pay import usd_to_share
from reliquary.base_market.runtime import BaseMarket, OrderRuntime, build_base_app
from reliquary.models.spec import MarketFactors
from reliquary.tinker_market.task import TinkerTask

F = MarketFactors((8192,), (1.0, 2.0), 0.1)
RATE = {"usd_per_alpha": 1.0, "miner_alpha_per_period": 100.0}
SEQ = [{"tokens": [5, 6, 7], "logprobs": [-0.1] * 3, "stop_reason": "stop"}]


class Clock:
    def __init__(self):
        self.t = time.time()

    def __call__(self):
        return self.t


class Records:
    def __init__(self):
        self.docs = []

    async def write_verdict(self, job_id, sid, doc):
        self.docs.append((job_id, doc))


def _pay(task_id):
    async def no(hk):
        return False

    async def strike(hk):
        pass

    async def nothing():
        pass

    return SimpleNamespace(records=Records(), job_id=f"job-{task_id}", is_banned=no, strike=strike,
                           banned_now=lambda hk: False, read_bans=nothing,
                           update=lambda task: None, stop_reason=lambda now: None,
                           settler=SimpleNamespace(observe=lambda sid, doc: None, set_max_price=lambda p: None),
                           config=lambda: {"task_id": task_id, "api_key_sha256s": []})


def _task(task_id, deadline_in):
    return TinkerTask(task_id=task_id, job_id=task_id, model_id="Q", model_revision="r", cap=0.1, max_price=None,
                      audit_params={}, active=True, admitting=True, max_tokens=100_000_000,
                      deadline_at=time.time() + deadline_in)


def _setup(tmp_path, mode):
    clock = Clock()
    tasks = {"o1": _task("o1", 600), "o2": _task("o2", 86_400)}
    pays = {t: _pay(t) for t in tasks}

    async def read_tasks():
        return tasks

    async def auth(token):
        return True

    m = BaseMarket("Q", "r", state_dir=tmp_path, read_tasks=read_tasks, factors=F, vocab_size=100,
                   make_order=lambda task: OrderRuntime(task=task, auth=auth, pay=pays[task.task_id]),
                   ceiling_usd=0.50, pay_mode=mode, family=None, clock=clock, **RATE)
    asyncio.run(m.refresh())
    return m, TestClient(build_base_app(m, validator_hotkey="5V", verify=False)), pays, clock


def _gw(order):
    return {"Authorization": "Bearer x", "x-forwarded-prefix": f"/rl/{order}"}


def _job(job_id):
    return {"job_id": job_id, "prompt_tokens": [1, 2], "num_samples": 1, "max_tokens": 4, "temperature": 1.0,
            "adapter": None, "nonce": "cd" * 16}


def _m(hk, **kw):
    return {"miner_hotkey": hk, "at": int(time.time()), "signature": "00"} | kw


def _verdict(job_id):
    return {"sample_id": f"{job_id}-0", "meta": {"job_id": job_id, "index": 0}, "tokens": 3, "admitted": True,
            "paid": True}


def test_market_per_base_end_to_end(tmp_path):
    m, c, pays, clock = _setup(tmp_path, "on")
    m.compat_until = clock.t - 1                        # past the date
    for hk, usd in (("5A", 0.20), ("5B", 0.30)):
        assert c.post("/rl/tinker/ask", json=_m(hk, micro_usd_per_munits=int(usd * 1e6))).json()["accepted"]
        m.admission.trust.verified(hk)
    assert c.post("/rl/tinker/ask", json=_m("5C", micro_usd_per_munits=600_000)).status_code == 400   # over ceiling
    m._served["o2"] = deque([(clock.t, 1e9, 1e9)])           # o2 far ahead of its floor, o1 behind
    for order in ("o2", "o1"):
        c.post("/rl/trainer/tinker/jobs", json=_job(f"{order}-1"), headers=_gw(order))
    m.tick()
    [first] = c.post("/rl/tinker/lease", json=_m("5A", max_jobs=1, free_tokens=10_000)).json()["jobs"]
    assert first["order_id"] == "o1"                    # the order behind its floor first
    [second] = c.post("/rl/tinker/lease", json=_m("5B", max_jobs=1, free_tokens=10_000)).json()["jobs"]
    c.post("/rl/trainer/tinker/jobs", json=_job("o2-2"), headers=_gw("o2"))
    [third] = c.post("/rl/tinker/lease", json=_m("5C", max_jobs=1, wait_s=0)).json()["jobs"]
    assert m.board.job(third["job_id"]).offer == 0.50   # a training step waits for no offer: at the ceiling without one
    for hk, job in (("5A", first), ("5B", second)):
        c.post("/rl/tinker/submit", json=_m(hk, job_id=job["job_id"], sequences=SEQ))
        order = job["order_id"]
        c.post("/rl/trainer/tinker/verdicts", json={"verdicts": [_verdict(job["job_id"])]}, headers=_gw(order))
    asyncio.run(m.upkeep_once())
    units = 3 * 1.0 + 2 * 0.1
    (job1, doc1), = pays["o1"].records.docs
    (job2, doc2), = pays["o2"].records.docs
    assert job1 == "job-o1" and doc1["hotkey"] == "5A" and doc1["lease_price"] == usd_to_share(0.20, **RATE)
    assert job2 == "job-o2" and doc2["hotkey"] == "5B" and doc2["lease_price"] == usd_to_share(0.30, **RATE)
    assert doc1["token_count"] == round(units)


def test_silent_miner_loses_its_lease(tmp_path):
    m, c, _, clock = _setup(tmp_path, "on")
    for hk in ("5A", "5B"):
        c.post("/rl/tinker/ask", json=_m(hk, micro_usd_per_munits=200_000))
    c.post("/rl/trainer/tinker/jobs", json=_job("j"), headers=_gw("o1"))
    m.tick()
    assert len(c.post("/rl/tinker/lease", json=_m("5A", max_jobs=1, free_tokens=10_000)).json()["jobs"]) == 1
    clock.t += 61
    got = c.post("/rl/tinker/lease", json=_m("5B", max_jobs=1, free_tokens=10_000)).json()["jobs"]
    assert [j["job_id"] for j in got] == ["j"]


def test_shadow_docs_are_the_per_order_markets(tmp_path):
    m, c, pays, _ = _setup(tmp_path, "shadow")
    c.post("/rl/trainer/tinker/jobs", json=_job("j"), headers=_gw("o1"))
    [job] = c.post("/rl/tinker/lease", json=_m("5A", max_jobs=1)).json()["jobs"]
    c.post("/rl/tinker/submit", json=_m("5A", job_id="j", sequences=SEQ))
    c.post("/rl/trainer/tinker/verdicts", json={"verdicts": [_verdict("j")]}, headers=_gw("o1"))
    asyncio.run(m.upkeep_once())
    (_, doc), = pays["o1"].records.docs
    assert "lease_price" not in doc and doc["token_count"] == 3
