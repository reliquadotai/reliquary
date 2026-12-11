import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from reliquary.tinker_market import signing
from reliquary.tinker_market.jobs import JobBoard
from reliquary.tinker_market.routes import build_router

TOKEN = "gw-secret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _auth(token):
    async def auth(given):
        return given == token

    return auth


def _client(**kw):
    board = JobBoard(vocab_size=100, lease_s=30)
    received = []
    app = FastAPI()
    app.include_router(build_router(board, gateway_auth=_auth(TOKEN), validator_hotkey="5Validator", verify=False,
                                    on_verdicts=received.extend, **kw))
    return TestClient(app), board, received


def _job(job_id="j1"):
    return {"job_id": job_id, "prompt_tokens": [1, 2], "num_samples": 1, "max_tokens": 4, "temperature": 1.0,
            "adapter": {"sha256": "a" * 64, "url": "https://r2/a"}, "nonce": "cd" * 16}


def _miner(**kw):
    return {"miner_hotkey": "5Miner", "at": int(time.time()), "signature": "00"} | kw


def test_gateway_routes_need_the_token():
    client, _, _ = _client()
    assert client.post("/rl/trainer/tinker/jobs", json=_job()).status_code == 401
    assert client.get("/rl/trainer/tinker/jobs/j1/result").status_code == 401
    assert client.post("/rl/trainer/tinker/verdicts", json={"verdicts": []}, headers={"Authorization": "Bearer x"}).status_code == 401


def test_a_sample_through_the_market():
    client, _, received = _client()
    assert client.post("/rl/trainer/tinker/jobs", json=_job(), headers=AUTH).json() == {"ok": True}
    assert client.get("/rl/trainer/tinker/jobs/j1/result", headers=AUTH).json() == {"state": "pending"}
    leased = client.post("/rl/tinker/lease", json=_miner(max_jobs=2)).json()["jobs"]
    assert [j["job_id"] for j in leased] == ["j1"] and leased[0]["adapter"]["sha256"] == "a" * 64
    seqs = [{"tokens": [5, 6], "logprobs": [-0.1, -0.2], "stop_reason": "stop"}]
    assert client.post("/rl/tinker/submit", json=_miner(job_id="j1", sequences=seqs)).json() == {"ok": True}
    done = client.get("/rl/trainer/tinker/jobs/j1/result", headers=AUTH).json()
    assert done == {"state": "done", "miner": "5Miner", "sequences": seqs}
    verdict = {"sample_id": "seq-1", "meta": {"miner": "5Miner", "job_id": "j1"}, "tokens": 2, "paid": True}
    assert client.post("/rl/trainer/tinker/verdicts", json={"verdicts": [verdict]}, headers=AUTH).json()["received"] == 1
    assert received == [verdict]


def test_miner_requests_are_checked():
    client, _, _ = _client(admit=lambda hotkey: hotkey != "5Banned")
    assert client.post("/rl/tinker/lease", json=_miner(max_jobs=1, at=1)).status_code == 401
    assert client.post("/rl/tinker/lease", json=_miner(max_jobs=0)).status_code == 400
    assert client.post("/rl/tinker/lease", json=_miner(max_jobs=1, miner_hotkey="5Banned")).status_code == 403
    assert client.post("/rl/tinker/submit", json=_miner(job_id="nope", sequences=[])).status_code == 409


def test_a_bad_signature_is_refused():
    board = JobBoard(vocab_size=100)
    app = FastAPI()
    app.include_router(build_router(board, gateway_auth=_auth(TOKEN), validator_hotkey="5Validator"))
    assert TestClient(app).post("/rl/tinker/lease", json=_miner(max_jobs=1)).status_code == 401


def test_signed_requests_verify_only_for_their_route():
    bt = pytest.importorskip("bittensor")
    keypair = bt.Keypair.create_from_uri("//Alice")
    lease = {"miner_hotkey": keypair.ss58_address, "at": 1, "max_jobs": 3, "adapters_held": ["b", "a"]}
    binding = signing.build_lease_binding(hotkey=lease["miner_hotkey"], at=1, max_jobs=3, adapters_held=["a", "b"],
                                          validator_hotkey="5V", path="/tinker/lease")
    lease["signature"] = keypair.sign(binding).hex()
    assert signing.verify_lease(lease, validator_hotkey="5V", path="/tinker/lease")
    assert not signing.verify_lease(lease, validator_hotkey="5V", path="/tinker/submit")
    assert not signing.verify_lease(lease | {"max_jobs": 4}, validator_hotkey="5V", path="/tinker/lease")
    seqs = [{"tokens": [1], "logprobs": [0.0], "stop_reason": "stop"}]
    sub = {"miner_hotkey": keypair.ss58_address, "at": 1, "job_id": "j", "sequences": seqs}
    sub["signature"] = keypair.sign(signing.build_submit_binding(
        hotkey=sub["miner_hotkey"], at=1, job_id="j", sequences=seqs, validator_hotkey="5V",
        path="/tinker/submit")).hex()
    assert signing.verify_submit(sub, validator_hotkey="5V", path="/tinker/submit")
    tampered = sub | {"sequences": [{"tokens": [2], "logprobs": [0.0], "stop_reason": "stop"}]}
    assert not signing.verify_submit(tampered, validator_hotkey="5V", path="/tinker/submit")


def test_the_gateway_pod_reads_its_task():
    board = JobBoard(vocab_size=1000)
    app = FastAPI()
    app.include_router(build_router(board, gateway_auth=_auth(TOKEN), validator_hotkey="5V",
                                    config=lambda: {"task_id": "order-tinker-t1", "model_id": "Qwen/Qwen3-8B"}))
    client = TestClient(app)
    assert client.get("/rl/trainer/tinker/config").status_code == 401
    assert client.get("/rl/trainer/tinker/config", headers=AUTH).json()["model_id"] == "Qwen/Qwen3-8B"


def test_an_offer_is_posted_on_an_auctioned_market_and_its_allowance_is_kept(tmp_path, monkeypatch):
    from reliquary.tinker_market import routes
    from reliquary.tinker_market.pricing import build_pricing
    from reliquary.validator import corpus_periods as cp

    monkeypatch.setattr(routes, "REFUSED_WAIT_S", 0.0)
    client, board, _ = _client()
    assert client.post("/rl/tinker/ask", json=_miner(micro_alpha_per_mtoken=500_000, capacity=1)).json()[
        "error"] == "not_auctioned"
    board.pricing = build_pricing(cp.price_params(2.0, 100.0, 0) | {"pricing": "auction"}, model_id="m",
                                  task_id="t", state_dir=tmp_path, demand=board.demand, holdings=board.holdings,
                                  mode="on")
    reply = client.post("/rl/tinker/ask", json=_miner(micro_alpha_per_mtoken=500_000, capacity=1)).json()
    assert reply["accepted"] and reply["pricing"] == "on"
    assert client.post("/rl/tinker/ask", json=_miner(micro_alpha_per_mtoken=0, capacity=1)).status_code == 400
    for job_id in ("j1", "j2"):
        client.post("/rl/trainer/tinker/jobs", headers=AUTH, json=_job(job_id))
    first = client.post("/rl/tinker/lease", json=_miner(max_jobs=2)).json()
    assert len(first["jobs"]) == 1                                         # its capacity: one job
    again = client.post("/rl/tinker/lease", json=_miner(max_jobs=2, wait_s=5)).json()
    assert again == {"jobs": [], "reason": "allowance_full"}


def test_the_ask_binding_is_its_own():
    bt = pytest.importorskip("bittensor")
    key = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    body = {"miner_hotkey": key.ss58_address, "at": 123, "micro_alpha_per_mtoken": 400_000, "capacity": 8}
    binding = signing.build_ask_binding(hotkey=key.ss58_address, at=123, micro_alpha_per_mtoken=400_000, capacity=8,
                                        validator_hotkey="5V", path="/tinker/ask")
    body["signature"] = key.sign(binding).hex()
    assert signing.verify_ask(body, validator_hotkey="5V", path="/tinker/ask")
    assert not signing.verify_ask(body | {"capacity": 9}, validator_hotkey="5V", path="/tinker/ask")
    assert not signing.verify_lease(body | {"max_jobs": 8}, validator_hotkey="5V", path="/tinker/ask")
