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


def _checkpoint_client():
    from reliquary.tinker_market.checkpoints import OrderCheckpoints
    from tests.unit.test_tinker_market_checkpoints import Clock, FakeS3

    s3 = FakeS3()
    oc = OrderCheckpoints(s3, "bkt", "order-1", clock=Clock())
    client, _, _ = _client(checkpoints=oc)
    return client, s3, oc


def test_checkpoint_routes_need_the_gateway_token():
    client, _, _ = _checkpoint_client()
    for path in ("uploads", "reads", "commit", "delete", "final-done"):
        assert client.post(f"/rl/trainer/tinker/checkpoints/{path}", json={}).status_code == 401
        assert client.post(f"/rl/trainer/tinker/checkpoints/{path}", json={},
                           headers={"Authorization": "Bearer x"}).status_code == 401


def test_a_refused_key_answers_403():
    client, _, oc = _checkpoint_client()
    reply = client.post("/rl/trainer/tinker/checkpoints/uploads", headers=AUTH,
                        json={"keys": ["reliquary/tinker-checkpoints/other/m/weights/n/c/f"], "sizes": [1]})
    assert reply.status_code == 403 and reply.json() == {"error": "scope"}
    key = oc.object_key("model-1", "weights", "s", "c1", "adapter.bin")
    big = client.post("/rl/trainer/tinker/checkpoints/uploads", headers=AUTH,
                      json={"keys": [key], "sizes": [6 * 1024**3]})
    assert big.status_code == 413 and big.json() == {"error": "size"}
    ok = client.post("/rl/trainer/tinker/checkpoints/uploads", headers=AUTH, json={"keys": [key], "sizes": [3]})
    assert ok.status_code == 200 and key in ok.json()["urls"]


def test_checkpoint_commit_reads_delete_and_final_done():
    client, s3, oc = _checkpoint_client()
    key = oc.object_key("model-1", "weights", "s", "c1", "adapter.bin")
    s3.objects[key] = (b"abc", '"x"')
    record = {"model_id": "model-1", "kind": "weights", "name": "s", "commit_id": "c1", "created_at": 5.0,
              "ttl_seconds": None, "files": [{"name": "adapter.bin", "size": 3, "sha256": "ab" * 32}]}
    post = lambda path, body: client.post(f"/rl/trainer/tinker/checkpoints/{path}", headers=AUTH, json=body)
    missing = post("commit", record | {"commit_id": "c2"})
    assert missing.status_code == 409 and missing.json() == {"error": "missing"}
    done = post("commit", record).json()
    assert done["ok"] is True and done["entry"]["commit_id"] == "c1"
    assert key in post("reads", {"keys": [key]}).json()["urls"]
    early = post("final-done", {"model_ids": ["model-1"]})
    assert early.status_code == 409 and early.json() == {"error": "closed"}        # not before the stop
    assert post("delete", {"model_id": "model-1", "kind": "weights", "name": "s"}).json() == {"ok": True}
    assert oc.index()["models"]["model-1"] == {}
    oc.stop(1000.0)
    assert post("final-done", {"model_ids": ["model-1"]}).json() == {"ok": True}


def test_read_a_checkpoint_by_name():
    client, s3, oc = _checkpoint_client()
    url = "/rl/trainer/tinker/checkpoints/reads"
    body = {"model_id": "model-1", "kind": "weights", "name": "s"}
    assert client.post(url, json=body).status_code == 401
    unknown = client.post(url, headers=AUTH, json=body)
    assert unknown.status_code == 409 and unknown.json() == {"error": "missing"}
    key = oc.object_key("model-1", "weights", "s", "c1", "adapter.bin")
    s3.objects[key] = (b"abc", '"x"')
    oc.commit({"model_id": "model-1", "kind": "weights", "name": "s", "commit_id": "c1", "created_at": 5.0,
               "ttl_seconds": None, "files": [{"name": "adapter.bin", "size": 3, "sha256": "ab" * 32}]})
    got = client.post(url, headers=AUTH, json=body)
    assert got.status_code == 200
    assert got.json()["entry"]["commit_id"] == "c1" and set(got.json()["urls"]) == {"adapter.bin"}


def test_checkpoint_routes_answer_503_without_checkpoints():
    client, _, _ = _client()
    reply = client.post("/rl/trainer/tinker/checkpoints/uploads", headers=AUTH, json={"keys": [], "sizes": []})
    assert reply.status_code == 503
    assert client.post("/rl/trainer/tinker/checkpoints/uploads", json={}).status_code == 401


def test_a_bad_request_shape_is_400_but_a_store_error_is_not():
    client, s3, oc = _checkpoint_client()
    assert client.post("/rl/trainer/tinker/checkpoints/uploads", headers=AUTH, json={"keys": []}).status_code == 400
    assert client.post("/rl/trainer/tinker/checkpoints/delete", headers=AUTH, json=[1]).status_code == 400
    oc.grant_reads = lambda keys: (_ for _ in ()).throw(ValueError("inside"))
    with pytest.raises(ValueError):
        client.post("/rl/trainer/tinker/checkpoints/reads", headers=AUTH, json={"keys": []})


_RECORD = {"model_id": "m", "kind": "weights", "name": "s", "commit_id": "c", "created_at": 5.0,
           "ttl_seconds": None, "files": [{"name": "a", "size": 1, "sha256": "ab" * 32}]}


@pytest.mark.parametrize("path, body", [
    ("uploads", {"keys": [1], "sizes": [1]}), ("uploads", {"keys": ["k"], "sizes": ["1"]}),
    ("uploads", {"keys": "k", "sizes": [1]}), ("reads", {"keys": [None]}), ("reads", {"keys": "k"}),
    ("final-done", {"model_ids": [3]}), ("final-done", {"model_ids": "m"}),
    ("delete", {"model_id": 1, "kind": "weights", "name": "s"}),
    ("commit", _RECORD | {"files": ["x"]}), ("commit", _RECORD | {"files": [{"name": "a"}]}),
    ("commit", _RECORD | {"files": [{"name": "a", "size": "1", "sha256": "x"}]}),
    ("commit", _RECORD | {"files": "x"}), ("commit", _RECORD | {"model_id": 1}),
    ("commit", _RECORD | {"created_at": "now"}), ("commit", _RECORD | {"ttl_seconds": "1"}),
    ("commit", {k: v for k, v in _RECORD.items() if k != "files"}),
])
def test_malformed_checkpoint_bodies_are_400(path, body):
    client, _, _ = _checkpoint_client()
    assert client.post(f"/rl/trainer/tinker/checkpoints/{path}", headers=AUTH, json=body).status_code == 400


def test_an_undeliverable_or_over_limit_commit_answers_409():
    from reliquary.tinker_market.checkpoints import CheckpointRefused

    client, s3, oc = _checkpoint_client()
    key = oc.object_key("model-1", "weights", "s", "c1", "adapter.bin")
    s3.objects[key] = (b"abc", '"x"')
    record = {"model_id": "model-1", "kind": "weights", "name": "s", "commit_id": "c1", "created_at": -5.0,
              "ttl_seconds": None, "files": [{"name": "adapter.bin", "size": 3, "sha256": "ab" * 32}]}
    def post(body):
        return client.post("/rl/trainer/tinker/checkpoints/commit", headers=AUTH, json=body)

    invalid = post(record)
    assert invalid.status_code == 409 and invalid.json() == {"error": "invalid"}
    oc.commit = lambda rec: (_ for _ in ()).throw(CheckpointRefused("limit"))
    limit = post(record | {"created_at": 5.0})
    assert limit.status_code == 409 and limit.json() == {"error": "limit"}
