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


# ---- routing commitments on a replay base ------------------------------------------------------------------------
from reliquary.moe.routing import RoutingShape, encode_routing, routing_sha256  # noqa: E402

SHAPE = RoutingShape(layers=1, top_k=1, experts=4)


def _replay_client(**kw):
    board = JobBoard(vocab_size=100, lease_s=30, routing_shape=SHAPE)
    delivered = []
    app = FastAPI()
    app.include_router(build_router(board, gateway_auth=_auth(TOKEN), validator_hotkey="5Validator", verify=False,
                                    on_delivery=lambda job_id, miner, counts, **kw: delivered.append(job_id), **kw))
    return TestClient(app), board, delivered


def test_a_gateway_job_defaults_to_commit_on_a_replay_base():
    client, _, delivered = _replay_client()
    assert client.post("/rl/trainer/tinker/jobs", json=_job(), headers=AUTH).json() == {"ok": True}
    [leased] = client.post("/rl/tinker/lease", json=_miner(max_jobs=1)).json()["jobs"]
    assert leased["routing"] == "commit"
    seqs = [{"tokens": [5, 6], "logprobs": [-0.1, -0.2], "stop_reason": "stop"}]
    assert client.post("/rl/tinker/submit", json=_miner(job_id="j1", sequences=seqs)).status_code == 409
    assert delivered == []
    assert client.post("/rl/trainer/tinker/jobs", json=_job("j2") | {"routing": "reveal"},
                       headers=AUTH).status_code == 400


def test_the_gateway_result_carries_the_routing_of_an_upload_job():
    client, _, delivered = _replay_client()
    client.post("/rl/trainer/tinker/jobs", json=_job() | {"routing": "upload"}, headers=AUTH)
    [leased] = client.post("/rl/tinker/lease", json=_miner(max_jobs=1)).json()["jobs"]
    assert leased["routing"] == "upload"
    canon = bytes([0, 3, 1])                                   # 2 prompt + 2 completion - 1 rows, 1 layer, top-1
    seqs = [{"tokens": [5, 6], "logprobs": [-0.1, -0.2], "stop_reason": "stop",
             "routing_sha256": routing_sha256(canon), "routing": encode_routing(canon)}]
    assert client.post("/rl/tinker/submit", json=_miner(job_id="j1", sequences=seqs)).json() == {"ok": True}
    assert delivered == ["j1"]
    done = client.get("/rl/trainer/tinker/jobs/j1/result", headers=AUTH).json()
    assert done == {"state": "done", "miner": "5Miner", "sequences": seqs}


# ---- routing reveals on a replay base ----------------------------------------------------------------------------
from reliquary.moe.reveals import RevealBook  # noqa: E402
from reliquary.tinker_market.jobs import SampleJob  # noqa: E402
from reliquary.tinker_market.store import JobStore  # noqa: E402


def _reveal_client(tmp_path, *, verify=False):
    board = JobBoard(vocab_size=100, lease_s=30, routing_shape=SHAPE, store=JobStore(tmp_path / "jobs.sqlite3"))
    outcomes = []
    book = RevealBook(tmp_path / "routing.sqlite3", base="qwen4-35b-a3b", shape=SHAPE, deadline_s=600.0,
                      now=time.time, on_outcome=lambda *a: outcomes.append(a))
    app = FastAPI()
    app.include_router(build_router(board, gateway_auth=_auth(TOKEN), validator_hotkey="5Validator", verify=verify,
                                    reveals=book))
    return TestClient(app), board, outcomes


def _committed_job(client, hotkey="5Miner", **miner):
    """A commit job delivered by ``hotkey``: its canonical routing."""
    client.post("/rl/trainer/tinker/jobs", json=_job(), headers=AUTH)
    client.post("/rl/tinker/lease", json=_miner(max_jobs=1, miner_hotkey=hotkey) | miner)
    canon = bytes([0, 3, 1])
    seqs = [{"tokens": [5, 6], "logprobs": [-0.1, -0.2], "stop_reason": "stop", "routing_sha256": routing_sha256(canon)}]
    assert client.post("/rl/tinker/submit", json=_miner(job_id="j1", sequences=seqs, miner_hotkey=hotkey)
                       | miner).json() == {"ok": True}
    return canon


def test_the_auditor_reads_a_requested_routing_once_revealed(tmp_path):
    client, _, outcomes = _reveal_client(tmp_path)
    canon = _committed_job(client)
    assert client.get("/rl/trainer/tinker/routing/j1/0", headers=AUTH).status_code == 404
    assert client.post("/rl/trainer/tinker/routing-requests", json={"job_id": "j1", "index": 0}).status_code == 401
    assert client.post("/rl/trainer/tinker/routing-requests", json={"job_id": "j1", "index": 5},
                       headers=AUTH).status_code == 404
    assert client.post("/rl/trainer/tinker/routing-requests", json={"job_id": "j1", "index": 0},
                       headers=AUTH).json() == {"ok": True}
    assert client.get("/rl/trainer/tinker/routing/j1/0", headers=AUTH).json() == {"state": "pending"}
    assert client.post("/rl/tinker/routing-requests", json=_miner()).json() == {
        "requests": [{"job_id": "j1", "index": 0}]}
    reveal = _miner(job_id="j1", index=0, routing=encode_routing(canon))
    assert client.post("/rl/tinker/routing", json=reveal | {"miner_hotkey": "5Other"}).status_code == 403
    assert client.post("/rl/tinker/routing", json=reveal).json() == {"ok": True}
    assert client.get("/rl/trainer/tinker/routing/j1/0", headers=AUTH).json() == {
        "state": "revealed", "routing": encode_routing(canon)}
    assert client.post("/rl/tinker/routing-requests", json=_miner()).json() == {"requests": []}
    assert outcomes == [("5Miner", "revealed", "j1/0")]


def test_an_invalid_reveal_answers_its_outcome(tmp_path):
    client, _, outcomes = _reveal_client(tmp_path)
    _committed_job(client)
    client.post("/rl/trainer/tinker/routing-requests", json={"job_id": "j1", "index": 0}, headers=AUTH)
    bad = client.post("/rl/tinker/routing", json=_miner(job_id="j1", index=0, routing=encode_routing(bytes([0, 3, 2]))))
    assert bad.status_code == 409 and bad.json() == {"ok": False, "error": "invalid"}
    assert client.get("/rl/trainer/tinker/routing/j1/0", headers=AUTH).json() == {"state": "failed"}
    assert client.post("/rl/tinker/routing", json=_miner(job_id="j1", index="x", routing="")).status_code == 400


def test_a_signed_reveal_is_accepted_and_an_unsigned_one_refused(tmp_path):
    bt = pytest.importorskip("bittensor")
    keypair = bt.Keypair.create_from_uri("//Alice")
    hotkey = keypair.ss58_address
    client, board, _ = _reveal_client(tmp_path, verify=True)
    at = int(time.time())
    board.submit(SampleJob(
        job_id="j1", prompt_tokens=(1, 2), num_samples=1, max_tokens=4, temperature=1.0, stop=(), adapter=None,
        nonce="cd" * 16, routing_mode="commit"))
    board.lease(hotkey, max_jobs=1)
    canon = bytes([0, 3, 1])
    board.submit_result(hotkey, "j1", [{"tokens": [5, 6], "logprobs": [-0.1, -0.2], "stop_reason": "stop",
                                        "routing_sha256": routing_sha256(canon)}])
    client.post("/rl/trainer/tinker/routing-requests", json={"job_id": "j1", "index": 0}, headers=AUTH)
    asks = {"miner_hotkey": hotkey, "at": at}
    assert client.post("/rl/tinker/routing-requests", json=asks | {"signature": "00"}).status_code == 401
    asks["signature"] = keypair.sign(signing.build_requests_binding(
        hotkey=hotkey, at=at, validator_hotkey="5Validator", path="/tinker/routing-requests")).hex()
    assert client.post("/rl/tinker/routing-requests", json=asks).json() == {"requests": [{"job_id": "j1", "index": 0}]}
    text = encode_routing(canon)
    reveal = {"miner_hotkey": hotkey, "at": at, "job_id": "j1", "index": 0, "routing": text}
    assert client.post("/rl/tinker/routing", json=reveal | {"signature": "00"}).status_code == 401
    assert client.get("/rl/trainer/tinker/routing/j1/0", headers=AUTH).json() == {"state": "pending"}
    reveal["signature"] = keypair.sign(signing.build_reveal_binding(
        hotkey=hotkey, at=at, job_id="j1", index=0, routing=text, validator_hotkey="5Validator",
        path="/tinker/routing")).hex()
    assert client.post("/rl/tinker/routing", json=reveal).json() == {"ok": True}
    assert client.get("/rl/trainer/tinker/routing/j1/0", headers=AUTH).json()["state"] == "revealed"


def test_reveal_routes_are_absent_on_a_plain_base():
    client, _, _ = _client()
    assert client.post("/rl/tinker/routing-requests", json=_miner()).status_code == 404
    assert client.post("/rl/tinker/routing", json=_miner(job_id="j1", index=0, routing="")).status_code == 404
    assert client.post("/rl/trainer/tinker/routing-requests", json={"job_id": "j1", "index": 0},
                       headers=AUTH).status_code == 404
    assert client.get("/rl/trainer/tinker/routing/j1/0", headers=AUTH).status_code == 404
    assert client.post("/rl/trainer/tinker/routing-stats", json={"job_id": "j1", "index": 0, "cells_over": 0,
                                                                 "cells": 1}, headers=AUTH).status_code == 404


def test_the_market_builds_its_reveal_book_only_on_a_replay_base(tmp_path):
    import argparse

    from reliquary.tinker_market.__main__ import build_market

    def args(model, state):
        return argparse.Namespace(vocab_size=1000, lease_s=60.0, state_dir=str(tmp_path / state), task_id="t",
                                  verdicts="", validator_hotkey="5V", no_verify=True, lab_model=model,
                                  lab_revision="main")

    replay = build_market(args("Qwen/Qwen4-35B-A3B", "a"), gateway_auth=_auth(TOKEN))
    assert replay.state.reveals.base == "qwen4-35b-a3b" and replay.state.reveals.deadline_s == 600
    assert (tmp_path / "a" / "tinker-routing.sqlite3").exists()
    with TestClient(replay) as client:
        assert client.post("/rl/trainer/tinker/routing-requests", json={"job_id": "j", "index": 0},
                           headers=AUTH).status_code == 404       # no such commitment
    plain = build_market(args("Qwen/Qwen3-8B", "b"), gateway_auth=_auth(TOKEN))
    assert plain.state.reveals is None and not (tmp_path / "b" / "tinker-routing.sqlite3").exists()


# ---- per-miner windows: the group rule and missed reveals --------------------------------------------------------
def test_routing_stats_are_attributed_to_the_committing_miner(tmp_path):
    board = JobBoard(vocab_size=100, lease_s=30, routing_shape=SHAPE, store=JobStore(tmp_path / "jobs.sqlite3"))
    seen = []
    app = FastAPI()
    app.include_router(build_router(board, gateway_auth=_auth(TOKEN), validator_hotkey="5Validator", verify=False,
                                    routing_stats=lambda *a: seen.append(a)))
    client = TestClient(app)
    _committed_job(client, hotkey="5Miner")
    stats = {"job_id": "j1", "index": 0, "cells_over": 3, "cells": 320}
    assert client.post("/rl/trainer/tinker/routing-stats", json=stats).status_code == 401
    assert client.post("/rl/trainer/tinker/routing-stats", json=stats | {"miner": "5Other"},
                       headers=AUTH).json() == {"ok": True}
    first_row = board.commitment("j1", 0).prompt_len - 1
    assert seen == [("5Miner", "j1", 0, 3, 320, first_row)], "the miner of the commitment, never the body's"
    assert client.post("/rl/trainer/tinker/routing-stats", json=stats | {"index": 1},
                       headers=AUTH).status_code == 404
    for bad in ({"cells_over": 321}, {"cells_over": -1}, {"cells": 0, "cells_over": 0}, {"cells": 1.5},
                {"index": "0"}, {"job_id": 1}, {"cells_over": True}):
        assert client.post("/rl/trainer/tinker/routing-stats", json=stats | bad, headers=AUTH).status_code == 400
    assert len(seen) == 1


def _replay_market(tmp_path, pay=None):
    """A Qwen4 market with its pay path: the app, its pay and its clock. ``pay``: restart a market on it."""
    import argparse

    from reliquary.tinker_market.__main__ import Pay, build_market
    from reliquary.tinker_market.task import build_tinker_task_entry, tinker_task
    from reliquary.validator import corpus_periods as cp
    from tests.unit.test_tinker_market_ledger import Archives, Clock, Records

    if pay is None:
        clock = Clock()
        task = tinker_task(build_tinker_task_entry(
            task_id="order-tinker-qwen4", job_id="order-tinker-qwen4", model_id="Qwen/Qwen4-35B-A3B",
            model_revision="main", cap=0.05, overrides=cp.price_params(1.0, 1.0, 0) | {"pricing": "auction"},
            audit_params={"audit_ban_after_failures": 3}))
        pay = Pay(task, records=Records(), archives=Archives(), oldest_pending=lambda: None, clock=clock)
    task, clock = pay.task, pay.clock
    args = argparse.Namespace(vocab_size=1000, lease_s=60.0, state_dir=str(tmp_path), task_id=task.task_id,
                              verdicts="", validator_hotkey="5V", no_verify=True)
    return build_market(args, gateway_auth=_auth(TOKEN), pay=pay), pay, clock


QWEN4_CANON = bytes(range(8)) * (3 * 40)      # 2 prompt + 2 completion - 1 rows, 40 layers, top-8 sorted


def _commit_and_request(client, job_id, hotkey="5Miner", digest="ab" * 32):
    """A commit job delivered by ``hotkey``, then its reveal requested."""
    at = int(time.time())
    client.post("/rl/trainer/tinker/jobs", json=_job(job_id), headers=AUTH)
    [job] = client.post("/rl/tinker/lease", json=_miner(max_jobs=1, miner_hotkey=hotkey, at=at)).json()["jobs"]
    assert job["routing"] == "commit"
    seqs = [{"tokens": [5, 6], "logprobs": [-0.1, -0.2], "stop_reason": "stop", "routing_sha256": digest}]
    assert client.post("/rl/tinker/submit", json=_miner(job_id=job_id, sequences=seqs, miner_hotkey=hotkey,
                                                        at=at)).json() == {"ok": True}
    assert client.post("/rl/trainer/tinker/routing-requests", json={"job_id": job_id, "index": 0},
                       headers=AUTH).json() == {"ok": True}


def _failures(pay, hotkey):
    import asyncio

    return len(asyncio.run(pay.miner_states.get(hotkey)).confirmed_failures)


def test_an_invalid_reveal_is_a_confirmed_failure(tmp_path):
    import asyncio

    app, pay, _ = _replay_market(tmp_path)
    with TestClient(app) as client:
        _commit_and_request(client, "j1")
        bad = client.post("/rl/tinker/routing", json=_miner(job_id="j1", index=0, routing="not-a-routing"))
        assert bad.json() == {"ok": False, "error": "invalid"}
        asyncio.run(app.state.strike_pending())
        assert _failures(pay, "5Miner") == 1


def test_two_missed_reveals_are_a_confirmed_failure(tmp_path):
    import asyncio

    app, pay, clock = _replay_market(tmp_path)
    with TestClient(app) as client:
        _commit_and_request(client, "j1")
        clock.t += 601
        app.state.reveals.sweep()
        asyncio.run(app.state.strike_pending())
        assert _failures(pay, "5Miner") == 0, "one miss in 16 requests is not a failure"
        _commit_and_request(client, "j2")
        clock.t += 601
        app.state.reveals.sweep()
        asyncio.run(app.state.strike_pending())
        assert _failures(pay, "5Miner") == 1


def test_a_failing_group_window_is_a_confirmed_failure(tmp_path):
    import asyncio

    app, pay, _ = _replay_market(tmp_path)
    assert (app.state.groups.size, app.state.groups.threshold) == (16, 0.0030)
    assert app.state.groups.min_cells == 32768 * 40            # the window also waits for 32768 rows
    with TestClient(app) as client:
        for i in range(16):
            _commit_and_request(client, f"j{i}")
            assert client.post("/rl/trainer/tinker/routing-stats", json={
                "job_id": f"j{i}", "index": 0, "cells_over": 410, "cells": 82000}, headers=AUTH).json() == {"ok": True}
        asyncio.run(app.state.strike_pending())
        assert _failures(pay, "5Miner") == 1


# ---- final-review fixes: downtime, commitment ttl, strikes --------------------------------------------------------
def test_market_downtime_leaves_pending_reveals_pending(tmp_path):
    from reliquary.moe.routing import encode_routing
    from reliquary.tinker_market.store import JobStore

    app, pay, clock = _replay_market(tmp_path)
    with TestClient(app) as client:
        _commit_and_request(client, "j1", digest=routing_sha256(QWEN4_CANON))
    store = JobStore(tmp_path / "tinker-jobs.sqlite3")
    store.mark_alive(time.time() - 1000)        # the market went quiet 1000 s ago
    store.close()
    clock.t += 1000
    app, _, _ = _replay_market(tmp_path, pay)
    with TestClient(app) as client:             # the restart takes the gap before serving reveals
        app.state.reveals.sweep()
        assert app.state.reveals.state("j1", 0) == "pending"
        reveal = _miner(job_id="j1", index=0, routing=encode_routing(QWEN4_CANON))
        assert client.post("/rl/tinker/routing", json=reveal).json() == {"ok": True}


def test_a_reveal_request_past_the_commitment_ttl_is_refused(tmp_path):
    from reliquary.tinker_market.store import JobStore

    clock = [time.time()]
    board = JobBoard(vocab_size=100, lease_s=30, routing_shape=SHAPE, store=JobStore(tmp_path / "jobs.sqlite3"),
                     clock=lambda: clock[0], commitment_ttl_s=14400.0)
    app = FastAPI()
    app.include_router(build_router(board, gateway_auth=_auth(TOKEN), validator_hotkey="5Validator", verify=False,
                                    reveals=RevealBook(tmp_path / "routing.sqlite3", base="qwen4-35b-a3b", shape=SHAPE,
                                                       deadline_s=600.0)))
    client = TestClient(app)
    _committed_job(client, at=int(clock[0]))
    clock[0] += 14401
    assert client.post("/rl/trainer/tinker/routing-requests", json={"job_id": "j1", "index": 0},
                       headers=AUTH).status_code == 404


def test_an_invalid_reveal_strikes_even_when_the_miss_window_fails(tmp_path, monkeypatch):
    import asyncio

    app, pay, _ = _replay_market(tmp_path)

    def broken(*a, **kw):
        raise RuntimeError("disk full")

    monkeypatch.setattr(app.state.misses, "record", broken)
    with TestClient(app) as client:
        _commit_and_request(client, "j1")
        client.post("/rl/tinker/routing", json=_miner(job_id="j1", index=0, routing="not-a-routing"))
        asyncio.run(app.state.strike_pending())
        assert _failures(pay, "5Miner") == 1


def test_a_strike_retried_counts_once(tmp_path):
    import asyncio

    _, pay, _ = _replay_market(tmp_path)
    asyncio.run(pay.strike("5Miner", failure_id="f" * 64))
    asyncio.run(pay.strike("5Miner", failure_id="f" * 64))
    assert _failures(pay, "5Miner") == 1
    asyncio.run(pay.strike("5Miner"))
    asyncio.run(pay.strike("5Miner"))
    assert _failures(pay, "5Miner") == 3, "without an id each call is its own failure"


def test_a_failing_strike_does_not_block_the_next(tmp_path):
    import asyncio

    app, pay, _ = _replay_market(tmp_path)
    app.state.misses.queue_strike("5Bad", "qwen4-35b-a3b", "a" * 64)
    app.state.misses.queue_strike("5Good", "qwen4-35b-a3b", "b" * 64)
    strike = pay.strike

    async def flaky(hotkey, failure_id=None):
        if hotkey == "5Bad":
            raise OSError("records unreachable")
        await strike(hotkey, failure_id=failure_id)

    pay.strike = flaky
    asyncio.run(app.state.strike_pending())
    assert _failures(pay, "5Good") == 1
    assert [s.hotkey for s in app.state.misses.strikes()] == ["5Bad"], "kept for the next pass"
    pay.strike = strike
    asyncio.run(app.state.strike_pending())
    assert _failures(pay, "5Bad") == 1 and app.state.misses.strikes() == []


def test_a_window_decision_survives_a_restart_before_its_strike(tmp_path):
    import asyncio

    app, pay, clock = _replay_market(tmp_path)
    with TestClient(app) as client:
        for job_id in ("j1", "j2"):
            _commit_and_request(client, job_id)
            clock.t += 601
            app.state.reveals.sweep()            # two misses: the window fails, no strike yet
    app, _, _ = _replay_market(tmp_path, pay)
    asyncio.run(app.state.strike_pending())
    assert _failures(pay, "5Miner") == 1


# ---- LoRA market phase 1 --------------------------------------------------------------------------------------

def test_heartbeat_lease_records_contact_without_jobs():
    client, board, _ = _client()
    reply = client.post("/rl/tinker/lease", json=_miner(max_jobs=0, free_tokens=50_000, max_context=8192))
    assert reply.status_code == 200 and reply.json()["jobs"] == []
    assert "5Miner" in board._contact


def test_lease_route_passes_free_tokens():
    client, board, _ = _client()
    client.post("/rl/trainer/tinker/jobs", json=_job("small"), headers=AUTH)
    assert len(client.post("/rl/tinker/lease", json=_miner(max_jobs=1, free_tokens=100)).json()["jobs"]) == 1
    big = _job("big") | {"max_tokens": 1000}
    client.post("/rl/trainer/tinker/jobs", json=big, headers=AUTH)
    assert client.post("/rl/tinker/lease", json=_miner(max_jobs=1, free_tokens=100)).json()["jobs"] == []
    assert len(client.post("/rl/tinker/lease", json=_miner(max_jobs=1, free_tokens=5000)).json()["jobs"]) == 1


def test_usd_ask_route_posts_to_the_admission():
    client, board, _ = _client()
    posted = []

    class Pricing:
        mode = "on"

        def post_usd(self, hk, usd):
            posted.append((hk, usd))

        def view(self, hk=None):
            return {"pricing": "on"}

    board.pricing = Pricing()
    reply = client.post("/rl/tinker/ask", json=_miner(micro_usd_per_munits=200_000))
    assert reply.json()["accepted"] is True and posted == [("5Miner", 0.2)]


def test_not_admitted_lease_names_the_cutoff():
    client, board, _ = _client()

    class Pricing:
        mode, applied = "on", True

        def admit(self, hk):
            return "not_admitted"

        def refusal_detail(self, hk):
            return {"error": "not_admitted", "cutoff_usd_per_munits": 0.1}

    board.pricing = Pricing()
    client.post("/rl/trainer/tinker/jobs", json=_job(), headers=AUTH)
    reply = client.post("/rl/tinker/lease", json=_miner(max_jobs=1, wait_s=0)).json()
    assert reply["jobs"] == [] and reply["reason"] == "not_admitted" and reply["cutoff_usd_per_munits"] == 0.1


def test_a_poller_with_only_reserved_jobs_free_does_not_spin():
    client, board, _ = _client()
    board.rank = lambda free, miner, held, tokens: [j for j in free if miner == "5A" or j.job_id != "r"]
    client.post("/rl/trainer/tinker/jobs", json=_job("r"), headers=AUTH)
    calls = []
    real = board.lease
    board.lease = lambda *a, **k: calls.append(1) or real(*a, **k)
    t0 = time.monotonic()
    reply = client.post("/rl/tinker/lease", json=_miner(max_jobs=1, wait_s=3)).json()
    assert reply["jobs"] == [] and 2.5 <= time.monotonic() - t0 < 4.5
    assert len(calls) <= 5


def test_observe_mode_counts_an_invalid_reveal_without_striking(tmp_path, monkeypatch):
    import asyncio

    monkeypatch.setenv("RELIQUARY_ROUTING_STRIKES", "observe")
    app, pay, _ = _replay_market(tmp_path)
    with TestClient(app) as client:
        _commit_and_request(client, "j1")
        client.post("/rl/tinker/routing", json=_miner(job_id="j1", index=0, routing="not-a-routing"))
        asyncio.run(app.state.strike_pending())
        assert _failures(pay, "5Miner") == 0
        assert app.state.misses.observed() == 1 and app.state.misses.strikes() == []
