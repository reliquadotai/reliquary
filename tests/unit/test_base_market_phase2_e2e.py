"""End to end on one per-base market (LoRA market phase 2): an uploaded Qwen4 adapter load-tested to ready, then an
eval order and a batch order on it, served by two miners and audited by one executor.

Real: the admin app (adapter upload, load-test verdict, market order intake), the base market (board, admission,
order sources, audit coordinator, reveal book, ledger), the audit executor's load test, the record and job stores
over one fake bucket, grading's reader and the v3 delivery. Faked at the edges: the bucket, the clock, the drand
round, the miners (tokens and routing), the executor's model and its scores (crafted diagnostics)."""
from __future__ import annotations

import asyncio
import io
import json
import tarfile
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

import tests.unit.test_admin_eval_jobs as base_tests
from reliquary.adapters.registry import AdapterRegistry, MemoryBlobs
from reliquary.admin.service import token_sha256
from reliquary.base_market import audit as audit_module
from reliquary.base_market.audit import HOLD_S, trust_doc_id
from reliquary.base_market.pay import usd_to_share
from reliquary.base_market.runtime import BaseMarket, OrderRuntime, build_base_app
from reliquary.base_market.trust import TrustRamp
from reliquary.infrastructure import corpus_executor_store as executors
from reliquary.infrastructure import corpus_job_store as job_store
from reliquary.infrastructure import corpus_record_store as record_store
from reliquary.models.registry import FAMILIES
from reliquary.moe.routing import RoutingShape, canonical_routing, encode_routing, routing_sha256
from tests.unit.test_adapters_validate import SHAPES, make
from tests.unit.test_admin_eval_jobs import admin  # noqa: F401
from tests.unit.test_jobs_cli import registry  # noqa: F401
from tests.unit.test_order_pinned import _order, pins  # noqa: F401

FAMILY = next(f for f in FAMILIES if f.id == "qwen4-35b-a3b")
QWEN4, REV = FAMILY.bases[0].repo, FAMILY.bases[0].revision
BASE = f"{QWEN4}@{REV}"
EOS = 151645
TOKEN = "exec-token"
ADMIN_URL = "https://admin.test"
RATE = {"usd_per_alpha": 1.0, "miner_alpha_per_period": 100.0}
OFFERS = {"5MinerA": 0.20, "5MinerB": 0.30}
RAND = "5e" * 32
GOOD = {"positions": 100, "stochastic": 50, "exact": 100, "max_miss": 0.0, "last_miss": 0.0}
DRIFT = {"positions": 100, "stochastic": 50, "exact": 90, "max_miss": 0.5, "last_miss": 0.0}   # over the floor
EVAL, BATCH = "order-eval-p1", "order-gen-p1"


class Clock:
    def __init__(self):
        self.t = time.time()

    def __call__(self):
        return self.t


class _Tok:
    """The admin's chat template for the eval set's messages."""

    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize, enable_thinking):
        return "|".join(m["content"] for m in messages)

    def encode(self, text, add_special_tokens):
        return [len(text) % 7 + 10, 11, 12]


class _Model(torch.nn.Module):
    """The executor's weights: one forward on the load test's prompt."""

    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4)

    def forward(self, input_ids=None):
        return input_ids


class Bridge:
    """The executor's HTTPS: absolute admin URLs to the admin app, relative paths to the base market."""

    def __init__(self, admin_client, market_client):
        self.admin, self.market = admin_client, market_client

    async def post(self, url, json=None, headers=None, timeout=None):
        if url.startswith(ADMIN_URL):
            return self.admin.post(url[len(ADMIN_URL):], json=json, headers=headers)
        return self.market.post(url, json=json, headers=headers)


def _upload_set(n=8):
    """A batch's token-id prompt file on the base (``orders.uploads``' set shape)."""
    from reliquary.eval.storage import SubnetEvalStore, subnet_key

    rows = [{"problem_id": f"r-{i}", "custom_id": f"r-{i}", "prompt_token_ids": [20, 21, 30 + i]} for i in range(n)]
    body = b"".join(json.dumps(r, sort_keys=True).encode() + b"\n" for r in rows)
    card = {"schema": "reliquary/eval-set/v1", "set_id": "up-0123456789abcdef01234567", "source_kind": "upload",
            "source": "upload", "env": None, "count": n, "model": QWEN4, "revision": REV, "graded": False,
            "sampling": {}, "prompt_tokens_max": 3}
    store = SubnetEvalStore()

    async def put():
        await store.put_bytes(subnet_key(card["set_id"], "prompts.jsonl"), body)
        await store.put_bytes(subnet_key(card["set_id"], "set.json"), json.dumps(card).encode())

    asyncio.run(put())
    return card["set_id"]


@pytest.fixture
def world(monkeypatch, tmp_path):
    """The adapter registry and the base market, wired into the admin app the ``admin`` fixture builds."""
    clock = Clock()
    blobs = MemoryBlobs()
    adapters = AdapterRegistry(blobs, clock=clock)
    holder: dict = {}

    async def signals(model, revision):
        return holder["market"].signals()

    real = base_tests.create_admin_app
    monkeypatch.setattr(base_tests, "create_admin_app", lambda **kw: real(
        **kw, adapter_registry=adapters, base_shapes=lambda repo, rev: SHAPES,
        upload_tokenizer=lambda m, r: (_Tok(), 1000), market_signals=signals))
    monkeypatch.setenv("RELIQUARY_BASE_MARKETS", QWEN4)
    monkeypatch.setenv("RELIQUARY_AUDIT_EXECUTOR_TOKEN", TOKEN)
    return SimpleNamespace(clock=clock, blobs=blobs, adapters=adapters, holder=holder, root=tmp_path)


def _market(world):
    """The base's market with ``__main__``'s own order and audit wiring, its stores on the fake bucket."""
    from reliquary.base_market.__main__ import base_tasks, make_market_order, market_audit
    from reliquary.infrastructure import task_registry_store
    from reliquary.infrastructure.corpus_job_store import BucketJobStore

    jobs = BucketJobStore()
    holder = world.holder

    async def read_tasks():
        entries, _ = await task_registry_store.read_registry(strict=False)
        return base_tasks(entries, QWEN4, REV)

    async def decoder(eos):
        return lambda tokens: " ".join(map(str, tokens))

    def make_order(task) -> OrderRuntime:
        return make_market_order(task, market=holder["market"], jobs=jobs, decoder=decoder, registry=world.adapters,
                                 archives=lambda task: None)

    market = BaseMarket(QWEN4, REV, state_dir=world.root / "market", read_tasks=read_tasks, make_order=make_order,
                        factors=FAMILY.market_factors, vocab_size=152_000, ceiling_usd=0.50, pay_mode="on",
                        trust=TrustRamp(start_units=20.0), clock=world.clock, **RATE)
    holder["market"] = market
    market_audit(market, registry=world.adapters, randomness=lambda received_at: RAND)
    asyncio.run(market.refresh())
    return market


def _executor(world, bridge):
    from reliquary.validator.corpus_audit_executor import BASE_MARKET_AUDIT_PREFIX, AdapterCache, AuditExecutor

    def fetch(url):                               # the signed URL of the private bucket
        assert url.startswith("memory://")
        return world.blobs.get(url[len("memory://"):].split("?")[0])

    attached = []

    def attach(model, path):
        assert sorted(p.name for p in path.iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]
        attached.append(path.name)
        return lambda: None

    ex = AuditExecutor(http=bridge, executor_id="exec1", token=TOKEN, model_id=QWEN4, model_revision=REV,
                       prefix=BASE_MARKET_AUDIT_PREFIX, base_market=True, admin_url=ADMIN_URL,
                       adapters=AdapterCache(world.root / "adapter-cache", fetch), attach=attach)
    ex._models = {"bfloat16": _Model()}
    ex.attached = attached
    return ex


def _miner(hk, **kw):
    return {"miner_hotkey": hk, "at": int(time.time()), "signature": "00"} | kw


SHAPE = RoutingShape(layers=FAMILY.shape.num_layers, top_k=FAMILY.moe_audit.top_k, experts=FAMILY.shape.experts)


def _routing(rows):
    return canonical_routing(np.tile(np.arange(SHAPE.top_k), (rows, SHAPE.layers, 1)), SHAPE, rows)


class Miners:
    """Two miners: lease, generate (tokens and a routing commitment), reveal what is asked."""

    def __init__(self, client):
        self.client = client
        self.routings: dict[tuple[str, int], bytes] = {}
        self.jobs: dict[str, list[dict]] = {hk: [] for hk in OFFERS}

    def ask(self):
        for hk, usd in OFFERS.items():
            got = self.client.post("/rl/tinker/ask", json=_miner(hk, micro_usd_per_munits=int(usd * 1e6)))
            assert got.json()["accepted"], got.text

    def work(self, hk, max_jobs):
        jobs = self.client.post("/rl/tinker/lease", json=_miner(hk, max_jobs=max_jobs, free_tokens=1_000_000))
        jobs = jobs.json()["jobs"]
        for job in jobs:
            seqs = []
            for k in range(job["num_samples"]):
                slot = job.get("rollout_start", 0) + k
                tokens = [100 + slot, 200 + len(job["prompt_tokens"]), EOS]
                canonical = _routing(len(job["prompt_tokens"]) + len(tokens) - 1)
                self.routings[(job["job_id"], k)] = canonical
                seqs.append({"tokens": tokens, "logprobs": [-0.1] * len(tokens), "stop_reason": "stop",
                             "routing_sha256": routing_sha256(canonical)})
            done = self.client.post("/rl/tinker/submit", json=_miner(hk, job_id=job["job_id"], sequences=seqs))
            assert done.status_code == 200, done.text
            self.jobs[hk].append(job)
        return jobs

    def reveal(self):
        for hk in OFFERS:
            asked = self.client.post("/rl/tinker/routing-requests", json=_miner(hk)).json()["requests"]
            for req in asked:
                text = encode_routing(self.routings[(req["job_id"], req["index"])])
                got = self.client.post("/rl/tinker/routing", json=_miner(hk, routing=text, **req))
                assert got.json() == {"ok": True}, got.text


def _tar(folder):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for f in sorted(folder.iterdir()):
            tar.add(f, arcname=f.name)
    return buf.getvalue()


def test_eval_and_batch_on_an_uploaded_adapter_end_to_end(world, admin, pins, monkeypatch):  # noqa: F811
    import hashlib

    monkeypatch.setattr(audit_module, "SPARE_S", 0.0)      # the hold itself is what is tested

    from reliquary.corpus.delivery import LocalDirectorySink, export_delivery
    from reliquary.eval.grading import collect_job_records
    from reliquary.infrastructure.corpus_record_store import BucketRecordStore
    from reliquary.validator.corpus_job_status import stored_job_counts

    monkeypatch.setattr(record_store, "get_s3_client", lambda **kw: admin.bucket)
    market = _market(world)
    client = TestClient(build_base_app(market, validator_hotkey="5V", verify=False))
    executor = _executor(world, Bridge(admin.client, client))

    # 1. Upload: validating; the executor's load test makes it ready.
    data = _tar(make(world.root, name="src"))
    asyncio.run(LocalDirectorySink(admin.root / "p").put_bytes("adapters-in/a.tar", data))
    uploaded = admin("POST", "/admin/v1/adapters", {
        "object_key": "adapters-in/a.tar", "sha256": hashlib.sha256(data).hexdigest(), "model": QWEN4,
        "revision": REV, "account": "acct", "visibility": "private"})
    assert uploaded.status_code == 200, uploaded.text
    sha = uploaded.json()["sha256"]
    assert uploaded.json()["status"] == "validating"
    asyncio.run(executors.register_executor(
        executor_id="exec1", token_sha256=token_sha256(TOKEN), model_id=QWEN4, model_revision=REV,
        expires_at=time.time() + 3600, now=time.time(), scope="corpus"))
    assert asyncio.run(executor.step()) is True
    assert executor.attached == [sha]
    assert admin("GET", f"/admin/v1/adapters/{sha}").json()["status"] == "ready"

    # 2. An eval order (8 prompts x 2) and a batch order (8 x 1) on the adapter, both on the base market.
    on = {"model": QWEN4, "revision": REV, "adapter": sha, "account": "acct", "max_new_tokens": 16,
          "max_price_usd_per_mtoken": {"input": 1.0, "output": 5.0}}
    from reliquary.admin import service as admin_service

    monkeypatch.setenv(admin_service.COLLECTOR_RAIL_ENV, "1")    # orders on the collector rail, as in production
    monkeypatch.setenv(admin_service.DEFAULT_RAIL_ENV, "collector")
    created = admin("POST", "/admin/v1/jobs", _order("eval", prompt_count=8, samples_per_prompt=2, **on))
    assert created.status_code == 201, created.text
    batch_set = _upload_set()
    created = admin("POST", "/admin/v1/jobs", _order("gen", prompt_count=8, samples_per_prompt=1, env="upload",
                                                     eval_set_id=batch_set, **on))
    assert created.status_code == 201, created.text
    asyncio.run(market.refresh())
    assert sorted(market.orders) == [EVAL, BATCH]
    for task_id in (EVAL, BATCH):                               # paid as bid by the payer: a nominal cap
        entry = admin.registry["entries"][task_id]
        assert float(entry.params["cap"]) == admin_service.COLLECTOR_MARKET_CAP and "cap_max" not in entry.params
    for runtime in market.orders.values():                      # pay as bid: the market pays "on"
        settler, first = runtime.pay.settler, runtime.task.params["payout_rail_from"]
        assert settler._pay_as_bid and settler._collector_from == first      # the registry's word, not the market's
    orphan = market.make_order(replace(market.orders[EVAL].task, task_id="order-eval-p9", job_id="order-eval-p9"))
    with pytest.raises(ValueError, match="has no manifest"):
        asyncio.run(orphan.source_factory())
    asyncio.run(market.upkeep_once())
    queued = list(market.board._jobs.values())
    assert sorted((j.order_id, j.num_samples) for j in queued) == [(EVAL, 2)] * 8 + [(BATCH, 1)] * 8
    status = client.get(f"/corpus/jobs/{EVAL}/status").json()          # what the platform polls
    assert (status["state"], status["prompts_total"], status["submissions_accepted"], status["complete"]) == \
        ("open", 8, 0, False)
    assert client.get("/corpus/jobs/order-gen-nope/status").status_code == 404
    assert {j.adapter.sha256 for j in queued} == {sha}

    # 3. Two miners past their probation on the base lease and submit; every audited sequence is revealed and
    # scored, one eval sequence fails (drift, uncharged) and is re-issued to the other miner.
    records = BucketRecordStore()
    asyncio.run(records.write_miners(trust_doc_id(BASE), {hk: {"audited_passed": 20} for hk in OFFERS}, None))
    miners = Miners(client)
    miners.ask()
    market.tick()          # a new miner's trust covers a job in flight: the cheaper alone falls short of demand
    for _ in range(20):
        if not any(j.leased_by is None for j in market.board._jobs.values()):
            break
        for hk in OFFERS:
            miners.work(hk, 4)
    assert not market.board._jobs, "every job leased and delivered"
    assert all(miners.jobs.values()), "both miners served"

    failed = []

    def crafted(lease):
        """GOOD diagnostics, except the first audited eval sequence (its prompt ends 11, 12)."""
        out = []
        for item in lease.items:
            target = item.tokens[1:3] == [11, 12]
            diag = DRIFT if target and not failed else GOOD
            if diag is DRIFT:
                failed.append(item.tokens[item.prompt_len] - 100)      # its draw slot
            out.append({"status": "ok", "chunks": [], "draw": diag, "routing": {"cells_over": 0, "cells": 400}})
        return out

    executor._score = crafted

    def audit_round():
        asyncio.run(market.upkeep_once())          # decisions; reveals asked
        miners.reveal()
        asyncio.run(market.upkeep_once())          # revealed: queued for the executor
        while asyncio.run(executor.step()):
            pass
        asyncio.run(market.upkeep_once())          # records, ledgers and pay documents written

    audit_round()
    assert failed, "one drawn eval sequence refused"
    [redo] = [j for j in market.board._jobs.values()]
    assert (redo.order_id, redo.num_samples, redo.rollout_start, len(redo.refused_by)) == (EVAL, 1, failed[0], 0), \
        "a drift is uncharged: nobody refused"
    other = next(hk for hk in OFFERS if hk not in redo.refused_by)
    assert [j["job_id"] for j in miners.work(other, 4)] == [redo.job_id]
    audit_round()
    assert not market.board._jobs

    # 4. Eval and batch alike: drawn sequences audited, the others held, then passed after the hold; the eval
    # is final and graded on every prompt.
    eval_job, _ = asyncio.run(job_store.read_job(EVAL))
    assert asyncio.run(stored_job_counts(records, EVAL, with_final=True))["final"] is False, "held eval sequences"
    before_hold = asyncio.run(stored_job_counts(records, BATCH))
    assert 0 < before_hold["unaudited"] < 8, "drawn sequences audited, the others held"
    world.clock.t += HOLD_S + 1

    async def turns():                               # verdicts finish on their own task; the next turn writes them
        for _ in range(2):
            await market.upkeep_once()
            await market._finish_task

    asyncio.run(turns())
    counts = asyncio.run(stored_job_counts(records, EVAL, with_final=True))
    assert counts["final"] is True and counts["submissions"] == counts["verdicts"] == 17, counts
    collected = asyncio.run(collect_job_records(eval_job, records))
    assert collected["samples_by_prompt"] == {p: 2 for p in range(8)} and 1 < collected["audited"] < 17
    batch_counts = asyncio.run(stored_job_counts(records, BATCH))
    assert batch_counts["unaudited"] == 0 and batch_counts["verdicts"] == 8
    status = client.get(f"/corpus/jobs/{EVAL}/status").json()
    assert (status["state"], status["complete"], status["prompts_complete"], status["prompts_exhausted"]) == \
        ("full", True, 8, 0), status
    assert status["submissions_accepted"] == status["audited"] == counts["verdicts"] and status["passed"] == 16

    # Pay documents: every passed verdict at its own miner's offer per work unit; the refusal unpaid.
    price = {hk: usd_to_share(usd, **RATE) for hk, usd in OFFERS.items()}
    verdicts = {job_id: [asyncio.run(records.read_verdict(job_id, sid))
                         for sid in asyncio.run(records.list_verdict_ids(job_id))] for job_id in (EVAL, BATCH)}
    paid = [v for vs in verdicts.values() for v in vs if v["passed"]]
    assert len(paid) == 16 + 8 and {v["hotkey"] for v in paid} == set(OFFERS)
    for v in paid:
        assert v["lease_price"] == price[v["hotkey"]] and v["adapter_sha256"] == sha and v["token_count"] > 0, v
    [refused] = [v for v in verdicts[EVAL] if not v["passed"]]
    assert "lease_price" not in refused and refused["reason"] == "draw_mismatch" and refused["penalty"] is False
    held = [v for v in verdicts[BATCH] if not v["audited"]]
    assert 0 < len(held) < 8 and len(held) == before_hold["unaudited"]

    # A v3 delivery of the batch lists its 8 rows.
    batch_job, _ = asyncio.run(job_store.read_job(BATCH))
    sink = LocalDirectorySink(world.root / "out")
    manifest = asyncio.run(export_delivery(job=batch_job, records=records, sink=sink, delivery_id="d-batch-1",
                                           schema_version=3, work_dir=world.root / "work"))
    assert manifest["rows"] == 8
    client.close()
    market.close()
