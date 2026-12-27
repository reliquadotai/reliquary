"""Eval and batch orders on a base market, with an optional adapter."""
from __future__ import annotations

import asyncio
import hashlib
import json
import time

import pytest

import tests.unit.test_admin_eval_jobs as base_tests
from reliquary.adapters.registry import AdapterRegistry, MemoryBlobs
from reliquary.eval import qualification as qual
from reliquary.models.registry import FAMILIES
from tests.unit.test_admin_eval_jobs import admin  # noqa: F401
from tests.unit.test_adapters_validate import SHAPES, make
from tests.unit.test_jobs_cli import registry  # noqa: F401
from tests.unit.test_order_pinned import SAMPLING, SET_ID, _order, pins  # noqa: F401

FAMILY = next(f for f in FAMILIES if f.id == "qwen4-35b-a3b")
QWEN4 = FAMILY.bases[0].repo
REV = "c" * 40


class _Tok:
    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize, enable_thinking):
        return "|".join(m["content"] for m in messages)

    def encode(self, text, add_special_tokens):
        return [len(text) % 7, 1, 2]


@pytest.fixture
def market(monkeypatch, tmp_path):
    adapters = AdapterRegistry(MemoryBlobs(), clock=lambda: 7.0)
    real = base_tests.create_admin_app
    monkeypatch.setattr(base_tests, "create_admin_app", lambda **kw: real(
        **kw, adapter_registry=adapters, upload_tokenizer=lambda m, r: (_Tok(), 1000),
        market_signals=_signals))
    monkeypatch.setenv("RELIQUARY_BASE_MARKETS", QWEN4)
    adapters.root = tmp_path
    return adapters


async def _signals(model, revision):
    return {"fleet_units_s": 10.0, "committed": {"t": {"remaining_units": 100.0}}}


def _ready(adapters, *, account="acct", visibility="private", revision=REV):
    from reliquary.adapters.registry import ingest_upload

    folder = make(adapters.root, name=f"src-{account}")
    entry = ingest_upload(adapters, tar_or_dir_bytes=folder, account=account, family=FAMILY, base_shapes=SHAPES,
                          base_repo=QWEN4, base_revision=revision, visibility=visibility)
    return adapters.mark(entry.sha256, "ready")


def _market_order(**kw):
    return _order(model=QWEN4, **kw)


def test_market_order_record_carries_adapter_and_deadline(market, admin, pins):  # noqa: F811
    entry = _ready(market)
    assert entry.status == "ready"
    created = admin("POST", "/admin/v1/jobs", _market_order(adapter=entry.sha256, account="acct"))
    assert created.status_code == 201, created.text
    record = asyncio.run(qual.EvalJobStore().read("order-eval-p1"))
    assert record["adapter"] == {"sha256": entry.sha256, "rank": entry.rank}
    assert record["base_market"] is True and record["account"] == "acct"
    expected_units = 5 * 4 * (512 + 3)
    wait = max(900.0, 3 * (100.0 + expected_units) / 10.0)
    assert abs(record["deadline_at"] - wait - time.time()) < 60
    params = admin.registry["entries"]["order-eval-p1"].params
    assert params["base_market"] is True and params["adapter_sha256"] == entry.sha256
    assert params["deadline_at"] == record["deadline_at"]
    # The job draws from the set itself; its token ids are an artifact the manifest names.
    from reliquary.eval import prompt_source as ps
    from reliquary.eval.storage import SubnetEvalStore
    from reliquary.infrastructure import corpus_job_store as job_store

    job, _ = asyncio.run(job_store.read_job("order-eval-p1"))
    assert ps.parse_eval_source(job.prompt_source).set_id == SET_ID
    market = job.market
    assert market["adapter"] == record["adapter"] and market["deadline_at"] == record["deadline_at"]
    artifact = asyncio.run(SubnetEvalStore().get_bytes(market["prompt_ids"]["key"]))
    assert hashlib.sha256(artifact).hexdigest() == market["prompt_ids"]["sha256"]
    assert market["prompt_ids"]["key"].endswith(f"/{SET_ID}/market-ids/{market['prompt_ids']['sha256']}.jsonl")
    lines = [json.loads(x) for x in artifact.splitlines()]
    assert [x["prompt_index"] for x in lines] == list(range(5)) and all(x["prompt_token_ids"] for x in lines)
    # The order control never serves it.
    from reliquary.validator.eval_control import order_job_refusal

    assert "base market" in order_job_refusal(admin.registry["entries"]["order-eval-p1"], job)
    assert admin("POST", "/admin/v1/jobs", _market_order(adapter=entry.sha256, account="acct")).status_code == 200


def test_market_order_without_adapter_records_none(market, admin, pins):  # noqa: F811
    assert admin("POST", "/admin/v1/jobs", _market_order()).status_code == 201
    record = asyncio.run(qual.EvalJobStore().read("order-eval-p1"))
    assert record["adapter"] is None and record["base_market"] is True
    assert "adapter_sha256" not in admin.registry["entries"]["order-eval-p1"].params


def test_private_adapter_of_another_account_is_refused(market, admin, pins):  # noqa: F811
    entry = _ready(market)
    refused = admin("POST", "/admin/v1/jobs", _market_order(adapter=entry.sha256, account="other"))
    assert refused.status_code == 400 and "adapter not yours" in refused.text
    unknown = admin("POST", "/admin/v1/jobs", _market_order(adapter="a" * 64, account="acct"))
    assert unknown.status_code == 400 and "adapter not ready" in unknown.text


def test_adapter_on_base_without_market_is_refused(market, admin, pins, monkeypatch):  # noqa: F811
    entry = _ready(market)
    monkeypatch.setenv("RELIQUARY_BASE_MARKETS", "")
    refused = admin("POST", "/admin/v1/jobs", _market_order(adapter=entry.sha256, account="acct"))
    assert refused.status_code == 400 and "adapters need a base market" in refused.text


def test_order_on_base_without_market_is_unchanged(market, admin, pins, monkeypatch):  # noqa: F811
    monkeypatch.setenv("RELIQUARY_BASE_MARKETS", "")
    assert admin("POST", "/admin/v1/jobs", _order()).status_code == 201
    record = asyncio.run(qual.EvalJobStore().read("order-eval-p1"))
    assert set(record) == {
        "schema", "job_id", "kind", "pin", "source", "contract_environment", "samples", "n", "min_new_tokens",
        "sampling", "max_new_tokens", "max_prompt_tokens", "thinking", "episode", "draw", "judge", "seed",
        "audit_q"}
    params = admin.registry["entries"]["order-eval-p1"].params
    assert not {"base_market", "deadline_at", "adapter_sha256"} & set(params)
    assert record["source"] == {"set_id": SET_ID, "problems": 5}
    from reliquary.infrastructure import corpus_job_store as job_store

    job, _ = asyncio.run(job_store.read_job("order-eval-p1"))
    assert job.market is None and "market" not in job.to_contract()


def test_market_order_needs_a_forced_draw(market, admin, pins):  # noqa: F811
    refused = admin("POST", "/admin/v1/jobs", _market_order(draw=None))
    assert refused.status_code == 400


def test_a_greedy_market_order_is_refused_at_intake(market, admin, pins):  # noqa: F811
    greedy = admin("POST", "/admin/v1/jobs", _market_order(sampling={**SAMPLING, "top_k": 1}))
    assert greedy.status_code == 400 and "greedy" in greedy.text
    assert "order-eval-p1" not in admin.registry["entries"]
    review = admin("POST", "/admin/v1/jobs/validate", _market_order(sampling={**SAMPLING, "top_k": 1}))
    assert review.status_code == 400 and "greedy" in review.text


def test_a_reviewed_market_order_creates_with_its_manifest_sha(market, admin, pins, monkeypatch):  # noqa: F811
    entry = _ready(market)
    body = _market_order(adapter=entry.sha256, account="acct")
    review = admin("POST", "/admin/v1/jobs/validate", body)
    assert review.status_code == 200, review.text
    contract = review.json()
    assert contract["manifest"]["market"]["adapter"] == {"sha256": entry.sha256, "rank": entry.rank}
    assert "order-eval-p1" not in admin.registry["entries"]
    from reliquary.base_market import intake

    real = intake.deadline_for
    monkeypatch.setattr(intake, "deadline_for", lambda *a, **kw: real(*a, **kw) + 30)  # the create's quote moved
    created = admin("POST", "/admin/v1/jobs", {**body, "manifest_sha256": contract["manifest_sha256"]})
    assert created.status_code == 201, created.text
    from reliquary.infrastructure import corpus_job_store as job_store

    job, _ = asyncio.run(job_store.read_job("order-eval-p1"))
    assert job.market["deadline_at"] == contract["manifest"]["market"]["deadline_at"]
    refused = admin("POST", "/admin/v1/jobs/validate", _market_order(adapter=entry.sha256, account="other"))
    assert refused.status_code == 400 and "adapter not yours" in refused.text, "validate checks the adapter"
