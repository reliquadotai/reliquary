"""The admin creates the base order already priced base, on a base stock shard only; no other order draws from
such a shard, and a base order draws from nothing else."""
from __future__ import annotations

import asyncio
import json

from reliquary.eval import qualification as qual
from tests.unit.test_admin_eval_jobs import MODEL, REVISION, admin  # noqa: F401
from tests.unit.test_jobs_cli import registry  # noqa: F401
from tests.unit.test_order_pinned import _on_upload, _order, pins  # noqa: F401

SHARD = "base-s7-verifiable-0000"


def _base_set(*, count=3, n=4):
    from reliquary.eval.storage import SubnetEvalStore, subnet_key

    rows = [{"problem_id": f"{SHARD}-{i:06d}", "env": "numina", "set_id": SHARD, "interaction": "single_turn",
             "messages": [{"role": "user", "content": f"What is {i} + 1?"}]} for i in range(count)]
    body = b"".join(json.dumps(r, sort_keys=True).encode() + b"\n" for r in rows)
    card = {"schema": "reliquary/eval-set/v1", "set_id": SHARD, "env": "base", "source": "base-stock",
            "source_kind": "base_stock", "interaction": "single_turn", "count": count, "n": n}
    store = SubnetEvalStore()

    async def put():
        await store.put_bytes(subnet_key(SHARD, "prompts.jsonl"), body)
        await store.put_bytes(subnet_key(SHARD, "set.json"), json.dumps(card).encode())

    asyncio.run(put())
    return SHARD


def _base_order(**kw):
    return _order("gen", job_id="order-gen-base-1", eval_set_id=_base_set(), env="base", prompt_count=3,
                  samples_per_prompt=4, max_new_tokens=16384, thinking=True,
                  sampling={"temperature": 0.6, "top_p": 0.95, "top_k": 0}, pricing="base", **kw)


def test_the_base_order_is_created_priced_base(admin, pins):  # noqa: F811
    from reliquary.shared.task_registry import validate_entry

    created = admin("POST", "/admin/v1/jobs", _base_order())
    assert created.status_code == 201, created.text
    entry = admin.registry["entries"]["order-gen-base-1"]
    assert entry.params["pricing"] == "base" and entry.params["cap"] == 0.0
    assert entry.params["audit_q"] == 0.02 and entry.params["audit_hold_seconds"] == 1800
    validate_entry(entry)
    record = asyncio.run(qual.EvalJobStore().read("order-gen-base-1"))
    assert record["kind"] == qual.GENERATION and record["audit_q"] == 0.02 and record["samples"] == 4
    # The order control serves it: the job matches its record.
    from reliquary.infrastructure import corpus_job_store as job_store
    from reliquary.validator.eval_control import order_job_refusal, qualification_refusal

    job, _ = asyncio.run(job_store.read_job("order-gen-base-1"))
    assert job.slots_per_prompt == 4 and job.sampling.max_new_tokens == 16384
    assert order_job_refusal(entry, job) is None and qualification_refusal(entry, job, record, None) is None
    assert admin("POST", "/admin/v1/jobs", _base_order()).status_code == 200          # a replay


def test_a_base_order_has_no_price_and_samples_its_audit(admin, pins):  # noqa: F811
    for change in ({"cap": 0.05}, {"audit_q": 1.0}, {"max_price_usd_per_mtoken": {"input": 0.1, "output": 0.5}}):
        refused = admin("POST", "/admin/v1/jobs", _base_order(**change))
        assert refused.status_code == 422, (change, refused.text)


def test_only_the_base_order_draws_from_a_base_stock_shard(admin, pins):  # noqa: F811
    body = {k: v for k, v in _base_order().items() if k != "pricing"}
    refused = admin("POST", "/admin/v1/jobs", body)
    assert refused.status_code == 422 and "base stock shard is drawn only by the base order" in refused.text
    evaluation = admin("POST", "/admin/v1/jobs", {**_base_order(), "job_id": "order-eval-base-1"})
    assert evaluation.status_code == 422


def test_a_base_order_draws_from_nothing_but_a_base_stock_shard(admin, pins):  # noqa: F811
    on_upload = admin("POST", "/admin/v1/jobs", {**_on_upload(admin), "pricing": "base"})
    assert on_upload.status_code == 422 and "a base order draws from a base stock shard" in on_upload.text
    on_env = admin("POST", "/admin/v1/jobs", {**_order("gen", eval_set_id=None), "pricing": "base"})
    assert on_env.status_code == 422
