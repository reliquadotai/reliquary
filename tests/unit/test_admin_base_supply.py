"""The base supply: a plan of stock shards, the next shard's base order created whenever none is active."""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace

from tests.unit.test_admin_eval_jobs import MODEL, REVISION, admin  # noqa: F401
from tests.unit.test_jobs_cli import registry  # noqa: F401
from tests.unit.test_order_pinned import pins  # noqa: F401

FIRST, SECOND = "base-s7-verifiable-0000", "base-s7-open-0001"


def _publish(set_id, *, count=3, n=4):
    from reliquary.eval.storage import SubnetEvalStore, subnet_key

    rows = [{"problem_id": f"{set_id}-{i:06d}", "env": "numina", "set_id": set_id, "interaction": "single_turn",
             "messages": [{"role": "user", "content": f"What is {i} + 1?"}]} for i in range(count)]
    body = b"".join(json.dumps(r, sort_keys=True).encode() + b"\n" for r in rows)
    card = {"schema": "reliquary/eval-set/v1", "set_id": set_id, "env": "base", "source": "base-stock",
            "source_kind": "base_stock", "interaction": "single_turn", "count": count, "n": n}
    store = SubnetEvalStore()

    async def put():
        await store.put_bytes(subnet_key(set_id, "prompts.jsonl"), body)
        await store.put_bytes(subnet_key(set_id, "set.json"), json.dumps(card).encode())

    asyncio.run(put())


def _plan(**kw):
    return {"model": MODEL, "revision": REVISION, "max_new_tokens": 16384, "thinking": True,
            "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "shards": [FIRST, SECOND], **kw}


def _supply(admin):  # noqa: F811
    return asyncio.run(admin.app.state.base_supply_once())


def _retire(admin, job_id):  # noqa: F811
    entries = admin.registry["entries"]
    entries[job_id] = replace(entries[job_id], status="retired", retired_at=1)


def test_no_plan_creates_nothing(admin, pins):  # noqa: F811
    assert _supply(admin) is None
    status = admin("GET", "/admin/v1/base")
    assert status.status_code == 200 and status.json() == {"active": None, "market": None, "plan": None}


def test_the_plan_runs_its_shards_in_order_one_at_a_time(admin, pins):  # noqa: F811
    _publish(FIRST, n=4)
    _publish(SECOND, n=1)
    assert admin("PUT", "/admin/v1/base/plan", _plan()).status_code == 200
    assert _supply(admin) == f"order-gen-{FIRST}"
    entry = admin.registry["entries"][f"order-gen-{FIRST}"]
    assert entry.params["pricing"] == "base" and entry.params["cap"] == 0.0
    assert _supply(admin) is None                                     # one base order at a time
    status = admin("GET", "/admin/v1/base").json()
    assert status["active"] == {"job_id": f"order-gen-{FIRST}", "task_id": entry.task_id,
                                "model": MODEL, "revision": REVISION}
    assert status["plan"]["started"] == 1 and status["plan"]["next"] == SECOND
    _retire(admin, f"order-gen-{FIRST}")                              # the shard ended
    assert _supply(admin) == f"order-gen-{SECOND}"
    from reliquary.infrastructure import corpus_job_store as job_store

    job, _ = asyncio.run(job_store.read_job(f"order-gen-{SECOND}"))
    assert job.slots_per_prompt == 1 and job.sampling.max_new_tokens == 16384      # the card's n
    _retire(admin, f"order-gen-{SECOND}")
    assert _supply(admin) is None                                     # exhausted
    assert admin("GET", "/admin/v1/base").json()["active"] is None


def test_an_unpublished_shard_holds_the_walk(admin, pins):  # noqa: F811
    _publish(SECOND, n=1)
    assert admin("PUT", "/admin/v1/base/plan", _plan()).status_code == 200
    assert _supply(admin) is None
    assert not [k for k in admin.registry["entries"] if k.startswith("order-gen-base")]
    _publish(FIRST)
    assert _supply(admin) == f"order-gen-{FIRST}"


def test_a_paused_plan_creates_nothing(admin, pins):  # noqa: F811
    _publish(FIRST)
    assert admin("PUT", "/admin/v1/base/plan", _plan(paused=True)).status_code == 200
    assert _supply(admin) is None


def test_a_bad_plan_is_refused(admin):  # noqa: F811
    for bad in (_plan(shards=[FIRST, FIRST]), _plan(revision="main"), _plan(shards=[]), _plan(cap=0.1),
                _plan(shards=[""]), _plan(shards=["x" * 101]), _plan(shards=["Base/s7"])):
        assert admin("PUT", "/admin/v1/base/plan", bad).status_code == 422, bad


def test_an_operator_base_order_is_left_alone(admin, pins):  # noqa: F811
    from tests.unit.test_admin_base_order import _base_order

    assert admin("POST", "/admin/v1/jobs", _base_order()).status_code == 201
    _publish(FIRST)
    assert admin("PUT", "/admin/v1/base/plan", _plan()).status_code == 200
    assert _supply(admin) is None                                     # another base order is active
    assert admin("GET", "/admin/v1/base").json()["active"]["job_id"] == "order-gen-base-1"


def test_a_shard_left_half_created_under_other_terms_is_skipped(admin, pins):  # noqa: F811
    _publish(FIRST, n=4)
    _publish(SECOND, n=1)
    assert admin("PUT", "/admin/v1/base/plan", _plan()).status_code == 200
    assert _supply(admin) == f"order-gen-{FIRST}"
    del admin.registry["entries"][f"order-gen-{FIRST}"]               # its registry write was lost
    assert admin("PUT", "/admin/v1/base/plan", _plan(max_new_tokens=8192)).status_code == 200
    assert _supply(admin) == f"order-gen-{SECOND}"                    # the first cannot be made as the plan says


def test_a_corrupt_stored_plan_can_be_replaced(admin, pins):  # noqa: F811
    from reliquary.admin import base_supply as supply
    from reliquary.infrastructure.corpus_job_store import _put

    asyncio.run(_put(supply.PLAN_KEY, b'{"model": "x", "unknown": 1}', None))
    assert admin("PUT", "/admin/v1/base/plan", _plan()).status_code == 200
    assert admin("GET", "/admin/v1/base").json()["plan"]["shards"] == 2


# ---- the base task on a base market (LoRA market phase 2b) ---------------------------------------------------------

from tests.unit.test_admin_market_orders import QWEN4, market  # noqa: E402,F401


def test_a_plan_on_a_market_base_creates_each_shard_as_a_market_order(market, admin, pins):  # noqa: F811
    from reliquary.infrastructure import corpus_job_store as job_store
    from reliquary.shared.task_registry import validate_entry
    from reliquary.validator.eval_control import order_job_refusal

    _publish(FIRST, n=4)
    assert admin("PUT", "/admin/v1/base/plan", _plan(model=QWEN4)).status_code == 200
    job_id = f"order-gen-{FIRST}"
    assert _supply(admin) == job_id
    entry = admin.registry["entries"][job_id]
    assert entry.params["pricing"] == "base" and entry.params["cap"] == 0.0 and entry.params["audit_q"] == 0.02
    assert entry.params["base_market"] is True
    validate_entry(entry)
    job, _ = asyncio.run(job_store.read_job(job_id))
    assert job.market["prompt_ids"]["sha256"] and job.slots_per_prompt == 4
    assert order_job_refusal(entry, job) == "a base market order is served by its market"
    status = admin("GET", "/admin/v1/base").json()
    # No order-control audit card for it: the market's audit pool audits it.
    assert status["active"] is None
    assert status["market"] == {"job_id": job_id, "task_id": entry.task_id, "model": QWEN4, "revision": REVISION}
    assert status["plan"]["served_by"] == "market"


def test_switching_the_plan_to_the_market_base_never_makes_a_shard_twice(market, admin, pins):  # noqa: F811
    _publish(FIRST, n=4)
    _publish(SECOND, n=1)
    assert admin("PUT", "/admin/v1/base/plan", _plan()).status_code == 200
    assert _supply(admin) == f"order-gen-{FIRST}"                      # the order control's
    first = admin.registry["entries"][f"order-gen-{FIRST}"]
    assert "base_market" not in first.params
    assert admin("GET", "/admin/v1/base").json()["plan"]["served_by"] == "order_control"
    assert admin("PUT", "/admin/v1/base/plan", _plan(model=QWEN4)).status_code == 200
    assert _supply(admin) is None                                     # the running shard ends first
    status = admin("GET", "/admin/v1/base").json()
    assert status["active"]["job_id"] == f"order-gen-{FIRST}" and status["market"] is None
    _retire(admin, f"order-gen-{FIRST}")
    assert _supply(admin) == f"order-gen-{SECOND}"
    second = admin.registry["entries"][f"order-gen-{SECOND}"]
    assert second.params["base_market"] is True
    assert admin.registry["entries"][f"order-gen-{FIRST}"].status == "retired"
    _retire(admin, f"order-gen-{SECOND}")
    assert _supply(admin) is None                                     # exhausted: the first is never made again
    assert {k for k in admin.registry["entries"] if k.startswith("order-gen-base")} == {
        f"order-gen-{FIRST}", f"order-gen-{SECOND}"}
