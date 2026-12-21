"""Tinker orders on the admin API: declared as training orders are, their task a Tinker market's."""
from __future__ import annotations

import pytest

from reliquary.admin import training
from reliquary.admin.training import CreateLora, lora_order_digest
from reliquary.rl_orders.lora_delivery import is_lora_order
from reliquary.tinker_market.task import is_tinker_entry, tinker_task
from tests.unit.test_admin_eval_jobs import MODEL, admin  # noqa: F401
from tests.unit.test_admin_token_ceilings import rates  # noqa: F401
from tests.unit.test_jobs_cli import registry  # noqa: F401

TASK = "order-tinker-t1"


def _order(**over):
    return {"training_id": "t1", "model": MODEL, "model_revision": "a" * 40, "deadline_seconds": 86400,
            "max_price_usd_per_mtoken": 2.0, **over}


@pytest.fixture
def on(monkeypatch, request, rates):  # noqa: F811
    from reliquary.tinker_market import task

    monkeypatch.setenv(training.TRAINING_ORDERS_ENV, "on")
    monkeypatch.setattr(task, "TINKER_BASE_MODELS", frozenset({MODEL}))
    return request.getfixturevalue("admin")


def test_a_tinker_order_is_a_training_order_whose_task_is_its_market(on):
    created = on("POST", "/admin/v1/training/lora", _order())
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["task_id"] == TASK and body["order"]["mode"] == "lora"
    assert on.registry["entries"][TASK].job_id.startswith("order-tinker-")
    assert body["order"]["usd_per_alpha"] > 0 and body["created"] is True
    entry = on.registry["entries"][TASK]
    assert is_tinker_entry(entry)
    task = tinker_task(entry)
    assert task.model_id == MODEL and task.max_price is not None and task.open
    assert entry.contract["eos_token_id"] == 151645


def test_a_replay_answers_the_order_and_another_order_under_its_id_is_refused(on):
    assert on("POST", "/admin/v1/training/lora", _order()).status_code == 201
    again = on("POST", "/admin/v1/training/lora", _order())
    assert again.status_code == 200 and again.json()["created"] is False
    assert on("POST", "/admin/v1/training/lora", _order(max_price_usd_per_mtoken=3.0)).status_code == 409


def test_only_a_base_the_gateway_serves(on):
    refused = on("POST", "/admin/v1/training/lora", _order(model="someone/Unknown"))
    assert refused.status_code == 422 and refused.json()["detail"] == "model_not_served_by_lora"


def test_status_and_retire_as_a_hosted_order(on):
    on("POST", "/admin/v1/training/lora", _order())
    assert on("GET", f"/admin/v1/training/{TASK}").json()["order"]["mode"] == "lora"
    assert on("POST", f"/admin/v1/training/{TASK}/retire", {}).json()["status"] == "retired"


def test_retire_keeps_a_tinker_pods_token_for_its_final_save(on):
    import hashlib

    from tests.unit.test_admin_training import _order as _hosted_order

    assert on("POST", "/admin/v1/training/lora", _order()).status_code == 201
    assert on("POST", "/admin/v1/training", _hosted_order(training_id="t2")).status_code == 201

    def pod(executor_id, task_id):
        body = {"executor_id": executor_id, "token_sha256": hashlib.sha256(executor_id.encode()).hexdigest(),
                "model_id": "m", "model_revision": "r", "expires_at": 4e12, "scope": "trainer", "task_id": task_id}
        assert on("POST", "/admin/v1/executors", body).status_code == 201

    pod("gateway-1", TASK)
    pod("pod-2", "order-train-t2")
    assert on("POST", f"/admin/v1/training/{TASK}/retire", {}).status_code == 200
    assert on("GET", "/admin/v1/executors/gateway-1").json()["status"] == "active"     # the platform ends it
    assert on("POST", "/admin/v1/training/order-train-t2/retire", {}).status_code == 200
    assert on("GET", "/admin/v1/executors/pod-2").json()["status"] == "revoked"


def test_tinker_route_is_gone(on):
    # 405, not 404: the path still matches the GET-only ``/training/{task_id}``.
    assert on("POST", "/admin/v1/training/tinker", _order()).status_code == 405
    assert TASK not in on.registry["entries"]


def test_is_lora_order_reads_legacy_mode():
    from types import SimpleNamespace

    def entry(mode):
        return SimpleNamespace(params={"training_order": {"mode": mode}})

    assert is_lora_order(entry("tinker")) and is_lora_order(entry("lora")) and not is_lora_order(entry("hosted"))


_FIXTURE = {"training_id": "t1", "model": "Qwen/Qwen3-8B", "model_revision": "a" * 40, "deadline_seconds": 86400,
            "max_price_usd_per_mtoken": 2.0, "max_tokens": 5000}


def test_lora_digest_equals_pre_rename_literal():
    # Computed with tinker_order_digest(CreateTinker(**_FIXTURE)) before the rename: replays of existing orders match.
    assert lora_order_digest(CreateLora(**_FIXTURE)) == "3647515076c86fef43f18ac696183f380af8797015614620eec7b93f29f8b6c9"


def test_digest_covers_max_tokens():
    assert lora_order_digest(CreateLora(**_FIXTURE)) != lora_order_digest(CreateLora(**{**_FIXTURE, "max_tokens": 6000}))


def test_a_lora_order_on_the_collector_rail_holds_a_nominal_cap(on, monkeypatch):
    # Paid as bid by the payer, never by the weights: its cap bounds no pay, so it takes no room from the pool.
    from reliquary.admin import service

    monkeypatch.setenv(training.RL_COLLECTOR_RAIL_ENV, "1")
    monkeypatch.setenv(service.COLLECTOR_RAIL_ENV, "1")
    created = on("POST", "/admin/v1/training/lora", _order(cap=0.84, payout_rail="collector"))
    assert created.status_code == 201, created.text
    assert float(on.registry["entries"][TASK].params["cap"]) == service.COLLECTOR_MARKET_CAP
    again = on("POST", "/admin/v1/training/lora", _order(cap=0.84, payout_rail="collector"))
    assert again.status_code == 200 and again.json()["created"] is False
