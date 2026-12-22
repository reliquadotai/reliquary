"""Per-pod trainer auth: a trainer executor's token opens its own task's trainer link."""
from __future__ import annotations

import asyncio
import hashlib


from reliquary.infrastructure import corpus_executor_store as executors
from tests.unit import test_admin_training as admin_training
from tests.unit.test_admin_eval_jobs import admin  # noqa: F401
from tests.unit.test_admin_token_ceilings import rates  # noqa: F401
from tests.unit.test_jobs_cli import registry  # noqa: F401

POD = "pod-token-" + "a" * 20
OTHER = "pod-token-" + "b" * 20


class _Store:
    scope_of = staticmethod(executors.scope_of)

    def __init__(self, *documents):
        self.documents = list(documents)

    async def list_executors(self):
        return list(self.documents)


def _doc(token, *, task="task-a", status="active", expires=1000.0, scope="trainer"):
    return {"executor_id": "e-" + token[-3:], "token_sha256": hashlib.sha256(token.encode()).hexdigest(),
            "scope": scope, "task_id": task, "status": status, "expires_at": expires}


def _status(client, token):
    return client.get("/rl/trainer/config", headers={"Authorization": f"Bearer {token}"}).status_code


def _trainer(**over):
    return {"executor_id": "pod-1", "token_sha256": hashlib.sha256(b"tok").hexdigest(),
            "model_id": "m", "model_revision": "r", "expires_at": 4e12, "scope": "trainer", **over}


def test_admin_registers_a_trainer_executor_with_its_task(request, monkeypatch, rates):  # noqa: F811
    monkeypatch.setenv(admin_training.training.TRAINING_ORDERS_ENV, "on")
    client = request.getfixturevalue("admin")
    assert client("POST", "/admin/v1/training", admin_training._order()).status_code == 201
    assert client("POST", "/admin/v1/executors", _trainer()).status_code == 422
    assert client("POST", "/admin/v1/executors", _trainer(task_id="default")).status_code == 422
    created = client("POST", "/admin/v1/executors", _trainer(task_id="order-train-t1"))
    assert created.status_code == 201 and created.json()["task_id"] == "order-train-t1"
    stored = asyncio.run(executors.read_executor("pod-1"))
    assert stored["scope"] == "trainer" and stored["task_id"] == "order-train-t1"


# --- heartbeats: the platform's readiness check reads the executor record's last_heartbeat ----------------------


def _settle(client):
    """Let the fire-and-forget beat tasks run (the TestClient's loop is gone after each call)."""
    import time
    time.sleep(0.05)
