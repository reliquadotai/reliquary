"""Adapter routes of the admin app: upload registration and the executor's load-test verdict."""
import asyncio
import hashlib
import io
import json
import secrets
import tarfile
import time

import pytest
from fastapi.testclient import TestClient

from reliquary.admin.auth import NONCE_HEADER, SIGNATURE_HEADER, TIMESTAMP_HEADER, sign_request
from reliquary.admin.service import create_admin_app, token_sha256
from reliquary.adapters.registry import AdapterRegistry, MemoryBlobs
from reliquary.corpus.delivery import LocalDirectorySink
from reliquary.infrastructure import corpus_executor_store as executors
from reliquary.models.registry import FAMILIES
from tests.unit.test_adapters_validate import SHAPES, make
from tests.unit.test_corpus_job_store import _FakeMultiObjectR2

SECRET = b"admin-secret"
FAMILY = next(f for f in FAMILIES if f.id == "qwen4-35b-a3b")
MODEL, REV = FAMILY.bases[0].repo, "c" * 40


@pytest.fixture
def api(tmp_path, monkeypatch):
    fake = _FakeMultiObjectR2()
    monkeypatch.setattr(executors, "get_s3_client", lambda **kw: fake)
    registry = AdapterRegistry(MemoryBlobs(), clock=lambda: 7.0)
    sink = LocalDirectorySink(tmp_path / "p")
    app = create_admin_app(secret=SECRET, pool_max=0.3, models={}, records=object(), deliveries=sink,
                           adapter_registry=registry, base_shapes=lambda repo, rev: SHAPES,
                           work_dir=tmp_path / "work", current_round=lambda: 1)

    def call(method, path, body=None, headers=None):
        data = b"" if body is None else json.dumps(body).encode()
        stamp, nonce = str(int(time.time())), secrets.token_hex(16)
        signed = {TIMESTAMP_HEADER: stamp, NONCE_HEADER: nonce, "content-type": "application/json",
                  SIGNATURE_HEADER: sign_request(SECRET, stamp, nonce, method, path, data)}
        return client.request(method, path, content=data, headers=headers if headers is not None else signed)

    with TestClient(app) as client:
        call.registry, call.sink, call.root = registry, sink, tmp_path
        yield call


def _upload(api, key="adapters-in/a.tar"):
    folder = make(api.root, name="src")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for f in sorted(folder.iterdir()):
            tar.add(f, arcname=f.name)
    data = buf.getvalue()
    asyncio.run(api.sink.put_bytes(key, data))
    return {"object_key": key, "sha256": hashlib.sha256(data).hexdigest(), "model": MODEL, "revision": REV,
            "account": "acct", "visibility": "private"}


def test_admin_upload_route_returns_validating_entry(api):
    body = _upload(api)
    got = api("POST", "/admin/v1/adapters", body)
    assert got.status_code == 200, got.text
    entry = got.json()
    assert entry["status"] == "validating" and entry["owner"] == "acct" and entry["rank"] == 4
    assert entry["base_revision"] == REV and entry["source"] == "uploaded"
    assert api("GET", f"/admin/v1/adapters/{entry['sha256']}").json() == entry
    assert api("GET", f"/admin/v1/adapters/{'0' * 64}").status_code == 404
    assert api("POST", "/admin/v1/adapters", {**body, "sha256": "0" * 64}).status_code == 422
    assert api("POST", "/admin/v1/adapters", {**body, "object_key": "adapters-in/none.tar"}).status_code == 404
    assert api("POST", "/admin/v1/adapters", {**body, "model": "other/Unserved"}).status_code == 422


def _executor(now, *, scope="corpus", status="active", task_id=None):
    asyncio.run(executors.register_executor(
        executor_id="exec1", token_sha256=token_sha256("tok"), model_id=MODEL, model_revision=REV,
        expires_at=now + 3600, now=now, scope=scope, task_id=task_id))
    if status != "active":
        asyncio.run(executors.set_executor_status("exec1", status, reason="test"))


def test_load_test_moves_to_ready_or_refused(api):
    sha = api("POST", "/admin/v1/adapters", _upload(api)).json()["sha256"]
    path = f"/admin/v1/adapters/{sha}/load-test"
    ok = {"ok": True, "detail": None}
    assert api("POST", path, ok, headers={"authorization": "Bearer tok", "content-type": "application/json"}).status_code == 401
    _executor(time.time())
    assert api("POST", path, ok, headers={"authorization": "Bearer wrong", "content-type": "application/json"}).status_code == 401
    done = api("POST", path, ok, headers={"authorization": "Bearer tok", "content-type": "application/json"})
    assert done.status_code == 200 and done.json()["status"] == "ready"
    assert api("GET", f"/admin/v1/adapters/{sha}").json()["status"] == "ready"
    # A verdict is final: a later report does not change it.
    again = api("POST", path, {"ok": False, "detail": "late"}, headers={"authorization": "Bearer tok", "content-type": "application/json"})
    assert again.json()["status"] == "ready"


def test_load_test_failure_refuses_with_detail(api):
    sha = api("POST", "/admin/v1/adapters", _upload(api)).json()["sha256"]
    _executor(time.time())
    got = api("POST", f"/admin/v1/adapters/{sha}/load-test", {"ok": False, "detail": "vLLM refused it"},
              headers={"authorization": "Bearer tok", "content-type": "application/json"})
    assert (got.json()["status"], got.json()["reason"]) == ("refused", "vLLM refused it")


def test_load_test_needs_an_active_audit_executor(api):
    sha = api("POST", "/admin/v1/adapters", _upload(api)).json()["sha256"]
    _executor(time.time(), scope="trainer", task_id="order-x")
    got = api("POST", f"/admin/v1/adapters/{sha}/load-test", {"ok": True}, headers={"authorization": "Bearer tok", "content-type": "application/json"})
    assert got.status_code == 401


def test_same_sha_other_base_answers_409(api):
    body = _upload(api)
    assert api("POST", "/admin/v1/adapters", body).status_code == 200
    got = api("POST", "/admin/v1/adapters", {**body, "revision": "d" * 40})
    assert got.status_code == 409 and got.json()["detail"] == "adapter registered for another base"


def test_load_test_accepts_a_live_card_sharing_its_token_with_a_revoked_one(api):
    sha = api("POST", "/admin/v1/adapters", _upload(api)).json()["sha256"]
    now = time.time()
    for executor_id in ("a-live", "z-revoked"):              # market cards share one token
        asyncio.run(executors.register_executor(
            executor_id=executor_id, token_sha256=token_sha256("tok"), model_id=MODEL, model_revision=REV,
            expires_at=now + 3600, now=now, scope="corpus"))
    asyncio.run(executors.set_executor_status("z-revoked", "revoked", reason="released"))
    got = api("POST", f"/admin/v1/adapters/{sha}/load-test", {"ok": True},
              headers={"authorization": "Bearer tok", "content-type": "application/json"})
    assert got.status_code == 200 and got.json()["status"] == "ready"
