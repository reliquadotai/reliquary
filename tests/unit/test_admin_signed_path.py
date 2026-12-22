"""The admin checks the signature over the path as sent: the platform signs an id's ":" and "@"
percent-encoded (a customer env version), other clients sign the decoded path."""

from __future__ import annotations

import secrets
import time

from fastapi.testclient import TestClient

from reliquary.admin.auth import NONCE_HEADER, SIGNATURE_HEADER, TIMESTAMP_HEADER, sign_request
from reliquary.admin.service import create_admin_app
from reliquary.infrastructure import sandbox_store
from tests.unit.test_corpus_job_store import _FakeMultiObjectR2

SECRET = b"admin-secret"
SENT = "/admin/v1/sandbox-machines/rlq-gw-test-a%3Ab%40c"
DECODED = "/admin/v1/sandbox-machines/rlq-gw-test-a:b@c"


def _client(monkeypatch) -> TestClient:
    monkeypatch.setattr(sandbox_store, "get_s3_client", lambda **kw: _FakeMultiObjectR2())
    return TestClient(create_admin_app(secret=SECRET, pool_max=0.3, models={}, records=object(),
                                       task_prefix="order-", sandbox_machine_prefix="rlq-gw-test-"))


def _get(client: TestClient, signed_path: str):
    stamp, nonce = str(int(time.time())), secrets.token_hex(16)
    headers = {TIMESTAMP_HEADER: stamp, NONCE_HEADER: nonce,
               SIGNATURE_HEADER: sign_request(SECRET, stamp, nonce, "GET", signed_path, b"")}
    return client.get(SENT, headers=headers)


def test_a_signature_over_the_encoded_path_as_sent_passes(monkeypatch):
    reply = _get(_client(monkeypatch), SENT)
    assert reply.status_code != 401, reply.text


def test_a_signature_over_the_decoded_path_still_passes(monkeypatch):
    reply = _get(_client(monkeypatch), DECODED)
    assert reply.status_code != 401, reply.text


def test_a_signature_over_another_path_is_refused(monkeypatch):
    reply = _get(_client(monkeypatch), "/admin/v1/sandbox-machines/rlq-gw-test-other")
    assert reply.status_code == 401 and reply.json()["detail"] == "bad_signature"
