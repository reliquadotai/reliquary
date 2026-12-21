"""Checkpoint publication: trainer-side deltas and anchors, the signed index on
GET /rl/checkpoint, and the miner's download plan with anchor fallback."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from reliquary.shared.ckpt_index import NoDownloadPath, plan_download
from reliquary.validator.rl_checkpoint import presigner  # noqa: E402

HOTKEY = "5ValidatorHotkey"


def fake_sign(payload: bytes) -> bytes:
    return hashlib.sha256(b"secret" + payload).digest()


def fake_verify(hotkey: str, payload: bytes, signature: bytes) -> bool:
    return hotkey == HOTKEY and signature == fake_sign(payload)


class MemoryStore:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def put_bytes(self, key, data):
        self.objects[key] = bytes(data)

    def put_file(self, key, path):
        self.objects[key] = Path(path).read_bytes()

    def get_bytes(self, key):
        return self.objects.get(key)

    def delete(self, key):
        del self.objects[key]


def _index(anchors, deltas, latest=10):
    return {"latest": {"version": latest, "sha256": "h"},
            "anchors": [{"version": v, "sha256": "a", "files": [{"key": f"a{v}", "size": s}]}
                        for v, s in anchors],
            "deltas": [{"from": f, "to": t, "key": f"d{f}-{t}", "size": s}
                       for f, t, s in deltas]}


def test_plan_picks_the_cheapest_route_by_bytes():
    steps = [(k, k + 1, 10) for k in range(5, 10)]
    index = _index([(5, 1000)], steps + [(5, 10, 30)])
    plan = plan_download(index, 7)  # 30 bytes either way: fewer steps wins
    assert [(d["from"], d["to"]) for d in plan.deltas] == [(5, 10)]
    index = _index([(5, 1000)], steps + [(5, 10, 45)])
    assert len(plan_download(index, 7).deltas) == 3
    assert plan_download(index, 2).anchor["version"] == 5  # too old: anchor + cheapest
    assert plan_download(index, None).bytes == 1045
    # A small recent anchor beats a long chain even for a miner holding a state.
    plan = plan_download(_index([(9, 5)], steps), 6)
    assert plan.anchor["version"] == 9 and plan.bytes == 15


def test_plan_without_route_raises():
    with pytest.raises(NoDownloadPath):
        plan_download(_index([], [(5, 6, 1)]), 2)


def test_presigned_url_is_local_and_never_carries_the_secret(monkeypatch):
    from reliquary.infrastructure.storage import public_checkpoint_bucket, public_checkpoint_client

    monkeypatch.setenv("R2_PUBLIC_ENDPOINT", "https://example.invalid")
    monkeypatch.setenv("R2_PUBLIC_BUCKET", "reliquary-public")
    monkeypatch.setenv("R2_PUBLIC_ACCESS_KEY_ID", "AKIDTEST")
    monkeypatch.setenv("R2_PUBLIC_SECRET_ACCESS_KEY", "SUPERSECRETVALUE")
    url = presigner(public_checkpoint_client(), public_checkpoint_bucket(), ttl=300)(
        "rl/run1/deltas/00000001-00000002.rqd")
    assert url.startswith("https://example.invalid/reliquary-public/rl/run1/deltas/")
    assert "X-Amz-Expires=300" in url and "SUPERSECRETVALUE" not in url


def test_public_client_requires_an_endpoint(monkeypatch):
    from reliquary.infrastructure.storage import public_checkpoint_client

    monkeypatch.delenv("R2_PUBLIC_ENDPOINT", raising=False)
    with pytest.raises(RuntimeError):
        public_checkpoint_client()
