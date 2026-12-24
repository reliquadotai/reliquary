"""Signed static publication of the run observation log (decision D, validator side)."""
import asyncio
import gzip
import hashlib
import json
from types import SimpleNamespace

import pytest
from bittensor_wallet import Keypair

from reliquary.infrastructure import storage
from reliquary.services import publication
from reliquary.services.publication import (
    PAGE_SEGMENTS,
    SEGMENT_CACHE,
    ObservationPublisher,
    encode_segment,
    index_key,
    public_events,
    segment_key,
    verify_index,
    verify_segment,
)

SECRET_HOTKEY = "5MinerHotkeyThatMustNeverBePublished"


def keypair():
    return Keypair.create_from_seed("0x" + "03" * 32)


def verify(body, key, **kw):
    return verify_index(body, key.ss58_address, expected_run_id="r1", **kw)


def publisher(rt, puts, *, clock=lambda: 1000.7, fail=None, get=None):
    key = keypair()

    async def put(key_, body, content_type, cache_control):
        if fail is not None:
            fail(key_)
        puts.append((key_, body, content_type, cache_control))
    return ObservationPublisher(rt, run_id="r1", task_id="next-rl", wallet=SimpleNamespace(hotkey=key),
                                put=put, get=get, clock=clock), key


def lines(body):
    return [json.loads(x) for x in gzip.decompress(body).decode().splitlines()]


def test_keys_follow_the_decided_layout():
    assert segment_key("r1", 7) == "observations/run-r1/seg-000007.jsonl.gz"
    assert index_key("r1") == "observations/run-r1/index.json"


def test_segment_bytes_are_deterministic():
    events = [{"type": "observation", "id": "a"}, {"type": "settle", "id": "a"}]
    assert encode_segment(events) == encode_segment(events)
    assert gzip.decompress(encode_segment(events)).decode().splitlines()[0] == '{"id":"a","type":"observation"}'
    assert encode_segment(events)[4:8] == b"\0\0\0\0"  # gzip mtime field


def test_reason_mapping_hides_submitter_state():
    events = [{"type": "observation", "id": "a", "reason": r, "ts": 1.0} for r in
              ("probation_limit", "banned", "already_scanned", "cap", "trained")]
    assert [e["reason"] for e in public_events(events, flush_at=5.0)] == \
        ["refused", "refused", "already_scanned", "cap", "trained"]
    assert [e["reason"] for e in events][:2] == ["probation_limit", "banned"]  # the input is untouched


def test_truncated_and_not_robust_publish_as_themselves():
    """I3: the batcher's lane reasons are public as such, not coarsened to ``refused``."""
    from reliquary.services.admission_policy import EXPLORATION_TRUNCATED, UNPROVEN_NOT_ROBUST
    events = [{"type": "observation", "id": str(i), "reason": r} for i, r in
              enumerate((EXPLORATION_TRUNCATED, UNPROVEN_NOT_ROBUST))]
    assert [e["reason"] for e in public_events(events, flush_at=1.0)] == ["truncated", "not_robust"]


# --- storage.upload_bytes (fake client, no network) ---

class _Client:
    def __init__(self, store, *, existing=None):
        self.store, self.calls = store, []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def put_object(self, **kw):
        from botocore.exceptions import ClientError
        self.calls.append(kw)
        if kw.get("IfNoneMatch") == "*" and kw["Key"] in self.store:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}, "ResponseMetadata": {"HTTPStatusCode": 412}}, "PutObject")
        self.store[kw["Key"]] = kw["Body"]

    async def get_object(self, **kw):
        body = self.store[kw["Key"]]
        return {"Body": SimpleNamespace(read=_async(body), close=lambda: None)}


def _async(value):
    async def read():
        return value
    return read


def test_upload_bytes_sets_headers_and_never_replaces_with_different_bytes(monkeypatch):
    store = {}
    client = _Client(store)
    monkeypatch.setattr(storage, "get_s3_client", lambda **kw: client)
    run = lambda body, **kw: asyncio.run(storage.upload_bytes("k", body, content_type="application/gzip",
                                                              cache_control=SEGMENT_CACHE, bucket_name="fake", **kw))
    assert run(b"one", if_absent=True) is True
    assert client.calls[0]["CacheControl"] == SEGMENT_CACHE and client.calls[0]["ContentType"] == "application/gzip"
    assert client.calls[0]["IfNoneMatch"] == "*" and client.calls[0]["Bucket"] == "fake"
    assert run(b"one", if_absent=True) is True                      # identical re-upload: idempotent
    with pytest.raises(ValueError, match="different bytes"):
        run(b"two", if_absent=True)
    assert store["k"] == b"one"
    assert run(b"two") is True and store["k"] == b"two"             # the index (no if_absent) is replaced
    assert "IfNoneMatch" not in client.calls[-1]


# --- Fix round 1: bounded head + immutable pages (R29), remote check (I-1), reasons, close (m-6) ---

def small_pages(monkeypatch, page=3):
    monkeypatch.setattr(publication, "PAGE_SEGMENTS", page)
    monkeypatch.setattr(publication, "SERVICE_OBSERVATION_SEGMENT_MAX_EVENTS", 1)  # one event per segment


def test_segment_verification_checks_size_and_hash(tmp_path):
    entry = {"sha256": hashlib.sha256(b"abc").hexdigest(), "size": 3}
    with pytest.raises(ValueError):
        verify_segment(b"abd", entry)
    with pytest.raises(ValueError):
        verify_segment(b"abc", {**entry, "size": 4})


# --- Fix round 2 (N-1 .. N-5) ---


def test_r30_window_aborted_is_public_on_settle_events_only_when_set():
    assert "window_aborted" in publication.PUBLIC_KEYS
    plain = {"type": "settle", "id": "a" * 64, "window": 1, "status": "trained", "proof": "proven", "ts": 5.0}
    flagged = {**plain, "window_aborted": True}
    out = publication.public_events([plain, flagged], flush_at=100.9)
    assert out[0] == {**plain, "ts": 100.0} and "window_aborted" not in out[0]
    assert out[1]["window_aborted"] is True
