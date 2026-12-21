"""A pod order's final model: copied to the private bucket once its bill is final, read back verified."""
from __future__ import annotations

import hashlib
import io
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError

from reliquary.protocol.release_contract import canonical_json_bytes
from reliquary.rl_orders.checkpoint_delivery import CHUNK_BYTES, CheckpointUnavailable
from reliquary.rl_orders.pod_delivery import (
    PREFIX,
    PodCheckpointStore,
    PodDeliveries,
    deliver_order,
    trainer_tokens_live,
)
from reliquary.shared.ckpt_index import index_key

TASK = "order-train-example"


def _error(code):
    return ClientError({"Error": {"Code": code}}, "op")


class Bucket:
    def __init__(self):
        self.objects, self.uploads, self.aborted, self.part_sizes = {}, {}, [], []

    def get_object(self, Bucket, Key, Range=None):
        if Key not in self.objects:
            raise _error("NoSuchKey")
        data = self.objects[Key]
        if Range:
            start, end = map(int, Range.removeprefix("bytes=").split("-"))
            data = data[start:end + 1]
        return {"Body": io.BytesIO(data)}

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, **_):
        if IfNoneMatch == "*" and Key in self.objects:
            raise _error("PreconditionFailed")
        self.objects[Key] = bytes(Body)

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise _error("404")
        return {"ContentLength": len(self.objects[Key])}

    def create_multipart_upload(self, Bucket, Key):
        self.uploads[Key] = {}
        return {"UploadId": Key}

    def upload_part(self, Bucket, Key, UploadId, PartNumber, Body):
        self.uploads[Key][PartNumber] = Body
        self.part_sizes.append(len(Body))
        return {"ETag": str(PartNumber)}

    def complete_multipart_upload(self, Bucket, Key, UploadId, MultipartUpload):
        parts = self.uploads.pop(Key)
        self.objects[Key] = b"".join(parts[p["PartNumber"]] for p in MultipartUpload["Parts"])

    def abort_multipart_upload(self, Bucket, Key, UploadId):
        self.uploads.pop(Key)
        self.aborted.append(Key)


class Source:
    def __init__(self):
        self.objects = {}

    def get_bytes(self, key):
        return self.objects.get(key)

    def put_bytes(self, key, data):
        self.objects[key] = data

    def put_file(self, key, path):
        self.objects[key] = path.read_bytes()

    def delete(self, key):
        self.objects.pop(key, None)

    def read_index(self, run_id):
        return self.objects.get(index_key(run_id))

    def iter_object(self, key, expected_size):
        value = self.objects[key]
        for start in range(0, len(value), 1024):       # shorter reads than a chunk: re-cut on the way
            yield value[start:start + 1024]


def _entry(status="retired", **order):
    return SimpleNamespace(task_id=TASK, status=status,
                           params={"training_order": {"training_id": "example", "order_sha256": "a" * 64, **order}})


def test_a_large_object_uploads_in_equal_parts_and_reads_across_chunks():
    bucket = Bucket()
    store = PodCheckpointStore(bucket, "private")
    data = bytes(range(256)) * (CHUNK_BYTES * 2 // 256) + b"tail"
    artifact = store._copy(TASK, kind="weights", name="model.safetensors", size=len(data),
                           sha256=hashlib.sha256(data).hexdigest(), deadline=float("inf"),
                           source=[data[i:i + 1_000_000] for i in range(0, len(data), 1_000_000)])
    assert bucket.part_sizes == [CHUNK_BYTES, CHUNK_BYTES, 4]
    assert [c["size"] for c in artifact["chunks"]] == [CHUNK_BYTES, CHUNK_BYTES, 4]
    assert bucket.objects[f"{PREFIX}{TASK}/objects/{artifact['sha256']}"] == data


def test_a_model_over_the_local_caches_limit_fits_the_pod_manifest():
    from reliquary.rl_orders import checkpoint_delivery as local
    from reliquary.rl_orders import pod_delivery as pods

    assert pods.MAX_TOTAL_BYTES == 128 * 1024 ** 3 > local.MAX_TOTAL_BYTES
    chunk = {"offset": pods.MAX_TOTAL_BYTES - CHUNK_BYTES, "size": CHUNK_BYTES, "sha256": "a" * 64}
    assert len(canonical_json_bytes([chunk] * pods.MAX_CHUNKS)) < pods.MANIFEST_BYTES - 128 * 400


def test_a_failed_large_copy_aborts_its_upload():
    bucket = Bucket()
    store = PodCheckpointStore(bucket, "private")
    data = b"x" * (CHUNK_BYTES + 5)
    with pytest.raises(CheckpointUnavailable):
        store._copy(TASK, kind="weights", name="model.safetensors", size=len(data), sha256="0" * 64,
                    source=[data], deadline=float("inf"))
    assert len(bucket.aborted) == 1 and not bucket.objects


def _deliver(store, *, final=True, version=2, executors=()):
    return deliver_order(_entry(), store, is_final=lambda entry: final,
                         read_summary=lambda run: {"task_id": TASK, "latest_checkpoint": version},
                         read_executors=lambda: list(executors), clock=lambda: 100.0)


def test_trainer_tokens_ignore_other_scopes():
    document = {"scope": "eval", "task_id": TASK, "status": "active", "expires_at": 200.0}
    assert not trainer_tokens_live(TASK, [document], now=100.0)


def test_deliveries_retry_a_failure_later_and_stop_once_done():
    now, calls, outcomes = [1000.0], [], [RuntimeError("r2 down"), "waiting", "delivered"]

    def deliver(entry):
        calls.append(entry.task_id)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    deliveries = PodDeliveries(deliver, clock=lambda: now[0])
    assert deliveries.offer(_entry())
    deliveries.join(5)
    assert not deliveries.offer(_entry())                         # backing off
    now[0] += 61
    assert deliveries.offer(_entry())
    deliveries.join(5)
    assert not deliveries.offer(_entry())                         # waiting
    now[0] += 61
    assert deliveries.offer(_entry())
    deliveries.join(5)
    now[0] += 7200
    assert not deliveries.offer(_entry()) and len(calls) == 3


class Offers:
    def __init__(self):
        self.seen = []

    def offer(self, entry):
        self.seen.append(entry.task_id)
        return False


class Proc:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code

    def terminate(self):
        self.code = 0

    def kill(self):
        self.code = -9
