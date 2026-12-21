"""Final checkpoint bytes remain reconstructable and owner-safe after the live index changes."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from reliquary.protocol.release_contract import canonical_sha256
from reliquary.rl_orders.checkpoint_delivery import CHUNK_BYTES, CheckpointUnavailable, R2CheckpointSource
from reliquary.shared.ckpt_index import index_key
from reliquary.validator.rl_training_usage import (
    BILLING_BASIS, TOKEN_METRIC, TRAINER_METRIC, USAGE_SCHEMA, stopped_document,
)


class MemoryStore:
    def __init__(self):
        self.objects = {}
        self.reads = []

    def get_bytes(self, key):
        return self.objects.get(key)

    def put_bytes(self, key, data):
        self.objects[key] = data

    def put_file(self, key, path):
        self.objects[key] = path.read_bytes()

    def delete(self, key):
        self.objects.pop(key, None)

    def read_index(self, run_id):
        self.reads.append(index_key(run_id))
        return self.objects.get(index_key(run_id))

    def iter_object(self, key, expected_size):
        self.reads.append(key)
        value = self.objects[key]
        for start in range(0, len(value), CHUNK_BYTES):
            yield value[start:start + CHUNK_BYTES]


def envelope(stopped, reference, **overrides):
    receipt = {"schema": USAGE_SCHEMA, "billing_basis": BILLING_BASIS, "token_metric": TOKEN_METRIC,
               "trainer_metric": TRAINER_METRIC, "task_id": stopped.task_id, "training_id": "example",
               "order_sha256": stopped.order_sha256, "quote_id": "quote-1", "quote_sha256": "1" * 64,
               "run_id": stopped.run_id, "runtime_id": stopped.runtime_id, "final": True, "drained": True,
               "matched_tokens": 100, "trainer_active_ms": 10000, "finished_at": 21, "event_cursor": 1,
               "accrual_count": 1, "consumption_sha256": "b" * 64,
               "termination_sha256": canonical_sha256(stopped_document(stopped)), "checkpoint": reference,
               **overrides}
    return {"receipt": receipt, "sha256": canonical_sha256(receipt)}


def reconstruction(store, manifest):
    by_id = {artifact["artifact_id"]: artifact for artifact in manifest["files"]}
    index_artifact = next(artifact for artifact in manifest["files"] if artifact["kind"] == "index")
    index = json.loads(store.open_range(manifest["task_id"], index_artifact["artifact_id"]).data)
    return index, by_id


def test_r2_source_is_read_only_bounded_and_closes_bodies():
    responses = []
    class Client:
        def get_object(self, **kwargs):
            body = io.BytesIO(b"abc")
            responses.append((kwargs, body))
            return {"Body": body, "ContentLength": 3}
    source = R2CheckpointSource(Client(), "private-checkpoints")
    assert source.read_index("run-1") == b"abc"
    assert list(source.iter_object("rl/run-1/anchors/00000000/model.safetensors", 3)) == [b"abc"]
    assert all(body.closed for _, body in responses)
    assert responses[0][0]["Key"] == "rl/run-1/index.json"
    with pytest.raises(CheckpointUnavailable, match="size"):
        list(source.iter_object("rl/run-1/anchors/00000000/model.safetensors", 2))
    assert responses[-1][1].closed
