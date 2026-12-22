"""A Tinker order's checkpoints: copied to its delivery once the bill is final, dropped 30 days after it retired."""
from __future__ import annotations

import hashlib
import io
from types import SimpleNamespace

import pytest

from reliquary.protocol.release_contract import canonical_sha256
from reliquary.rl_orders import pod_delivery
from reliquary.rl_orders.checkpoint_delivery import CHUNK_BYTES, CheckpointUnavailable, _artifact_id
from reliquary.rl_orders.pod_delivery import NONE_SCHEMA, SCHEMA, SCHEMA_V2, PodCheckpointStore, PodDeliveries
from reliquary.rl_orders.lora_delivery import RETENTION_S, deliver_lora, peft_named, sweep_expired
from reliquary.tinker_market.checkpoints import PREFIX as TINKER_PREFIX
from reliquary.tinker_market.checkpoints import OrderCheckpoints
from reliquary.validator.rl_supervisor import Supervisor

TASK = "order-tinker-t1"
RETIRED = 5_000.0


class _Err(Exception):
    def __init__(self, code):
        self.response = {"Error": {"Code": code}}


class Bucket:
    """The private bucket, as both the market's index and the delivery use it."""

    def __init__(self):
        self.objects, self.etags, self.uploads, self._n = {}, {}, {}, 0

    def get_object(self, Bucket, Key, Range=None):
        if Key not in self.objects:
            raise _Err("NoSuchKey")
        data = self.objects[Key]
        if Range:
            start, end = map(int, Range.removeprefix("bytes=").split("-"))
            data = data[start:end + 1]
        return {"Body": io.BytesIO(data), "ETag": self.etags[Key]}

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, IfMatch=None, **_):
        if IfNoneMatch == "*" and Key in self.objects:
            raise _Err("PreconditionFailed")
        if IfMatch is not None and self.etags.get(Key) != IfMatch:
            raise _Err("PreconditionFailed")
        self._n += 1
        self.objects[Key], self.etags[Key] = bytes(Body), f'"e{self._n}"'

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise _Err("404")
        return {"ContentLength": len(self.objects[Key]), "ETag": self.etags[Key]}

    def delete_object(self, Bucket, Key):
        self.objects.pop(Key, None)

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None, MaxKeys=1000):
        keys = sorted(k for k in self.objects if k.startswith(Prefix) and k > (ContinuationToken or ""))
        page, more = keys[:2], len(keys) > 2              # small pages: the listing must follow them
        return {"Contents": [{"Key": k} for k in page], "IsTruncated": more,
                **({"NextContinuationToken": page[-1]} if more else {})}

    def create_multipart_upload(self, Bucket, Key):
        self.uploads[Key] = {}
        return {"UploadId": Key}

    def upload_part(self, Bucket, Key, UploadId, PartNumber, Body):
        self.uploads[Key][PartNumber] = Body
        return {"ETag": str(PartNumber)}

    def complete_multipart_upload(self, Bucket, Key, UploadId, MultipartUpload):
        parts = self.uploads.pop(Key)
        self.put_object(Bucket, Key, b"".join(parts[p["PartNumber"]] for p in MultipartUpload["Parts"]))

    def abort_multipart_upload(self, Bucket, Key, UploadId):
        self.uploads.pop(Key)


def _entry(task_id=TASK, status="retired"):
    return SimpleNamespace(task_id=task_id, status=status, retired_at=123,
                           params={"training_order": {"mode": "lora", "training_id": "t1",
                                                      "order_sha256": "a" * 64}})


def _save(bucket, oc, model, kind, name, created, files, commit="c1"):
    for file, data in files.items():
        bucket.put_object("private", oc.object_key(model, kind, name, commit, file), data)
    return oc.commit({"model_id": model, "kind": kind, "name": name, "commit_id": commit, "created_at": created,
                      "ttl_seconds": None, "files": [{"name": f, "size": len(d), "sha256": hashlib.sha256(d).hexdigest()}
                                                     for f, d in files.items()]})


@pytest.fixture
def setup():
    bucket = Bucket()
    store = PodCheckpointStore(bucket, "private")
    oc = OrderCheckpoints(bucket, "private", TASK, clock=lambda: 1000.0)
    return bucket, store, oc


def _deliver(store, oc, *, final=True, saves="done"):
    return deliver_lora(_entry(), store, oc, is_final=lambda e: final, final_saves=saves,
                          retired_time=lambda e: RETIRED)


def _tinker_keys(bucket, task=TASK):
    return [k for k in bucket.objects if k.startswith(f"{TINKER_PREFIX}{task}/")]


def test_delivery_waits_for_the_bill_and_the_final_saves(setup):
    bucket, store, oc = setup
    _save(bucket, oc, "m1", "weights", "step-1", 10.0, {"adapter.safetensors": b"abc"})
    assert _deliver(store, oc, final=False) == "waiting"
    for saves in ("running", "pending", None):
        assert _deliver(store, oc, saves=saves) == "waiting"
    assert store.load_manifest(TASK) is None
    assert _deliver(store, oc, saves="none") == "delivered"
    assert store.load_manifest(TASK)["schema"] == SCHEMA_V2
    assert _deliver(store, oc, final=False) == "delivered"            # a manifest answers at once


def test_delivery_lists_every_checkpoint_and_names_the_latest(setup):
    bucket, store, oc = setup
    config = b'{"r": 32}'
    big = bytes(range(256)) * (CHUNK_BYTES // 256 + 3)                 # over one chunk: a multipart copy
    _save(bucket, oc, "m1", "weights", "step-1", 10.0, {"adapter.safetensors": b"one", "adapter_config.json": config})
    _save(bucket, oc, "m1", "auto", "20", 30.0, {"adapter.safetensors": big, "adapter_config.json": config})
    _save(bucket, oc, "m2", "external_weights", "final", 20.0, {"adapter.safetensors": b"two"})
    _save(bucket, oc, "m2", "sampler_weights", "s1", 30.0, {"adapter.safetensors": b"three"})
    assert _deliver(store, oc) == "delivered"
    manifest = store.load_manifest(TASK)
    assert manifest["training_id"] == "t1" and manifest["order_sha256"] == "a" * 64
    assert "run_id" not in manifest and "checkpoint" not in manifest
    assert manifest["latest"] == {"model_id": "m1", "kind": "auto", "name": "20"}      # ties: model id first
    listed = {(c["model_id"], c["kind"], c["name"]): c for c in manifest["checkpoints"]}
    assert set(listed) == {("m1", "weights", "step-1"), ("m1", "auto", "20"), ("m2", "external_weights", "final"),
                           ("m2", "sampler_weights", "s1")}
    assert listed[("m2", "external_weights", "final")]["created_at"] == 20.0
    files = {f["artifact_id"]: f for f in manifest["files"]}
    assert {f["kind"] for f in files.values()} == {"adapter"}
    assert len(files) == 5                                             # the shared config is stored once
    auto = [files[a] for a in listed[("m1", "auto", "20")]["artifact_ids"]]
    weights = next(f for f in auto if f["name"] == "adapter.safetensors")
    assert weights["size"] == len(big) and len(weights["chunks"]) == 2
    read = store.open_range(TASK, weights["artifact_id"], f"bytes={CHUNK_BYTES - 2}-{CHUNK_BYTES + 1}")
    assert read.data == big[CHUNK_BYTES - 2:CHUNK_BYTES + 2]
    assert _tinker_keys(bucket) == []                                  # the private copies are gone


def test_a_corrupted_object_fails_the_delivery(setup):
    bucket, store, oc = setup
    _save(bucket, oc, "m1", "weights", "step-1", 10.0, {"adapter.safetensors": b"abc"})
    key = oc.object_key("m1", "weights", "step-1", "c1", "adapter.safetensors")
    bucket.objects[key] = b"abd"
    with pytest.raises(CheckpointUnavailable):
        _deliver(store, oc)
    assert store.load_manifest(TASK) is None
    assert key in bucket.objects                                       # kept for the retry


def test_no_commit_delivers_no_steps(setup):
    bucket, store, oc = setup
    assert _deliver(store, oc) == "no_steps"
    assert store.load_manifest(TASK) is None
    marker = store.load_none(TASK)
    assert marker == {"schema": NONE_SCHEMA, "task_id": TASK, "decided_at": 1000.0,
                      "expires_at": RETIRED + RETENTION_S}
    assert list(bucket.objects) == [f"reliquary/rl-delivery/{TASK}/none.json"]
    _save(bucket, oc, "m1", "weights", "late", 10.0, {"adapter.safetensors": b"abc"})
    assert _deliver(store, oc) == "no_steps"                             # decided once, across restarts
    assert store.load_manifest(TASK) is None and store.load_none(TASK) == marker


def test_a_no_steps_decision_past_its_retention_writes_no_marker(setup):
    bucket, store, oc = setup
    late = deliver_lora(_entry(), store, oc, is_final=lambda e: True, final_saves="none",
                          retired_time=lambda e: 1000.0 - RETENTION_S)
    assert late == "no_steps" and store.load_none(TASK) is None


def test_expires_at_is_retirement_plus_30_days(setup):
    bucket, store, oc = setup
    _save(bucket, oc, "m1", "weights", "step-1", 10.0, {"adapter.safetensors": b"abc"})
    _deliver(store, oc)
    assert RETENTION_S == 30 * 86_400
    assert store.load_manifest(TASK)["expires_at"] == RETIRED + RETENTION_S


def test_sweep_deletes_after_expiry_only(setup):
    bucket, store, oc = setup
    _save(bucket, oc, "m1", "weights", "step-1", 10.0, {"adapter.safetensors": b"abc"})
    _deliver(store, oc)
    bucket.put_object("private", f"{TINKER_PREFIX}{TASK}/m1/weights/late/c9/x.bin", b"left")   # a leftover
    nothing = OrderCheckpoints(bucket, "private", "order-tinker-t3", clock=lambda: 1000.0)
    assert deliver_lora(_entry("order-tinker-t3"), store, nothing, is_final=lambda e: True, final_saves="none",
                          retired_time=lambda e: RETIRED) == "no_steps"
    tasks3 = {"order-tinker-t3": RETIRED}
    assert sweep_expired(store, tasks3, RETIRED + RETENTION_S - 1) == [] and store.load_none("order-tinker-t3")
    assert sweep_expired(store, tasks3, RETIRED + RETENTION_S) == ["order-tinker-t3"]
    assert store.load_none("order-tinker-t3") is None
    empty = OrderCheckpoints(bucket, "private", "order-tinker-t2")
    _save(bucket, empty, "m1", "weights", "step-1", 10.0, {"adapter.safetensors": b"z"})       # never delivered
    bucket.put_object("private", "reliquary/rl-delivery/order-other/manifest.json", b"{}")
    expires = RETIRED + RETENTION_S
    tasks = {TASK: RETIRED, "order-tinker-t2": RETIRED + 10}
    assert sweep_expired(store, tasks, expires - 1) == []
    assert store.load_manifest(TASK) is not None
    assert sweep_expired(store, tasks, expires) == [TASK]
    assert not [k for k in bucket.objects if TASK + "/" in k]
    assert _tinker_keys(bucket, "order-tinker-t2")                     # its own clock: 10 s later
    assert sweep_expired(store, {"order-tinker-t2": RETIRED + 10}, expires + 10) == ["order-tinker-t2"]
    assert list(bucket.objects) == ["reliquary/rl-delivery/order-other/manifest.json"]


def _artifact(name, kind, data):
    chunks = [{"offset": o, "size": len(data[o:o + CHUNK_BYTES]),
               "sha256": hashlib.sha256(data[o:o + CHUNK_BYTES]).hexdigest()} for o in range(0, len(data), CHUNK_BYTES)]
    art = {"name": name, "kind": kind, "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
           "content_type": "application/octet-stream", "chunks": chunks}
    return {**art, "artifact_id": _artifact_id(art)}


def _sealed(manifest):
    return {**manifest, "manifest_sha256": canonical_sha256(manifest)}


def _load(bucket, store, manifest):
    bucket.objects.pop(f"reliquary/rl-delivery/{TASK}/manifest.json", None)
    import json

    bucket.put_object("private", f"reliquary/rl-delivery/{TASK}/manifest.json", json.dumps(manifest).encode())
    return store.load_manifest(TASK)


def test_v1_hosted_manifests_still_validate(setup):
    bucket, store, _ = setup
    v1 = {"schema": SCHEMA, "task_id": TASK, "training_id": "t1", "order_sha256": "a" * 64, "run_id": TASK,
          "checkpoint": {"version": 2, "sha256": "b" * 64}, "index_sha256": "c" * 64,
          "files": [_artifact("w.bin", "weights", b"w"), _artifact("checkpoint-index.json", "index", b"{}")]}
    assert _load(bucket, store, _sealed(v1))["checkpoint"]["version"] == 2
    with pytest.raises(ValueError):                                    # v1 rules unchanged
        _load(bucket, store, _sealed({**v1, "files": v1["files"][:1]}))
    with pytest.raises(ValueError):                                    # no v2 field in a v1 manifest
        _load(bucket, store, _sealed({**v1, "expires_at": 1.0}))
    adapter = _artifact("adapter.safetensors", "adapter", b"x")
    v2 = {"schema": SCHEMA_V2, "task_id": TASK, "training_id": "t1", "order_sha256": "a" * 64,
          "checkpoints": [{"model_id": "m1", "kind": "weights", "name": "s", "created_at": 1.0,
                           "artifact_ids": [adapter["artifact_id"]]}],
          "latest": {"model_id": "m1", "kind": "weights", "name": "s"}, "expires_at": 9.0, "files": [adapter]}
    assert _load(bucket, store, _sealed(v2))["latest"]["name"] == "s"
    for broken in ({**v2, "run_id": TASK}, {**v2, "latest": {"model_id": "m1", "kind": "weights", "name": "x"}},
                   {**v2, "files": [_artifact("w.bin", "weights", b"w")]},
                   {**v2, "files": [adapter, _artifact("other.bin", "adapter", b"y")]}):
        with pytest.raises(ValueError):
            _load(bucket, store, _sealed(broken))


def test_deliveries_route_tinker_orders(monkeypatch, setup):
    bucket, store, oc = setup
    _save(bucket, oc, "m1", "weights", "step-1", 10.0, {"adapter.safetensors": b"abc"})
    from reliquary.rl_orders import lora_delivery
    from reliquary.validator import rl_spend, rl_supervisor

    monkeypatch.setattr(PodCheckpointStore, "from_env", classmethod(lambda cls, **kw: store))
    monkeypatch.setattr(rl_supervisor, "admin_final", lambda e: True)
    monkeypatch.setattr(rl_spend, "read_spend", lambda t: {"task_id": t, "final_saves": "done"})
    monkeypatch.setattr(lora_delivery, "entry_retired_time", lambda e: RETIRED)
    monkeypatch.setattr(pod_delivery, "deliver_order", lambda *a, **k: pytest.fail("hosted path"))
    assert PodDeliveries()._from_env(_entry()) == "delivered"
    assert store.load_manifest(TASK)["expires_at"] == RETIRED + RETENTION_S
    swept = PodDeliveries()
    swept._store = store
    assert swept.sweep([_entry()], RETIRED + RETENTION_S) == [TASK]
    assert store.load_manifest(TASK) is None
    assert swept.sweep([_entry()], RETIRED + RETENTION_S + 1) == []          # swept once per process


class Sweeps:
    def __init__(self):
        self.calls = []

    def offer(self, entry):
        return False

    def sweep(self, entries, now):
        self.calls.append(([e.task_id for e in entries], now))
        return []


def test_the_supervisor_sweeps_retired_tinker_orders_hourly(tmp_path):
    now, deliveries = [1000.0], Sweeps()
    entries = {"order-tinker-t1": _entry(), "order-tinker-t2": _entry("order-tinker-t2", status="active"),
               "pod": SimpleNamespace(task_id="pod", status="retired", params={"training_order": {}})}
    sup = Supervisor(lambda: entries, lambda *a: SimpleNamespace(poll=lambda: None), ports=range(9100, 9105), map_path=tmp_path / "map.json",
                     clock=lambda: now[0], final_of=lambda e: True, deliveries=deliveries)
    sup.tick()
    now[0] += 60
    sup.tick()
    now[0] += 3600
    sup.tick()
    assert deliveries.calls == [(["order-tinker-t1"], 1000.0), (["order-tinker-t1"], 4660.0)]


@pytest.mark.parametrize("saves", ["pending", "running", None])
def test_final_saves_stuck_in_the_summary_deliver_once_the_index_times_out(setup, saves):
    bucket, store, oc = setup
    _save(bucket, oc, "m1", "weights", "step-1", 10.0, {"adapter.safetensors": b"abc"})
    oc.stop(1000.0 - 599)
    assert _deliver(store, oc, saves=saves) == "waiting"                # the window is still open
    stopped = OrderCheckpoints(bucket, "private", TASK, clock=lambda: 1001.0 + 1)
    assert _deliver(store, stopped, saves=saves) == "delivered"         # 601 s after the stop


def test_an_index_entry_the_manifest_cannot_hold_is_skipped(setup, caplog):
    import json

    bucket, store, oc = setup
    # bittensor's import leaves loggers that exist then at CRITICAL (shared/log_levels.py): ask for ERROR here.
    caplog.set_level("ERROR", logger="reliquary.rl_orders.lora_delivery")
    _save(bucket, oc, "m1", "weights", "step-1", 10.0, {"adapter.safetensors": b"abc"})
    key = f"{TINKER_PREFIX}{TASK}/index.json"
    doc = json.loads(bucket.objects[key])
    good = doc["models"]["m1"]["weights/step-1"]
    bad = {**good, "files": [{"name": "_x.bin", "size": 3, "sha256": "ab" * 32}]}
    doc["models"]["m1"]["auto/7"] = {**bad, "kind": "auto", "name": "7", "created_at": 99.0}
    doc["models"]["m2"] = {"weights/a": {**good, "model_id": "m2", "name": "a", "created_at": -1},
                           "weights/b": {**good, "model_id": "m2", "name": "b", "created_at": 50.0,
                                         "files": [{**good["files"][0], "sha256": "zz"}]}}
    bucket.put_object("private", key, json.dumps(doc).encode())
    assert _deliver(store, oc) == "delivered"
    manifest = store.load_manifest(TASK)
    assert [(c["model_id"], c["name"]) for c in manifest["checkpoints"]] == [("m1", "step-1")]
    assert manifest["latest"]["name"] == "step-1"
    assert sum("skipping checkpoint" in r.message for r in caplog.records) == 3


@pytest.mark.parametrize("saves", ["running", None])
def test_a_retired_order_whose_index_never_stopped_stops_at_retirement(setup, saves):
    bucket, store, oc = setup
    _save(bucket, oc, "m1", "weights", "step-1", 10.0, {"adapter.safetensors": b"abc"})

    def attempt(at, retired):
        later = OrderCheckpoints(bucket, "private", TASK, clock=lambda: at)
        return deliver_lora(_entry(), store, later, is_final=lambda e: True, final_saves=saves,
                              retired_time=lambda e: retired)

    assert attempt(1000.0, 900.0) == "waiting"
    assert oc.index()["stopped_at"] == 900.0
    assert attempt(1100.0, 950.0) == "waiting"                          # an earlier stop is kept
    assert oc.index()["stopped_at"] == 900.0
    assert attempt(900.0 + 601, 900.0) == "delivered"


def test_a_save_past_its_customer_ttl_is_not_delivered(setup, caplog):
    import json

    bucket, store, oc = setup
    caplog.set_level("INFO", logger="reliquary.rl_orders.lora_delivery")
    _save(bucket, oc, "m1", "weights", "kept", 10.0, {"adapter.safetensors": b"abc"})
    _save(bucket, oc, "m1", "weights", "expired", 20.0, {"adapter.safetensors": b"def"})
    _save(bucket, oc, "m1", "weights", "alive", 30.0, {"adapter.safetensors": b"ghi"})
    key = f"{TINKER_PREFIX}{TASK}/index.json"
    doc = json.loads(bucket.objects[key])
    doc["models"]["m1"]["weights/expired"]["ttl_seconds"] = 980          # 20 + 980 = 1000: past at delivery
    doc["models"]["m1"]["weights/alive"]["ttl_seconds"] = 971            # 30 + 971 = 1001: still alive
    bucket.put_object("private", key, json.dumps(doc).encode())
    assert _deliver(store, oc) == "delivered"
    manifest = store.load_manifest(TASK)
    assert sorted(c["name"] for c in manifest["checkpoints"]) == ["alive", "kept"]
    assert any("expired" in r.getMessage() and "ttl" in r.getMessage().lower() for r in caplog.records)


def test_an_order_whose_saves_all_expired_delivers_no_steps(setup):
    import json

    bucket, store, oc = setup
    _save(bucket, oc, "m1", "weights", "gone", 10.0, {"adapter.safetensors": b"abc"})
    key = f"{TINKER_PREFIX}{TASK}/index.json"
    doc = json.loads(bucket.objects[key])
    doc["models"]["m1"]["weights/gone"]["ttl_seconds"] = 60
    bucket.put_object("private", key, json.dumps(doc).encode())
    assert _deliver(store, oc) == "no_steps"


def test_the_delivery_skip_pass_counts_chunks():
    from reliquary.rl_orders.checkpoint_delivery import MAX_CHUNKS
    from reliquary.rl_orders.lora_delivery import _saved

    size = 40 * CHUNK_BYTES + 1                                          # 41 chunks, 40 chunks' worth of bytes
    def entry(name, created, n):
        return {"model_id": "m1", "kind": "weights", "name": name, "commit_id": "c1", "created_at": created,
                "ttl_seconds": None, "files": [{"name": f"f{i}.bin", "size": size, "sha256": "ab" * 32}
                                               for i in range(n)]}
    index = {"models": {"m1": {"weights/old": entry("old", 1.0, 200), "weights/new": entry("new", 2.0, 200)}}}
    assert 400 * 41 > MAX_CHUNKS
    assert [e["name"] for e in _saved(TASK, index, now=3.0)] == ["new"]


def _managed_entry():
    entry = _entry()
    entry.params["training_order"]["lora"] = {"loop": "managed"}
    return entry


def _named_and_auto_saves(bucket, oc, *, final_at=None):
    _save(bucket, oc, "m1", "weights", "000010", 100.0, {"adapter.safetensors": b"ten"})
    if final_at is not None:
        _save(bucket, oc, "m1", "weights", "final", final_at, {"adapter.safetensors": b"fin"})
    _save(bucket, oc, "m1", "auto", "final", 300.0, {"adapter.safetensors": b"auto"})


def _deliver_entry(entry, store, oc):
    return deliver_lora(entry, store, oc, is_final=lambda e: True, final_saves="done", retired_time=lambda e: RETIRED)


def _slots(manifest):
    return {f'{c["kind"]}/{c["name"]}' for c in manifest["checkpoints"]}


def test_managed_delivery_skips_auto(setup):
    bucket, store, oc = setup
    _named_and_auto_saves(bucket, oc, final_at=200.0)
    assert _deliver_entry(_managed_entry(), store, oc) == "delivered"
    manifest = store.load_manifest(TASK)
    assert _slots(manifest) == {"weights/000010", "weights/final"}
    assert manifest["latest"] == {"model_id": "m1", "kind": "weights", "name": "final"}


def test_managed_gave_up_latest_is_newest_named(setup):
    bucket, store, oc = setup
    _save(bucket, oc, "m1", "weights", "000010", 100.0, {"adapter.safetensors": b"ten"})
    _save(bucket, oc, "m1", "weights", "000020", 200.0, {"adapter.safetensors": b"twenty"})
    _save(bucket, oc, "m1", "auto", "final", 300.0, {"adapter.safetensors": b"auto"})
    assert _deliver_entry(_managed_entry(), store, oc) == "delivered"
    assert store.load_manifest(TASK)["latest"] == {"model_id": "m1", "kind": "weights", "name": "000020"}


def test_byol_delivery_unchanged(setup):
    bucket, store, oc = setup
    _save(bucket, oc, "m1", "weights", "000010", 100.0, {"adapter.safetensors": b"ten"})
    _save(bucket, oc, "m1", "weights", "000020", 200.0, {"adapter.safetensors": b"twenty"})
    _save(bucket, oc, "m1", "auto", "final", 300.0, {"adapter.safetensors": b"auto"})
    assert _deliver_entry(_entry(), store, oc) == "delivered"
    manifest = store.load_manifest(TASK)
    assert "auto/final" in _slots(manifest)
    assert manifest["latest"] == {"model_id": "m1", "kind": "auto", "name": "final"}


def test_managed_with_only_auto_saves_delivers_the_newest(setup):
    bucket, store, oc = setup
    _save(bucket, oc, "m1", "auto", "5", 100.0, {"adapter.safetensors": b"old"})
    _save(bucket, oc, "m1", "auto", "9", 300.0, {"adapter.safetensors": b"new"})
    assert _deliver_entry(_managed_entry(), store, oc) == "delivered"
    manifest = store.load_manifest(TASK)
    assert _slots(manifest) == {"auto/9"}
    assert manifest["latest"] == {"model_id": "m1", "kind": "auto", "name": "9"}


def test_managed_delivery_holds_only_the_retained_saves(setup):
    # final and the newest MANAGED_PERIODIC_KEPT periodic saves (both kinds): what the loop keeps
    from reliquary.tinker_market.checkpoints import MANAGED_PERIODIC_KEPT

    bucket, store, oc = setup
    for i, step in enumerate(range(10, 70, 10)):
        model = "m0" if step < 30 else "m1"                   # a pod loss: the earlier saves under another model
        for kind in ("weights", "sampler_weights"):
            _save(bucket, oc, model, kind, f"{step:06d}", float(step), {"adapter.safetensors": bytes([i, 1])})
    _save(bucket, oc, "m1", "weights", "final", 500.0, {"adapter.safetensors": b"fin"})
    _save(bucket, oc, "m1", "auto", "final", 600.0, {"adapter.safetensors": b"auto"})
    assert _deliver_entry(_managed_entry(), store, oc) == "delivered"
    manifest = store.load_manifest(TASK)
    kept = [f"{s:06d}" for s in range(70 - 10 * MANAGED_PERIODIC_KEPT, 70, 10)]
    assert _slots(manifest) == {"weights/final", *(f"{k}/{n}" for k in ("weights", "sampler_weights") for n in kept)}
    assert manifest["latest"] == {"model_id": "m1", "kind": "weights", "name": "final"}


def test_trained_adapter_registered_on_delivery(setup):
    bucket, store, oc = setup
    _named_and_auto_saves(bucket, oc, final_at=200.0)
    _save(bucket, oc, "m1", "sampler_weights", "final", 200.0, {"adapter_model.safetensors": b"peft", "adapter_parametrization.json": b"{}"})
    entry = _managed_entry()
    entry.params["training_order"]["account"] = "acct"
    entry.contract = {"model_id": "r/m", "model_revision": "a" * 40}
    seen = []
    done = deliver_lora(entry, store, oc, is_final=lambda e: True, final_saves="done", retired_time=lambda e: RETIRED,
                        register=lambda files, **kw: seen.append((files, kw)))
    assert done == "delivered"
    assert seen == [({"adapter_model.safetensors": b"peft"}, {"account": "acct", "model": "r/m", "revision": "a" * 40})]


def test_a_failing_registration_never_blocks_the_delivery(setup):
    bucket, store, oc = setup
    _named_and_auto_saves(bucket, oc, final_at=200.0)
    entry = _managed_entry()
    entry.params["training_order"]["account"] = "acct"
    entry.contract = {"model_id": "r/m", "model_revision": "a" * 40}

    def boom(files, **kw):
        raise RuntimeError("registry down")

    assert deliver_lora(entry, store, oc, is_final=lambda e: True, final_saves="done", retired_time=lambda e: RETIRED,
                        register=boom) == "delivered"
    assert store.load_manifest(TASK) is not None


def test_the_delivered_peft_adapter_carries_the_names_peft_loads(setup):
    import torch
    from safetensors.torch import load, save

    bucket, store, oc = setup
    names = ("model.layers.0.q_proj.lora_A.weight", "model.layers.0.q_proj.lora_B.weight")
    tensors = {n: torch.full((2, 3), float(i), dtype=torch.bfloat16) for i, n in enumerate(names)}
    raw = save(tensors, metadata={"format": "pt"})
    _save(bucket, oc, "m1", "weights", "final", 200.0, {"adapter_model.safetensors": raw})
    _save(bucket, oc, "m1", "sampler_weights", "final", 200.0, {"adapter_model.safetensors": raw})
    assert _deliver_entry(_managed_entry(), store, oc) == "delivered"
    manifest = store.load_manifest(TASK)
    by_id = {f["artifact_id"]: f for f in manifest["files"]}
    got = {c["kind"]: by_id[c["artifact_ids"][0]] for c in manifest["checkpoints"]}
    body = {k: bucket.objects[f"{store._folder(TASK)}/objects/{f['sha256']}"] for k, f in got.items()}
    assert body["weights"] == raw                                # the training state is delivered as saved
    delivered = load(body["sampler_weights"])
    assert set(delivered) == {"base_model.model." + n for n in names}
    assert all(torch.equal(delivered["base_model.model." + n], t) for n, t in tensors.items())
    assert peft_named(body["sampler_weights"]) == body["sampler_weights"]
    assert peft_named(b"not safetensors") == b"not safetensors"
