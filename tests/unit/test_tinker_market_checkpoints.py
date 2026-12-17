import json

import pytest

from reliquary.tinker_market.checkpoints import (
    CheckpointRefused, OrderCheckpoints, PREFIX, FINAL_WINDOW_S)

TASK = "order-1"
MODEL = "model-b5eaea603d53"


class _Err(Exception):
    def __init__(self, code):
        self.response = {"Error": {"Code": code}}


class _Body:
    def __init__(self, data):
        self._d = data

    def read(self, *a):
        return self._d


class FakeS3:
    def __init__(self):
        self.objects = {}
        self.deleted = []
        self.fail_next_put = 0
        self._n = 0

    def put_object(self, Bucket, Key, Body, IfMatch=None, IfNoneMatch=None, **kw):
        if self.fail_next_put:
            self.fail_next_put -= 1
            raise _Err("PreconditionFailed")
        cur = self.objects.get(Key)
        if IfNoneMatch == "*" and cur is not None:
            raise _Err("PreconditionFailed")
        if IfMatch is not None and (cur is None or cur[1] != IfMatch):
            raise _Err("PreconditionFailed")
        self._n += 1
        self.objects[Key] = (Body, f'"e{self._n}"')

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise _Err("NoSuchKey")
        body, etag = self.objects[Key]
        return {"Body": _Body(body), "ETag": etag}

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise _Err("404")
        body, etag = self.objects[Key]
        return {"ContentLength": len(body), "ETag": etag}

    def delete_object(self, Bucket, Key):
        self.deleted.append(Key)
        self.objects.pop(Key, None)

    def generate_presigned_url(self, op, Params, ExpiresIn):
        return f"https://r2/{op}/{Params['Key']}?ttl={ExpiresIn}"


class _Sized(bytes):
    """An object whose HEAD answers a large size without holding it."""

    def __new__(cls, size):
        obj = super().__new__(cls, b"")
        obj.size = size
        return obj

    def __len__(self):
        return self.size


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


def _make():
    s3, clock = FakeS3(), Clock()
    return s3, clock, OrderCheckpoints(s3, "bkt", TASK, clock=clock)


def _save(s3, oc, name="step-1", commit="c1", kind="weights", data=b"abc", model=MODEL):
    key = oc.object_key(model, kind, name, commit, "adapter.bin")
    s3.objects[key] = (data, '"x"')
    rec = {"model_id": model, "kind": kind, "name": name, "commit_id": commit,
           "created_at": 5.0, "ttl_seconds": None,
           "files": [{"name": "adapter.bin", "size": len(data), "sha256": "ab" * 32}]}
    return key, rec


def test_keys_outside_the_order_are_refused():
    s3, _, oc = _make()
    for bad in (f"{PREFIX}other/{MODEL}/weights/a/c/f", f"{PREFIX}{TASK}/{MODEL}/weights/../c/f",
                f"{PREFIX}{TASK}//weights/a/c/f", f"{PREFIX}{TASK}/index.json"):
        with pytest.raises(CheckpointRefused) as e:
            oc.grant_uploads([bad], [1])
        assert e.value.code == "scope"
    with pytest.raises(CheckpointRefused) as e:
        oc.object_key(MODEL, "weights", "a/b", "c", "f")
    assert e.value.code == "scope"


def test_upload_grants_are_put_urls_of_900_s():
    _, _, oc = _make()
    key = oc.object_key(MODEL, "weights", "a", "c", "f")
    url = oc.grant_uploads([key], [10])[key]
    assert "put_object" in url and "ttl=900" in url


def test_a_file_over_5_gib_is_refused():
    _, _, oc = _make()
    key = oc.object_key(MODEL, "weights", "a", "c", "f")
    with pytest.raises(CheckpointRefused) as e:
        oc.grant_uploads([key], [5 * 1024**3 + 1])
    assert e.value.code == "size"


def test_commit_checks_each_object_and_records_it():
    s3, _, oc = _make()
    _, rec = _save(s3, oc)
    entry = oc.commit(rec)
    assert oc.index()["models"][MODEL]["weights/step-1"] == entry
    assert entry["commit_id"] == "c1"
    _, rec2 = _save(s3, oc, name="b", commit="c2")
    rec2["files"][0]["size"] += 1
    with pytest.raises(CheckpointRefused) as e:
        oc.commit(rec2)
    assert e.value.code == "size"
    rec3 = dict(rec2, name="c", commit_id="c3")
    with pytest.raises(CheckpointRefused) as e:
        oc.commit(rec3)
    assert e.value.code == "missing"


def test_an_overwrite_points_at_the_new_commit_then_deletes_the_old():
    s3, _, oc = _make()
    k1, r1 = _save(s3, oc, commit="c1")
    oc.commit(r1)
    k2, r2 = _save(s3, oc, commit="c2")
    oc.commit(r2)
    assert oc.index()["models"][MODEL]["weights/step-1"]["commit_id"] == "c2"
    assert s3.deleted == [k1] and k2 in s3.objects


def test_racing_commits_both_land():
    s3, _, oc = _make()
    _, r1 = _save(s3, oc, name="a", commit="c1")
    _, r2 = _save(s3, oc, name="b", commit="c2")
    oc.commit(r1)
    s3.fail_next_put = 1
    oc.commit(r2)
    assert set(oc.index()["models"][MODEL]) == {"weights/a", "weights/b"}


def test_commit_conflict_after_five_retries():
    s3, _, oc = _make()
    _, r1 = _save(s3, oc)
    s3.fail_next_put = 5
    with pytest.raises(CheckpointRefused) as e:
        oc.commit(r1)
    assert e.value.code == "conflict"


def test_reads_only_for_indexed_keys():
    s3, _, oc = _make()
    key, rec = _save(s3, oc)
    oc.commit(rec)
    url = oc.grant_reads([key])[key]
    assert "get_object" in url and "ttl=3600" in url
    with pytest.raises(CheckpointRefused) as e:
        oc.grant_reads([oc.object_key(MODEL, "weights", "zz", "c", "f")])
    assert e.value.code == "scope"


def test_delete_removes_the_entry_then_the_objects():
    s3, _, oc = _make()
    key, rec = _save(s3, oc)
    oc.commit(rec)
    oc.delete(MODEL, "weights", "step-1")
    assert oc.index()["models"].get(MODEL, {}) == {}
    assert key not in s3.objects


def test_after_stop_only_final_commits_until_done_or_600_s():
    s3, clock, oc = _make()
    _, r = _save(s3, oc)
    oc.commit(r)
    assert oc.final_state(clock()) == "running" and not oc.closed(clock())
    oc.stop(clock())
    assert oc.final_state(clock()) == "pending"
    _, rx = _save(s3, oc, name="x", commit="c9")
    with pytest.raises(CheckpointRefused) as e:
        oc.commit(rx)
    assert e.value.code == "closed"
    k, rf = _save(s3, oc, name="final", commit="c5", kind="auto")
    oc.grant_uploads([k], [3])
    oc.commit(rf)
    _, rf2 = _save(s3, oc, name="final", commit="c6", kind="sampler_weights")
    with pytest.raises(CheckpointRefused):
        oc.commit(rf2)
    assert oc.final_state(clock()) == "pending"
    oc.final_done([MODEL])
    assert oc.final_state(clock()) == "done" and oc.closed(clock())
    with pytest.raises(CheckpointRefused) as e:
        oc.grant_uploads([k], [3])
    assert e.value.code == "closed"
    assert oc.index()["closed_at"] is not None


def test_timeout_closes_and_is_done_and_survives_restart():
    s3, clock, oc = _make()
    _, r = _save(s3, oc)
    oc.commit(r)
    oc.stop(clock())
    clock.t += FINAL_WINDOW_S + 1
    assert oc.closed(clock.t) and oc.final_state(clock.t) == "done"
    _, rf = _save(s3, oc, name="final", commit="c5")
    with pytest.raises(CheckpointRefused) as e:
        oc.commit(rf)
    assert e.value.code == "closed"
    again = OrderCheckpoints(s3, "bkt", TASK, clock=clock)
    assert again.closed(clock.t)
    assert json.loads(s3.objects[f"{PREFIX}{TASK}/index.json"][0])["stopped_at"] == 1000.0


def test_final_state_waits_for_the_final_done_even_without_models():
    """A model the customer never saved has nothing in the index until the gateway's final save lands: an empty
    index at the stop is "pending" (the pod is kept), "none" only once the gateway reported no live model."""
    _, clock, oc = _make()
    assert oc.final_state(clock()) == "running"
    oc.stop(clock())
    assert oc.final_state(clock()) == "pending" and not oc.closed(clock())
    oc.final_done([])
    assert oc.final_state(clock()) == "none" and oc.closed(clock())


def test_an_empty_index_times_out_done_after_600_s():
    _, clock, oc = _make()
    oc.stop(clock())
    clock.t += FINAL_WINDOW_S
    assert oc.final_state(clock()) == "done"


def test_a_final_save_of_a_never_saved_model_lands_before_none():
    s3, clock, oc = _make()
    oc.stop(clock())
    k, rf = _save(s3, oc, name="final", commit="c5", kind="auto")
    oc.grant_uploads([k], [3])
    oc.commit(rf)
    assert oc.final_state(clock()) == "pending"
    oc.final_done([MODEL])
    assert oc.final_state(clock()) == "done"


def test_the_gateways_encoded_model_ids_close_the_window():
    """Session model ids ``<session>:train:<n>`` are indexed as their bucket segment (':' -> '..'); the
    gateway's final-done names them the same way."""
    s3, clock, oc = _make()
    model = "session-ab..train..0"
    oc.commit(_save(s3, oc, model=model)[1])
    oc.stop(clock())
    oc.final_done([model])
    assert oc.final_state(clock()) == "done" and oc.closed(clock())


def test_a_delete_that_removes_nothing_does_not_rewrite_the_index():
    s3, _, oc = _make()
    oc.commit(_save(s3, oc)[1])
    before = s3.objects[f"{PREFIX}{TASK}/index.json"]
    oc.delete(MODEL, "weights", "never-saved")
    assert s3.objects[f"{PREFIX}{TASK}/index.json"] == before


def test_no_upload_grant_for_a_key_already_indexed():
    s3, _, oc = _make()
    key, rec = _save(s3, oc)
    oc.commit(rec)
    with pytest.raises(CheckpointRefused) as e:
        oc.grant_uploads([key], [3])
    assert e.value.code == "conflict"
    assert s3.objects[key][0] == b"abc"


def test_after_stop_only_automatic_saves_are_deleted():
    s3, clock, oc = _make()
    oc.commit(_save(s3, oc)[1])
    oc.commit(_save(s3, oc, name="3", commit="c3", kind="auto")[1])
    oc.stop(clock())
    with pytest.raises(CheckpointRefused) as e:
        oc.delete(MODEL, "weights", "step-1")
    assert e.value.code == "closed"
    oc.delete(MODEL, "auto", "3")
    assert set(oc.index()["models"][MODEL]) == {"weights/step-1"}


def test_chunks_count_against_the_manifest_limit():
    from reliquary.rl_orders.checkpoint_delivery import CHUNK_BYTES, MAX_CHUNKS

    s3, _, oc = _make()
    # one byte past a chunk boundary costs a whole chunk: 400 files of 40 chunks + 1 byte fit the byte limit
    # (16000 chunks' worth) but need 16400 chunks
    n, size = 400, 40 * CHUNK_BYTES + 1
    files = []
    for i in range(n):
        s3.objects[oc.object_key(MODEL, "weights", "big", "c1", f"f{i}.bin")] = (_Sized(size), '"x"')
        files.append({"name": f"f{i}.bin", "size": size, "sha256": "ab" * 32})
    assert n * size <= MAX_CHUNKS * CHUNK_BYTES and n * 41 > MAX_CHUNKS
    rec = {"model_id": MODEL, "kind": "weights", "name": "big", "commit_id": "c1", "created_at": 5.0,
           "ttl_seconds": None, "files": files}
    with pytest.raises(CheckpointRefused) as e:
        oc.commit(rec)
    assert e.value.code == "limit"
    oc.commit(rec | {"files": files[:n - 1]})


def test_a_failed_object_delete_after_the_swap_does_not_fail_the_commit():
    s3, _, oc = _make()
    _, r1 = _save(s3, oc, commit="c1")
    oc.commit(r1)

    def boom(Bucket, Key):
        raise _Err("InternalError")
    s3.delete_object = boom
    _, r2 = _save(s3, oc, commit="c2")
    entry = oc.commit(r2)
    assert entry["commit_id"] == "c2"
    assert oc.index()["models"][MODEL]["weights/step-1"]["commit_id"] == "c2"
    oc.delete(MODEL, "weights", "step-1")
    assert oc.index()["models"][MODEL] == {}


@pytest.mark.parametrize("change", [
    {"files": [{"name": "adapter.bin", "size": 3, "sha256": "AB" * 32}]},
    {"files": [{"name": "adapter.bin", "size": 3, "sha256": "ab" * 31}]},
    {"files": [{"name": "_adapter.bin", "size": 3, "sha256": "ab" * 32}]},
    {"files": [{"name": ".adapter.bin", "size": 3, "sha256": "ab" * 32}]},
    {"created_at": -1.0}, {"created_at": float("inf")}, {"created_at": float("nan")}, {"created_at": True},
])
def test_a_record_the_delivery_could_not_hold_is_refused(change):
    s3, _, oc = _make()
    _, rec = _save(s3, oc)
    with pytest.raises(CheckpointRefused) as e:
        oc.commit(rec | change)
    assert e.value.code == "invalid"
    assert oc.index()["models"] == {}


def test_the_257th_live_checkpoint_is_refused():
    from reliquary.tinker_market.checkpoints import MAX_CHECKPOINTS

    s3, _, oc = _make()
    for i in range(MAX_CHECKPOINTS):
        oc.commit(_save(s3, oc, name=f"s{i}", model=f"m{i % 4}")[1])
    _, rec = _save(s3, oc, name="one-more")
    with pytest.raises(CheckpointRefused) as e:
        oc.commit(rec)
    assert e.value.code == "limit"
    oc.commit(_save(s3, oc, name="s1", commit="c2", model="m1")[1])        # a re-save of a live slot still lands
    oc.delete("m0", "weights", "s0")
    oc.commit(rec)


def test_files_over_the_manifest_limit_are_refused():
    from reliquary.rl_orders.pod_delivery import MAX_V2_FILES

    s3, _, oc = _make()
    files = []
    for i in range(MAX_V2_FILES // 2 + 1):
        for name in ("big", "big2"):
            s3.objects[oc.object_key(MODEL, "weights", name, "c1", f"f{i}.bin")] = (b"x", '"x"')
        files.append({"name": f"f{i}.bin", "size": 1, "sha256": "ab" * 32})
    rec = {"model_id": MODEL, "kind": "weights", "name": "big", "commit_id": "c1", "created_at": 5.0,
           "ttl_seconds": None, "files": files[:MAX_V2_FILES // 2]}
    oc.commit(rec)
    with pytest.raises(CheckpointRefused) as e:
        oc.commit(rec | {"name": "big2", "files": files})
    assert e.value.code == "limit"


def test_after_stop_only_the_gateways_auto_final_lands_once_per_model():
    s3, clock, oc = _make()
    oc.commit(_save(s3, oc, name="final", commit="c1", kind="external_weights")[1])    # the customer's own
    oc.stop(clock())
    key, auto = _save(s3, oc, name="final", commit="c2", kind="auto")
    assert key in oc.grant_uploads([key], [3])
    oc.commit(auto)
    for kind, commit in (("external_weights", "c3"), ("auto", "c4")):
        k, rec = _save(s3, oc, name="final", commit=commit, kind=kind)
        for call in (lambda: oc.grant_uploads([k], [3]), lambda: oc.commit(rec)):
            with pytest.raises(CheckpointRefused) as e:
                call()
            assert e.value.code == "closed"
    models = oc.index()["models"][MODEL]
    assert models["external_weights/final"]["commit_id"] == "c1" and models["auto/final"]["commit_id"] == "c2"


def test_the_gateways_final_done_closes_the_window_whatever_it_names():
    """A model whose session ended before the stop stays in the index, but the gateway no longer holds it and never
    reports it: its report alone closes the window."""
    s3, clock, oc = _make()
    for model in ("x-ended", "a", "b"):
        oc.commit(_save(s3, oc, model=model)[1])
    oc.stop(clock())
    oc.final_done(["a", "b"])
    assert oc.final_state(clock()) == "done" and oc.closed(clock())
    k, rf = _save(s3, oc, name="final", commit="c9", kind="auto", model="x-ended")
    with pytest.raises(CheckpointRefused) as e:
        oc.commit(rf)
    assert e.value.code == "closed"


def test_an_empty_final_done_is_done_with_checkpoints_and_none_without():
    s3, clock, full = _make()
    full.commit(_save(s3, full)[1])
    full.stop(clock())
    full.final_done([])
    assert full.final_state(clock()) == "done" and full.closed(clock())
    _, clock, empty = _make()
    empty.stop(clock())
    empty.final_done([])
    assert empty.final_state(clock()) == "none" and empty.closed(clock())


def test_a_final_done_before_the_stop_is_refused():
    s3, clock, oc = _make()
    oc.commit(_save(s3, oc)[1])
    with pytest.raises(CheckpointRefused) as e:
        oc.final_done([MODEL])
    assert e.value.code == "closed"
    assert oc.index()["final_done"] == [] and not oc.index()["final_reported"]
    oc.stop(clock())
    assert oc.final_state(clock()) == "pending"


def test_read_checkpoint_returns_entry_and_urls():
    s3, _, oc = _make()
    files = ["adapter_model.safetensors", "adapter_state--.metadata"]
    rec = {"model_id": MODEL, "kind": "weights", "name": "000010", "commit_id": "c10", "created_at": 5.0,
           "ttl_seconds": None, "files": []}
    for f in files:
        s3.objects[oc.object_key(MODEL, "weights", "000010", "c10", f)] = (b"abc", '"x"')
        rec["files"].append({"name": f, "size": 3, "sha256": "ab" * 32})
    oc.commit(rec)
    entry, urls = oc.read_checkpoint(MODEL, "weights", "000010")
    assert entry["commit_id"] == "c10"
    assert {f["name"] for f in entry["files"]} == set(files)
    assert set(urls) == set(files) and all("get_object" in u for u in urls.values())


def test_read_unindexed_refused():
    _, _, oc = _make()
    with pytest.raises(CheckpointRefused) as e:
        oc.read_checkpoint(MODEL, "weights", "000010")
    assert e.value.code == "missing"


@pytest.mark.parametrize("kind", ["weights", "sampler_weights"])
def test_managed_final_named_after_stop(kind):
    s3 = FakeS3()
    clock = Clock()
    managed = OrderCheckpoints(s3, "bkt", TASK, clock=clock, managed=True)
    key = managed.object_key(MODEL, kind, "final", "c1", "f")
    managed.stop(clock())
    assert key in managed.grant_uploads([key], [3])
    plain = OrderCheckpoints(s3, "bkt", TASK, clock=clock)
    with pytest.raises(CheckpointRefused) as e:
        plain.grant_uploads([key], [3])
    assert e.value.code == "closed"
    clock.t += FINAL_WINDOW_S + 1
    for oc in (managed, plain):
        with pytest.raises(CheckpointRefused) as e:
            oc.grant_uploads([key], [3])
        assert e.value.code == "closed"


def _managed_save(s3, oc, model, name, created, files=1):
    recs = []
    for kind in ("weights", "sampler_weights"):
        fs = []
        for i in range(files):
            key = oc.object_key(model, kind, name, "c1", f"f{i}.bin")
            s3.objects[key] = (b"abc", '"x"')
            fs.append({"name": f"f{i}.bin", "size": 3, "sha256": "ab" * 32})
        recs.append({"model_id": model, "kind": kind, "name": name, "commit_id": "c1", "created_at": created,
                     "ttl_seconds": 604800, "files": fs})
    for rec in recs:
        oc.commit(rec)


def test_a_managed_order_keeps_only_its_newest_periodic_saves():
    # the backstop of the loop's own pruning: a lost pod's saves cannot be deleted through its replacement
    from reliquary.tinker_market.checkpoints import MANAGED_PERIODIC_HELD

    s3, clock = FakeS3(), Clock()
    oc = OrderCheckpoints(s3, "bkt", TASK, clock=clock, managed=True)
    oc.commit(_save(s3, oc, name="7", commit="a1", kind="auto")[1])       # the gateway's own: not the loop's
    for step in range(10, 400, 10):
        model = "old-model" if step < 200 else MODEL                       # a pod loss at step 200
        clock.t += 1
        _managed_save(s3, oc, model, f"{step:06d}", created=float(step))
    models = oc.index()["models"]
    held = sorted((e["model_id"], e["name"]) for es in models.values() for e in es.values()
                  if e["kind"] == "weights")
    assert held == [(MODEL, f"{s:06d}") for s in range(400 - 10 * MANAGED_PERIODIC_HELD, 400, 10)]
    assert all(f"sampler_weights/{n}" in models[MODEL] for _, n in held)
    assert "auto/7" in models[MODEL]
    assert not any(k.startswith(f"{PREFIX}{TASK}/old-model/") for k in s3.objects), "evicted objects are deleted"
    # final never goes
    _managed_save(s3, oc, MODEL, "final", created=1000.0)
    for step in range(400, 460, 10):
        clock.t += 1
        _managed_save(s3, oc, MODEL, f"{step:06d}", created=float(step + 1000))
    assert "weights/final" in oc.index()["models"][MODEL]


def test_eviction_ranks_by_the_markets_clock_not_the_pods():
    from reliquary.tinker_market.checkpoints import MANAGED_PERIODIC_HELD

    s3, clock = FakeS3(), Clock()
    oc = OrderCheckpoints(s3, "bkt", TASK, clock=clock, managed=True)
    clock.t = 100000.0
    for step in range(10, 60, 10):                                         # the lost pod
        clock.t += 600
        _managed_save(s3, oc, "old-model", f"{step:06d}", created=clock.t)
    for step in range(60, 60 + 10 * MANAGED_PERIODIC_HELD, 10):            # the replacement: clock 2 h behind
        clock.t += 600
        _managed_save(s3, oc, MODEL, f"{step:06d}", created=clock.t - 7200)
    models = oc.index()["models"]
    held = sorted((e["model_id"], e["name"]) for es in models.values() for e in es.values()
                  if e["kind"] == "weights")
    assert held == [(MODEL, f"{s:06d}") for s in range(60, 60 + 10 * MANAGED_PERIODIC_HELD, 10)]
    assert "old-model" not in models or not models["old-model"]


def test_a_plain_order_keeps_every_save():
    s3, clock = FakeS3(), Clock()
    oc = OrderCheckpoints(s3, "bkt", TASK, clock=clock)
    for step in range(10, 100, 10):
        _managed_save(s3, oc, MODEL, f"{step:06d}", created=float(step))
    assert len(oc.index()["models"][MODEL]) == 18


def test_the_retained_saves_stay_under_every_cap():
    # the retention the comment in checkpoints.py derives: none of it grows with the run's length
    from reliquary.rl_orders.checkpoint_delivery import CHUNK_BYTES, MAX_CHUNKS
    from reliquary.rl_orders.pod_delivery import MAX_TOTAL_BYTES, MAX_V2_FILES
    from reliquary.tinker_market.checkpoints import (
        AUTO_SAVES_HELD, MANAGED_FILES_PER_AUTO_SAVE, MANAGED_FILES_PER_SAVE, MANAGED_PERIODIC_HELD,
        MANAGED_PERIODIC_KEPT, MANAGED_SAVE_BYTES, MAX_CHECKPOINTS,
    )

    assert MANAGED_PERIODIC_HELD == MANAGED_PERIODIC_KEPT + 1
    saves = MANAGED_PERIODIC_HELD + 1                       # + final
    assert 2 * saves + AUTO_SAVES_HELD <= MAX_CHECKPOINTS
    assert saves * MANAGED_FILES_PER_SAVE + AUTO_SAVES_HELD * MANAGED_FILES_PER_AUTO_SAVE <= MAX_V2_FILES
    assert (saves + AUTO_SAVES_HELD) * MANAGED_SAVE_BYTES <= MAX_TOTAL_BYTES
    assert (saves + AUTO_SAVES_HELD) * (MANAGED_SAVE_BYTES // CHUNK_BYTES + MANAGED_FILES_PER_SAVE) <= MAX_CHUNKS
