"""Serving the catalog from the registry snapshot: the file the controllers load, the supervisor's watch."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys

import pytest
from bittensor_wallet import Keypair

from reliquary.customer_env import parse_env_id
from reliquary.customer_env import snapshot as snap
from reliquary.customer_env.registry import Registry, subnet_key
from reliquary.customer_env.registry_watch import CATALOG_FILE, SHADOW_FILE, RegistryWatch
from reliquary.env_catalog import CATALOG_FILE_ENV, CODE_CATALOG, catalog_document, from_document
from tests.unit.test_rl_supervisor import Rig

KEY = Keypair.create_from_mnemonic(Keypair.generate_mnemonic())


def signer(payload):
    return bytes(KEY.sign(payload)).hex()


class Bucket:
    def __init__(self):
        self.objects = {}

    async def get_bytes(self, key):
        return self.objects.get(key)

    async def create_bytes(self, key, body):
        if key in self.objects:
            return False
        self.objects[key] = body
        return True

    async def replace_bytes(self, key, body):
        self.objects[key] = body


def reference(env):
    """The reference line the env hub writes for a catalog env (``reliquary_envhub.native``)."""
    line = {"schema": snap.NATIVE_REFERENCE_SCHEMA, "format": "native", "ref": "subnet-env", "key": env["name"],
            "env": env["name"], "kind": env["kind"], "lengths": env["lengths"], "orders": env["orders"],
            "bridged": env["bridged"], "rows": [{k: r[k] for k in snap.ROW_IDENTITY if k in r} for r in env["rows"]]}
    return json.dumps(line, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def served_envs(catalog=None):
    catalog = catalog or catalog_document(CODE_CATALOG)
    return [e for e in catalog["environments"] if set(e["live_uses"]) & {"rl", "batch"}]


def publish(tmp_path, bucket, envs, *, block=1, db="envs.sqlite"):
    registry = Registry(str(tmp_path / db))
    for e in envs:
        body = reference(e)
        env = parse_env_id(f"customer:reliquary/{e['name'].replace('_', '-')}@{hashlib.sha256(body).hexdigest()}")
        if registry.get(str(env)) is None:
            registry.submit(env, f"x/{e['name']}")
        registry.update(str(env), status="qualified", uses=[u for u in ("rl", "batch") if u in e["live_uses"]],
                        format="native", kind="single_turn",
                        source={"hub": "reliquary", "catalog": "subnet", "kind": "subnet-env", "aliases": [e["name"]]})
        bucket.objects[subnet_key(env, "tasks.jsonl")] = body
        bucket.objects[subnet_key(env, "record.json")] = json.dumps(registry.get(str(env)).view()).encode()
    for record in registry.qualified():               # what this snapshot drops is no longer qualified
        if all(record.env_id.split("@")[1] != hashlib.sha256(reference(e)).hexdigest() for e in envs):
            registry.update(record.env_id, status="disabled")
    return asyncio.run(snap.publish(registry, bucket, activate_at_block=block, signer_ss58=KEY.ss58_address,
                                    signer=signer))


def head_body(bucket):
    return snap.verify(bucket.objects[snap.HEAD_KEY], KEY.ss58_address)


def test_the_served_catalog_is_the_code_s_catalog(tmp_path):
    bucket = Bucket()
    publish(tmp_path, bucket, served_envs())
    body = head_body(bucket)
    document = snap.served_catalog(body, read_tasks=asyncio.run(snap.read_versions(bucket, body)))
    assert document["snapshot"] == 1 and len(document["environments"]) == len(served_envs())
    assert catalog_document(from_document(document)) == catalog_document(CODE_CATALOG)


def test_a_served_catalog_is_whole_and_consistent_or_refused():
    envs = served_envs()
    document = {"schema": "reliquary/env-catalog/v1", "environments": envs}
    with pytest.raises(ValueError, match="not an environment catalog"):
        from_document({**document, "schema": "x"})
    with pytest.raises(ValueError, match=f"no version of {envs[0]['name']}"):
        from_document({**document, "environments": envs[1:]})
    code = json.loads(json.dumps(next(e for e in envs if e["name"] == "reliquary_code_v1")))
    code["rows"][1]["start"] -= 1                          # RL now reaches into the batch rows, with no ruling
    with pytest.raises(ValueError, match="overlap"):
        from_document({**document, "environments": [e for e in envs if e["name"] != code["name"]] + [code]})
    new = {**code, "name": "reliquary_new_v1", "rows": [r for r in code["rows"] if r["use"] == "rl"]}
    assert "reliquary_new_v1" in from_document({**document, "environments": [*envs, new]})


def test_the_catalog_file_is_what_a_process_serves_and_a_bad_one_stops_it(tmp_path):
    bucket = Bucket()
    envs = served_envs()
    smaller = json.loads(json.dumps(envs))
    math = next(e for e in smaller if e["name"] == "reliquary_hard_math_v1")
    math["rows"] = [r for r in math["rows"] if r["use"] != "batch"]
    math["live_uses"] = ["rl"]
    publish(tmp_path, bucket, smaller)
    body = head_body(bucket)
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(snap.served_catalog(body, read_tasks=asyncio.run(snap.read_versions(bucket, body)))))
    probe = ("from reliquary.env_catalog import CATALOG; "
             "print(sorted(r.use for r in CATALOG['reliquary_hard_math_v1'].rows))")
    env = {**os.environ, CATALOG_FILE_ENV: str(path)}
    out = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "['rl']"
    path.write_text("{}")
    bad = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    assert bad.returncode != 0 and "not an environment catalog" in bad.stderr


def test_the_snapshot_in_force_is_found_back_through_the_chain(tmp_path):
    bucket = Bucket()
    envs = served_envs()
    publish(tmp_path, bucket, envs, block=100)
    moved = json.loads(json.dumps(envs))
    moved[0]["lengths"] = {k: v + 1 for k, v in moved[0]["lengths"].items()}
    publish(tmp_path, bucket, moved, block=200)
    assert asyncio.run(snap.active_at(bucket, KEY.ss58_address, 99)) is None
    assert asyncio.run(snap.active_at(bucket, KEY.ss58_address, 150))["number"] == 1
    assert asyncio.run(snap.active_at(bucket, KEY.ss58_address, 200))["number"] == 2
    report = asyncio.run(snap.shadow_check(bucket, KEY.ss58_address))
    assert any(d.split(": ", 1)[1].startswith("lengths ") for d in report["divergences"]), report
    bucket.objects[snap.snapshot_key(1)] = bucket.objects[snap.snapshot_key(1)].replace(b'"number":1', b'"number":1 ')
    with pytest.raises(snap.SnapshotInvalid, match="not the one 2 follows"):
        asyncio.run(snap.active_at(bucket, KEY.ss58_address, 150))


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_shadow_mode_reports_and_serves_nothing(tmp_path):
    bucket, clock = Bucket(), Clock()
    watch = RegistryWatch(bucket, KEY.ss58_address, state_dir=tmp_path, every_s=600, clock=clock)
    assert watch.ready and watch.child_env() == {} and watch.tick() is False
    assert json.loads((tmp_path / SHADOW_FILE).read_text())["divergences"] == ["no snapshot is published"]
    publish(tmp_path, bucket, served_envs())
    assert watch.tick() is False                           # not due yet
    clock.now = 600
    watch.tick()
    assert json.loads((tmp_path / SHADOW_FILE).read_text())["divergences"] == []
    assert not (tmp_path / CATALOG_FILE).exists()


def test_serve_mode_writes_the_catalog_in_force_and_asks_a_restart_when_it_changes(tmp_path):
    bucket, clock, block = Bucket(), Clock(), [50]
    watch = RegistryWatch(bucket, KEY.ss58_address, state_dir=tmp_path, mode="serve", every_s=600, clock=clock,
                          block_of=lambda: block[0])
    assert not watch.ready and watch.child_env() == {CATALOG_FILE_ENV: str(tmp_path / CATALOG_FILE)}
    envs = served_envs()
    publish(tmp_path, bucket, envs, block=100)
    assert watch.tick() is False and not watch.ready       # not in force yet
    block[0], clock.now = 100, 600
    assert watch.tick() is False and watch.ready           # the first catalog: nothing runs yet to restart
    first = (tmp_path / CATALOG_FILE).read_text()
    moved = json.loads(json.dumps(envs))
    moved = [e for e in moved if e["name"] != "reliquary_code_v1"] + [
        {**next(e for e in moved if e["name"] == "reliquary_code_v1"), "orders": False}]
    publish(tmp_path, bucket, moved, block=300)
    block[0], clock.now = 250, 1200
    assert watch.tick() is False                           # published, not in force
    block[0], clock.now = 300, 1800
    assert watch.tick() is True and (tmp_path / CATALOG_FILE).read_text() != first
    served = (tmp_path / CATALOG_FILE).read_text()
    head = parse_env_id(next(v["env_id"] for v in head_body(bucket)["versions"]
                             if v["aliases"][0]["alias"] == "reliquary_code_v1"))
    bucket.objects[subnet_key(head, "tasks.jsonl")] = b"tampered\n"
    clock.now = 2400
    assert watch.tick() is False and (tmp_path / CATALOG_FILE).read_text() == served
    again = RegistryWatch(bucket, KEY.ss58_address, state_dir=tmp_path, mode="serve", block_of=lambda: 300)
    assert again.ready                                     # a supervisor restart serves the last good file


class Watch:
    def __init__(self):
        self.ready, self.changed = False, False

    def tick(self):
        changed, self.changed = self.changed, False
        return changed


def test_the_supervisor_waits_for_a_catalog_and_restarts_controllers_on_a_new_one(tmp_path):
    watch = Watch()
    rig = Rig(tmp_path, registry_watch=watch)
    rig.add("t-a")
    rig.sup.tick()
    assert rig.spawned == []
    watch.ready = True
    rig.sup.tick()
    assert rig.spawned == [("t-a", 9100)]
    watch.changed = True
    rig.sup.tick()
    assert rig.procs["t-a"].signals == ["term"] and rig.spawned == [("t-a", 9100)]
    rig.procs["t-a"].code = 0
    rig.sup.tick()
    rig.sup.tick()
    assert [t for t, _ in rig.spawned] == ["t-a", "t-a"]


# -- the sync other hosts run next to their services ---------------------------------------------------------

from reliquary.customer_env.registry_watch import sync  # noqa: E402


class Stop(Exception):
    pass


def test_sync_once_in_shadow_reports_and_serves_nothing(tmp_path):
    bucket = Bucket()
    publish(tmp_path, bucket, served_envs())
    watch = RegistryWatch(bucket, KEY.ss58_address, state_dir=tmp_path)
    restarts = []
    assert sync(watch, on_change=lambda: restarts.append(1), once=True) is True
    assert json.loads((tmp_path / SHADOW_FILE).read_text())["divergences"] == []
    assert not (tmp_path / CATALOG_FILE).exists() and restarts == []


def test_sync_once_in_serve_writes_the_catalog_or_says_it_cannot(tmp_path):
    bucket, block = Bucket(), [50]
    watch = RegistryWatch(bucket, KEY.ss58_address, state_dir=tmp_path, mode="serve", block_of=lambda: block[0])
    assert sync(watch, once=True) is False                 # nothing published: the host may not serve
    publish(tmp_path, bucket, served_envs(), block=50)
    watch = RegistryWatch(bucket, KEY.ss58_address, state_dir=tmp_path, mode="serve", block_of=lambda: block[0])
    restarts = []
    assert sync(watch, on_change=lambda: restarts.append(1), once=True) is True
    assert from_document(json.loads((tmp_path / CATALOG_FILE).read_text())) and restarts == [1]


def test_sync_restarts_the_services_on_a_new_snapshot_and_survives_a_failed_restart(tmp_path):
    bucket, clock, block = Bucket(), Clock(), [100]
    envs = served_envs()
    publish(tmp_path, bucket, envs, block=100)
    watch = RegistryWatch(bucket, KEY.ss58_address, state_dir=tmp_path, mode="serve", every_s=600, clock=clock,
                          block_of=lambda: block[0])
    moved = [e for e in envs if e["name"] != "reliquary_code_v1"] + [
        {**next(e for e in envs if e["name"] == "reliquary_code_v1"), "orders": False}]
    calls, steps = [], iter(range(10))

    def restart():
        calls.append(clock.now)
        if len(calls) == 2:
            raise RuntimeError("systemctl failed")

    def sleep(_):
        step = next(steps)
        if step == 0:                                       # a new snapshot, in force at the next check
            publish(tmp_path, bucket, moved, block=100)
        if step == 3:
            raise Stop
        clock.now += 600

    with pytest.raises(Stop):
        sync(watch, on_change=restart, sleep=sleep)
    assert calls == [0.0, 600.0]                            # first write, then the new snapshot (failed: logged)
    assert '"orders": false' in (tmp_path / CATALOG_FILE).read_text().replace("\n ", "")


def test_the_sync_command_refuses_to_run_without_a_signer(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "RELIQUARY_REGISTRY_SIGNER"}
    out = subprocess.run([sys.executable, "-m", "reliquary.cli.main", "registry", "sync", "--state-dir",
                          str(tmp_path), "--once"], env=env, capture_output=True, text=True)
    assert out.returncode == 2 and "RELIQUARY_REGISTRY_SIGNER is not set" in out.stderr
