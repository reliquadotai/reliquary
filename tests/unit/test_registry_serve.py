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
from reliquary.protocol.release_contract import canonical_json_bytes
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


GRADER_IMAGE = "registry.example/reliquary/single-turn-grader@sha256:" + "9" * 64


def runtime_body(env):
    """The runtime body and provenance a catalog env's version carries (``native.json``), or None."""
    from reliquary.protocol.environment_catalog import CODE_PROVENANCE, environment_body_contract

    if env.get("runtime", "code") != "code":
        return env["runtime"]
    if snap.code_runtime(env["name"]) is None:
        return None
    return {"body": environment_body_contract(env["name"]), "provenance": CODE_PROVENANCE.get(env["name"])}


def grader_pin(env):
    if "grader" in env:
        return env["grader"]
    pin = snap.code_grader(env["name"])
    return None if pin is None else {**pin, "image": GRADER_IMAGE if env["kind"] == "single_turn" else None}


def reference(env):
    """The reference line the env hub writes for a catalog env (``reliquary_envhub.native``, with grader pins)."""
    runtime = runtime_body(env)
    line = {"schema": snap.NATIVE_REFERENCE_SCHEMA, "format": "native", "ref": "subnet-env", "key": env["name"],
            "env": env["name"], "kind": env["kind"], "lengths": env["lengths"], "orders": env["orders"],
            "bridged": env["bridged"], "rows": [{k: r[k] for k in snap.ROW_IDENTITY if k in r} for r in env["rows"]],
            "runtime": None if runtime is None else {
                "body_sha256": hashlib.sha256(canonical_json_bytes(runtime["body"])).hexdigest(),
                "environment_contract_id": runtime["body"].get("environment_contract_id"),
                "environment_manifest_sha256": runtime["body"].get("environment_manifest_sha256"),
                "provenance": runtime["provenance"]}}
    grader = grader_pin(env)
    if grader is not None:
        line["grader"] = grader
    return json.dumps(line, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def native_json(env):
    return json.dumps({"schema": snap.NATIVE_REFERENCE_SCHEMA, "kind": "subnet-env",
                       "runtime": runtime_body(env)}, sort_keys=True).encode()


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
        bucket.objects[subnet_key(env, "native.json")] = native_json(e)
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


# -- runtime bodies and grader pins -----------------------------------------------------------------------------------

def served_file(tmp_path, bucket, name="catalog.json"):
    body = head_body(bucket)
    path = tmp_path / name
    path.write_text(json.dumps(snap.served_catalog(body, read_tasks=asyncio.run(snap.read_versions(bucket, body)))))
    return path


def run_probe(path, probe):
    env = {**os.environ, CATALOG_FILE_ENV: str(path)}
    return subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)


def test_the_served_file_serves_the_code_s_runtime_bodies_and_specs(tmp_path):
    from reliquary.environment.served_specs import INSTALLED_SPECS, served_specs
    from reliquary.protocol import environment_catalog as runtime

    bucket = Bucket()
    publish(tmp_path, bucket, served_envs())
    path = served_file(tmp_path, bucket)
    document = json.loads(path.read_text())
    code = next(e for e in document["environments"] if e["name"] == "reliquary_code_v1")
    assert code["runtime"]["body"] == runtime.environment_body_contract("reliquary_code_v1")
    assert code["grader"]["image"] == GRADER_IMAGE and code["grader"]["spec"]["name"] == "reliquary_code_v1"
    assert runtime.from_document(document) == (dict(runtime.CODE_ENVIRONMENT_CATALOG), dict(runtime.CODE_PROVENANCE))
    assert served_specs(document) == dict(INSTALLED_SPECS)
    probe = ("from reliquary.protocol import environment_catalog as r; from reliquary.environment import served_specs as g; "
             "assert r.ENVIRONMENT_CATALOG == r.CODE_ENVIRONMENT_CATALOG and r.ENVIRONMENT_CATALOG is not "
             "r.CODE_ENVIRONMENT_CATALOG; assert g.SERVED_SPECS == g.INSTALLED_SPECS; print('same')")
    out = run_probe(path, probe)
    assert out.returncode == 0 and out.stdout.strip() == "same", out.stderr


def test_a_runtime_body_or_spec_that_is_not_the_pinned_one_is_refused(tmp_path):
    from reliquary.environment.served_specs import served_specs
    from reliquary.protocol import environment_catalog as runtime

    bucket = Bucket()
    publish(tmp_path, bucket, served_envs())
    body = head_body(bucket)
    code = parse_env_id(next(v["env_id"] for v in body["versions"] if v["aliases"][0]["alias"] == "reliquary_code_v1"))
    good = bucket.objects[subnet_key(code, "native.json")]
    carried = json.loads(good)
    carried["runtime"]["body"]["max_new_tokens"] += 1
    bucket.objects[subnet_key(code, "native.json")] = json.dumps(carried).encode()
    with pytest.raises(snap.SnapshotInvalid, match="not the one its reference pins"):
        snap.served_catalog(body, read_tasks=asyncio.run(snap.read_versions(bucket, body)))
    assert any("not the one its reference pins" in d
               for d in asyncio.run(snap.shadow_check(bucket, KEY.ss58_address))["divergences"])
    del bucket.objects[subnet_key(code, "native.json")]
    with pytest.raises(snap.SnapshotInvalid, match="native.json"):
        snap.served_catalog(body, read_tasks=asyncio.run(snap.read_versions(bucket, body)))
    bucket.objects[subnet_key(code, "native.json")] = good
    document = json.loads(served_file(tmp_path, bucket).read_text())
    # What the file serves is held again where it is loaded.
    no_body = json.loads(json.dumps(document))
    next(e for e in no_body["environments"] if e["name"] == "reliquary_code_v1")["runtime"] = None
    with pytest.raises(ValueError, match="without its runtime body"):
        runtime.from_document(no_body)
    other = json.loads(json.dumps(document))
    next(e for e in other["environments"] if e["name"] == "reliquary_code_v1")["grader"]["spec"][
        "reward_lattice_policy"] = "binary-v1"
    with pytest.raises(ValueError, match="not the installed one"):
        served_specs(other)
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(no_body))
    out = run_probe(broken, "import reliquary.protocol.environment_catalog")
    assert out.returncode != 0 and "without its runtime body" in out.stderr


def test_shadow_names_a_moved_runtime_body_a_moved_grader_and_a_missing_pin(tmp_path):
    bucket = Bucket()
    envs = json.loads(json.dumps(served_envs()))
    logic = next(e for e in envs if e["name"] == "reliquary_logic_v2")
    body = runtime_body(logic)["body"]
    logic["runtime"] = {"body": {**body, "max_new_tokens": body["max_new_tokens"] * 2}, "provenance": None}
    math = next(e for e in envs if e["name"] == "reliquary_hard_math_v1")
    math["grader"] = {**grader_pin(math), "spec": {**grader_pin(math)["spec"], "attainable_rewards": [0.0, 0.5, 1.0]}}
    science = next(e for e in envs if e["name"] == "reliquary_science_v1")
    science["grader"] = None
    publish(tmp_path, bucket, envs)
    report = asyncio.run(snap.shadow_check(bucket, KEY.ss58_address))["divergences"]
    assert any("runtime body" in d for d in report if "reliquary-logic-v2" in d), report
    assert any("grader pin differs from the code's in spec" in d for d in report if "reliquary-hard-math" in d)
    assert any(d.endswith("no grader pin") for d in report if "reliquary-science" in d)
    assert len(report) == 3, report


CHEM = "reliquary_chem_v1"


def chemistry():
    """A subnet env no code table names: its rows, runtime body and grader spec exist only in its version."""
    from reliquary.environment.served_specs import INSTALLED_SPECS, spec_document
    from reliquary.protocol.environment_catalog import environment_body_contract

    manifest = "c" * 64
    body = {**environment_body_contract("reliquary_hard_math_v1"), "max_new_tokens": 12288,
            "environment_manifest_sha256": manifest}
    spec = {**spec_document(INSTALLED_SPECS["reliquary_hard_math_v1"]), "name": CHEM,
            "factory_path": "reliquary_chem:ChemistryEnvironment", "environment_manifest_sha256": manifest,
            "external_distribution": "reliquary-chem", "external_artifact_resource": "reliquary_chem/artifact.json"}
    return {"name": CHEM, "kind": "single_turn", "lengths": {"train": 5000}, "orders": True, "bridged": False,
            "live_uses": ["batch", "rl"],
            "rows": [{"use": "rl", "split": "train", "start": 0, "end": 4000, "live": True},
                     {"use": "batch", "split": "train", "start": 4000, "end": 5000, "live": True}],
            "runtime": {"body": body, "provenance": None},
            "grader": {"spec": spec, "image": GRADER_IMAGE,
                       "source": {"repo": "https://github.com/reliquadotai/reliquary-environments.git",
                                  "commit": "4" * 40, "subdirectory": "environments/reasoning/reliquary_chem"}}}


def test_a_new_subnet_env_is_served_from_its_version_alone(tmp_path):
    bucket = Bucket()
    publish(tmp_path, bucket, [*served_envs(), chemistry()])
    path = served_file(tmp_path, bucket)
    probe = f"""
import json
from reliquary.env_catalog import CATALOG, CODE_CATALOG
from reliquary.environment.served_specs import SERVED_SPECS, INSTALLED_SPECS
from reliquary.protocol.environment_catalog import ENVIRONMENT_CATALOG, CODE_ENVIRONMENT_CATALOG
from reliquary.protocol.composition import compose_profile, model_spec_of, run_policy_of
from reliquary.protocol.profiles import PROFILES
from reliquary.protocol.release_contract import canonical_json_bytes
assert "{CHEM}" not in CODE_CATALOG and "{CHEM}" not in CODE_ENVIRONMENT_CATALOG and "{CHEM}" not in INSTALLED_SPECS
env = CATALOG["{CHEM}"]
assert [(r.use, r.start, r.end) for r in env.rows] == [("rl", 0, 4000), ("batch", 4000, 5000)], env.rows
assert SERVED_SPECS["{CHEM}"].external_distribution == "reliquary-chem"
base = PROFILES["teutonic-9b-reliquary-suite-v9-dev1"]
profile = compose_profile(profile_id="chem", model=model_spec_of(base), run=run_policy_of(base),
                          environments=["{CHEM}"])
served = json.load(open({str(path)!r}))
chem = next(e for e in served["environments"] if e["name"] == "{CHEM}")
contract = profile.to_generation_contract()["environments"]["{CHEM}"]
assert canonical_json_bytes(contract) == canonical_json_bytes(chem["runtime"]["body"])
print(contract["max_new_tokens"])
"""
    out = run_probe(path, probe)
    assert out.returncode == 0 and out.stdout.strip() == "12288", out.stderr
    # Shadow knows the code has no such env.
    report = asyncio.run(snap.shadow_check(bucket, KEY.ss58_address))["divergences"]
    assert report == [f"{v['env_id']}: the code has no env {CHEM!r}" for v in head_body(bucket)["versions"]
                      if v["aliases"][0]["alias"] == CHEM]
    # A new env whose code would have to be in this image is refused: only an external package is served.
    inside = chemistry()
    inside["grader"]["spec"].update(external_distribution=None, external_artifact_resource=None)
    from reliquary.environment.served_specs import served_specs
    with pytest.raises(ValueError, match="external package"):
        served_specs({"environments": [inside]})
