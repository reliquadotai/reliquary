"""The registry snapshot: signed, numbered, the same for every validator, and read in shadow against the code."""

import asyncio
import hashlib
import json

import pytest
from bittensor_wallet import Keypair

from reliquary.customer_env import parse_env_id
from reliquary.customer_env import snapshot as snap
from reliquary.customer_env.registry import Registry, subnet_key
from reliquary.env_catalog import catalog_document
from tests.unit.test_corpus_job_store import _r2_client  # noqa: F401 - the fake subnet bucket

KEY = Keypair.create_from_mnemonic(Keypair.generate_mnemonic())
OTHER = Keypair.create_from_mnemonic(Keypair.generate_mnemonic())


def signer(key=KEY):
    return lambda payload: bytes(key.sign(payload)).hex()


def _entry(env_id, uses=("eval",), aliases=()):
    return {"env_id": env_id, "account": env_id.split(":")[1].split("/")[0], "format": "harbor", "kind": "agentic",
            "uses": list(uses), "record_sha256": "0" * 64, "aliases": list(aliases)}


def _body(number=1, block=100, entries=None):
    return snap.build(number=number, activate_at_block=block, signer=KEY.ss58_address,
                      entries=entries or [_entry("customer:cat/b@" + "b" * 64), _entry("customer:cat/a@" + "a" * 64)])


def test_a_snapshot_is_signed_canonical_and_read_back():
    body = _body()
    assert [v["env_id"] for v in body["versions"]][0].startswith("customer:cat/a@")  # sorted
    data = snap.sign(body, signer=signer())
    assert snap.verify(data, KEY.ss58_address) == body
    with pytest.raises(snap.SnapshotInvalid, match="another key"):
        snap.verify(data, OTHER.ss58_address)
    forged = json.loads(data)
    forged["versions"][0]["uses"] = ["rl"]
    with pytest.raises(snap.SnapshotInvalid, match="bad signature"):
        snap.verify(json.dumps(forged, sort_keys=True, separators=(",", ":")).encode(), KEY.ss58_address)
    with pytest.raises(snap.SnapshotInvalid, match="bad signature"):
        snap.verify(snap.sign({**body, "signer": KEY.ss58_address}, signer=signer(OTHER)), KEY.ss58_address)
    with pytest.raises(snap.SnapshotInvalid, match="stale"):
        snap.verify(data, KEY.ss58_address, min_number=2)
    with pytest.raises(snap.SnapshotInvalid, match="not canonical"):
        snap.verify(json.dumps(json.loads(data), indent=1).encode(), KEY.ss58_address)


def test_an_env_named_by_two_versions_or_a_version_twice_is_refused():
    alias = [{"type": "env", "alias": "reliquary_code_v1"}]
    with pytest.raises(ValueError, match="named by two versions"):
        _body(entries=[_entry("customer:reliquary/a@" + "a" * 64, aliases=alias),
                       _entry("customer:reliquary/b@" + "b" * 64, aliases=alias)])
    with pytest.raises(ValueError, match="twice"):
        _body(entries=[_entry("customer:cat/a@" + "a" * 64)] * 2)


def test_every_validator_switches_at_the_same_block():
    one, two = _body(1, block=100), _body(2, block=200)
    assert snap.active([one, two], 99) is None
    assert snap.active([one, two], 150) is one and snap.active([two, one], 200) is two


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


def _qualified(registry, bucket, account, name, body, *, uses, aliases=(), frozen=True):
    sha = hashlib.sha256(body).hexdigest()
    env = parse_env_id(f"customer:{account}/{name}@{sha}")
    registry.submit(env, f"x/{name}")
    registry.update(str(env), status="qualified", uses=list(uses), format="native", kind="single_turn",
                    source={"hub": "reliquary", "catalog": "subnet", "kind": "subnet-env", "aliases": list(aliases)})
    bucket.objects[subnet_key(env, "tasks.jsonl")] = body
    if frozen:
        bucket.objects[subnet_key(env, "record.json")] = json.dumps(registry.get(str(env)).view()).encode()
    return str(env)


def _native_lines(e):
    line = {"schema": snap.NATIVE_REFERENCE_SCHEMA, "format": "native", "ref": "subnet-env", "key": e["name"],
            "env": e["name"], "kind": e["kind"], "lengths": e["lengths"], "orders": e["orders"],
            "bridged": e["bridged"], "rows": [{k: r[k] for k in snap.ROW_IDENTITY if k in r} for r in e["rows"]]}
    return json.dumps(line, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def test_the_admin_publishes_numbered_snapshots_and_the_head(tmp_path):
    registry, bucket = Registry(str(tmp_path / "envs.sqlite")), Bucket()
    a = _qualified(registry, bucket, "cat", "a", b"a\n", uses=["eval"])
    missing = _qualified(registry, bucket, "cat", "b", b"b\n", uses=["rl", "batch"], frozen=False)
    first = asyncio.run(snap.publish(registry, bucket, activate_at_block=100, signer_ss58=KEY.ss58_address,
                                     signer=signer()))
    assert (first["number"], first["versions"], first["skipped"]) == (1, 1, [missing])
    head = snap.verify(bucket.objects[snap.HEAD_KEY], KEY.ss58_address)
    assert [v["env_id"] for v in head["versions"]] == [a] and head["previous_sha256"] is None
    record_bytes = bucket.objects[subnet_key(parse_env_id(a), "record.json")]
    assert head["versions"][0]["record_sha256"] == hashlib.sha256(record_bytes).hexdigest()
    published_one = bucket.objects[snap.snapshot_key(1)]
    second = asyncio.run(snap.publish(registry, bucket, activate_at_block=200, signer_ss58=KEY.ss58_address,
                                      signer=signer()))
    head = snap.verify(bucket.objects[snap.HEAD_KEY], KEY.ss58_address, min_number=2)
    assert second["number"] == 2 and head["previous_sha256"] == hashlib.sha256(published_one).hexdigest()
    assert bucket.objects[snap.snapshot_key(1)] == published_one  # create-only: never rewritten
    with pytest.raises(ValueError, match="no earlier"):
        asyncio.run(snap.publish(registry, bucket, activate_at_block=150, signer_ss58=KEY.ss58_address,
                                 signer=signer()))


def test_the_shadow_read_finds_where_the_snapshot_and_the_code_disagree(tmp_path):
    catalog = catalog_document()
    registry, bucket = Registry(str(tmp_path / "envs.sqlite")), Bucket()
    served = [e for e in catalog["environments"] if set(e["live_uses"]) & {"rl", "batch"}]
    for e in served:
        uses = [u for u in ("rl", "batch") if u in e["live_uses"]]
        _qualified(registry, bucket, "reliquary", e["name"].replace("_", "-"), _native_lines(e),
                   uses=uses, aliases=[e["name"]])
    asyncio.run(snap.publish(registry, bucket, activate_at_block=1, signer_ss58=KEY.ss58_address, signer=signer()))
    report = asyncio.run(snap.shadow_check(bucket, KEY.ss58_address, catalog=catalog))
    assert report["divergences"] == [] and report["versions"] == len(served)

    moved = json.loads(json.dumps(catalog))
    code = next(e for e in moved["environments"] if e["name"] == "reliquary_code_v1")
    code["rows"][1]["start"] += 1
    gone = served[0]["name"]
    moved["environments"].append({**json.loads(json.dumps(code)), "name": "reliquary_new_v1"})
    report = asyncio.run(snap.shadow_check(bucket, KEY.ss58_address, catalog=moved))
    assert any("rows of 'reliquary_code_v1' are not the code's" in d for d in report["divergences"])
    assert "reliquary_new_v1: serves RL or batch rows in code and has no version" in report["divergences"]
    moved["environments"] = [e for e in moved["environments"] if e["name"] != gone]
    report = asyncio.run(snap.shadow_check(bucket, KEY.ss58_address, catalog=moved))
    assert any(f"the code has no env {gone!r}" in d for d in report["divergences"])


def test_no_snapshot_is_a_divergence():
    report = asyncio.run(snap.shadow_check(Bucket(), KEY.ss58_address, catalog=catalog_document()))
    assert report == {"snapshot": None, "divergences": ["no snapshot is published"]}


def test_an_entry_reads_the_alias_names_the_env_hub_records():
    view = {"env_id": "customer:reliquary/x@" + "a" * 64, "account": "reliquary", "format": "native",
            "kind": "single_turn", "uses": ["batch", "rl"]}
    env = snap.entry({**view, "source": {"hub": "reliquary", "kind": "subnet-env", "aliases": ["reliquary_x_v1"]}}, b"{}")
    sets = snap.entry({**view, "source": {"hub": "reliquary", "kind": "eval-set", "aliases": ["b-set", "a-set"]}}, b"{}")
    assert env["aliases"] == [{"type": "env", "alias": "reliquary_x_v1"}] and env["uses"] == ["rl", "batch"]
    assert sets["aliases"] == [{"type": "set_id", "alias": "a-set"}, {"type": "set_id", "alias": "b-set"}]


def test_the_head_moves_on_the_real_subnet_store_and_a_race_is_refused(tmp_path, _r2_client):  # noqa: F811
    from reliquary.eval.storage import SetConflict, SubnetEvalStore

    store, registry = SubnetEvalStore(), Registry(str(tmp_path / "envs.sqlite"))
    for name, body in (("a", b"a\n"), ("b", b"b\n")):
        env = parse_env_id(f"customer:cat/{name}@{hashlib.sha256(body).hexdigest()}")
        registry.submit(env, f"x/{name}")
        registry.update(str(env), status="qualified", uses=["eval"], format="harbor", kind="agentic")
        asyncio.run(store.create_bytes(subnet_key(env, "record.json"), json.dumps(registry.get(str(env)).view()).encode()))
    for number in (1, 2):
        published = asyncio.run(snap.publish(registry, store, activate_at_block=number, signer_ss58=KEY.ss58_address,
                                             signer=signer()))
        assert published["number"] == number
        head = asyncio.run(store.get_bytes(snap.HEAD_KEY))
        assert snap.verify(head, KEY.ss58_address)["number"] == number
    stale = _r2_client.objects[snap.HEAD_KEY][1]
    asyncio.run(store.replace_bytes(snap.HEAD_KEY, b"someone else"))

    async def read_stale(key, **kwargs):
        return b"", stale

    import reliquary.infrastructure.corpus_job_store as raw
    original, raw._get = raw._get, read_stale
    try:
        with pytest.raises(SetConflict, match="changed while"):
            asyncio.run(store.replace_bytes(snap.HEAD_KEY, b"ours"))
    finally:
        raw._get = original
    assert _r2_client.objects[snap.HEAD_KEY][0] == b"someone else"
