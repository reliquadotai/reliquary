"""The registry snapshot: the signed list of versions every validator serves from, the same for all of them.

The admin's registry (sqlite) is never read by a validator. The admin publishes, in the subnet bucket, a numbered
snapshot of every qualified version: its id (which pins its ``tasks.jsonl``), the sha256 of its frozen
``record.json``, its uses as the registry has them now, and its aliases (the old names a native version stands
for). The snapshot is canonical JSON signed by one sr25519 key (``SIGNED_DOMAIN``), and names the block from which
it applies, so every validator switches at the same block; one that cannot verify a snapshot keeps the last one it
verified.

    reliquary/registry-snapshots/<number, 8 digits>.json   create-only, one per number
    reliquary/registry-snapshots/head.json                 the latest, overwritten

The RL supervisor reads it (``customer_env.registry_watch``): in shadow, ``divergences`` lists where it disagrees
with the catalog in code; serving, ``served_catalog`` of the snapshot in force (``active_at``) is the file the
controllers load as their catalog (``env_catalog.CATALOG_FILE_ENV``), and the runtime bodies their contracts are built
from (``protocol.environment_catalog``).

A subnet env's version pins its rows, its runtime body (by digest; the body itself is its ``native.json``) and,
since grader pins, what it is graded with: its ``EnvironmentSpec`` (package, entry points, policies), its package
source and, single-turn, the grader image. A version
registered before grader pins has none: it keeps its id, and shadow reports it until its pinned version is
registered.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from reliquary.protocol.release_contract import canonical_json_bytes

SCHEMA = "reliquary/registry-snapshot/v1"
SIGNED_DOMAIN = b"reliquary/registry-snapshot/v1\n"
PREFIX = "reliquary/registry-snapshots"
HEAD_KEY = f"{PREFIX}/head.json"
NATIVE_ACCOUNT = "reliquary"
NATIVE_REFERENCE_SCHEMA = "reliquary/native-reference/v1"
ROW_IDENTITY = ("use", "split", "start", "end", "live", "eval_set")
USES = ("rl", "eval", "batch")


class SnapshotInvalid(ValueError):
    """The snapshot cannot be trusted or read; the message says why."""


def snapshot_key(number: int) -> str:
    if not isinstance(number, int) or number < 1:
        raise ValueError("a snapshot number is a positive integer")
    return f"{PREFIX}/{number:08d}.json"


def entry(record: Mapping[str, Any], record_bytes: bytes) -> dict:
    """One version of the snapshot, from its registry view and the bytes of its frozen ``record.json``. The env hub
    records a native version's aliases as names (``source.aliases``): a subnet env's name its catalog env, any
    other its set ids."""
    source = record.get("source") or {}
    named = "env" if source.get("kind") == "subnet-env" else "set_id"
    aliases = sorted({(named, a) if isinstance(a, str) else (str(a.get("type")), str(a.get("alias")))
                      for a in source.get("aliases") or ()
                      if (isinstance(a, str) and a) or (isinstance(a, Mapping) and a.get("alias"))})
    return {"env_id": record["env_id"], "account": record["account"], "format": record.get("format"),
            "kind": record.get("kind"), "uses": [u for u in USES if u in set(record.get("uses") or ())],
            "record_sha256": hashlib.sha256(record_bytes).hexdigest(),
            "aliases": [{"type": t, "alias": a} for t, a in aliases]}


def build(*, number: int, activate_at_block: int, signer: str, entries: Iterable[Mapping[str, Any]],
          previous_sha256: str | None = None) -> dict:
    """The snapshot body (unsigned). ``previous_sha256``: the sha256 of the previous snapshot's published bytes."""
    snapshot_key(number)
    if not isinstance(activate_at_block, int) or activate_at_block < 0:
        raise ValueError("activate_at_block is a block number")
    versions = sorted((dict(e) for e in entries), key=lambda e: e["env_id"])
    ids = [e["env_id"] for e in versions]
    if len(set(ids)) != len(ids):
        raise ValueError("a version is listed twice")
    claimed: dict[tuple[str, str], str] = {}
    for e in versions:
        for alias in e.get("aliases") or ():
            key = (alias["type"], alias["alias"])
            if key in claimed and claimed[key] != e["env_id"] and alias["type"] == "env":
                raise ValueError(f"the env {alias['alias']!r} is named by two versions")
            claimed[key] = e["env_id"]
    return {"schema": SCHEMA, "number": number, "activate_at_block": activate_at_block, "signer": signer,
            "previous_sha256": previous_sha256, "versions": versions}


def signing_payload(body: Mapping[str, Any]) -> bytes:
    return SIGNED_DOMAIN + canonical_json_bytes(dict(body))


def sign(body: Mapping[str, Any], *, wallet=None, signer: Callable[[bytes], str] | None = None) -> bytes:
    """The published bytes: canonical JSON of ``body`` and its signature, by ``wallet``'s hotkey or ``signer``
    (``payload -> hex signature``)."""
    payload = signing_payload(body)
    signature = signer(payload) if signer is not None else bytes(wallet.hotkey.sign(payload)).hex()
    return canonical_json_bytes({**body, "signature": signature})


def verify(data: bytes, signer_ss58: str, *, min_number: int = 0) -> dict:
    """The snapshot body when ``signer_ss58`` signed it and its number is at least ``min_number``; SnapshotInvalid
    otherwise."""
    from bittensor_wallet import Keypair

    try:
        document = json.loads(data)
    except ValueError:
        raise SnapshotInvalid("not JSON") from None
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise SnapshotInvalid("not a registry snapshot")
    body = {k: v for k, v in document.items() if k != "signature"}
    if body.get("signer") != signer_ss58:
        raise SnapshotInvalid("signed by another key (signature not checked)")
    try:
        ok = Keypair(ss58_address=signer_ss58).verify(signing_payload(body), bytes.fromhex(document["signature"]))
    except Exception:
        ok = False
    if not ok:
        raise SnapshotInvalid("bad signature")
    if canonical_json_bytes(document) != bytes(data).strip():
        raise SnapshotInvalid("not canonical")
    if not isinstance(body.get("number"), int) or body["number"] < max(1, min_number):
        raise SnapshotInvalid("stale snapshot")
    return body


def active(snapshots: Iterable[Mapping[str, Any]], block: int) -> Mapping[str, Any] | None:
    """The snapshot in force at ``block``: the highest number whose activation block has come."""
    due = [s for s in snapshots if s["activate_at_block"] <= block]
    return max(due, key=lambda s: s["number"]) if due else None


ENTRY_FIELDS = ("kind", "lengths", "orders", "bridged")


def _native_env(version: Mapping[str, Any]) -> str | None:
    """The catalog env a native version stands for (its env alias), or None."""
    if version.get("account") != NATIVE_ACCOUNT:
        return None
    return next((a["alias"] for a in version.get("aliases") or () if a["type"] == "env"), None)


def _reference(version: Mapping[str, Any], env: str, data: bytes | None) -> tuple[dict | None, str | None]:
    """The version's subnet-env reference line for ``env`` from its ``tasks.jsonl``, or why there is none."""
    if data is None:
        return None, "tasks.jsonl is not in the bucket"
    if hashlib.sha256(data).hexdigest() != version["env_id"].rsplit("@", 1)[-1]:
        return None, "tasks.jsonl does not hash to the version"
    lines = [json.loads(line) for line in data.splitlines() if line.strip()]
    refs = [line for line in lines if line.get("schema") == NATIVE_REFERENCE_SCHEMA
            and line.get("ref") == "subnet-env" and line.get("env") == env]
    if len(refs) != 1:
        return None, f"it holds {len(refs)} subnet-env references of {env!r}"
    return refs[0], None




def _runtime(version: Mapping[str, Any], env: str, ref: Mapping[str, Any],
             read_native: Callable[[str], bytes | None] | None) -> tuple[dict | None, str | None]:
    """The runtime body the reference pins (``{"body", "provenance"}``) from the version's ``native.json``, or None
    when it pins none; the reason when the body cannot be read or is not the one pinned."""
    pinned = ref.get("runtime")
    if pinned is None:
        return None, None
    data = None if read_native is None else read_native(version["env_id"])
    if data is None:
        return None, "native.json (its runtime body) is not in the bucket"
    try:
        carried = (json.loads(data).get("runtime") or {})
        body = carried["body"]
    except (ValueError, KeyError, TypeError, AttributeError):
        return None, "native.json carries no runtime body"
    if hashlib.sha256(canonical_json_bytes(body)).hexdigest() != pinned.get("body_sha256"):
        return None, f"the runtime body of {env!r} in native.json is not the one its reference pins"
    for key in ("environment_contract_id", "environment_manifest_sha256"):
        if body.get(key) != pinned.get(key):
            return None, f"the runtime body of {env!r} names another {key}"
    return {"body": body, "provenance": pinned.get("provenance")}, None


def code_runtime(env: str) -> dict | None:
    """The code's runtime body digest for ``env`` (the reference's ``runtime`` without provenance), or None."""
    from reliquary.protocol.environment_catalog import CODE_ENVIRONMENT_CATALOG, body_contract

    if env not in CODE_ENVIRONMENT_CATALOG:
        return None
    body = body_contract(env, CODE_ENVIRONMENT_CATALOG[env])
    return {"body_sha256": hashlib.sha256(canonical_json_bytes(body)).hexdigest(),
            "environment_contract_id": body.get("environment_contract_id"),
            "environment_manifest_sha256": body.get("environment_manifest_sha256")}


def code_grader(env: str) -> dict | None:
    """What the code grades ``env`` with: its installed spec (``environment.registry.spec_document``) and, for an
    agentic package, its git source (``miner.env_packages``), or None when the code has no grader for it."""
    from reliquary.environment.served_specs import INSTALLED_SPECS, spec_document
    from reliquary.miner.env_packages import ENV_PACKAGES

    spec = INSTALLED_SPECS.get(env)
    package = next((p for p in ENV_PACKAGES if p.distribution == env), None)
    if spec is None and package is None:
        return None
    return {"spec": None if spec is None else spec_document(spec),
            "source": None if package is None else {"repo": package.repo, "commit": package.commit,
                                                    "subdirectory": package.subdirectory}}


def _code_entry(env: Mapping[str, Any]) -> dict:
    return {"kind": env.get("kind"), "lengths": dict(env.get("lengths") or {}), "orders": bool(env.get("orders")),
            "bridged": bool(env.get("bridged")),
            "rows": [{k: r[k] for k in ROW_IDENTITY if k in r} for r in env["rows"]]}


def divergences(body: Mapping[str, Any], *, catalog: Mapping[str, Any],
                read_tasks: Callable[[str], bytes | None],
                read_native: Callable[[str], bytes | None] | None = None) -> list[str]:
    """Where the snapshot's native versions disagree with the catalog in code (``env_catalog.catalog_document()``):
    an env with live RL or batch rows and no version, a version of an env the code does not know, other rows, or
    another kind, pinned lengths, order or bridge flag, another runtime body (``protocol.environment_catalog``), or
    a grader pin that is missing or names another spec (package, entry points, policies) or source than the code
    grades it with.
    ``read_tasks(env_id)`` gives a version's frozen ``tasks.jsonl``, ``read_native`` its ``native.json`` (default:
    ``read_tasks.native``). Empty: they agree."""
    if read_native is None:
        read_native = getattr(read_tasks, "native", None)
    out: list[str] = []
    code = {e["name"]: e for e in catalog["environments"]}
    wanted = {name for name, e in code.items() if set(e.get("live_uses") or ()) & {"rl", "batch"}}
    seen: set[str] = set()
    for version in body["versions"]:
        env = _native_env(version)
        if env is None:
            continue
        seen.add(env)
        if env not in code:
            out.append(f"{version['env_id']}: the code has no env {env!r}")
            continue
        ref, why = _reference(version, env, read_tasks(version["env_id"]))
        if ref is None:
            out.append(f"{version['env_id']}: {why}")
            continue
        mine = _code_entry(code[env])
        if ref.get("rows") != mine["rows"]:
            out.append(f"{version['env_id']}: its rows of {env!r} are not the code's")
        for name in ENTRY_FIELDS:
            theirs = ref.get(name) if name in ("kind", "lengths") else bool(ref.get(name))
            if name == "lengths":
                theirs = dict(theirs or {})
            if theirs != mine[name]:
                out.append(f"{version['env_id']}: {name} {theirs!r} where the code has {mine[name]!r}")
        uses = [u for u in USES if u in set(code[env].get("live_uses") or ()) & {"rl", "batch"}]
        if version["uses"] != uses:
            out.append(f"{version['env_id']}: uses {version['uses']} where the code serves {uses}")
        theirs = ref.get("runtime")
        theirs = None if theirs is None else {k: theirs.get(k) for k in ("body_sha256", "environment_contract_id",
                                                                         "environment_manifest_sha256")}
        if theirs != code_runtime(env):
            out.append(f"{version['env_id']}: runtime body {theirs and theirs['body_sha256'][:12]} where the code "
                       f"has {(code_runtime(env) or {}).get('body_sha256', 'none')[:12]}")
        elif theirs is not None and read_native is not None:
            _, why = _runtime(version, env, ref, read_native)
            if why:
                out.append(f"{version['env_id']}: {why}")
        grader, mine = ref.get("grader"), code_grader(env)
        if grader is None:
            out.append(f"{version['env_id']}: no grader pin")
        elif mine is None:
            out.append(f"{version['env_id']}: pins a grader for {env!r}, which the code has none for")
        else:
            moved = ["spec"] if grader.get("spec") != mine["spec"] else []
            if mine["source"] is not None and grader.get("source") != mine["source"]:
                moved.append("source")
            if moved:
                out.append(f"{version['env_id']}: its grader pin differs from the code's in {', '.join(moved)}")
    out += [f"{env}: serves RL or batch rows in code and has no version" for env in sorted(wanted - seen)]
    return out


def served_catalog(body: Mapping[str, Any], *, read_tasks: Callable[[str], bytes | None],
                   read_native: Callable[[str], bytes | None] | None = None) -> dict:
    """The catalog document (``env_catalog.CATALOG_SCHEMA``) of the snapshot's native versions: one entry per env a
    version stands for, from its reference line, with the runtime body it pins (from its ``native.json``, checked
    against the pinned digest) and its grader pin. ``env_catalog`` and ``protocol.environment_catalog`` serve it
    when ``RELIQUARY_ENV_CATALOG_FILE`` names it. ``read_native`` defaults to ``read_tasks.native``
    (``read_versions``). SnapshotInvalid when a version cannot be read: a partial catalog is never served."""
    if read_native is None:
        read_native = getattr(read_tasks, "native", None)
    environments = []
    for version in body["versions"]:
        env = _native_env(version)
        if env is None:
            continue
        ref, why = _reference(version, env, read_tasks(version["env_id"]))
        if ref is None:
            raise SnapshotInvalid(f"{version['env_id']}: {why}")
        runtime, why = _runtime(version, env, ref, read_native)
        if why:
            raise SnapshotInvalid(f"{version['env_id']}: {why}")
        environments.append({
            "name": env, "version": version["env_id"], "kind": ref["kind"], "lengths": dict(ref.get("lengths") or {}),
            "orders": bool(ref.get("orders")), "bridged": bool(ref.get("bridged")),
            "rows": [{k: r[k] for k in ROW_IDENTITY if k in r} for r in ref["rows"]],
            "runtime": runtime, "grader": ref.get("grader")})
    return {"schema": "reliquary/env-catalog/v1", "snapshot": body["number"],
            "environments": sorted(environments, key=lambda e: e["name"])}


async def publish(registry, store, *, activate_at_block: int, signer_ss58: str, wallet=None,
                  signer: Callable[[bytes], str] | None = None) -> dict:
    """The admin's step: the next snapshot of ``registry``'s qualified versions, written create-only under its
    number, then as the head. ``store`` is the subnet bucket (async ``get_bytes``, ``create_bytes``,
    ``replace_bytes``). A version whose ``record.json`` is not in the bucket is left out and named in ``skipped``."""
    from reliquary.customer_env import parse_env_id
    from reliquary.customer_env.registry import subnet_key

    head = await store.get_bytes(HEAD_KEY)
    previous = json.loads(head) if head else None
    entries, skipped = [], []
    for record in registry.qualified():
        data = await store.get_bytes(subnet_key(parse_env_id(record.env_id), "record.json"))
        if data is None:
            skipped.append(record.env_id)
            continue
        entries.append(entry(record.view(), data))
    body = build(number=(previous["number"] + 1) if previous else 1, activate_at_block=activate_at_block,
                 signer=signer_ss58, entries=entries,
                 previous_sha256=hashlib.sha256(head).hexdigest() if head else None)
    if previous and previous["activate_at_block"] > activate_at_block:
        raise ValueError("a snapshot activates no earlier than the one before it")
    published = sign(body, wallet=wallet, signer=signer)
    if not await store.create_bytes(snapshot_key(body["number"]), published):
        raise ValueError(f"snapshot {body['number']} is already published")
    await store.replace_bytes(HEAD_KEY, published)
    return {"number": body["number"], "versions": len(entries), "skipped": skipped,
            "sha256": hashlib.sha256(published).hexdigest()}


async def active_at(store, signer_ss58: str, block: int) -> dict | None:
    """The verified snapshot in force at ``block``: the head, or the one before it while the head's block has not
    come (each one checked against the ``previous_sha256`` the next names). None: none is in force yet."""
    head = await store.get_bytes(HEAD_KEY)
    if head is None:
        return None
    body = verify(head, signer_ss58)
    while body["activate_at_block"] > block:
        if body["number"] == 1 or body.get("previous_sha256") is None:
            return None
        data = await store.get_bytes(snapshot_key(body["number"] - 1))
        if data is None or hashlib.sha256(data).hexdigest() != body["previous_sha256"]:
            raise SnapshotInvalid(f"snapshot {body['number'] - 1} is missing or not the one {body['number']} follows")
        body = verify(data, signer_ss58)
    return body


class Versions:
    """``read_tasks`` for a snapshot: a native version's ``tasks.jsonl`` by id; ``native(env_id)`` its
    ``native.json``."""

    def __init__(self, tasks: Mapping[str, bytes | None], natives: Mapping[str, bytes | None]) -> None:
        self._tasks, self._natives = dict(tasks), dict(natives)

    def __call__(self, env_id: str) -> bytes | None:
        return self._tasks.get(env_id)

    def native(self, env_id: str) -> bytes | None:
        return self._natives.get(env_id)


async def read_versions(store, body: Mapping[str, Any]) -> Versions:
    """``read_tasks`` for ``body``: the native versions' ``tasks.jsonl`` and ``native.json``, read once from
    ``store``."""
    from reliquary.customer_env import parse_env_id
    from reliquary.customer_env.registry import subnet_key

    tasks, natives = {}, {}
    for version in body["versions"]:
        if _native_env(version) is not None:
            env = parse_env_id(version["env_id"])
            tasks[version["env_id"]] = await store.get_bytes(subnet_key(env, "tasks.jsonl"))
            natives[version["env_id"]] = await store.get_bytes(subnet_key(env, "native.json"))
    return Versions(tasks, natives)


async def shadow_check(store, signer_ss58: str, *, catalog: Mapping[str, Any] | None = None) -> dict:
    """The validator's shadow read: the head snapshot verified, and its divergences from the catalog in code (the
    code's entries, also while the catalog is served from a snapshot)."""
    if catalog is None:
        from reliquary.env_catalog import CODE_CATALOG, catalog_document

        catalog = catalog_document(CODE_CATALOG)
    head = await store.get_bytes(HEAD_KEY)
    if head is None:
        return {"snapshot": None, "divergences": ["no snapshot is published"]}
    body = verify(head, signer_ss58)
    read_tasks = await read_versions(store, body)
    return {"snapshot": body["number"], "activate_at_block": body["activate_at_block"],
            "versions": len(body["versions"]), "divergences": divergences(body, catalog=catalog, read_tasks=read_tasks)}


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - operator command
    """``publish`` (the admin, with the signing wallet) or ``check`` (a validator, in shadow), on the subnet bucket
    (``eval.storage.SubnetEvalStore``'s credentials)."""
    import argparse
    import asyncio

    from reliquary.eval.storage import SubnetEvalStore

    parser = argparse.ArgumentParser(prog="python -m reliquary.customer_env.snapshot")
    sub = parser.add_subparsers(dest="command", required=True)
    pub = sub.add_parser("publish")
    pub.add_argument("--db", required=True, help="the admin's RELIQUARY_CUSTOMER_ENV_DB")
    pub.add_argument("--activate-at-block", type=int, required=True)
    pub.add_argument("--wallet-name", required=True)
    pub.add_argument("--wallet-hotkey", required=True)
    pub.add_argument("--wallet-path", default=None)
    chk = sub.add_parser("check")
    chk.add_argument("--signer", required=True, help="the ss58 address the snapshot must be signed by")
    args = parser.parse_args(argv)
    store = SubnetEvalStore()
    if args.command == "publish":
        import bittensor_wallet

        from reliquary.customer_env.registry import Registry

        wallet = bittensor_wallet.Wallet(name=args.wallet_name, hotkey=args.wallet_hotkey,
                                         **({"path": args.wallet_path} if args.wallet_path else {}))
        result = asyncio.run(publish(Registry(args.db), store, activate_at_block=args.activate_at_block,
                                     signer_ss58=wallet.hotkey.ss58_address, wallet=wallet))
    else:
        result = asyncio.run(shadow_check(store, args.signer))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not result.get("divergences") else 1


__all__ = ["HEAD_KEY", "PREFIX", "SCHEMA", "SIGNED_DOMAIN", "SnapshotInvalid", "Versions", "active", "build",
           "code_grader", "code_runtime", "divergences", "entry", "publish", "read_versions", "served_catalog",
           "shadow_check", "sign", "signing_payload", "snapshot_key", "verify"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
