"""The registry snapshot: the signed list of versions every validator serves from, the same for all of them.

The admin's registry (sqlite) is never read by a validator. The admin publishes, in the subnet bucket, a numbered
snapshot of every qualified version: its id (which pins its ``tasks.jsonl``), the sha256 of its frozen
``record.json``, its uses as the registry has them now, and its aliases (the old names a native version stands
for). The snapshot is canonical JSON signed by one sr25519 key (``SIGNED_DOMAIN``), and names the block from which
it applies, so every validator switches at the same block; one that cannot verify a snapshot keeps the last one it
verified.

    reliquary/registry-snapshots/<number, 8 digits>.json   create-only, one per number
    reliquary/registry-snapshots/head.json                 the latest, overwritten

While the catalog still lives in code (``env_catalog``), a validator reads the snapshot in shadow: ``divergences``
lists where the two disagree, and nothing is served from the snapshot yet.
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
    """One version of the snapshot, from its registry view and the bytes of its frozen ``record.json``."""
    source = record.get("source") or {}
    aliases = sorted({(str(a.get("type")), str(a.get("alias"))) for a in source.get("aliases") or ()
                      if isinstance(a, Mapping) and a.get("alias")})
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


def divergences(body: Mapping[str, Any], *, catalog: Mapping[str, Any],
                read_tasks: Callable[[str], bytes | None]) -> list[str]:
    """Where the snapshot's native versions disagree with the catalog in code (``env_catalog.catalog_document()``):
    an env with live RL or batch rows and no version, a version of an env the code does not know, or other rows.
    ``read_tasks(env_id)`` gives a version's frozen ``tasks.jsonl``. Empty: they agree."""
    out: list[str] = []
    code = {e["name"]: e for e in catalog["environments"]}
    wanted = {name for name, e in code.items() if set(e.get("live_uses") or ()) & {"rl", "batch"}}
    seen: set[str] = set()
    for version in body["versions"]:
        envs = [a["alias"] for a in version.get("aliases") or () if a["type"] == "env"]
        if version["account"] != NATIVE_ACCOUNT or not envs:
            continue
        env = envs[0]
        seen.add(env)
        if env not in code:
            out.append(f"{version['env_id']}: the code has no env {env!r}")
            continue
        data = read_tasks(version["env_id"])
        if data is None:
            out.append(f"{version['env_id']}: tasks.jsonl is not in the bucket")
            continue
        if hashlib.sha256(data).hexdigest() != version["env_id"].rsplit("@", 1)[-1]:
            out.append(f"{version['env_id']}: tasks.jsonl does not hash to the version")
            continue
        lines = [json.loads(line) for line in data.splitlines() if line.strip()]
        rows = [line.get("rows") for line in lines if line.get("schema") == NATIVE_REFERENCE_SCHEMA
                and line.get("ref") == "subnet-env" and line.get("env") == env]
        mine = [{k: r[k] for k in ROW_IDENTITY if k in r} for r in code[env]["rows"]]
        if rows != [mine]:
            out.append(f"{version['env_id']}: its rows of {env!r} are not the code's")
        uses = [u for u in USES if u in set(code[env].get("live_uses") or ()) & {"rl", "batch"}]
        if version["uses"] != uses:
            out.append(f"{version['env_id']}: uses {version['uses']} where the code serves {uses}")
    out += [f"{env}: serves RL or batch rows in code and has no version" for env in sorted(wanted - seen)]
    return out


async def publish(registry, store, *, activate_at_block: int, signer_ss58: str, wallet=None,
                  signer: Callable[[bytes], str] | None = None) -> dict:
    """The admin's step: the next snapshot of ``registry``'s qualified versions, written create-only under its
    number, then as the head. ``store`` is the subnet bucket (async ``get_bytes``, ``create_bytes``,
    ``put_bytes``). A version whose ``record.json`` is not in the bucket is left out and named in ``skipped``."""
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
    await store.put_bytes(HEAD_KEY, published)
    return {"number": body["number"], "versions": len(entries), "skipped": skipped,
            "sha256": hashlib.sha256(published).hexdigest()}


async def shadow_check(store, signer_ss58: str, *, catalog: Mapping[str, Any] | None = None) -> dict:
    """The validator's shadow read: the head snapshot verified, and its divergences from the catalog in code."""
    from reliquary.customer_env import parse_env_id
    from reliquary.customer_env.registry import subnet_key

    if catalog is None:
        from reliquary.env_catalog import catalog_document

        catalog = catalog_document()
    head = await store.get_bytes(HEAD_KEY)
    if head is None:
        return {"snapshot": None, "divergences": ["no snapshot is published"]}
    body = verify(head, signer_ss58)
    tasks = {}
    for version in body["versions"]:
        if version["account"] == NATIVE_ACCOUNT and any(a["type"] == "env" for a in version.get("aliases") or ()):
            tasks[version["env_id"]] = await store.get_bytes(subnet_key(parse_env_id(version["env_id"]), "tasks.jsonl"))
    return {"snapshot": body["number"], "activate_at_block": body["activate_at_block"],
            "versions": len(body["versions"]), "divergences": divergences(body, catalog=catalog, read_tasks=tasks.get)}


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


__all__ = ["HEAD_KEY", "PREFIX", "SCHEMA", "SIGNED_DOMAIN", "SnapshotInvalid", "active", "build", "divergences",
           "entry", "publish", "shadow_check", "sign", "signing_payload", "snapshot_key", "verify"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
