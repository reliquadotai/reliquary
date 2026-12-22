"""The delivery of a Tinker order: every checkpoint its gateway saved, kept 30 days after the order retired.

The gateway mirrors each named save under ``reliquary/tinker-checkpoints/<task>/`` (``tinker_market.checkpoints``).
Once the order's bill is final and its final saves are committed (or timed out), each indexed file is copied into
``reliquary/rl-delivery/<task>/objects/`` by ``PodCheckpointStore._copy``, which re-hashes it against the index
(the PEFT adapter's tensors are renamed on the way, ``peft_named``);
the v2 manifest is written last, then the mirror is dropped. ``sweep_expired`` deletes both folders at the
manifest's ``expires_at`` (``retired_at`` + 30 days: the one clock the routes and the platform read).
"""
from __future__ import annotations

import hashlib
import json
import logging
import struct
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from reliquary.adapters.validate import peft_key
from reliquary.admin.training import is_managed_order
from reliquary.protocol.release_contract import canonical_json_bytes, canonical_sha256
from reliquary.rl_orders.checkpoint_delivery import FREEZE_SECONDS, MANIFEST_BYTES, CheckpointConflict, CheckpointUnavailable
from reliquary.rl_orders.pod_delivery import (
    _ABSENT, _CONFLICT, MAX_TOTAL_BYTES, MAX_V2_FILES, MIN_COPY_BYTES_PER_S, NONE_SCHEMA, PREFIX, SCHEMA_V2,
    PodCheckpointStore,
    _code, validate_manifest,
)
from reliquary.tinker_market.checkpoints import PREFIX as TINKER_PREFIX
from reliquary.rl_orders.checkpoint_delivery import MAX_CHUNKS
from reliquary.tinker_market.checkpoints import (
    FINAL_NAME, MANAGED_PERIODIC_KEPT, MAX_CHECKPOINTS, PERIODIC_KINDS, OrderCheckpoints, chunk_count, record_problem,
    ttl_expired,
)

logger = logging.getLogger(__name__)

RETENTION_S = 30 * 86_400
FINAL_SAVES_SETTLED = frozenset({"done", "none"})
ADAPTER_WEIGHTS = "adapter_model.safetensors"
PEFT_FILES = ("adapter_config.json", ADAPTER_WEIGHTS)


def is_lora_order(entry: Any) -> bool:
    """A LoRA RL order; ``tinker`` is the mode orders declared before the rename carry."""
    order = (getattr(entry, "params", None) or {}).get("training_order")
    return isinstance(order, Mapping) and order.get("mode") in ("lora", "tinker")


def entry_retired_time(entry: Any) -> float:
    """When the order retired, in seconds (the registry stamps a drand round)."""
    from reliquary.admin.service import _round_time

    if entry.retired_at is None:
        raise CheckpointUnavailable("the order has not retired")
    return _round_time(int(entry.retired_at))


def _private_source(checkpoints: OrderCheckpoints, key: str) -> Iterable[bytes]:
    try:
        body = checkpoints.client.get_object(Bucket=checkpoints.bucket, Key=key)["Body"]
    except Exception as exc:
        raise CheckpointUnavailable(f"checkpoint object unreadable: {key}") from exc
    try:
        yield from iter(lambda: body.read(1024 * 1024), b"")
    finally:
        body.close()


def peft_named(data: bytes) -> bytes:
    """A safetensors file with the tensor names HF PEFT loads (``base_model.model.``), which the trainer's sampler
    export leaves out. Only the header changes; anything else comes back as it is."""
    try:
        end = 8 + struct.unpack("<Q", data[:8])[0]
        header = json.loads(data[8:end])
        named = {k if k == "__metadata__" else peft_key(k): v for k, v in header.items()}
    except (struct.error, ValueError, AttributeError):
        return data
    if list(named) == list(header) or len(named) != len(header):
        return data
    raw = json.dumps(named, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + data[end:]


def _deliverable(checkpoints: OrderCheckpoints, item: Mapping, f: Mapping) -> tuple[int, str, Iterable[bytes]]:
    """One saved file as delivered: its size, sha256 and bytes."""
    source = _private_source(checkpoints, checkpoints.object_key(
        item["model_id"], item["kind"], item["name"], item["commit_id"], f["name"]))
    if (item["kind"], f["name"]) != ("sampler_weights", ADAPTER_WEIGHTS):
        return int(f["size"]), f["sha256"], source
    data = b"".join(source)
    if hashlib.sha256(data).hexdigest() != f["sha256"]:
        raise CheckpointUnavailable("checkpoint bytes differ from publication")
    data = peft_named(data)
    return len(data), hashlib.sha256(data).hexdigest(), [data]


def _saved(task_id: str, index: Mapping, *, now: float) -> list[dict]:
    """The index's deliverable checkpoints, in a fixed order (model, kind, name). An entry the manifest could not
    hold is skipped and logged, newest first within the manifest's limits: the rest is still delivered. An entry
    whose customer TTL ran out by ``now`` is skipped (the customer asked for it to go)."""
    found = [e for es in (index.get("models") or {}).values() if isinstance(es, Mapping) for e in es.values()]
    valid = []
    for e in found:
        problem = record_problem(e)
        if problem is None and ttl_expired(e, now):
            logger.warning("lora delivery of %s: skipping checkpoint %s/%s/%s (its customer TTL of %ss expired)",
                           task_id, e["model_id"], e["kind"], e["name"], e["ttl_seconds"])
        elif problem is None:
            valid.append(e)
        else:
            logger.error("lora delivery of %s: skipping checkpoint %r (%s)", task_id,
                         {k: e.get(k) for k in ("model_id", "kind", "name", "commit_id")} if isinstance(e, Mapping)
                         else e, problem[1])
    kept, slots, files, size, chunks = [], set(), 0, 0, 0
    for e in sorted(valid, key=lambda e: (-float(e["created_at"]), e["model_id"], e["kind"], e["name"])):
        slot = (e["model_id"], e["kind"], e["name"])
        weight, blocks = sum(f["size"] for f in e["files"]), chunk_count(e["files"])
        if (slot in slots or len(kept) >= MAX_CHECKPOINTS or files + len(e["files"]) > MAX_V2_FILES
                or size + weight > MAX_TOTAL_BYTES or chunks + blocks > MAX_CHUNKS):
            logger.error("lora delivery of %s: skipping checkpoint %s/%s/%s (duplicate or over the manifest's "
                         "limits)", task_id, *slot)
            continue
        kept.append(e)
        slots.add(slot)
        files, size, chunks = files + len(e["files"]), size + weight, chunks + blocks
    return sorted(kept, key=lambda e: (e["model_id"], e["kind"], e["name"]))


def _retained(named: list[dict]) -> list[dict]:
    """A managed order's named saves the loop keeps: ``final`` and the newest ``MANAGED_PERIODIC_KEPT`` periodic
    ones (each with both kinds), whatever a failed prune or a lost pod left in the index."""
    periodic: dict[tuple[str, str], float] = {}
    for e in named:
        if e["kind"] in PERIODIC_KINDS and e["name"] != FINAL_NAME:
            key = (e["model_id"], e["name"])
            periodic[key] = max(periodic.get(key, float("-inf")), float(e["created_at"]))
    kept = set(sorted(periodic, key=lambda k: (-periodic[k], k))[:MANAGED_PERIODIC_KEPT])
    return [e for e in named if e["name"] == FINAL_NAME or e["kind"] not in PERIODIC_KINDS
            or (e["model_id"], e["name"]) in kept]


def deliver_lora(entry: Any, store: PodCheckpointStore, checkpoints: OrderCheckpoints, *,
                   is_final: Callable[[Any], bool], final_saves: str | None,
                   retired_time: Callable[[Any], float] = entry_retired_time,
                   register: Callable[..., Any] | None = None) -> str:
    """One attempt: ``delivered`` (the manifest exists), ``no_steps`` (no checkpoint was ever committed) or
    ``waiting`` (the bill is not final, or the final saves are still landing). ``register(files, account=, model=,
    revision=)`` takes a managed order's final adapter (``register_final``); its failure never blocks the delivery."""
    task_id = entry.task_id
    if store.load_manifest(task_id) is not None:
        return "delivered"
    if store.load_none(task_id) is not None:
        return "no_steps"
    if not is_final(entry):
        return "waiting"
    # The summary can stay "pending" (controller stopped or crashed in the window): the index times out on its own.
    if final_saves not in FINAL_SAVES_SETTLED:
        if entry.status == "retired" and checkpoints.index().get("stopped_at") is None:
            # The market never stopped the index: its 600 s window runs from the retirement (stop keeps an earlier one).
            checkpoints.stop(float(retired_time(entry)))
        if checkpoints.final_state(checkpoints.clock()) not in FINAL_SAVES_SETTLED:
            return "waiting"
    saved = _saved(task_id, checkpoints.index(), now=checkpoints.clock())
    managed = is_managed_order(entry)
    if managed:
        # The gateway's own saves are not the loop's; with no named save, the newest of them is all there is.
        named = _retained([e for e in saved if e["kind"] != "auto"])
        saved = named or sorted(saved, key=lambda e: (-float(e["created_at"]), e["model_id"], e["name"]))[:1]
    if not saved:
        _mark_none(store, task_id, now=checkpoints.clock(), expires_at=float(retired_time(entry)) + RETENTION_S)
        return "no_steps"
    total = sum(f["size"] for e in saved for f in e["files"])
    deadline = store.clock() + max(FREEZE_SECONDS * 2, total // MIN_COPY_BYTES_PER_S)
    files: dict[str, dict] = {}
    listed = []
    for item in saved:
        ids = []
        for f in item["files"]:
            size, sha256, source = _deliverable(checkpoints, item, f)
            artifact = store._copy(task_id, kind="adapter", name=f["name"], size=size, sha256=sha256,
                                   source=source, deadline=deadline)
            files.setdefault(artifact["artifact_id"], artifact)
            if artifact["artifact_id"] not in ids:
                ids.append(artifact["artifact_id"])
        listed.append({"model_id": item["model_id"], "kind": item["kind"], "name": item["name"],
                       "created_at": float(item["created_at"]), "artifact_ids": ids})
    newest = min(listed, key=lambda c: (-c["created_at"], c["model_id"], c["kind"], c["name"]))
    final = [c for c in listed if (c["kind"], c["name"]) == ("weights", "final")] if managed else []
    latest = min(final, key=lambda c: c["model_id"]) if final else newest
    order = entry.params["training_order"]
    manifest = {"schema": SCHEMA_V2, "task_id": task_id, "training_id": order["training_id"],
                "order_sha256": order["order_sha256"], "checkpoints": listed,
                "latest": {k: latest[k] for k in ("model_id", "kind", "name")},
                "expires_at": float(retired_time(entry)) + RETENTION_S, "files": list(files.values())}
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    validate_manifest(manifest)
    raw = canonical_json_bytes(manifest)
    if len(raw) > MANIFEST_BYTES:
        raise CheckpointUnavailable("checkpoint manifest exceeds limits")
    try:
        store.client.put_object(Bucket=store.bucket, Key=f"{store._folder(task_id)}/manifest.json", Body=raw,
                                ContentType="application/json", IfNoneMatch="*")
    except Exception as exc:
        if _code(exc) not in _CONFLICT:
            raise
        kept = store.load_manifest(task_id)
        if kept is None or kept["manifest_sha256"] != manifest["manifest_sha256"]:
            raise CheckpointConflict("another manifest was published for this order") from exc
    if managed and register is not None:
        finals = [e for e in saved if (e["kind"], e["name"]) == ("sampler_weights", FINAL_NAME)]
        register_final(entry, checkpoints, finals, register)
    removed = delete_prefix(store.client, store.bucket, f"{TINKER_PREFIX}{task_id}/")
    logger.info("lora delivery of %s: %d checkpoints, %d files; %s mirror objects dropped",
                task_id, len(listed), len(files), removed)
    return "delivered"


def register_final(entry: Any, checkpoints: OrderCheckpoints, finals: list[dict], register: Callable[..., Any]) -> None:
    """Hand the order's final adapter (its ``sampler_weights`` files by name: ``weights`` is the training state)
    to the adapter registry; logged, never raised."""
    task_id = entry.task_id
    try:
        order, contract = entry.params["training_order"], entry.contract or {}
        account = order.get("account")
        if not finals or not account or not contract.get("model_id") or not contract.get("model_revision"):
            logger.warning("lora delivery of %s: no final adapter or account to register", task_id)
            return
        final = min(finals, key=lambda e: e["model_id"])
        files = {f["name"]: b"".join(_private_source(checkpoints, checkpoints.object_key(
            final["model_id"], final["kind"], final["name"], final["commit_id"], f["name"]))) for f in final["files"]
            if f["name"] in PEFT_FILES}
        register(files, account=account, model=contract["model_id"], revision=contract["model_revision"])
    except Exception:
        logger.exception("lora delivery of %s: the final adapter was not registered", task_id)


def adapter_registrar(registry: Any = None, *, base_shapes: Callable[[str, str], Any] | None = None) -> Callable[..., Any]:
    """The ``register`` of a delivery: the files go to ``ingest_upload`` as a trained, private adapter."""
    def register(files: Mapping[str, bytes], *, account: str, model: str, revision: str) -> Any:
        import io
        import tarfile

        from reliquary.adapters.base_shapes import hub_base_shapes
        from reliquary.adapters.registry import AdapterRegistry, R2Blobs, ingest_upload
        from reliquary.models import registry as model_registry

        family = model_registry.family_for_repo(model)
        if family is None or not (family.lora and family.lora.allowed_targets):
            logger.info("lora delivery: %s has no adapter market; the final adapter is not registered", model)
            return None
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for name, data in sorted(files.items()):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        shapes = (base_shapes or hub_base_shapes)(model, revision)
        return ingest_upload(registry or AdapterRegistry(R2Blobs()), tar_or_dir_bytes=buf.getvalue(), account=account,
                             family=family, base_shapes=shapes, base_repo=model, base_revision=revision,
                             visibility="private", source="trained")
    return register


def _mark_none(store: PodCheckpointStore, task_id: str, *, now: float, expires_at: float) -> None:
    """Record that the order delivered nothing (create-only: the first decision stands). Past its retention there is
    nothing left to say: no marker."""
    if now >= expires_at:
        return
    marker = {"schema": NONE_SCHEMA, "task_id": task_id, "decided_at": float(now), "expires_at": expires_at}
    try:
        store.client.put_object(Bucket=store.bucket, Key=f"{store._folder(task_id)}/none.json",
                                Body=canonical_json_bytes(marker), ContentType="application/json", IfNoneMatch="*")
    except Exception as exc:
        if _code(exc) not in _CONFLICT:
            raise
    logger.info("lora delivery of %s: nothing to deliver (marker until %.0f)", task_id, expires_at)


def delete_prefix(client: Any, bucket: str, prefix: str) -> int | None:
    """Delete every object under ``prefix``, best-effort: the count, or None when it failed (logged)."""
    count, token = 0, None
    try:
        while True:
            page = client.list_objects_v2(Bucket=bucket, Prefix=prefix,
                                          **({"ContinuationToken": token} if token else {}))
            for item in page.get("Contents", []):
                try:
                    client.delete_object(Bucket=bucket, Key=item["Key"])
                    count += 1
                except Exception as exc:
                    if _code(exc) not in _ABSENT:
                        raise
            token = page.get("NextContinuationToken")
            if not page.get("IsTruncated") or not token:
                return count
    except Exception:
        logger.exception("lora delivery: could not delete %s (%d objects deleted)", prefix, count)
        return None


def sweep_expired(store: PodCheckpointStore, task_ids: Mapping[str, float], now: float) -> list[str]:
    """``task_ids``: retired Tinker orders and when each retired. Deletes an order's delivery and any leftover mirror
    once its manifest's ``expires_at`` (no manifest: retirement + ``RETENTION_S``) is past; the orders swept."""
    swept = []
    for task_id, retired in sorted(task_ids.items()):
        try:
            manifest = store.load_manifest(task_id)
        except Exception:
            logger.exception("lora retention: the manifest of %s is unreadable; kept", task_id)
            continue
        expires = float(manifest["expires_at"]) if manifest is not None and "expires_at" in manifest \
            else float(retired) + RETENTION_S
        if now < expires:
            continue
        try:                                   # the manifest first: no route serves a half-deleted delivery
            store.client.delete_object(Bucket=store.bucket, Key=f"{PREFIX}{task_id}/manifest.json")
        except Exception as exc:
            if _code(exc) not in _ABSENT:
                logger.exception("lora retention: could not delete the manifest of %s", task_id)
                continue
        delivery = delete_prefix(store.client, store.bucket, f"{PREFIX}{task_id}/")
        mirror = delete_prefix(store.client, store.bucket, f"{TINKER_PREFIX}{task_id}/")
        if delivery is None or mirror is None:
            continue
        logger.info("lora retention: %s expired at %.0f; %d delivery and %d mirror objects deleted",
                    task_id, expires, delivery, mirror)
        swept.append(task_id)
    return swept
