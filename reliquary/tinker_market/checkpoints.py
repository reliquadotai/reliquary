"""An order's Tinker checkpoints in the private bucket: presigned grants scoped
to one order's prefix, and the order's ``index.json`` (compare-and-swap)."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from typing import Any, Callable

from reliquary.rl_orders.checkpoint_delivery import _COMPONENT as _FILE_NAME
from reliquary.rl_orders.checkpoint_delivery import CHUNK_BYTES, MAX_CHUNKS
from reliquary.rl_orders.pod_delivery import _ABSENT, _CONFLICT, MAX_TOTAL_BYTES, MAX_V2_FILES, _code
from reliquary.shared.task_id import TASK_ID_RE
from reliquary.validator.rl_checkpoint import presigner

logger = logging.getLogger(__name__)

PREFIX = "reliquary/tinker-checkpoints/"
PUT_TTL_S = 900
GET_TTL_S = 3600
MAX_FILE_BYTES = 5 * 1024**3
FINAL_WINDOW_S = 600.0
KINDS = ("weights", "sampler_weights", "external_weights", "auto")
FINAL_NAME = "final"
FINAL_KIND = "auto"                         # the gateway's final save after the stop: auto/final, one per model
FINAL_SLOT = f"{FINAL_KIND}/{FINAL_NAME}"
CAS_RETRIES = 5
MAX_CHECKPOINTS = 256                       # live checkpoints per order: what one delivery manifest lists
# A managed order's retention. Its loop saves "both" (weights/<name> and sampler_weights/<name>) every 10 steps;
# kept, they reach the file cap (MAX_V2_FILES 512) after 35-70 saves, a few hours of training. So the loop keeps its
# last MANAGED_PERIODIC_KEPT periodic saves plus final and deletes the older ones through its gateway (whose delete
# removes this index's copy first: ``delete``), and the commit of a managed order evicts any periodic save past the
# newest MANAGED_PERIODIC_HELD (the loop's K, plus the new save committed before the loop deletes the oldest): the
# saves a lost pod made cannot be deleted through its replacement. At the peak the index holds HELD + 1 named saves
# (with final) and the gateway's own AUTO_SAVES_HELD (2 kept + auto/final). Per save, at most:
# - files: a "both" save is ~7-15 (DCP .metadata, one .distcp per rank, the adapter, its parametrization, then the
#   sampler export); 32 bounds it up to 16 ranks, 16 an auto save. 5 * 32 + 3 * 16 = 208 <= 512.
# - entries: 2 * 5 + 3 = 13 <= MAX_CHECKPOINTS.
# - bytes: a rank-32 adapter with its Adam state is a few GiB; 15 GiB bounds it. 8 * 15 GiB = 120 GiB <= 128 GiB, and
#   8 * (15 GiB / 8 MiB + 32) = 15,616 chunks <= MAX_CHUNKS 16,384.
# None of it grows with the run's length, so a run up to the order's longest deadline stays under every cap.
MANAGED_PERIODIC_KEPT = 3
MANAGED_PERIODIC_HELD = MANAGED_PERIODIC_KEPT + 1
AUTO_SAVES_HELD = 3
MANAGED_FILES_PER_SAVE = 32
MANAGED_FILES_PER_AUTO_SAVE = 16
MANAGED_SAVE_BYTES = 15 * 1024**3
PERIODIC_KINDS = ("weights", "sampler_weights")
_SEGMENT = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def chunk_count(files: list[dict]) -> int:
    """The delivery manifest's chunks for these files (``CHUNK_BYTES`` each, the last one short)."""
    return sum(-(-int(f["size"]) // CHUNK_BYTES) for f in files)


def ttl_expired(record: dict, now: float) -> bool:
    """The customer's TTL (``ttl_seconds`` from ``created_at``) has run out."""
    ttl = record.get("ttl_seconds")
    return ttl is not None and float(record["created_at"]) + float(ttl) <= now


class CheckpointRefused(ValueError):
    def __init__(self, code: str, message: str = ""):
        super().__init__(message or code)
        self.code = code


def _segment(value: Any) -> str:
    if not isinstance(value, str) or value in (".", "..") or not _SEGMENT.match(value):
        raise CheckpointRefused("scope", f"bad path segment {value!r}")
    return value


def record_problem(record: Any) -> tuple[str, str] | None:
    """Why a checkpoint record cannot be delivered, as ``(refusal code, reason)``, or None. The commit refuses it;
    the delivery skips an entry an older index already holds."""
    try:
        model_id, kind, name = record["model_id"], record["kind"], record["name"]
        commit_id, files, created = record["commit_id"], record["files"], record["created_at"]
    except (KeyError, TypeError):
        return "scope", "malformed record"
    for value in (model_id, name, commit_id):
        if not isinstance(value, str) or value in (".", "..") or not _SEGMENT.match(value):
            return "scope", f"bad path segment {value!r}"
    if kind not in KINDS:
        return "scope", f"bad kind {kind!r}"
    if not isinstance(files, list) or not files:
        return "scope", "no files"
    if isinstance(created, bool) or not isinstance(created, (int, float)) or not math.isfinite(created) \
            or created < 0:
        return "invalid", "created_at must be a finite time >= 0"
    ttl = record.get("ttl_seconds")
    if ttl is not None and (isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or not math.isfinite(ttl)
                            or ttl < 0):
        return "invalid", "ttl_seconds must be null or a finite number >= 0"
    for f in files:
        if not isinstance(f, dict):
            return "scope", "malformed file"
        size = f.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or not 0 <= size <= MAX_FILE_BYTES:
            return "size", f"bad size for {f.get('name')!r}"
        if not isinstance(f.get("name"), str) or not _FILE_NAME.match(f["name"]):
            return "invalid", f"bad file name {f.get('name')!r}"
        if not isinstance(f.get("sha256"), str) or not _SHA256.match(f["sha256"]):
            return "invalid", f"bad sha256 for {f['name']!r}"
    return None


class OrderCheckpoints:
    def __init__(self, client: Any, bucket: str, task_id: str, *,
                 clock: Callable[[], float] = time.time, managed: bool = False):
        if not TASK_ID_RE.match(task_id):
            raise CheckpointRefused("scope", "bad task id")
        self.client, self.bucket, self.task_id, self.clock = client, bucket, task_id, clock
        self.managed = managed          # a managed loop's own final save: weights/final, sampler_weights/final
        self._root = f"{PREFIX}{task_id}/"
        self._index_key = f"{self._root}index.json"

    # -- keys and grants -------------------------------------------------

    def object_key(self, model_id: str, kind: str, name: str, commit_id: str, file: str) -> str:
        if kind not in KINDS:
            raise CheckpointRefused("scope", f"bad kind {kind!r}")
        parts = [_segment(p) for p in (model_id, kind, name, commit_id, file)]
        return self._root + "/".join(parts)

    def _parse(self, key: str) -> list[str]:
        if not isinstance(key, str) or not key.startswith(self._root):
            raise CheckpointRefused("scope", "key outside the order")
        parts = key[len(self._root):].split("/")
        if len(parts) != 5 or parts[1] not in KINDS:
            raise CheckpointRefused("scope", "key outside the layout")
        for p in parts:
            _segment(p)
        return parts

    def grant_uploads(self, keys: list[str], sizes: list[int]) -> dict[str, str]:
        if len(keys) != len(sizes):
            raise CheckpointRefused("scope", "keys and sizes differ")
        parsed = [self._parse(k) for k in keys]
        now = self.clock()
        doc, _ = self._load()
        if self._closed(doc, now):
            raise CheckpointRefused("closed")
        for model_id, kind, name, *_ in parsed:
            if doc.get("stopped_at") is not None and not self._final_open(doc, model_id, kind, name):
                raise CheckpointRefused("closed")
        for size in sizes:
            if not isinstance(size, int) or size < 0 or size > MAX_FILE_BYTES:
                raise CheckpointRefused("size")
        if set(keys) & self._indexed(doc):
            # an indexed object is immutable: a re-save is a new commit id
            raise CheckpointRefused("conflict", "key already indexed")
        presign = presigner(self.client, self.bucket, PUT_TTL_S, "put_object")
        return {k: presign(k) for k in keys}

    def _indexed(self, doc: dict) -> set[str]:
        return {self.object_key(e["model_id"], e["kind"], e["name"], e["commit_id"], f["name"])
                for entries in doc["models"].values() for e in entries.values() for f in e["files"]}

    def grant_reads(self, keys: list[str]) -> dict[str, str]:
        doc, _ = self._load()
        known = self._indexed(doc)
        for k in keys:
            if k not in known:
                raise CheckpointRefused("scope", "key is not indexed")
        presign = presigner(self.client, self.bucket, GET_TTL_S, "get_object")
        return {k: presign(k) for k in keys}

    def read_checkpoint(self, model_id: str, kind: str, name: str) -> tuple[dict, dict[str, str]]:
        """An indexed checkpoint's entry and a GET url per file; an unindexed one is refused as ``missing``."""
        if kind not in KINDS:
            raise CheckpointRefused("scope", f"bad kind {kind!r}")
        _segment(model_id), _segment(name)
        entry = self._load()[0]["models"].get(model_id, {}).get(f"{kind}/{name}")
        if entry is None:
            raise CheckpointRefused("missing", "no such checkpoint")
        presign = presigner(self.client, self.bucket, GET_TTL_S, "get_object")
        return entry, {f["name"]: presign(self.object_key(model_id, kind, name, entry["commit_id"], f["name"]))
                       for f in entry["files"]}

    # -- the index -------------------------------------------------------

    def _fresh(self) -> dict:
        return {"task_id": self.task_id, "models": {}, "closed_at": None,
                "stopped_at": None, "final_done": [], "final_reported": False}

    def _load(self) -> tuple[dict, str | None]:
        try:
            got = self.client.get_object(Bucket=self.bucket, Key=self._index_key)
        except Exception as exc:
            if _code(exc) in _ABSENT:
                return self._fresh(), None
            raise
        doc = json.loads(got["Body"].read())
        for k, v in self._fresh().items():
            doc.setdefault(k, v)
        return doc, got["ETag"]

    def _mutate(self, fn: Callable[[dict], bool | None]) -> dict:
        """``fn`` changes the document in place; returning False leaves the index as it is (no write)."""
        for _ in range(CAS_RETRIES):
            doc, etag = self._load()
            if fn(doc) is False:
                return doc
            now = self.clock()
            if doc["closed_at"] is None and self._closed(doc, now):
                doc["closed_at"] = now
            kwargs = {"IfMatch": etag} if etag else {"IfNoneMatch": "*"}
            try:
                self.client.put_object(
                    Bucket=self.bucket, Key=self._index_key,
                    Body=json.dumps(doc, sort_keys=True).encode(),
                    ContentType="application/json", **kwargs)
            except Exception as exc:
                if _code(exc) in _CONFLICT:
                    continue
                raise
            return doc
        raise CheckpointRefused("conflict", "index changed under us")

    def index(self) -> dict:
        return self._load()[0]

    # -- commit and delete -----------------------------------------------

    def _delete_objects(self, entry: dict) -> None:
        for f in entry["files"]:
            key = self.object_key(entry["model_id"], entry["kind"], entry["name"],
                                  entry["commit_id"], f["name"])
            try:
                self.client.delete_object(Bucket=self.bucket, Key=key)
            except Exception as exc:
                # The index already moved on; the orphan sweep reclaims leftovers.
                if _code(exc) not in _ABSENT:
                    logger.warning("checkpoint object delete failed: %s (%s)", key, exc)

    def commit(self, record: dict) -> dict:
        problem = record_problem(record)
        if problem is not None:
            raise CheckpointRefused(*problem)
        model_id, kind, name = record["model_id"], record["kind"], record["name"]
        commit_id, files = record["commit_id"], record["files"]
        ttl, created = record.get("ttl_seconds"), record["created_at"]
        keys = [self.object_key(model_id, kind, name, commit_id, f["name"]) for f in files]
        for key, f in zip(keys, files):
            size = f["size"]
            try:
                head = self.client.head_object(Bucket=self.bucket, Key=key)
            except Exception as exc:
                if _code(exc) in _ABSENT:
                    raise CheckpointRefused("missing", key) from exc
                raise
            if int(head["ContentLength"]) != size:
                raise CheckpointRefused("size", key)
        entry = {"model_id": model_id, "kind": kind, "name": name, "commit_id": commit_id,
                 "created_at": created, "ttl_seconds": ttl,
                 "files": [{"name": f["name"], "size": f["size"], "sha256": f["sha256"]}
                           for f in files]}
        replaced: list[dict] = []

        def apply(doc: dict) -> None:
            replaced.clear()
            now = self.clock()
            if self._closed(doc, now):
                raise CheckpointRefused("closed")
            entries = doc["models"].setdefault(model_id, {})
            if doc["stopped_at"] is not None and not self._final_open(doc, model_id, kind, name):
                raise CheckpointRefused("closed")
            slot = f"{kind}/{name}"
            old = entries.get(slot)
            entry["committed_at"] = now         # the market's clock: the pod's created_at may run behind
            if self.managed and kind in PERIODIC_KINDS and name != FINAL_NAME:
                replaced.extend(self._evict_periodic(doc, model_id, name, now, float(created)))
            live = [e for es in doc["models"].values() for k, e in es.items() if es is not entries or k != slot]
            live.append(entry)
            if (len(live) > MAX_CHECKPOINTS or sum(len(e["files"]) for e in live) > MAX_V2_FILES
                    or sum(f["size"] for e in live for f in e["files"]) > MAX_TOTAL_BYTES
                    or sum(chunk_count(e["files"]) for e in live) > MAX_CHUNKS):
                raise CheckpointRefused("limit", "the order holds too many checkpoints; delete some first")
            if old is not None and old["commit_id"] != commit_id:
                replaced.append(old)
            entries[slot] = entry

        self._mutate(apply)
        for old in replaced:
            self._delete_objects(old)
        return entry

    @staticmethod
    def _evict_periodic(doc: dict, model_id: str, name: str, now: float, created: float) -> list[dict]:
        """A managed order's periodic saves past the newest MANAGED_PERIODIC_HELD, the one being committed counted
        in: taken out of ``doc`` (both kinds) and returned for their objects to be deleted. Ranked by the market's
        commit time (an older entry without one by its ``created_at``), never by a pod's clock alone."""
        saves: dict[tuple[str, str], tuple[float, float]] = {(model_id, name): (now, created)}
        for m, es in doc["models"].items():
            for e in es.values():
                if e["kind"] in PERIODIC_KINDS and e["name"] != FINAL_NAME:
                    key = (m, e["name"])
                    rank = (float(e.get("committed_at", e["created_at"])), float(e["created_at"]))
                    saves[key] = max(saves.get(key, (float("-inf"), 0.0)), rank)
        newest = sorted(saves, key=lambda k: (-saves[k][0], -saves[k][1], k))
        evicted = []
        for m, n in newest[MANAGED_PERIODIC_HELD:]:
            if (m, n) == (model_id, name):
                continue
            for kind in PERIODIC_KINDS:
                gone = doc["models"].get(m, {}).pop(f"{kind}/{n}", None)
                if gone is not None:
                    evicted.append(gone)
        return evicted

    def delete(self, model_id: str, kind: str, name: str) -> None:
        _segment(model_id), _segment(name)
        if kind not in KINDS:
            raise CheckpointRefused("scope", "bad kind")
        removed: list[dict] = []

        def apply(doc: dict) -> bool:
            removed.clear()
            if doc["stopped_at"] is not None and kind != FINAL_KIND:
                # after the stop the customer's saves are the delivery's: only the gateway's retention deletes
                raise CheckpointRefused("closed")
            old = doc["models"].get(model_id, {}).pop(f"{kind}/{name}", None)
            if old is None:
                return False
            removed.append(old)
            return True

        self._mutate(apply)
        for old in removed:
            self._delete_objects(old)

    # -- the final window ------------------------------------------------

    def stop(self, now: float) -> None:
        def apply(doc: dict) -> None:
            if doc["stopped_at"] is None:
                doc["stopped_at"] = now
        self._mutate(apply)

    def final_done(self, model_ids: list[str]) -> None:
        def apply(doc: dict) -> None:
            if doc["stopped_at"] is None:          # an early report must not latch and close the window at the stop
                raise CheckpointRefused("closed", "final-done before the stop")
            doc["final_done"] = sorted(set(doc["final_done"]) | set(model_ids))
            doc["final_reported"] = True               # even with no model: "none" needs the gateway's word
        self._mutate(apply)

    def _final_open(self, doc: dict, model_id: str, kind: str, name: str) -> bool:
        """After the stop: only the gateway's auto/final, once per model (a customer's own ``final`` is untouched).
        A managed loop's own final save (weights/final, sampler_weights/final) is open too, once per slot."""
        slot = f"{kind}/{name}"
        slots = (FINAL_SLOT, f"weights/{FINAL_NAME}", f"sampler_weights/{FINAL_NAME}") if self.managed \
            else (FINAL_SLOT,)
        return slot in slots and slot not in doc["models"].get(model_id, {})

    @staticmethod
    def _live(doc: dict) -> set[str]:
        return {m for m, entries in doc["models"].items() if entries}

    @staticmethod
    def _reported(doc: dict) -> bool:
        # an index written before ``final_reported`` existed recorded a report as a non-empty list
        return bool(doc["final_reported"] or doc["final_done"])

    def _closed(self, doc: dict, now: float) -> bool:
        if doc["closed_at"] is not None:
            return True
        stopped = doc["stopped_at"]
        if stopped is None:
            return False
        if now - stopped >= FINAL_WINDOW_S:
            return True
        return self._reported(doc)          # the gateway's report is authoritative (a model it no longer holds too)

    def closed(self, now: float) -> bool:
        return self._closed(self._load()[0], now)

    def final_state(self, now: float) -> str:
        doc, _ = self._load()
        if doc["stopped_at"] is None:
            return "running"
        if now - doc["stopped_at"] >= FINAL_WINDOW_S:
            return "done"
        # until the gateway reports, an empty index may only mean its final save has not landed yet
        if not self._reported(doc):
            return "pending"
        # reported: closed, whatever it named (a session that ended before the stop is never reported)
        return "done" if self._live(doc) else "none"
