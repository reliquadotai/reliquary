"""The adapter registry: content-addressed adapter tarballs and their entries, in a key/value blob store."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Literal, Mapping, Protocol

from reliquary.adapters.normalize import normalize_adapter
from reliquary.adapters.validate import AdapterRefused, validate_adapter
from reliquary.models.spec import Family

logger = logging.getLogger(__name__)

Status = Literal["validating", "ready", "refused"]


@dataclass(frozen=True)
class AdapterEntry:
    sha256: str
    family_id: str
    base_repo: str
    base_revision: str
    rank: int
    targets: tuple[str, ...]
    owner: str
    visibility: Literal["private", "public"]
    source: Literal["trained", "uploaded"]
    status: Status
    reason: str | None
    created_at: float
    # Other accounts that uploaded the same bytes: they may use a private adapter too (``owner`` is the first).
    accounts: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {**asdict(self), "targets": list(self.targets)}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "AdapterEntry":
        return cls(**{**doc, "targets": tuple(doc["targets"]), "created_at": float(doc["created_at"]),
                      "accounts": tuple(doc.get("accounts") or ())})


class Blobs(Protocol):
    def put(self, key: str, data: bytes) -> None: ...
    def get(self, key: str) -> bytes | None: ...
    def exists(self, key: str) -> bool: ...
    def signed_url(self, key: str, ttl_s: int) -> str: ...
    def list(self, prefix: str) -> list[str]: ...


class MemoryBlobs:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put(self, key: str, data: bytes) -> None:
        self.objects[key] = bytes(data)

    def get(self, key: str) -> bytes | None:
        return self.objects.get(key)

    def exists(self, key: str) -> bool:
        return key in self.objects

    def signed_url(self, key: str, ttl_s: int) -> str:
        return f"memory://{key}?ttl={int(ttl_s)}"

    def list(self, prefix: str) -> list[str]:
        return sorted(k for k in self.objects if k.startswith(prefix))


class R2Blobs:
    """The private bucket (``rl_orders.pod_delivery.private_client``)."""

    def __init__(self, client=None, bucket: str | None = None) -> None:
        if client is None:
            import os

            from reliquary.rl_orders.pod_delivery import private_client

            client, bucket = private_client(), bucket or os.getenv("R2_BUCKET_ID", "reliquary")
        self.client, self.bucket = client, bucket

    def put(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data)

    def get(self, key: str) -> bytes | None:
        try:
            return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except Exception as exc:
            if getattr(exc, "response", {}).get("Error", {}).get("Code") in {"NoSuchKey", "404", "NotFound"}:
                return None
            raise

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception as exc:
            if getattr(exc, "response", {}).get("Error", {}).get("Code") in {"NoSuchKey", "404", "NotFound"}:
                return False
            raise

    def list(self, prefix: str) -> list[str]:
        keys, kw = [], {"Bucket": self.bucket, "Prefix": prefix}
        while True:
            page = self.client.list_objects_v2(**kw)
            keys += [o["Key"] for o in page.get("Contents") or ()]
            if not page.get("IsTruncated"):
                return keys
            kw = {**kw, "ContinuationToken": page["NextContinuationToken"]}

    def signed_url(self, key: str, ttl_s: int) -> str:
        return self.client.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=int(ttl_s))


def _tar_key(sha: str) -> str:
    return f"adapters/{sha}.tar"


def _doc_key(sha: str) -> str:
    return f"adapters/{sha}.json"


class AdapterRegistry:
    def __init__(self, store: Blobs, *, clock: Callable[[], float] = time.time) -> None:
        self.store, self.clock = store, clock

    def add(self, tar_bytes: bytes | None, sha256: str, entry: AdapterEntry) -> AdapterEntry:
        """Idempotent by sha: a known adapter keeps its entry, unless it was refused (the new result replaces it).
        A refused one has no tarball."""
        known = self.get(sha256)
        if known is not None and known.status != "refused":
            return known
        if tar_bytes is not None:
            self.store.put(_tar_key(sha256), tar_bytes)
        self.store.put(_doc_key(sha256), json.dumps(entry.to_dict(), sort_keys=True).encode())
        return entry

    def get(self, sha256: str) -> AdapterEntry | None:
        raw = self.store.get(_doc_key(sha256))
        return None if raw is None else AdapterEntry.from_dict(json.loads(raw))

    def grant(self, sha256: str, account: str) -> AdapterEntry:
        """Let another account that uploaded the same bytes use the adapter."""
        entry = self.get(sha256)
        if entry is None:
            raise KeyError(sha256)
        if account == entry.owner or account in entry.accounts:
            return entry
        entry = AdapterEntry.from_dict({**entry.to_dict(), "accounts": [*entry.accounts, account]})
        self.store.put(_doc_key(sha256), json.dumps(entry.to_dict(), sort_keys=True).encode())
        return entry

    def mark(self, sha256: str, status: Status, reason: str | None = None) -> AdapterEntry:
        entry = self.get(sha256)
        if entry is None:
            raise KeyError(sha256)
        entry = AdapterEntry.from_dict({**entry.to_dict(), "status": status, "reason": reason})
        self.store.put(_doc_key(sha256), json.dumps(entry.to_dict(), sort_keys=True).encode())
        return entry

    def signed_url(self, sha256: str, ttl_s: int = 3600) -> str:
        return self.store.signed_url(_tar_key(sha256), ttl_s)

    def list(self, status: Status) -> list[AdapterEntry]:
        """Every entry in ``status`` (one read per entry: a listing for the audit's load tests, not a hot path)."""
        out = []
        for key in self.store.list("adapters/"):
            if key.endswith(".json") and (entry := self.get(key[len("adapters/"):-len(".json")])) is not None \
                    and entry.status == status:
                out.append(entry)
        return out

    def usable(self, sha256: str, *, account: str, family_id: str, revision: str) -> AdapterEntry:
        entry = self.get(sha256)
        if entry is None or entry.status != "ready":
            raise AdapterRefused("adapter not ready")
        if entry.visibility != "public" and account != entry.owner and account not in entry.accounts:
            raise AdapterRefused("adapter not yours")
        if (entry.family_id, entry.base_revision) != (family_id, revision):
            raise AdapterRefused("adapter of another base")
        return entry


def _extract(data: bytes, dest: Path) -> None:
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tar:
            tar.extractall(dest, filter="data")
    except (tarfile.TarError, OSError, ValueError) as exc:
        raise AdapterRefused("not a LoRA adapter") from exc


def _adapter_root(dest: Path) -> Path:
    """The folder holding adapter_config.json: the root or its single sub-folder."""
    if (dest / "adapter_config.json").exists():
        return dest
    subs = [p for p in dest.iterdir() if p.is_dir()]
    return subs[0] if len(subs) == 1 else dest


def ingest_upload(registry: AdapterRegistry, *, tar_or_dir_bytes: bytes | Path, account: str, family: Family,
                  base_shapes: Mapping[str, tuple[int, int]], base_repo: str, base_revision: str,
                  visibility: Literal["private", "public"] = "private",
                  source: Literal["trained", "uploaded"] = "uploaded") -> AdapterEntry:
    """Validate and normalise an adapter (a tar's bytes, or a folder), then register it ``validating``.
    A refusal is registered ``refused`` with its reason."""
    def entry_of(sha: str, status: Status, reason: str | None, rank: int = 0, targets: tuple = ()) -> AdapterEntry:
        return AdapterEntry(sha, family.id, base_repo, base_revision, rank, tuple(targets), account, visibility,
                            source, status, reason, float(registry.clock()))

    raw = None if isinstance(tar_or_dir_bytes, Path) else bytes(tar_or_dir_bytes)
    fallback = hashlib.sha256(raw if raw is not None else str(tar_or_dir_bytes).encode()).hexdigest()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            if raw is None:
                root = Path(tar_or_dir_bytes)
            else:
                _extract(raw, Path(tmp))
                root = _adapter_root(Path(tmp))
            valid = validate_adapter(root, family=family, base_shapes=base_shapes)
            tar, sha = normalize_adapter(root, family=family)
    except AdapterRefused as exc:
        return registry.add(None, fallback, entry_of(fallback, "refused", exc.reason))
    except Exception:
        logger.exception("adapter %s could not be read", fallback)
        return registry.add(None, fallback, entry_of(fallback, "refused", "not a LoRA adapter"))
    known = registry.get(sha)
    if known is not None and known.status != "refused":
        if (known.family_id, known.base_revision) != (family.id, base_revision):
            raise AdapterRefused("adapter registered for another base")
        return known if account == known.owner else registry.grant(sha, account)
    return registry.add(tar, sha, entry_of(sha, "validating", None, valid.rank, valid.targets))
