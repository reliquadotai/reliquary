"""Durable HF checkpoint publication, R2 mirror and conditional candidate commit.

A single local transaction retains its snapshot until the R2 manifest commits.
Recovery recognizes only this transaction's immutable HF commit; foreign or
unavailable HEADs freeze publication. HF history is never rewritten.
"""

from __future__ import annotations

from fnmatch import fnmatchcase
import hashlib
import logging
import os
from pathlib import Path

from reliquary.shared.checkpoint_identity import require_immutable_checkpoint_revision
from reliquary.shared.checkpoint_namespace import (
    CheckpointNamespace, active_checkpoint_namespace,
    LEGACY_CANDIDATE_MANIFEST_KEY, LEGACY_CHECKPOINT_PREFIX,
)

logger = logging.getLogger(__name__)
CANDIDATE_MANIFEST_KEY = LEGACY_CANDIDATE_MANIFEST_KEY
R2_CHECKPOINT_PREFIX = LEGACY_CHECKPOINT_PREFIX
PUBLICATION_RECEIPT = "reliquary_publication.json"
PENDING_PUBLICATION = "publication.json"
WEIGHT_PATTERNS = (
    "model.safetensors", "model.safetensors.index.json", "model-*.safetensors",
    "pytorch_model.bin", "pytorch_model.bin.index.json", "pytorch_model-*.bin",
)
# Weight blobs are mirrored AFTER the candidate manifest: the controller stages
# only metadata, so the multi-gigabyte upload stays off the rotation path.
# MIRROR_COMPLETE is written last; any reader that needs the weights from the
# mirror must see it first.
MIRROR_DEFERRED_SUFFIXES = (".safetensors", ".bin")
MIRROR_COMPLETE = "reliquary_mirror_complete.json"
# The deferred mirror and its marker are the new trainer's protocol: used for a
# task-scoped namespace, or when this flag is "1". Otherwise (the legacy
# namespace, the live run) every file is mirrored before the manifest and no
# marker is written or required, exactly as before, so a controller and a
# trainer of either release adopt each other's checkpoints.
MIRROR_MARKER_ENV = "RELIQUARY_CHECKPOINT_MIRROR_MARKER"


class PublicationConflict(RuntimeError):
    """Local or remote state cannot be attributed to this publication."""


def checkpoint_key(revision: str, filename: str, *, namespace: CheckpointNamespace | None = None) -> str:
    revision = require_immutable_checkpoint_revision(revision)
    if (
        not isinstance(filename, str)
        or not filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or Path(filename).name != filename
    ):
        raise ValueError("checkpoint filename must be a single path component")
    namespace = namespace or active_checkpoint_namespace()
    return f"{namespace.checkpoint_prefix}/{revision}/{filename}"


def _multipart_transfer_config():
    from boto3.s3.transfer import TransferConfig

    return TransferConfig(
        multipart_threshold=32 * 1024 * 1024,
        multipart_chunksize=32 * 1024 * 1024,
        max_concurrency=16,
    )


def _verify_weight_file_set(api, repo_id, revision, files) -> None:
    def weights(names):
        return {name for name in names if any(fnmatchcase(name, p) for p in WEIGHT_PATTERNS)}

    if weights(api.list_repo_files(repo_id, revision=revision)) != weights(files):
        raise PublicationConflict("HF publication has an unexpected weight file set")


def _file_identity(path: Path) -> dict:
    if not path.is_file() or path.is_symlink():
        raise PublicationConflict("snapshot requires regular files without symlinks")
    size = path.stat().st_size
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
            blob.update(chunk)
        os.fsync(handle.fileno())
    return {"size": size, "sha256": sha.hexdigest(), "blob_id": blob.hexdigest()}
