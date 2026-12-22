"""One explicitly allocated Linux training runtime, with owned cgroup/processes and a durable journal.

This module never provisions hardware or submits weights. Run it only with an operator-owned private config.
An unfinished journal is a reconciliation boundary, never permission to adopt or kill recorded PIDs.
"""
from __future__ import annotations

import math
import os
import re
import stat
import time
from dataclasses import dataclass
from pathlib import Path

from reliquary.shared.strict_json import strict_json_loads

SCHEMA = "reliquary/training-supervisor/v1"
RUNTIME_SCHEMA = "reliquary/training-runtime/v1"
PROCESS_SCOPE = "local-cgroup-v2-v1"
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,62}\Z")
_CREDENTIALS = frozenset({
    "R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET_ID", "R2_ENDPOINT_URL", "R2_REGION",
    "R2_PUBLIC_ENDPOINT", "R2_PUBLIC_ACCESS_KEY_ID", "R2_PUBLIC_SECRET_ACCESS_KEY", "R2_PUBLIC_BUCKET",
    "RELIQUARY_SIGNER_URL", "RELIQUARY_SIGNER_CA", "RELIQUARY_SIGNER_CERT", "RELIQUARY_SIGNER_KEY",
    "RELIQUARY_SIGNER_EXPECTED_HOTKEY", "HF_TOKEN",
})


class ReconciliationRequired(RuntimeError):
    """Ownership or finality is uncertain; new work must remain closed."""


def _private_regular_file(info: os.stat_result) -> bool:
    return stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and info.st_mode & 0o077 == 0


def _private_bytes(path: Path, limit: int = 65536) -> bytes:
    # A FIFO can block on open before fstat gets a chance to reject it.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not _private_regular_file(os.fstat(fd)):
            raise ValueError("operator files must be regular, owned by this user and private")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("operator file exceeds its bound")
        return data
    finally:
        os.close(fd)


@dataclass(frozen=True)
class StoppedProcess:
    role: str
    pid: int
    pgid: int
    start_id: str
    returncode: int
    started_at: float
    stopped_at: float


@dataclass(frozen=True)
class StoppedRuntime:
    task_id: str
    order_sha256: str
    run_id: str
    runtime_id: str
    started_at: float
    stopped_at: float
    trainer_elapsed_ns: int
    latest_checkpoint: int | None
    processes: tuple[StoppedProcess, ...]
    backend: str = "single"
    process_scope: str = PROCESS_SCOPE
    cgroup_id: str = ""
    cgroup_empty_at: float = 0.0


def _checked_snapshot(snapshot, binding: dict, started_at: float, now: float) -> dict | None:
    if snapshot is None:
        return None
    if (not isinstance(snapshot, dict) or snapshot.get("schema") != RUNTIME_SCHEMA
            or any(snapshot.get(key) != value for key, value in binding.items())):
        raise ReconciliationRequired("runtime evidence names another task/order/session")
    at = snapshot.get("observed_at")
    if type(at) not in (int, float) or not math.isfinite(at) or not started_at <= at <= now + 5 or now - at > 10:
        return None
    for field in ("controller_ready", "trainer_ready", "admission_closed", "drained"):
        if type(snapshot.get(field)) is not bool:
            raise ReconciliationRequired("runtime evidence has no strict readiness/drain state")
    checkpoint = snapshot.get("latest_checkpoint")
    if checkpoint is not None and (type(checkpoint) is not int or checkpoint < 0):
        raise ReconciliationRequired("runtime checkpoint identity is invalid")
    fields = ("schema", *binding, "observed_at", "controller_ready", "trainer_ready", "admission_closed",
              "drained", "latest_checkpoint")
    observed = {key: snapshot[key] for key in fields}
    for field in ("drain_requested", "trainer_quiesced"):
        if field in snapshot:
            if type(snapshot[field]) is not bool:
                raise ReconciliationRequired("runtime evidence has no strict stop state")
            observed[field] = snapshot[field]
    return observed


def read_runtime_view(root: str | Path, task_id: str, *, now: float | None = None) -> dict:
    """A bounded public projection; a stale journal never establishes a running runtime."""
    unknown = {"state": "unknown", "managed": False}
    if not isinstance(task_id, str) or not _ID.fullmatch(task_id):
        return unknown
    directory = Path(root) / task_id
    if directory.is_symlink():
        return unknown
    try:
        journal = strict_json_loads(_private_bytes(directory / "journal.json", 1 << 20))
        if (not isinstance(journal, dict) or journal.get("schema") != SCHEMA or journal.get("task_id") != task_id
                or not _HEX.fullmatch(journal.get("order_sha256", ""))):
            return unknown
        binding = {key: journal[key] for key in ("task_id", "order_sha256", "run_id", "runtime_id")}
        observed = _checked_snapshot(journal.get("observation"), binding, journal["started_at"],
                                     time.time() if now is None else now)
        result = {**binding, "state": "unknown", "managed": False, "started_at": journal["started_at"],
                  "updated_at": journal["updated_at"]}
        if observed is not None and journal["state"] in {"running", "draining"}:
            result.update(state=journal["state"], managed=True, observed_at=observed["observed_at"],
                          latest_checkpoint=observed["latest_checkpoint"])
            if journal["state"] == "running" and not (observed["controller_ready"] and observed["trainer_ready"]):
                result.update(state="unknown", managed=False)
        return result
    except (OSError, ValueError, KeyError, TypeError, ReconciliationRequired):
        return unknown
