"""The managed loop's status documents in the public bucket: one per order (``rl/<task>/loop.json``) and the loop
runner's own (``rl/lora-loops/status.json``). The loop supervisor (``lora_rl.supervisor``) writes them."""
from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

LOOP_SCHEMA = "reliquary/lora-loop/v1"
# ``{"grader_socket": bool, "sandbox": bool, "running": int, "limit": int, "available": bool, "reason": str | None,
# "key_fingerprint": str | None, "written_at": float}``. ``available`` false: the runner cannot start loops
# (``reason``), managed orders are refused. ``key_fingerprint``: its loop key secret's (``keys.secret_fingerprint``),
# which each managed order's market checks against its own. ``sandbox``: agentic episodes can play (else the admin
# refuses agentic mixes).
RUNNER_STATUS_KEY = "rl/lora-loops/status.json"

LoopState = Literal["starting", "running", "waiting_gateway", "stopping", "done", "gave_up"]
Get = Callable[[str], Awaitable[bytes | None]]
Put = Callable[[str, bytes, str, str], Awaitable[None]]
_HEAD_CACHE = "no-cache"


def loop_key_path(task_id: str) -> str:
    return f"rl/{task_id}/loop.json"


@dataclass
class LoopStatus:
    task_id: str
    state: LoopState
    step: int
    last_checkpoint_at: float | None
    restarts: list[float]          # every restart (observed)
    failures: list[float]          # failed restarts only (counted toward give-up)
    outages: list[tuple[float, float]]
    replayed_tokens: int
    reason: str | None
    written_at: float

    def to_document(self) -> dict:
        return {"schema": LOOP_SCHEMA, "task_id": self.task_id, "state": self.state, "step": self.step,
                "last_checkpoint_at": self.last_checkpoint_at, "restarts": list(self.restarts),
                "failures": list(self.failures), "outages": [[start, end] for start, end in self.outages],
                "replayed_tokens": self.replayed_tokens, "reason": self.reason, "written_at": self.written_at}

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> LoopStatus:
        if document.get("schema") != LOOP_SCHEMA:
            raise ValueError(f"not a {LOOP_SCHEMA} document")
        checkpoint = document.get("last_checkpoint_at")
        return cls(task_id=str(document["task_id"]), state=document["state"], step=int(document["step"]),
                   last_checkpoint_at=None if checkpoint is None else float(checkpoint),
                   restarts=[float(t) for t in document.get("restarts", [])],
                   failures=[float(t) for t in document.get("failures", [])],
                   outages=[(float(start), float(end)) for start, end in document.get("outages", [])],
                   replayed_tokens=int(document.get("replayed_tokens", 0)), reason=document.get("reason"),
                   written_at=float(document["written_at"]))


async def _read_json(get: Get, key: str) -> Any | None:
    body = await get(key)
    return None if body is None else json.loads(body)


async def read_runner_status(get: Get) -> dict | None:
    """The runner's last status (None: never written). ``get``: the public bucket's (``public_bucket_get``)."""
    return await _read_json(get, RUNNER_STATUS_KEY)


async def read_loop_status(get: Get, task_id: str) -> LoopStatus | None:
    document = await _read_json(get, loop_key_path(task_id))
    return None if document is None else LoopStatus.from_document(document)


async def write_loop_status(put: Put, status: LoopStatus) -> None:
    await put(loop_key_path(status.task_id), json.dumps(status.to_document(), sort_keys=True).encode(),
              "application/json", _HEAD_CACHE)


async def write_runner_status(put: Put, *, grader_socket: bool, running: int, limit: int, written_at: float,
                              reason: str | None = None, key_fingerprint: str | None = None,
                              sandbox: bool = False, sandbox_reason: str | None = None) -> None:
    """``reason`` set: the runner cannot run managed orders (``available`` false). ``sandbox``: its loops can play
    agentic episodes (else ``sandbox_reason``: why not)."""
    document = {"grader_socket": bool(grader_socket), "sandbox": bool(sandbox), "sandbox_reason": sandbox_reason,
                "running": int(running),
                "limit": int(limit),
                "available": reason is None, "reason": reason, "key_fingerprint": key_fingerprint,
                "written_at": float(written_at)}
    await put(RUNNER_STATUS_KEY, json.dumps(document, sort_keys=True).encode(), "application/json", _HEAD_CACHE)


def public_bucket_io() -> tuple[Put, Get]:
    """The public bucket's writer and reader (``rl_observations.bucket_io``)."""
    from reliquary.infrastructure.storage import public_checkpoint_bucket, public_checkpoint_client
    from reliquary.validator.rl_observations import bucket_io

    return bucket_io(public_checkpoint_client(), public_checkpoint_bucket())


def public_bucket_get() -> Get:
    """The public bucket's reader."""
    return public_bucket_io()[1]


__all__ = ["LOOP_SCHEMA", "RUNNER_STATUS_KEY", "LoopStatus", "loop_key_path", "public_bucket_get", "public_bucket_io",
           "read_loop_status", "read_runner_status", "write_loop_status", "write_runner_status"]
