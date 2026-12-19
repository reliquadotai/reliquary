"""The closing document of an ended contract task: the debt its contracts could not take from the task's later
submissions, per hotkey, written once when the order control ends the task.

``reliquary/corpus-closings/<task_id>.json``. Not a period archive: it sits under a prefix the weight setters never
list. The object's last-modified time is when the task closed; the document also carries that time (``closed_at``,
when it was written) for a copy outside the bucket, whose files' times prove nothing.

Readers list the prefix once (``list_closings``) and fetch each listed document (``R2ClosingStore.get``). Any
error is an error: a refusal (403) is never read as "no document".
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from pathlib import Path

from reliquary.shared.task_id import normalise_task_id

CLOSINGS_PREFIX = "reliquary/corpus-closings/"
CLOSING_SCHEMA = "reliquary/corpus-closing/v1"


def closing_key(task_id: str) -> str:
    return f"{CLOSINGS_PREFIX}{normalise_task_id(task_id)}.json"


def task_of_key(key: str) -> str | None:
    """The task a listed key is the closing of; None for any other key under the prefix."""
    if not key.startswith(CLOSINGS_PREFIX) or not key.endswith(".json"):
        return None
    task = key[len(CLOSINGS_PREFIX):-len(".json")]
    try:  # the round trip refuses a nested key and an empty name (it would read back as default.json)
        return task if closing_key(task) == key else None
    except ValueError:
        return None


async def list_closings(**client_kwargs) -> dict[str, float | None]:
    """Every closing document in the bucket, in one paginated listing of the prefix: task id -> the object's
    last-modified time (epoch seconds; None when the listing gives none). Any error raises."""
    from reliquary.infrastructure import storage

    bucket = client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")
    found: dict[str, float | None] = {}
    async with storage.get_s3_client(**client_kwargs) as client:
        paginator = client.get_paginator("list_objects_v2")
        async for page in paginator.paginate(Bucket=bucket, Prefix=CLOSINGS_PREFIX):
            for obj in page.get("Contents", []) or []:
                task = task_of_key(obj["Key"])
                if task is not None:
                    modified = obj.get("LastModified")
                    found[task] = None if modified is None else float(modified.timestamp())
    return found


def _is_precondition(exc) -> bool:
    code = str(exc.response.get("Error", {}).get("Code", ""))
    return code in {"PreconditionFailed", "412"} or exc.response.get("ResponseMetadata", {}).get(
        "HTTPStatusCode") == 412


class R2ClosingStore:
    """Closing documents in the bucket. ``guard`` (as the settler's period archives) refuses a task this process
    does not serve."""

    def __init__(self, guard=None, **client_kwargs) -> None:
        self._guard = guard
        self._client_kwargs = client_kwargs

    def _bucket(self) -> str:
        return self._client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")

    async def write_once(self, task_id: str, document: dict) -> bool:
        """False when an object already exists: it is never overwritten (conditional put)."""
        from botocore.exceptions import ClientError

        from reliquary.infrastructure import storage

        if self._guard is not None:
            self._guard.refuse_unserved(task_id)
        body = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
        async with storage.get_s3_client(**self._client_kwargs) as client:
            try:
                await client.put_object(Bucket=self._bucket(), Key=closing_key(task_id), Body=body,
                                        ContentType="application/json", IfNoneMatch="*")
            except ClientError as exc:
                if _is_precondition(exc):
                    return False
                raise
        return True

    async def get(self, task_id: str, *, client=None):
        """The document of a listed closing, parsed. Any error raises, a missing key (it was listed) and a refusal
        included; a body that is not JSON raises ``ValueError``. ``client``: an open one to read with (None: a fresh
        one)."""
        from reliquary.infrastructure import storage

        async with (contextlib.nullcontext(client) if client is not None
                    else storage.get_s3_client(**self._client_kwargs)) as s3:
            resp = await s3.get_object(Bucket=self._bucket(), Key=closing_key(task_id))
            body = await storage._read_object_body(resp)
        return json.loads(body)


class DirectoryClosings:
    """The same documents in ``<root>/closings/<task_id>.json``. A file's time is never read: a copy keeps the
    close time in the document (``closed_at``)."""

    def __init__(self, root: str | os.PathLike) -> None:
        self._root = Path(root) / "closings"

    def _path(self, task_id: str) -> Path:
        return self._root / f"{normalise_task_id(task_id)}.json"

    async def write_once(self, task_id: str, document: dict) -> bool:
        def write() -> bool:
            self._root.mkdir(parents=True, exist_ok=True)
            try:
                with self._path(task_id).open("x") as handle:
                    json.dump(document, handle, sort_keys=True)
            except FileExistsError:
                return False
            return True

        return await asyncio.to_thread(write)

    def listed(self) -> list[str]:
        """The tasks with a closing file, in one listing of the folder."""
        if not self._root.is_dir():
            return []
        return sorted(path.name[:-len(".json")] for path in self._root.glob("*.json")
                      if path.is_file() and self._path_or_none(path.name[:-len(".json")]) == path)

    def _path_or_none(self, task_id: str) -> Path | None:
        try:
            return self._path(task_id)
        except ValueError:
            return None

    async def get(self, task_id: str):
        """The document, parsed; a body that is not JSON raises ``ValueError``."""
        return json.loads(self._path(task_id).read_text())


__all__ = ["CLOSINGS_PREFIX", "CLOSING_SCHEMA", "DirectoryClosings", "R2ClosingStore", "closing_key", "list_closings",
           "task_of_key"]
