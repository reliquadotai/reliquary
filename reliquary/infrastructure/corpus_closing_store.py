"""The closing document of an ended contract task: the debt its contracts could not take from the task's later
submissions, per hotkey, written once when the order control ends the task.

``reliquary/corpus-closings/<task_id>.json``. Not a period archive: it sits under a prefix the weight setters never
list. The object's last-modified time is when the task closed.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from reliquary.shared.task_id import normalise_task_id

CLOSINGS_PREFIX = "reliquary/corpus-closings/"
CLOSING_SCHEMA = "reliquary/corpus-closing/v1"


def closing_key(task_id: str) -> str:
    return f"{CLOSINGS_PREFIX}{normalise_task_id(task_id)}.json"


def _is_missing(exc) -> bool:
    code = str(exc.response.get("Error", {}).get("Code", ""))
    return code in {"NoSuchKey", "404", "NotFound"}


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

    async def read(self, task_id: str) -> tuple[dict, float] | None:
        """The document and its last-modified time (epoch seconds), None when absent."""
        from botocore.exceptions import ClientError

        from reliquary.infrastructure import storage

        async with storage.get_s3_client(**self._client_kwargs) as client:
            try:
                resp = await client.get_object(Bucket=self._bucket(), Key=closing_key(task_id))
            except ClientError as exc:
                if _is_missing(exc):
                    return None
                raise
            body = await storage._read_object_body(resp)
            modified = resp["LastModified"].timestamp()
        return json.loads(body), float(modified)


class DirectoryClosings:
    """The same documents in ``<root>/closings/<task_id>.json``; a file's modification time is its close time."""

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

    async def read(self, task_id: str) -> tuple[dict, float] | None:
        path = self._path(task_id)
        try:
            return json.loads(path.read_text()), path.stat().st_mtime
        except FileNotFoundError:
            return None


__all__ = ["CLOSINGS_PREFIX", "CLOSING_SCHEMA", "DirectoryClosings", "R2ClosingStore", "closing_key"]
