"""The debt documents of a contract task, per hotkey, each written once by the order control: one per exit claim
resolved with a debt (``kind`` "claim", ``doc_id`` the claim id), and one at the task's end with the debt its
contracts could not take from the task's later submissions (``kind`` "end", ``doc_id`` "end").

``reliquary/corpus-closings/<task_id>/<doc_id>.json``. Not period archives: they sit under a prefix the weight
setters never list. An object's last-modified time is when it was written.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path

from reliquary.shared.task_id import normalise_task_id

CLOSINGS_PREFIX = "reliquary/corpus-closings/"
CLOSING_SCHEMA = "reliquary/corpus-closing/v2"
END_DOC_ID = "end"
_DOC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")


def doc_id_of(doc_id: str) -> str:
    """``doc_id`` when it is one safe path segment, else ValueError."""
    if not isinstance(doc_id, str) or not _DOC_ID_RE.match(doc_id):
        raise ValueError(f"unusable closing document id {doc_id!r}")
    return doc_id


def closing_key(task_id: str, doc_id: str) -> str:
    return f"{CLOSINGS_PREFIX}{normalise_task_id(task_id)}/{doc_id_of(doc_id)}.json"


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

    async def write_once(self, task_id: str, doc_id: str, document: dict) -> bool:
        """False when an object already exists: it is never overwritten (conditional put)."""
        from botocore.exceptions import ClientError

        from reliquary.infrastructure import storage

        key = closing_key(task_id, doc_id)
        if self._guard is not None:
            self._guard.refuse_unserved(task_id)
        body = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
        async with storage.get_s3_client(**self._client_kwargs) as client:
            try:
                await client.put_object(Bucket=self._bucket(), Key=key, Body=body,
                                        ContentType="application/json", IfNoneMatch="*")
            except ClientError as exc:
                if _is_precondition(exc):
                    return False
                raise
        return True

    async def read(self, task_id: str, doc_id: str) -> tuple[dict, float] | None:
        """The document and its last-modified time (epoch seconds), None when absent."""
        from botocore.exceptions import ClientError

        from reliquary.infrastructure import storage

        async with storage.get_s3_client(**self._client_kwargs) as client:
            try:
                resp = await client.get_object(Bucket=self._bucket(), Key=closing_key(task_id, doc_id))
            except ClientError as exc:
                if _is_missing(exc):
                    return None
                raise
            body = await storage._read_object_body(resp)
            modified = resp["LastModified"].timestamp()
        return json.loads(body), float(modified)


class DirectoryClosings:
    """The same documents in ``<root>/closings/<task_id>/<doc_id>.json`` (dry runs only). A document's time is
    the seconds in its sidecar ``<doc_id>.json.closed_at`` when present, else the file's modification time."""

    def __init__(self, root: str | os.PathLike) -> None:
        self._root = Path(root) / "closings"

    def _path(self, task_id: str, doc_id: str) -> Path:
        return self._root / normalise_task_id(task_id) / f"{doc_id_of(doc_id)}.json"

    async def write_once(self, task_id: str, doc_id: str, document: dict) -> bool:
        path = self._path(task_id, doc_id)

        def write() -> bool:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with path.open("x") as handle:
                    json.dump(document, handle, sort_keys=True)
            except FileExistsError:
                return False
            return True

        return await asyncio.to_thread(write)

    async def read(self, task_id: str, doc_id: str) -> tuple[dict, float] | None:
        path = self._path(task_id, doc_id)
        try:
            document = json.loads(path.read_text())
            at = path.stat().st_mtime
        except FileNotFoundError:
            return None
        sidecar = path.with_name(path.name + ".closed_at")
        if sidecar.exists():
            at = float(sidecar.read_text().strip())
        return document, float(at)


__all__ = ["CLOSINGS_PREFIX", "CLOSING_SCHEMA", "DirectoryClosings", "END_DOC_ID", "R2ClosingStore", "closing_key",
           "doc_id_of"]
