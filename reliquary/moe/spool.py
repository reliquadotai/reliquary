"""A miner's canonical routing bytes per (job_id, index), on disk until revealed or expired.

One file per sequence, named by the sha256 of its key: a JSON line ``[job_id, index]``, then the canonical bytes
zlib-compressed. Past ``ttl_s`` (``spool_ttl_s``: the market's commitment hold plus the reveal deadline) a file is
dropped; past ``max_bytes`` the oldest files go, each one still within its ttl logged.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import zlib
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

DEFAULT_TTL_S = 3600.0

logger = logging.getLogger(__name__)


def spool_ttl_s(audit) -> float:
    """How long a miner keeps a routing (``audit``: the family's ``moe_audit``): the market requests a reveal up
    to ``commitment_ttl_s`` after delivery and waits ``reveal_deadline_s`` for it."""
    return float(audit.commitment_ttl_s + audit.reveal_deadline_s)


def _name(job_id: str, index: int) -> str:
    return hashlib.sha256(f"{job_id}\0{int(index)}".encode()).hexdigest()


class RoutingSpool:
    def __init__(self, path: Path, *, max_bytes: int, ttl_s: float = DEFAULT_TTL_S,
                 now: Callable[[], float] = time.time) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)
        self.ttl_s = float(ttl_s)
        self._now = now
        self._lock = threading.Lock()
        self._files: OrderedDict[str, tuple[int, float]] = OrderedDict()   # name -> (size, written at), oldest first
        self._bytes = 0
        found = []
        for file in self.path.iterdir():
            if file.is_file() and len(file.name) == 64:
                st = file.stat()
                found.append((st.st_mtime, file.name, st.st_size))
            elif file.name.endswith(".tmp"):
                file.unlink(missing_ok=True)
        for written, name, size in sorted(found):
            self._files[name] = (size, written)
            self._bytes += size
        self.prune()

    def put(self, job_id: str, index: int, canonical: bytes) -> None:
        name = _name(job_id, index)
        data = json.dumps([job_id, int(index)]).encode() + b"\n" + zlib.compress(canonical, 6)
        tmp = self.path / f"{name}.tmp"
        tmp.write_bytes(data)
        with self._lock:
            os.replace(tmp, self.path / name)
            old = self._files.pop(name, None)
            if old is not None:
                self._bytes -= old[0]
            self._files[name] = (len(data), self._now())
            self._bytes += len(data)
        self.prune()

    def get(self, job_id: str, index: int) -> bytes | None:
        name = _name(job_id, index)
        with self._lock:
            entry = self._files.get(name)
            if entry is None or self._now() - entry[1] > self.ttl_s:
                return None
        try:
            key, _, body = (self.path / name).read_bytes().partition(b"\n")
            if json.loads(key) != [job_id, int(index)]:
                return None
            return zlib.decompress(body)
        except (OSError, ValueError, zlib.error):
            return None

    def prune(self) -> None:
        """Drop the expired files, then the oldest until the spool fits ``max_bytes``."""
        drop = []
        with self._lock:
            now = self._now()
            while self._files:
                name, (size, written) = next(iter(self._files.items()))
                if now - written <= self.ttl_s and self._bytes <= self.max_bytes:
                    break
                del self._files[name]
                self._bytes -= size
                drop.append((name, now - written <= self.ttl_s))
        for name, unexpired in drop:
            if unexpired:
                logger.warning("routing spool full: %s evicted before its ttl", self._key(name))
            (self.path / name).unlink(missing_ok=True)

    def _key(self, name: str) -> str:
        """``job_id/index`` of a spooled file, read from its first line."""
        try:
            with open(self.path / name, "rb") as handle:
                job_id, index = json.loads(handle.readline())
            return f"{job_id}/{index}"
        except (OSError, ValueError, TypeError):
            return name
