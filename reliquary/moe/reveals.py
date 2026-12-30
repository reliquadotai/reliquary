"""Routing reveals of a replayed MoE base: requests, the committing miner's reveals, and their deadline.

A request names one delivered sequence and its commitment; it stays ``pending`` until the committing miner reveals
the routing (``revealed`` when it decodes, has the sequence's row count and matches the commitment, else
``failed``) or ``deadline_s`` passes (``missed``; a later reveal changes nothing). The market's own downtime
moves the pending deadlines (``extend``). Each closed request is reported
once to ``on_outcome(hotkey, outcome, sequence_key)`` with outcome ``"revealed" | "missed" | "invalid"``.

Several processes may open the same file (the base market's fronts take the reveals, its core asks for them). One
opened with ``on_outcome`` None reports nothing: what it closes waits in the file, in the same transaction, for the
``report`` of the process that has a callback.

Rows are keyed by ``(base, job_id, idx)`` in one SQLite file (WAL, one connection, its own lock); closed rows are
kept ``retention_s`` after they close (``prune``), or until their owner no longer needs them (``drop``).
"""
from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path

from reliquary.moe.routing import RoutingInvalid, RoutingShape, decode_routing, routing_rows, routing_sha256

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reveals (base TEXT NOT NULL, job_id TEXT NOT NULL, idx INTEGER NOT NULL,
    miner TEXT NOT NULL, routing_sha256 TEXT NOT NULL, rows INTEGER NOT NULL, requested REAL NOT NULL,
    state TEXT NOT NULL, closed REAL, routing BLOB, PRIMARY KEY (base, job_id, idx));
CREATE INDEX IF NOT EXISTS reveals_open ON reveals(base, state, requested);
CREATE INDEX IF NOT EXISTS reveals_closed ON reveals(base, closed) WHERE closed IS NOT NULL;
CREATE TABLE IF NOT EXISTS outcomes (seq INTEGER PRIMARY KEY AUTOINCREMENT, base TEXT NOT NULL,
    job_id TEXT NOT NULL, idx INTEGER NOT NULL, miner TEXT NOT NULL, outcome TEXT NOT NULL);
"""
PRUNE_BATCH = 1                   # closed rows dropped in one transaction: another write waits meanwhile (MB each)
BUSY_S = 30.0                     # how long a write waits for another process's
WAL_KEPT_BYTES = 256 << 20        # the write-ahead file is cut back to this once copied to the database

_OUTCOME = {"revealed": "revealed", "missed": "missed", "failed": "invalid"}


def sequence_key(job_id: str, idx: int) -> str:
    return f"{job_id}/{idx}"


class RevealBook:
    def __init__(self, path: str | Path, *, base: str, shape: RoutingShape, deadline_s: float,
                 now: Callable[[], float] = time.time,
                 on_outcome: Callable[[str, str, str], None] | None = lambda hotkey, outcome, key: None,
                 retention_s: float = 14400.0) -> None:
        self.base, self.shape, self.deadline_s = base, shape, float(deadline_s)
        self.retention_s = float(retention_s)
        self._now, self._on_outcome = now, on_outcome
        self.path, self._closed = Path(path), False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock, self._prune_lock = threading.Lock(), threading.Lock()
        self.db = self._open()
        self.db.executescript(_SCHEMA)
        self._prune_db: sqlite3.Connection | None = None      # ``prune``'s own: the book's reads never wait for it

    def _open(self) -> sqlite3.Connection:
        db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None, timeout=BUSY_S)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA secure_delete=OFF")          # a dropped routing's pages are freed, not written over
        db.execute(f"PRAGMA journal_size_limit={WAL_KEPT_BYTES}")
        return db

    def close(self) -> None:
        with self._prune_lock, self.lock:
            self._closed = True
            self.db.close()
            if self._prune_db is not None:
                self._prune_db.close()

    def request(self, job_id: str, index: int, commitment) -> None:
        """Ask the committing miner for this sequence's routing (``commitment``: ``store.Commitment``). A second
        request of the same sequence changes nothing."""
        rows = routing_rows(commitment.prompt_len, commitment.completion_len)
        with self.lock:
            self.db.execute(
                "INSERT OR IGNORE INTO reveals(base, job_id, idx, miner, routing_sha256, rows, requested, state) "
                "VALUES(?,?,?,?,?,?,?, 'pending')",
                (self.base, job_id, int(index), commitment.miner, commitment.routing_sha256, rows, self._now()))

    def requested_at(self, job_id: str, index: int) -> float | None:
        """When the sequence's reveal was asked (moved by ``extend`` over our downtime), None if never."""
        row = self._row(job_id, index, "requested")
        return None if row is None else float(row[0])

    def open_for(self, miner: str) -> list[tuple[str, int]]:
        """The miner's pending requests still within their deadline, oldest first."""
        with self.lock:
            return [(job_id, int(idx)) for job_id, idx in self.db.execute(
                "SELECT job_id, idx FROM reveals WHERE base=? AND miner=? AND state='pending' AND requested>=? "
                "ORDER BY requested, job_id, idx", (self.base, miner, self._now() - self.deadline_s))]

    def state(self, job_id: str, index: int) -> str | None:
        """``"pending" | "revealed" | "missed" | "failed"``, or None when never requested."""
        row = self._row(job_id, index, "state")
        return None if row is None else row[0]

    def routing(self, job_id: str, index: int) -> bytes | None:
        """The revealed canonical bytes, or None."""
        row = self._row(job_id, index, "routing")
        return None if row is None or row[0] is None else bytes(row[0])

    def reveal(self, miner: str, job_id: str, index: int, text: str) -> str:
        """The outcome of a reveal (transport text). KeyError: never requested; PermissionError: not the
        committing miner. A closed request answers its outcome again and changes nothing."""
        row = self._row(job_id, index, "miner, routing_sha256, rows, requested, state")
        if row is None:
            raise KeyError(sequence_key(job_id, index))
        committer, digest, rows, requested, state = row
        if committer != miner:
            raise PermissionError("not the committing miner")
        if state != "pending":
            return _OUTCOME[state]
        if self._now() > requested + self.deadline_s:
            return self._close(job_id, index, committer, "missed")
        shape = self.shape
        try:
            canonical = decode_routing(text, shape, int(rows), max_bytes=int(rows) * shape.layers * shape.top_k)
        except RoutingInvalid:
            canonical = None
        if canonical is None or routing_sha256(canonical) != digest:
            return self._close(job_id, index, committer, "failed")
        return self._close(job_id, index, committer, "revealed", canonical)

    def extend(self, gap_s: float) -> None:
        """The market was down ``gap_s``: every pending request's deadline moves by it."""
        if gap_s <= 0:
            return
        with self.lock:
            self.db.execute("UPDATE reveals SET requested = requested + ? WHERE base=? AND state='pending'",
                            (float(gap_s), self.base))

    def sweep(self) -> None:
        """What the other processes closed, reported; then requests past their deadline become ``missed``. ``prune``
        drops the closed ones."""
        self.report()
        now = self._now()
        with self.lock:
            late = self.db.execute("SELECT job_id, idx, miner FROM reveals WHERE base=? AND state='pending' "
                                   "AND requested<?", (self.base, now - self.deadline_s)).fetchall()
        for job_id, idx, miner in late:
            self._close(job_id, int(idx), miner, "missed")

    def report(self) -> int:
        """The outcomes left by the processes that report nothing, in the order they closed; how many. Taken from the
        file first: one is never counted twice against its miner."""
        if self._on_outcome is None:
            return 0
        with self.lock:
            if self.db.execute("SELECT 1 FROM outcomes WHERE base=? LIMIT 1", (self.base,)).fetchone() is None:
                return 0
            taken = sorted(self.db.execute("DELETE FROM outcomes WHERE base=? RETURNING seq, miner, outcome, job_id, "
                                           "idx", (self.base,)).fetchall())
        for _, miner, outcome, job_id, idx in taken:
            self._on_outcome(miner, outcome, sequence_key(job_id, idx))
        return len(taken)

    def prune(self, limit: int = PRUNE_BATCH) -> int:
        """At most ``limit`` rows closed ``retention_s`` ago dropped; how many were. A backlog dropped in one
        transaction, 30 GB of routings, held the market for more than a quarter of an hour (2026-12-29)."""
        with self._prune_lock:
            if self._closed:
                return 0
            return self._pruner().execute(
                "DELETE FROM reveals WHERE rowid IN (SELECT rowid FROM reveals WHERE base=? AND closed<? "
                "AND closed IS NOT NULL ORDER BY closed LIMIT ?)",
                (self.base, self._now() - self.retention_s, int(limit))).rowcount

    def closed_before(self, when: float) -> list[tuple[int, str, int]]:
        """The rows closed before ``when``, oldest first, for ``drop``: (row, job_id, idx)."""
        with self._prune_lock:
            if self._closed:
                return []
            return [(int(row), job_id, int(idx)) for row, job_id, idx in self._pruner().execute(
                "SELECT rowid, job_id, idx FROM reveals WHERE base=? AND closed<? AND closed IS NOT NULL "
                "ORDER BY closed", (self.base, float(when)))]

    def drop(self, rows: list[int]) -> int:
        """These closed rows (``closed_before``) dropped in one transaction."""
        with self._prune_lock:
            if self._closed or not rows:
                return 0
            return self._pruner().execute(
                f"DELETE FROM reveals WHERE base=? AND closed IS NOT NULL AND rowid IN ({','.join('?' * len(rows))})",
                (self.base, *rows)).rowcount

    def _pruner(self) -> sqlite3.Connection:
        if self._prune_db is None:
            self._prune_db = self._open()
        return self._prune_db

    def _row(self, job_id: str, index: int, columns: str):
        with self.lock:
            return self.db.execute(f"SELECT {columns} FROM reveals WHERE base=? AND job_id=? AND idx=?",
                                   (self.base, job_id, int(index))).fetchone()

    def _close(self, job_id: str, index: int, miner: str, state: str, routing: bytes | None = None) -> str:
        """Close a pending row; the outcome is reported only by the call that closed it."""
        outcome = _OUTCOME[state]
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                changed = self.db.execute(
                    "UPDATE reveals SET state=?, closed=?, routing=? WHERE base=? AND job_id=? AND idx=? "
                    "AND state='pending'", (state, self._now(), routing, self.base, job_id, int(index))).rowcount
                if not changed:
                    current = self.db.execute("SELECT state FROM reveals WHERE base=? AND job_id=? AND idx=?",
                                              (self.base, job_id, int(index))).fetchone()
                elif self._on_outcome is None:
                    self.db.execute("INSERT INTO outcomes(base, job_id, idx, miner, outcome) VALUES(?,?,?,?,?)",
                                    (self.base, job_id, int(index), miner, outcome))
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
        if not changed:
            return _OUTCOME[current[0]]
        if self._on_outcome is not None:
            self._on_outcome(miner, outcome, sequence_key(job_id, index))
        return outcome
