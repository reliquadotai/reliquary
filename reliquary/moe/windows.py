"""Per-miner windows of a replayed MoE base, keyed by ``(hotkey, base)`` and spanning jobs.

``GroupWindows``: the routing statistic of a miner's replayed sequences (``cells_over`` of ``cells``). The window
holds the last ``size`` sequences and decides on every add once full: it fails when
``sum(cells_over) / sum(cells) > threshold`` and then starts again empty; a pass keeps it sliding. A sequence added
with an ``allowance`` (``MoeAudit.group_allowance``) counts that many cells in place of ``cells * threshold``; a
window holding one fails when ``sum(cells_over) > sum(allowance)``. With ``min_cells`` the window also needs that
many cells before it decides: it grows past ``size`` sequences until it holds them, and its oldest sequence leaves
only while ``size`` sequences and ``min_cells`` cells remain. With ``early_factor`` a window of ``size`` sequences short
of ``min_cells`` still fails when its cells over exceed ``early_factor`` times what it allows. A sequence
(``ref``) counts once while it is in the window.

``MissWindows``: a miner's reveal requests, missed or not. ``record`` fails when the misses among the last ``size``
requests reach ``limit``; the window then starts again empty.

A failing window queues its strike (``strikes``: hotkey, base, a failure id stable per decision) in the same
transaction that clears it; the market strikes each and then calls ``struck``.

Each class keeps one SQLite file (WAL, one connection, its own lock). Windows span the jobs of one market's state
directory: a market per order keeps them per order, a per-base market shares them across its orders.
"""
from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from pathlib import Path
from typing import NamedTuple

_STRIKES = """
CREATE TABLE IF NOT EXISTS strikes (seq INTEGER PRIMARY KEY AUTOINCREMENT, hotkey TEXT NOT NULL, base TEXT NOT NULL,
    failure_id TEXT NOT NULL UNIQUE, at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS observed (seq INTEGER PRIMARY KEY AUTOINCREMENT, hotkey TEXT NOT NULL,
    base TEXT NOT NULL, failure_id TEXT NOT NULL UNIQUE, at REAL NOT NULL);"""


class Strike(NamedTuple):
    hotkey: str
    base: str
    failure_id: str


def failure_id(kind: str, hotkey: str, base: str, ref: str) -> str:
    """The 64-hex id of one confirmed failure: the same decision gives the same id."""
    return hashlib.sha256(f"moe-strike:{kind}:{base}:{hotkey}:{ref}".encode()).hexdigest()


class _Db:
    def __init__(self, path: str | Path, schema: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(schema + _STRIKES)

    def _queue(self, hotkey: str, base: str, failure: str) -> None:
        """Inside the caller's transaction."""
        self.db.execute("INSERT OR IGNORE INTO strikes(hotkey, base, failure_id, at) VALUES(?,?,?,?)",
                        (hotkey, base, failure, time.time()))

    def queue_strike(self, hotkey: str, base: str, failure: str) -> None:
        with self.lock:
            self._queue(hotkey, base, failure)

    def strikes(self) -> list[Strike]:
        """The queued strikes, oldest first."""
        with self.lock:
            return [Strike(*row) for row in self.db.execute(
                "SELECT hotkey, base, failure_id FROM strikes ORDER BY seq")]

    def struck(self, failure: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM strikes WHERE failure_id=?", (failure,))

    def observe(self, failure: str) -> None:
        """Observe-only mode: move a queued strike to ``observed`` (counted, never struck)."""
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("INSERT OR IGNORE INTO observed(hotkey, base, failure_id, at) "
                            "SELECT hotkey, base, failure_id, at FROM strikes WHERE failure_id=?", (failure,))
            self.db.execute("DELETE FROM strikes WHERE failure_id=?", (failure,))

    def observed(self) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM observed").fetchone()[0]

    def close(self) -> None:
        with self.lock:
            self.db.close()


class GroupWindows(_Db):
    def __init__(self, path: str | Path, *, size: int, threshold: float, min_cells: int = 0,
                 early_factor: float = 0.0) -> None:
        if size < 1 or not 0 <= threshold < 1 or min_cells < 0 or not (early_factor == 0 or early_factor >= 1):
            raise ValueError("size >= 1, 0 <= threshold < 1, min_cells >= 0 and early_factor 0 or >= 1")
        self.size, self.threshold, self.min_cells = int(size), float(threshold), int(min_cells)
        self.early_factor = float(early_factor)
        super().__init__(path, """
            CREATE TABLE IF NOT EXISTS groups (seq INTEGER PRIMARY KEY AUTOINCREMENT, hotkey TEXT NOT NULL,
                base TEXT NOT NULL, ref TEXT NOT NULL, cells_over INTEGER NOT NULL, cells INTEGER NOT NULL,
                UNIQUE (hotkey, base, ref));""")
        with self.lock:
            columns = {row[1] for row in self.db.execute("PRAGMA table_info(groups)")}
            if "allowance" not in columns:
                self.db.execute("ALTER TABLE groups ADD COLUMN allowance REAL")

    def add(self, hotkey: str, base: str, cells_over: int, cells: int, ref: str,
            allowance: float | None = None) -> bool:
        """Add one sequence's statistic; True when it completes a failing window."""
        if not 0 <= cells_over <= cells or cells <= 0:
            raise ValueError("0 <= cells_over <= cells and cells > 0")
        if allowance is not None and not 0 <= allowance:
            raise ValueError("allowance >= 0")
        key = (hotkey, base)
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            added = self.db.execute("INSERT OR IGNORE INTO groups(hotkey, base, ref, cells_over, cells, allowance) "
                                    "VALUES(?,?,?,?,?,?)", (*key, ref, int(cells_over), int(cells),
                                                            None if allowance is None else float(allowance))).rowcount
            if not added:
                return False
            self._trim(key)
            count, over, total, allowed, held = self.db.execute(
                "SELECT COUNT(*), SUM(cells_over), SUM(cells), SUM(COALESCE(allowance, cells * ?)), COUNT(allowance) "
                "FROM groups WHERE hotkey=? AND base=?", (self.threshold, *key)).fetchone()
            factor = 1.0 if total >= self.min_cells else self.early_factor
            if count < self.size or not factor or (
                    over <= factor * allowed if held else over / total <= factor * self.threshold):
                return False
            self.db.execute("DELETE FROM groups WHERE hotkey=? AND base=?", key)
            self.last_failure = (int(over), float(allowed) if held else float(total) * self.threshold)
            self._queue(hotkey, base, failure_id("group", hotkey, base, ref))
            return True

    def _trim(self, key: tuple[str, str]) -> None:
        """Inside the caller's transaction: drop the oldest sequences while ``size`` and ``min_cells`` still hold."""
        if not self.min_cells:
            self.db.execute("DELETE FROM groups WHERE hotkey=? AND base=? AND seq NOT IN (SELECT seq FROM groups "
                            "WHERE hotkey=? AND base=? ORDER BY seq DESC LIMIT ?)", (*key, *key, self.size))
            return
        kept, cells, cut = 0, 0, None
        for seq, n in self.db.execute("SELECT seq, cells FROM groups WHERE hotkey=? AND base=? ORDER BY seq DESC",
                                      key).fetchall():
            if kept >= self.size and cells >= self.min_cells:
                cut = seq
                break
            kept, cells = kept + 1, cells + n
        if cut is not None:
            self.db.execute("DELETE FROM groups WHERE hotkey=? AND base=? AND seq <= ?", (*key, cut))

    def count(self, hotkey: str, base: str) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM groups WHERE hotkey=? AND base=?",
                                   (hotkey, base)).fetchone()[0]


class MissWindows(_Db):
    def __init__(self, path: str | Path, *, size: int = 16, limit: int = 2) -> None:
        if size < 1 or not 1 <= limit <= size:
            raise ValueError("size >= 1 and 1 <= limit <= size")
        self.size, self.limit = int(size), int(limit)
        super().__init__(path, """
            CREATE TABLE IF NOT EXISTS requests (seq INTEGER PRIMARY KEY AUTOINCREMENT, hotkey TEXT NOT NULL,
                base TEXT NOT NULL, missed INTEGER NOT NULL);
            CREATE INDEX IF NOT EXISTS requests_of ON requests(hotkey, base, seq);""")

    def record(self, hotkey: str, base: str, missed: bool, ref: str = "") -> bool:
        """Record one closed request (``ref``: its sequence); True when the misses among the last ``size`` reach
        ``limit``."""
        key = (hotkey, base)
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("INSERT INTO requests(hotkey, base, missed) VALUES(?,?,?)", (*key, int(bool(missed))))
            self.db.execute("DELETE FROM requests WHERE hotkey=? AND base=? AND seq NOT IN (SELECT seq FROM requests "
                            "WHERE hotkey=? AND base=? ORDER BY seq DESC LIMIT ?)", (*key, *key, self.size))
            misses = self.db.execute("SELECT SUM(missed) FROM requests WHERE hotkey=? AND base=?", key).fetchone()[0]
            if misses < self.limit:
                return False
            self.db.execute("DELETE FROM requests WHERE hotkey=? AND base=?", key)
            self._queue(hotkey, base, failure_id("misses", hotkey, base, ref))
            return True

    def count(self, hotkey: str, base: str) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM requests WHERE hotkey=? AND base=?",
                                   (hotkey, base)).fetchone()[0]
