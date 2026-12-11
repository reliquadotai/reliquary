"""A Tinker market's jobs on disk (``JobBoard(store=...)``): queued and leased jobs, results not read yet, failures
not read yet, and the market's own liveness. A restart reloads them, so the gateway's jobs and the miners' leases
outlive it; the time the market was down is extended onto the leases it found open (``JobBoard.note_alive``).

One SQLite file in the market's state dir, written through on every change (WAL, one connection, its own lock).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from reliquary.tinker_market.jobs import JobResult, SampleJob

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (job_id TEXT PRIMARY KEY, body TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS results (job_id TEXT PRIMARY KEY, miner TEXT NOT NULL, sequences TEXT NOT NULL,
    finished REAL NOT NULL, price REAL);
CREATE TABLE IF NOT EXISTS failed (job_id TEXT PRIMARY KEY, reason TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS alive (id INTEGER PRIMARY KEY CHECK (id = 0), at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS downtime (start REAL NOT NULL, end REAL NOT NULL);
"""


def _job_body(job: "SampleJob") -> str:
    return json.dumps({
        "prompt_tokens": list(job.prompt_tokens), "num_samples": job.num_samples, "max_tokens": job.max_tokens,
        "temperature": job.temperature, "stop": list(job.stop),
        "adapter": None if job.adapter is None else {"sha256": job.adapter.sha256, "url": job.adapter.url,
                                                     "rank": job.adapter.rank},
        "nonce": job.nonce, "leased_by": job.leased_by, "leased_at": job.leased_at,
        "lease_expires": job.lease_expires, "refused_by": sorted(job.refused_by), "attempts": job.attempts,
        "free_expiry": job.free_expiry, "price": job.price, "offer": job.offer}, separators=(",", ":"))


def _job_of(job_id: str, body: str, created: float) -> "SampleJob":
    from reliquary.tinker_market.jobs import Adapter, SampleJob

    d = json.loads(body)
    adapter = d.get("adapter")
    return SampleJob(job_id=job_id, prompt_tokens=tuple(d["prompt_tokens"]), num_samples=int(d["num_samples"]),
                     max_tokens=int(d["max_tokens"]), temperature=float(d["temperature"]), stop=tuple(d["stop"]),
                     adapter=None if adapter is None else Adapter(adapter["sha256"], adapter["url"],
                                                                 int(adapter.get("rank", 32))),
                     nonce=d["nonce"], created=float(created), leased_by=d.get("leased_by"),
                     leased_at=float(d.get("leased_at") or 0.0), lease_expires=float(d.get("lease_expires") or 0.0),
                     refused_by=set(d.get("refused_by") or ()), attempts=int(d.get("attempts") or 0),
                     free_expiry=bool(d.get("free_expiry")), price=d.get("price"), offer=d.get("offer"))


class JobStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(_SCHEMA)
        if "price" not in {row[1] for row in self.db.execute("PRAGMA table_info(results)")}:
            self.db.execute("ALTER TABLE results ADD COLUMN price REAL")

    def close(self) -> None:
        with self.lock:
            self.db.close()

    def load(self) -> tuple[list["SampleJob"], list["JobResult"], dict[str, str]]:
        from reliquary.tinker_market.jobs import JobResult

        with self.lock:
            jobs = [_job_of(*row) for row in self.db.execute(
                "SELECT job_id, body, created FROM jobs ORDER BY created, job_id")]
            results = [JobResult(job_id, miner, json.loads(sequences), float(finished), price)
                       for job_id, miner, sequences, finished, price in self.db.execute(
                           "SELECT job_id, miner, sequences, finished, price FROM results")]
            failed = dict(self.db.execute("SELECT job_id, reason FROM failed"))
        return jobs, results, failed

    def save_jobs(self, jobs) -> None:
        rows = [(job.job_id, _job_body(job), job.created) for job in jobs]
        if rows:
            with self.lock:
                self.db.executemany("INSERT OR REPLACE INTO jobs(job_id, body, created) VALUES(?,?,?)", rows)

    def drop_job(self, job_id: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM jobs WHERE job_id=?", (job_id,))

    def finish(self, job_id: str, *, result: "JobResult | None" = None, failure: str | None = None) -> None:
        """A job leaves the queue with its result or its failure, in one transaction."""
        with self.lock:
            self.db.execute("BEGIN")
            try:
                self.db.execute("DELETE FROM jobs WHERE job_id=?", (job_id,))
                if result is not None:
                    self.db.execute("INSERT OR REPLACE INTO results(job_id, miner, sequences, finished, price) "
                                    "VALUES(?,?,?,?,?)", (job_id, result.miner,
                                                          json.dumps(result.sequences, separators=(",", ":")),
                                                          result.finished, result.price))
                if failure is not None:
                    self.db.execute("INSERT OR REPLACE INTO failed(job_id, reason) VALUES(?,?)", (job_id, failure))
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def drop_result(self, job_id: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM results WHERE job_id=?", (job_id,))
            self.db.execute("DELETE FROM failed WHERE job_id=?", (job_id,))

    def last_alive(self) -> float | None:
        with self.lock:
            row = self.db.execute("SELECT at FROM alive WHERE id=0").fetchone()
        return None if row is None else float(row[0])

    def mark_alive(self, at: float, *, downtime: tuple[float, float] | None = None) -> None:
        with self.lock:
            self.db.execute("BEGIN")
            try:
                self.db.execute("INSERT INTO alive(id, at) VALUES(0, ?) ON CONFLICT(id) DO UPDATE SET at=excluded.at",
                                (at,))
                if downtime is not None:
                    self.db.execute("INSERT INTO downtime(start, end) VALUES(?,?)", downtime)
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def downtimes(self) -> list[tuple[float, float]]:
        with self.lock:
            return [(float(a), float(b)) for a, b in self.db.execute("SELECT start, end FROM downtime ORDER BY start")]
