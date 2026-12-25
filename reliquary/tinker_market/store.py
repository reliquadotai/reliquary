"""A Tinker market's jobs on disk (``JobBoard(store=...)``): queued and leased jobs, results not read yet, failures
not read yet, and the market's own liveness. A restart reloads them, so the gateway's jobs and the miners' leases
outlive it; the time the market was down is extended onto the leases it found open (``JobBoard.note_alive``).
A replay base's routing commitments (``commitments``) outlive the result's read until ``prune_commitments``.

One SQLite file in the market's state dir, written through on every change (WAL, one connection, its own lock).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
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
CREATE TABLE IF NOT EXISTS commitments (job_id TEXT NOT NULL, idx INTEGER NOT NULL, miner TEXT NOT NULL,
    routing_sha256 TEXT NOT NULL, prompt_len INTEGER NOT NULL, completion_len INTEGER NOT NULL, at REAL NOT NULL,
    PRIMARY KEY (job_id, idx));
CREATE INDEX IF NOT EXISTS commitments_at ON commitments(at);
"""


@dataclass(frozen=True)
class Commitment:
    """A delivered sequence's routing commitment on a replay base."""
    miner: str
    routing_sha256: str
    prompt_len: int
    completion_len: int
    at: float


def _job_body(job: "SampleJob") -> str:
    return json.dumps({
        "prompt_tokens": list(job.prompt_tokens), "num_samples": job.num_samples, "max_tokens": job.max_tokens,
        "temperature": job.temperature, "stop": list(job.stop),
        "adapter": None if job.adapter is None else {"sha256": job.adapter.sha256, "url": job.adapter.url,
                                                     "rank": job.adapter.rank},
        "nonce": job.nonce, "leased_by": job.leased_by, "leased_at": job.leased_at,
        "lease_expires": job.lease_expires, "refused_by": sorted(job.refused_by), "attempts": job.attempts,
        "let_go": job.let_go, "free_expiry": job.free_expiry, "price": job.price, "offer": job.offer,
        "routing_mode": job.routing_mode, "order_id": job.order_id, "job_class": job.job_class,
        "episode_id": job.episode_id, "turn": job.turn, "prev_miner": job.prev_miner,
        "prev_context_len": job.prev_context_len, "units": job.units,
        "draw": job.draw, "draw_offset": job.draw_offset,
        "rollout_start": job.rollout_start, **({"images": list(job.images)} if job.images else {})},
        separators=(",", ":"))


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
                     let_go=list(d.get("let_go") or ()),
                     free_expiry=bool(d.get("free_expiry")), price=d.get("price"), offer=d.get("offer"),
                     routing_mode=d.get("routing_mode"), order_id=d.get("order_id") or "",
                     job_class=d.get("job_class") or "pressed", episode_id=d.get("episode_id") or "",
                     turn=int(d.get("turn") or 0), prev_miner=d.get("prev_miner"),
                     prev_context_len=int(d.get("prev_context_len") or 0), units=float(d.get("units") or 0.0),
                     draw=d.get("draw"), draw_offset=int(d.get("draw_offset") or 0),
                     rollout_start=int(d.get("rollout_start") or 0), images=tuple(d.get("images") or ()))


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

    def finish(self, job_id: str, *, result: "JobResult | None" = None, failure: str | None = None,
               commitments=()) -> None:
        """A job leaves the queue with its result or its failure, in one transaction. ``commitments``: the result's
        ``(idx, routing_sha256, prompt_len, completion_len)`` on a replay base."""
        with self.lock:
            self.db.execute("BEGIN")
            try:
                self.db.execute("DELETE FROM jobs WHERE job_id=?", (job_id,))
                if result is not None:
                    self.db.execute("INSERT OR REPLACE INTO results(job_id, miner, sequences, finished, price) "
                                    "VALUES(?,?,?,?,?)", (job_id, result.miner,
                                                          json.dumps(result.sequences, separators=(",", ":")),
                                                          result.finished, result.price))
                if result is not None and commitments:
                    self.db.executemany(
                        "INSERT OR REPLACE INTO commitments(job_id, idx, miner, routing_sha256, prompt_len, "
                        "completion_len, at) VALUES(?,?,?,?,?,?,?)",
                        [(job_id, idx, result.miner, digest, prompt_len, completion_len, result.finished)
                         for idx, digest, prompt_len, completion_len in commitments])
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

    def commitment(self, job_id: str, idx: int) -> Commitment | None:
        with self.lock:
            row = self.db.execute("SELECT miner, routing_sha256, prompt_len, completion_len, at FROM commitments "
                                  "WHERE job_id=? AND idx=?", (job_id, idx)).fetchone()
        return None if row is None else Commitment(row[0], row[1], int(row[2]), int(row[3]), float(row[4]))

    def prune_commitments(self, before: float) -> None:
        with self.lock:
            self.db.execute("DELETE FROM commitments WHERE at < ?", (before,))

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
