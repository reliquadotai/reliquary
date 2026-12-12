"""Owner-only, opt-in corpus observations. No customer payload is persisted."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import re
import sqlite3
import threading
import time
from contextlib import closing
from functools import lru_cache

from fastapi import Request
from fastapi.responses import JSONResponse

log = logging.getLogger(__name__)
DAY = 86_400_000
KEY = re.compile(r"[1-9A-HJ-NP-Za-km-z]{47,49}\Z")
JOB = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}\Z")


class LeaseObservations:
    def __init__(self, path):
        self.path = path
        self._next_prune = 0.0
        self._prune_lock = threading.Lock()
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS allocations(
                    job TEXT NOT NULL, hotkey TEXT NOT NULL, lease TEXT NOT NULL,
                    cohort TEXT NOT NULL, granted INTEGER NOT NULL,
                    prompt INTEGER NOT NULL, slot INTEGER NOT NULL,
                    received INTEGER, submission TEXT UNIQUE, PRIMARY KEY(job,hotkey,lease));
                CREATE INDEX IF NOT EXISTS allocation_time ON allocations(granted);
                CREATE INDEX IF NOT EXISTS allocation_slot ON allocations(job,hotkey,prompt,slot);
            """)

    def connect(self):
        return sqlite3.connect(self.path, timeout=0.2)

    def prune(self, now):
        if time.monotonic() < self._next_prune or not self._prune_lock.acquire(blocking=False):
            return
        try:
            with closing(self.connect()) as db, db:
                cursor = db.execute("""DELETE FROM allocations WHERE rowid IN
                    (SELECT rowid FROM allocations WHERE granted<? ORDER BY granted LIMIT 4096)""",
                                    (now - 7 * DAY,))
            self._next_prune = time.monotonic() + (2 if cursor.rowcount == 4096 else 60)
        finally:
            self._prune_lock.release()

    def grants(self, job, hotkey, leases):
        self._grants(job, hotkey, [(l.lease_id, int(l.granted_at * 1000), l.prompt_index, l.slot)
                                   for l in leases])

    def rl_grants(self, job, hotkey, leases):
        self._grants(job, hotkey, [(l.lease_id, int(l.issued_at * 1000), l.prompt_idx, l.checkpoint)
                                   for l in leases])

    def _grants(self, job, hotkey, rows):
        if not rows or not JOB.fullmatch(job) or not KEY.fullmatch(hotkey):
            return
        self.prune(int(time.time() * 1000))
        cohort = hashlib.sha256(f"{job}:{hotkey}:{rows[0][0]}".encode()).hexdigest()
        with closing(self.connect()) as db, db:
            db.executemany("INSERT OR IGNORE INTO allocations VALUES(?,?,?,?,?,?,?,NULL,NULL)",
                           [(job, hotkey, lease, cohort, granted, prompt, slot)
                            for lease, granted, prompt, slot in rows])

    def rl_receipt(self, job, hotkey, lease, at):
        # RL signatures bind the immutable lease ID, even after a prompt was reassigned.
        with closing(self.connect()) as db, db:
            db.execute("""UPDATE allocations SET received=? WHERE job=? AND hotkey=? AND lease=?
                       AND granted<=? AND (received IS NULL OR received>?)""", (at,job,hotkey,lease,at,at))

    def signed_receipt(self, job, hotkey, lease, at, signed_id):
        self.receipt(job, hotkey, lease, at, signed_id())

    def receipt(self, job, hotkey, lease, at, submission):
        # This protocol signs the job and slot, not a lease ID. Do not time an
        # ambiguous re-allocation of the same slot to the same hotkey.
        with closing(self.connect()) as db, db:
            db.execute("""UPDATE OR IGNORE allocations SET received=?, submission=?
                WHERE job=? AND hotkey=? AND lease=? AND granted<=?
                AND (received IS NULL OR received>?) AND NOT EXISTS (
                    SELECT 1 FROM allocations a WHERE a.job=allocations.job
                    AND a.hotkey=allocations.hotkey AND a.prompt=allocations.prompt
                    AND a.slot=allocations.slot AND a.lease!=allocations.lease AND a.granted<=?)""",
                       (at, submission, job, hotkey, lease, at, at, at))

    def snapshot(self, now):
        self.prune(now)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN")
            # Both projections see one database cut. A cohort that received
            # nothing stays in the roster but contributes no latency sample.
            roster = db.execute("""SELECT job,hotkey,MIN(granted),MAX(granted),MIN(received),MAX(received)
                FROM allocations GROUP BY job,hotkey
                HAVING MAX(MAX(granted),COALESCE(MAX(received),0))>=?
                ORDER BY MAX(MAX(granted),COALESCE(MAX(received),0)) DESC,job,hotkey LIMIT 256""",
                                (now - DAY,)).fetchall()
            first = db.execute("""SELECT job,hotkey,cohort,MIN(granted),MIN(received) FROM allocations
                GROUP BY job,hotkey,cohort HAVING MIN(received) BETWEEN ? AND ?
                ORDER BY MIN(received) DESC,cohort LIMIT 512""", (now - DAY, now)).fetchall()
        return {"schema": "reliquary/validator-leases/v1", "observedAt": now,
                "miners": [dict(zip(("taskId", "hotkey", "firstLeaseAt", "lastLeaseAt",
                                     "firstReturnAt", "lastReturnAt"), row)) for row in roster],
                "firstReturns": [dict(zip(("taskId", "hotkey", "cohort", "grantedAt",
                                           "receivedAt"), row)) for row in first]}


@lru_cache(maxsize=1)
def journal(path):
    return LeaseObservations(path)


async def observe(path, operation, *args):
    # Telemetry storage failures never refuse a grant, submission or payout.
    try:
        await asyncio.to_thread(lambda: getattr(journal(path), operation)(*args))
    except Exception as exc:
        log.warning("Lease observation skipped (%s)", type(exc).__name__)


def current_holdings(books):
    rows, remaining = [], 256
    for task, book in books[:512]:
        if not JOB.fullmatch(task):
            continue
        counts = book.observed_holdings()
        pairs = sorted(((h, n) for h, n in counts.items() if KEY.fullmatch(h) and n > 0),
                       key=lambda pair: (-pair[1], pair[0]))
        rows.append({"taskId": task, "minerCount": len(pairs),
                     "miners": [{"hotkey": h, "openLeases": n} for h, n in pairs[:remaining]]})
        remaining = max(0, remaining - len(pairs))
    return rows


def register(app, routes=None):
    url = "/corpus/owner/lease-observations"
    if not os.environ.get("RELIQUARY_OWNER_LEASE_DB") or len(os.environ.get("RELIQUARY_OWNER_LEASE_READ_TOKEN", "")) < 32:
        return
    if any(getattr(route, "path", None) == url for route in app.routes):
        return

    @app.get(url, include_in_schema=False)
    async def export(request: Request):
        path = os.environ.get("RELIQUARY_OWNER_LEASE_DB")
        secret = os.environ.get("RELIQUARY_OWNER_LEASE_READ_TOKEN", "")
        headers = {"Cache-Control": "private, no-store", "X-Robots-Tag": "noindex, nofollow"}
        if not path or len(secret) < 32:
            return JSONResponse({}, status_code=404, headers=headers)
        provided = request.headers.get("Authorization", "")
        if not hmac.compare_digest(provided.encode(), ("Bearer " + secret).encode()):
            return JSONResponse({}, status_code=403, headers=headers)
        try:
            books = []
            if routes is not None:
                for job, router in routes.routers.items():
                    book = getattr(router, "draw_leases", {}).get(job)
                    if book is not None:
                        books.append((job, book))
            if rl := getattr(app.state, "owner_rl_lease_book", None):
                books.append(rl)
            data = await asyncio.to_thread(lambda: journal(path).snapshot(int(time.time() * 1000)))
            data["holdings"] = await asyncio.to_thread(current_holdings, books)
        except (OSError, sqlite3.Error):
            return JSONResponse({}, status_code=503, headers=headers)
        return JSONResponse(data, headers=headers)
