"""Owner-only, opt-in corpus observations. No customer payload is persisted."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import queue
import re
import sqlite3
import threading
import time
import weakref
from contextlib import closing
from functools import lru_cache

from fastapi import Request
from fastapi.responses import JSONResponse

log = logging.getLogger(__name__)
DAY = 86_400_000
KEY = re.compile(r"[1-9A-HJ-NP-Za-km-z]{47,49}\Z")
JOB = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}\Z")
QUEUE_LIMIT = 50_000          # pending writes; beyond it observations are dropped, never a request slowed
BATCH = 1_000                 # writes per transaction
_journals: weakref.WeakSet = weakref.WeakSet()


class LeaseObservations:
    def __init__(self, path):
        self.path = path
        self._next_prune = 0.0
        self._prune_lock = threading.Lock()
        # Writes leave the request at once: one thread applies them in order, in batches, on its own connection.
        self._pending: queue.Queue = queue.Queue(QUEUE_LIMIT)
        self._dropped = 0
        _journals.add(self)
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
        threading.Thread(target=self._write_loop, name="lease-observations", daemon=True).start()

    def submit(self, operation, *args):
        """Queue a write (``grants``, ``rl_grants``, ``rl_receipt``, ``signed_receipt``); never blocks."""
        try:
            self._pending.put_nowait((operation, args))
        except queue.Full:
            self._dropped += 1
            if self._dropped in (1, 10, 100) or self._dropped % 10_000 == 0:
                log.warning("Lease observations dropped: %d (writer behind)", self._dropped)

    def flush(self):
        """Wait until every queued write is applied."""
        self._pending.join()

    def _write_loop(self):
        db = None
        while True:
            batch = [self._pending.get()]
            while len(batch) < BATCH:
                try:
                    batch.append(self._pending.get_nowait())
                except queue.Empty:
                    break
            try:
                if db is None:
                    db = sqlite3.connect(self.path, timeout=5.0)
                self.prune(int(time.time() * 1000))
                with db:
                    for operation, args in batch:
                        getattr(self, "_" + operation)(db, *args)
            except Exception as exc:
                log.warning("Lease observations skipped: %d (%s)", len(batch), type(exc).__name__)
                if db is not None:
                    db.close()
                db = None
            finally:
                for _ in batch:
                    self._pending.task_done()

    def connect(self):
        return sqlite3.connect(self.path, timeout=5.0)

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
        self.submit("grants", job, hotkey, [(x.lease_id, int(x.granted_at * 1000), x.prompt_index, x.slot)
                                            for x in leases])

    def rl_grants(self, job, hotkey, leases):
        self.submit("grants", job, hotkey, [(x.lease_id, int(x.issued_at * 1000), x.prompt_idx, x.checkpoint)
                                            for x in leases])

    def rl_receipt(self, job, hotkey, lease, at):
        self.submit("rl_receipt", job, hotkey, lease, at)

    def signed_receipt(self, job, hotkey, lease, at, signed_id):
        self.submit("receipt", job, hotkey, lease, at, signed_id)

    def _grants(self, db, job, hotkey, rows):
        if not rows or not JOB.fullmatch(job) or not KEY.fullmatch(hotkey):
            return
        # A grant answer may resend leases the hotkey already holds: those keep their group, only the new leases
        # form one (timed from their own grant).
        ids = [row[0] for row in rows]
        known = {lease for (lease,) in db.execute(
            f"SELECT lease FROM allocations WHERE job=? AND hotkey=? AND lease IN ({','.join('?' * len(ids))})",
            (job, hotkey, *ids))}
        rows = [row for row in rows if row[0] not in known]
        if not rows:
            return
        cohort = hashlib.sha256(f"{job}:{hotkey}:{rows[0][0]}".encode()).hexdigest()
        db.executemany("INSERT OR IGNORE INTO allocations VALUES(?,?,?,?,?,?,?,NULL,NULL)",
                       [(job, hotkey, lease, cohort, granted, prompt, slot)
                        for lease, granted, prompt, slot in rows])

    def _rl_receipt(self, db, job, hotkey, lease, at):
        # RL signatures bind the immutable lease ID, even after a prompt was reassigned.
        db.execute("""UPDATE allocations SET received=? WHERE job=? AND hotkey=? AND lease=?
                   AND granted<=? AND (received IS NULL OR received>?)""", (at, job, hotkey, lease, at, at))

    def _receipt(self, db, job, hotkey, lease, at, submission):
        # This protocol signs the job and slot, not a lease ID. Do not time an
        # ambiguous re-allocation of the same slot to the same hotkey.
        if callable(submission):
            submission = submission()
        db.execute("""UPDATE OR IGNORE allocations SET received=?, submission=?
            WHERE job=? AND hotkey=? AND lease=? AND granted<=?
            AND (received IS NULL OR received>?) AND NOT EXISTS (
                SELECT 1 FROM allocations a WHERE a.job=allocations.job
                AND a.hotkey=allocations.hotkey AND a.prompt=allocations.prompt
                AND a.slot=allocations.slot AND a.lease!=allocations.lease AND a.granted<=?)""",
                   (at, submission, job, hotkey, lease, at, at, at))

    def receipt(self, job, hotkey, lease, at, submission):
        self.submit("receipt", job, hotkey, lease, at, submission)

    def snapshot(self, now, *, markets=None, books=()):
        for pending in list(_journals):      # every writer on this process, not only this one's
            pending.flush()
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
            if markets is not None:
                # Count distinct recorded leases, including resubmitted batches only once.
                grants = dict(db.execute("""SELECT job,COUNT(*) FROM allocations
                    WHERE granted BETWEEN ? AND ? GROUP BY job ORDER BY COUNT(*) DESC,job LIMIT 512""",
                                         (now - DAY, now)))
        data = {"schema": "reliquary/validator-leases/v1", "observedAt": now,
                "miners": [dict(zip(("taskId", "hotkey", "firstLeaseAt", "lastLeaseAt",
                                     "firstReturnAt", "lastReturnAt"), row)) for row in roster],
                "firstReturns": [dict(zip(("taskId", "hotkey", "cohort", "grantedAt",
                                           "receivedAt"), row)) for row in first]}
        if markets is not None:
            from reliquary.corpus.token_auction import TokenAuction

            activity = []
            by_job = dict(books)
            for job, auction in markets:
                read = getattr(auction, "observed_market", None)
                try:
                    metrics = read() if read is not None else {}
                    book = by_job.get(job)
                    if book is not None and hasattr(book, "observed_slots"):
                        convert = auction.params.alpha_of if type(auction) is TokenAuction else None
                        metrics.update(book.observed_slots(alpha_of=convert))
                except Exception as exc:
                    log.warning("Market observation skipped (%s)", type(exc).__name__)
                    metrics = {}
                if job in grants:
                    metrics["grants24h"] = grants[job]
                if metrics:
                    activity.append({"taskId": job, **metrics})
            data["marketActivity"] = activity
        return data


@lru_cache(maxsize=1)
def journal(path):
    return LeaseObservations(path)


async def observe(path, operation, *args):
    # Queued, never awaited on disk: telemetry never slows or refuses a grant, submission or payout.
    try:
        getattr(journal(path), operation)(*args)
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
            # Older consumers validate a strict v1 payload. Negotiate the additive projection.
            markets = None
            if request.headers.get("X-Owner-Lease-Metrics") == "1" and routes is not None:
                markets = [(job, getattr(router, "auction", None)) for job, router in routes.routers.items()
                           if JOB.fullmatch(job)][:64]
            data = await asyncio.to_thread(lambda: journal(path).snapshot(
                int(time.time() * 1000), markets=markets, books=books))
            data["holdings"] = await asyncio.to_thread(current_holdings, books)
        except (OSError, sqlite3.Error):
            return JSONResponse({}, status_code=503, headers=headers)
        return JSONResponse(data, headers=headers)
