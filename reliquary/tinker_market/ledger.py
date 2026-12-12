"""What a ``tinker:<base>`` market adds to the corpus pay path: who delivered which sample, and its verdicts.

Pay, bans and settlement are the corpus job's (the same as an order's generation task):

* the verdict documents go to the job's record store (``records.write_verdict``: ``hotkey``, ``passed``,
  ``token_count``, ``received_at``), and ``CorpusPeriodSettler`` pays each closed period from them (min(cap, max
  price x verified tokens), split by tokens) into the period archive the weight setter reads;
* a strike is ``audit_policy.after_confirmed_failure`` on the job's ``MinerStates``: suspect, then banned after
  ``ban_after_failures``, with the unpaid work received up to it forfeited; admission is ``ban_check``.

What only this market knows, kept here in a local SQLite file:

* **Deliveries** (``deliver``): who submitted each sequence of a job and its token count. A verdict names a sample
  (``meta.job_id``, ``meta.index``) and is credited to the miner that delivered it, never to the one it names.
* **Verdicts** (``intake``): the gateway's training-forward verdict per sample. The first verdict of a sample counts
  (trained several times, paid once). Paid samples become one verdict document per miner and intake (an outbox,
  written by ``flush``: a crash delays a write, never loses or repeats it).
* **Unused samples are not paid**: no verdict, no pay (the cookbook drops groups whose rewards are equal; honest
  miners lose those at the customers' drop rate, the price carries it).
* **Strikes**: one refused sample is unpaid, not a strike (stale async samples are refused honestly, ~2 %). A
  hotkey whose verdicts since its last strike are mostly refused (``strike_rate`` of the last ``strike_window``, at
  least ``strike_min``) takes one confirmed failure.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS deliveries (job_id TEXT, idx INTEGER, miner TEXT NOT NULL, tokens INTEGER NOT NULL,
    at REAL NOT NULL, PRIMARY KEY (job_id, idx));
CREATE TABLE IF NOT EXISTS verdicts (job_id TEXT, idx INTEGER, miner TEXT NOT NULL, admitted INTEGER NOT NULL,
    at REAL NOT NULL, PRIMARY KEY (job_id, idx));
CREATE INDEX IF NOT EXISTS verdicts_by_miner ON verdicts (miner, at);
CREATE TABLE IF NOT EXISTS strikes (miner TEXT PRIMARY KEY, after_row INTEGER NOT NULL, at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS outbox (submission_id TEXT PRIMARY KEY, doc TEXT NOT NULL, received_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS stop (id INTEGER PRIMARY KEY CHECK (id = 0), at REAL NOT NULL, reason TEXT NOT NULL);
"""


@dataclass(frozen=True)
class LedgerConfig:
    strike_window: int = 50
    strike_min: int = 20
    strike_rate: float = 0.5
    delivery_ttl_s: float = 4 * 3600.0     # past the gateway's sample TTL: a later verdict finds nothing


class TinkerLedger:
    def __init__(self, path: str | Path, config: LedgerConfig = LedgerConfig(), *,
                 clock: Callable[[], float] = time.time) -> None:
        self.config = config
        self.clock = clock
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(_SCHEMA)
        if "price" not in {row[1] for row in self.db.execute("PRAGMA table_info(deliveries)")}:
            self.db.execute("ALTER TABLE deliveries ADD COLUMN price REAL")     # its lease's price (pricing.py)

    def close(self) -> None:
        self.db.close()

    def deliver(self, job_id: str, miner: str, token_counts: Iterable[int], now: float | None = None, *,
                price: float | None = None) -> None:
        now = float(self.clock()) if now is None else now
        with _Tx(self):
            self.db.executemany("INSERT OR IGNORE INTO deliveries(job_id, idx, miner, tokens, at, price) "
                                "VALUES(?,?,?,?,?,?)",
                                [(job_id, i, miner, int(n), now, price) for i, n in enumerate(token_counts)])

    def miners_of(self, rows: Iterable[dict]) -> set[str]:
        """The miners that delivered the samples these verdicts name."""
        out = set()
        with self.lock:
            for row in rows:
                meta = row.get("meta") if isinstance(row, dict) else None
                try:
                    found = self.db.execute("SELECT miner FROM deliveries WHERE job_id=? AND idx=?",
                                            (str(meta["job_id"]), int(meta["index"]))).fetchone()
                except (TypeError, KeyError, ValueError):
                    continue
                if found is not None:
                    out.add(found[0])
        return out

    def intake(self, rows: Iterable[dict], *, forfeited: Callable[[str], bool] = lambda miner: False,
               now: float | None = None,
               debit: Callable[[str, float], float] | None = None) -> tuple[dict, list[str]]:
        """The gateway's verdicts. Returns the counts and the hotkeys that just earned a strike. ``forfeited``:
        a hotkey whose pay is withheld (banned): its samples are recorded, not paid. ``debit(hotkey, value)``: the
        auction applied (pricing.py): each paid document carries its leases' price (``lease_price``, the highest of
        them: the settler pays a period's tokens at one price) and the debt taken back from its value
        (``lease_debit``), as an auction-priced corpus verdict."""
        now = float(self.clock()) if now is None else now
        counts = {"paid": 0, "unpaid": 0, "refused": 0, "ignored": 0}
        paid: dict[str, list[tuple[int, float | None]]] = {}
        touched: set[str] = set()
        with _Tx(self):
            for row in rows:
                meta = row.get("meta") if isinstance(row, dict) else None
                try:
                    job_id, idx = str(meta["job_id"]), int(meta["index"])
                except (TypeError, KeyError, ValueError):
                    counts["ignored"] += 1
                    continue
                found = self.db.execute("SELECT miner, tokens, price FROM deliveries WHERE job_id=? AND idx=?",
                                        (job_id, idx)).fetchone()
                if found is None or self.db.execute("SELECT 1 FROM verdicts WHERE job_id=? AND idx=?",
                                                    (job_id, idx)).fetchone():
                    counts["ignored"] += 1
                    continue
                miner, tokens, price = found
                admitted = bool(row.get("admitted"))
                self.db.execute("INSERT INTO verdicts(job_id, idx, miner, admitted, at) VALUES(?,?,?,?,?)",
                                (job_id, idx, miner, int(admitted), now))
                touched.add(miner)
                if not admitted:
                    counts["refused"] += 1
                elif not row.get("paid") or forfeited(miner):
                    counts["unpaid"] += 1
                else:
                    counts["paid"] += 1
                    paid.setdefault(miner, []).append((int(tokens), price))
            for miner, samples in sorted(paid.items()):
                sid = hashlib.sha256(f"tinker:{now!r}:{miner}:{uuid.uuid4().hex}".encode()).hexdigest()
                tokens = sum(n for n, _ in samples)
                doc = {"hotkey": miner, "passed": True, "token_count": tokens, "samples": len(samples),
                       "received_at": now, "source": "tinker"}
                prices = [p for _, p in samples if p is not None]
                if debit is not None and prices:
                    doc["lease_price"] = max(prices)
                    value = sum(n * (p if p is not None else max(prices)) for n, p in samples)
                    taken = float(debit(miner, value))
                    if taken > 0:
                        doc["lease_debit"] = taken
                self.db.execute("INSERT INTO outbox(submission_id, doc, received_at) VALUES(?,?,?)",
                                (sid, json.dumps(doc, sort_keys=True), now))
            struck = [m for m in sorted(touched) if self._strike_due(m, now)]
        return counts, struck

    def _strike_due(self, miner: str, now: float) -> bool:
        c = self.config
        row = self.db.execute("SELECT after_row FROM strikes WHERE miner=?", (miner,)).fetchone()
        recent = self.db.execute("SELECT rowid, admitted FROM verdicts WHERE miner=? AND rowid>? "
                                 "ORDER BY rowid DESC LIMIT ?", (miner, -1 if row is None else row[0],
                                                                 c.strike_window)).fetchall()
        if len(recent) < c.strike_min or sum(1 for _, a in recent if not a) / len(recent) <= c.strike_rate:
            return False
        self.db.execute("INSERT INTO strikes(miner, after_row, at) VALUES(?,?,?) ON CONFLICT(miner) "
                        "DO UPDATE SET after_row=excluded.after_row, at=excluded.at", (miner, recent[0][0], now))
        return True

    def stopped_at(self) -> float | None:
        """When the order stopped for good (retired, deadline, token limit), once recorded; None while it runs."""
        with self.lock:
            row = self.db.execute("SELECT at FROM stop WHERE id=0").fetchone()
        return None if row is None else float(row[0])

    def stop_reason(self) -> str | None:
        with self.lock:
            row = self.db.execute("SELECT reason FROM stop WHERE id=0").fetchone()
        return None if row is None else str(row[0])

    def record_stop(self, reason: str, now: float | None = None) -> float:
        now = float(self.clock()) if now is None else now
        with _Tx(self):
            self.db.execute("INSERT OR IGNORE INTO stop(id, at, reason) VALUES(0, ?, ?)", (now, reason))
        return self.stopped_at()

    def unwritten(self) -> int:
        with self.lock:
            return int(self.db.execute("SELECT COUNT(*) FROM outbox").fetchone()[0])

    def oldest_unwritten(self) -> float | None:
        """When the oldest verdict document not yet in the store was received: what holds a period's close."""
        with self.lock:
            row = self.db.execute("SELECT MIN(received_at) FROM outbox").fetchone()
        return None if row is None or row[0] is None else float(row[0])

    async def flush(self, records, job_id: str, observe: Callable[[str, dict], None] = lambda sid, doc: None) -> int:
        """Write the outbox to the job's record store (create-only: a retried write is a no-op)."""
        with self.lock:
            pending = self.db.execute("SELECT submission_id, doc FROM outbox ORDER BY received_at").fetchall()
        for sid, raw in pending:
            doc = json.loads(raw)
            await records.write_verdict(job_id, store_id(sid), doc)
            observe(store_id(sid), doc)
            with _Tx(self):
                self.db.execute("DELETE FROM outbox WHERE submission_id=?", (sid,))
        return len(pending)

    def prune(self, now: float | None = None) -> None:
        now = float(self.clock()) if now is None else now
        with _Tx(self):
            self.db.execute("DELETE FROM deliveries WHERE at<?", (now - self.config.delivery_ttl_s,))
            self.db.execute("DELETE FROM verdicts WHERE at<?", (now - 7 * 86_400.0,))


def store_id(sid: str) -> str:
    """The record store's id of an outbox document: 64 hex (``corpus_record_store``). An outbox written before
    2026-12-12 holds ``tinker-<ms>-<hex>`` ids: hashed, so a retried write of one keeps one id."""
    if len(sid) == 64 and all(c in "0123456789abcdef" for c in sid):
        return sid
    return hashlib.sha256(sid.encode()).hexdigest()


class _Tx:
    def __init__(self, ledger: TinkerLedger) -> None:
        self.ledger = ledger

    def __enter__(self):
        self.ledger.lock.acquire()
        self.ledger.db.execute("BEGIN IMMEDIATE")
        return self

    def __exit__(self, kind, value, tb):
        try:
            self.ledger.db.execute("ROLLBACK" if kind is not None else "COMMIT")
        finally:
            self.ledger.lock.release()
        return False
