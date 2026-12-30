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
  written by ``flush``: a crash delays a write, never loses or repeats it); a row carrying its own ``doc`` and
  ``submission_id`` (an order sequence's audit verdict) becomes that document, paid, under that id.
* **Unused samples are not paid**: no verdict, no pay (the cookbook drops groups whose rewards are equal; honest
  miners lose those at the customers' drop rate, the price carries it).
* **Strikes**: one refused sample is unpaid, not a strike (stale async samples are refused honestly, ~2 %). A
  hotkey whose verdicts since its last strike are mostly refused (``strike_rate`` of the last ``strike_window``, at
  least ``strike_min``) takes one confirmed failure.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS deliveries (job_id TEXT, idx INTEGER, miner TEXT NOT NULL, tokens INTEGER NOT NULL,
    at REAL NOT NULL, PRIMARY KEY (job_id, idx));
CREATE TABLE IF NOT EXISTS verdicts (job_id TEXT, idx INTEGER, miner TEXT NOT NULL, admitted INTEGER NOT NULL,
    at REAL NOT NULL, PRIMARY KEY (job_id, idx));
CREATE INDEX IF NOT EXISTS verdicts_by_miner ON verdicts (miner, at);
CREATE INDEX IF NOT EXISTS verdicts_by_miner_row ON verdicts (miner);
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


WRITE_CONCURRENCY = 32      # bucket writes of one flush in flight at once (~90 ms each: serial, ~11 a second)


async def bounded_gather(items, write, limit: int = WRITE_CONCURRENCY) -> list:
    """``write(item)`` for each item, at most ``limit`` at once; each result or the exception it raised."""
    items = list(items)
    results: list = [None] * len(items)
    left = iter(range(len(items)))          # shared: a task per slot, not per item (a backlog holds 100,000)

    async def worker() -> None:
        for k in left:
            try:
                results[k] = await write(items[k])
            except Exception as error:  # noqa: BLE001 - the caller's, in its item's place
                results[k] = error

    await asyncio.gather(*(worker() for _ in range(min(limit, len(items)))))
    return results


def raise_first(results: list) -> None:
    for result in results:
        if isinstance(result, BaseException):
            raise result


class TinkerLedger:
    def __init__(self, path: str | Path, config: LedgerConfig = LedgerConfig(), *,
                 clock: Callable[[], float] = time.time) -> None:
        self.config = config
        self.clock = clock
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(_SCHEMA)
        cols = {row[1] for row in self.db.execute("PRAGMA table_info(deliveries)")}
        if "price" not in cols:
            self.db.execute("ALTER TABLE deliveries ADD COLUMN price REAL")     # its lease's price (pricing.py)
        if "units" not in cols:                                                # per-base market: work units, order
            self.db.execute("ALTER TABLE deliveries ADD COLUMN units REAL")
            self.db.execute("ALTER TABLE deliveries ADD COLUMN order_id TEXT NOT NULL DEFAULT ''")
        if "order_id" not in {row[1] for row in self.db.execute("PRAGMA table_info(outbox)")}:
            self.db.execute("ALTER TABLE outbox ADD COLUMN order_id TEXT NOT NULL DEFAULT ''")
        # An order's oldest document is asked for at every status and settle: not a read of the whole outbox.
        self.db.execute("CREATE INDEX IF NOT EXISTS outbox_order ON outbox(order_id, received_at)")
        # Dropped by age at every upkeep, counted by order at every status: not a read of the whole table.
        self.db.execute("CREATE INDEX IF NOT EXISTS deliveries_at ON deliveries(at)")
        self.db.execute("CREATE INDEX IF NOT EXISTS deliveries_order ON deliveries(order_id, at)")
        self.db.execute("CREATE INDEX IF NOT EXISTS verdicts_at ON verdicts(at)")
        self._writing: set[str] = set()                   # documents a flush is writing

    def close(self) -> None:
        self.db.close()

    def deliver(self, job_id: str, miner: str, token_counts: Iterable[int], now: float | None = None, *,
                price: float | None = None, units: Iterable[float] | None = None, order_id: str = "") -> None:
        now = float(self.clock()) if now is None else now
        counts = list(token_counts)
        weights = [None] * len(counts) if units is None else [float(u) for u in units]
        with _Tx(self):
            self.db.executemany("INSERT OR IGNORE INTO deliveries(job_id, idx, miner, tokens, at, price, units, "
                                "order_id) VALUES(?,?,?,?,?,?,?,?)",
                                [(job_id, i, miner, int(n), now, price, w, order_id)
                                 for i, (n, w) in enumerate(zip(counts, weights))])

    def order_of_job(self, job_id: str) -> str | None:
        """The order a delivered job was for (per-base market), while its deliveries are kept."""
        with self.lock:
            row = self.db.execute("SELECT order_id FROM deliveries WHERE job_id=? LIMIT 1", (job_id,)).fetchone()
        return None if row is None or not row[0] else str(row[0])

    def delivered_since(self, order_id: str, since: float) -> int:
        """Sequences delivered for an order since ``since`` (per-base market)."""
        with self.lock:
            row = self.db.execute("SELECT COUNT(*) FROM deliveries WHERE order_id=? AND at>=?",
                                  (order_id, since)).fetchone()
        return int(row[0])

    def has_verdict(self, job_id: str, idx: int) -> bool:
        return self.verdict_of(job_id, idx) is not None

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
               debit: Callable[[str, float], float] | None = None,
               pay_admitted: bool = False, order_id: str | None = None) -> tuple[dict, list[str]]:
        """The gateway's verdicts. Returns the counts and the hotkeys that just earned a strike. ``forfeited``:
        a hotkey whose pay is withheld (banned): its samples are recorded, not paid. ``debit(hotkey, value)``: the
        auction applied (pricing.py): each paid document carries its leases' price (``lease_price``, the highest of
        them: the settler pays a period's tokens at one price) and the debt taken back from its value
        (``lease_debit``), as an auction-priced corpus verdict."""
        now = float(self.clock()) if now is None else now
        counts = {"paid": 0, "unpaid": 0, "refused": 0, "ignored": 0}
        paid: dict[tuple[str, str, float | None], list[tuple[float, float | None]]] = {}
        touched: set[str] = set()
        with _Tx(self):
            for row in rows:
                meta = row.get("meta") if isinstance(row, dict) else None
                try:
                    job_id, idx = str(meta["job_id"]), int(meta["index"])
                except (TypeError, KeyError, ValueError):
                    counts["ignored"] += 1
                    continue
                found = self.db.execute("SELECT miner, tokens, price, units, order_id FROM deliveries "
                                        "WHERE job_id=? AND idx=?", (job_id, idx)).fetchone()
                if found is None or self.db.execute("SELECT 1 FROM verdicts WHERE job_id=? AND idx=?",
                                                    (job_id, idx)).fetchone():
                    counts["ignored"] += 1
                    continue
                miner, tokens, price, units, delivered_for = found
                if order_id is not None and (delivered_for or "") != order_id:
                    counts["ignored"] += 1             # another order's delivery: never this order's verdict
                    continue
                order_of_row = delivered_for
                admitted = bool(row.get("admitted"))
                self.db.execute("INSERT INTO verdicts(job_id, idx, miner, admitted, at) VALUES(?,?,?,?,?)",
                                (job_id, idx, miner, int(admitted), now))
                touched.add(miner)
                if not admitted:
                    counts["refused"] += 1
                elif not (pay_admitted or row.get("paid")) or forfeited(miner):
                    counts["unpaid"] += 1
                elif isinstance(row.get("doc"), dict) and isinstance(row.get("submission_id"), str):
                    # an order's sequence (base market audit): its own verdict document, under its submission id
                    counts["paid"] += 1
                    self._own_doc(row["submission_id"], row["doc"], miner, tokens, price, units, delivered_for,
                                  now, debit)
                else:
                    counts["paid"] += 1
                    # a unit-priced sample (per-base market) is grouped by order and price: paid at its own offer
                    key = (miner, order_of_row or "", price if units is not None else None)
                    paid.setdefault(key, []).append((float(units) if units is not None else int(tokens), price))
            for (miner, doc_order, _), samples in sorted(paid.items(), key=lambda kv: (kv[0][0], kv[0][1],
                                                                                       kv[0][2] or 0.0)):
                sid = hashlib.sha256(f"tinker:{now!r}:{miner}:{uuid.uuid4().hex}".encode()).hexdigest()
                tokens = round(sum(n for n, _ in samples))
                doc = {"hotkey": miner, "passed": True, "token_count": tokens, "samples": len(samples),
                       "received_at": now, "source": "tinker"}
                prices = [p for _, p in samples if p is not None]
                if debit is not None and prices:
                    doc["lease_price"] = max(prices)
                    value = sum(n * (p if p is not None else max(prices)) for n, p in samples)
                    taken = float(debit(miner, value))
                    if taken > 0:
                        doc["lease_debit"] = taken
                self.db.execute("INSERT INTO outbox(submission_id, doc, received_at, order_id) VALUES(?,?,?,?)",
                                (sid, json.dumps(doc, sort_keys=True), now, doc_order))
            struck = [m for m in sorted(touched) if self._strike_due(m, now)]
        return counts, struck

    def _own_doc(self, sid: str, doc: dict, miner: str, tokens: int, price: float | None, units: float | None,
                 order_id: str | None, now: float, debit: Callable[[str, float], float] | None) -> None:
        """One sequence's paid verdict document: its units (or tokens) at its lease's price."""
        amount = float(units) if units is not None else int(tokens)
        doc = {**doc, "hotkey": miner, "passed": True, "samples": 1, "received_at": now,
               "token_count": round(amount), "source": "tinker"}
        if debit is not None and price is not None:
            doc["lease_price"] = price
            taken = float(debit(miner, amount * price))
            if taken > 0:
                doc["lease_debit"] = taken
        self.db.execute("INSERT INTO outbox(submission_id, doc, received_at, order_id) VALUES(?,?,?,?)",
                        (sid, json.dumps(doc, sort_keys=True), now, order_id or ""))

    def delivery(self, job_id: str, idx: int) -> dict | None:
        """A kept delivery: ``{miner, tokens, price, units, order_id}``."""
        with self.lock:
            row = self.db.execute("SELECT miner, tokens, price, units, order_id FROM deliveries WHERE job_id=? "
                                  "AND idx=?", (job_id, int(idx))).fetchone()
        return None if row is None else dict(zip(("miner", "tokens", "price", "units", "order_id"), row))

    def pay_pruned(self, job_id: str, idx: int, delivered: Mapping, *, sid: str, doc: dict,
                   debit: Callable[[str, float], float] | None = None, now: float | None = None) -> bool:
        """A passed sequence whose delivery was pruned before its verdict: paid from the delivery as the caller
        kept it (``delivery``), the document ``intake`` would write. False when a verdict is already recorded."""
        now = float(self.clock()) if now is None else now
        with _Tx(self):
            if self.db.execute("SELECT 1 FROM verdicts WHERE job_id=? AND idx=?", (job_id, int(idx))).fetchone():
                return False
            self.db.execute("INSERT INTO verdicts(job_id, idx, miner, admitted, at) VALUES(?,?,?,?,?)",
                            (job_id, int(idx), delivered["miner"], 1, now))
            self._own_doc(sid, doc, delivered["miner"], int(delivered["tokens"]), delivered.get("price"),
                          delivered.get("units"), delivered.get("order_id"), now, debit)
        return True

    def verdict_of(self, job_id: str, idx: int) -> bool | None:
        """A recorded verdict's ``admitted``, or None."""
        with self.lock:
            row = self.db.execute("SELECT admitted FROM verdicts WHERE job_id=? AND idx=?", (job_id, int(idx))
                                  ).fetchone()
        return None if row is None else bool(row[0])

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

    def unwritten(self, order_id: str | None = None) -> int:
        """Verdict documents not yet in the store (``order_id``: that order's only, on a per-base market)."""
        with self.lock:
            row = (self.db.execute("SELECT COUNT(*) FROM outbox").fetchone() if order_id is None else
                   self.db.execute("SELECT COUNT(*) FROM outbox WHERE order_id=?", (order_id,)).fetchone())
        return int(row[0])

    def oldest_unwritten(self, order_id: str | None = None) -> float | None:
        """When the oldest verdict document not yet in the store was received: what holds a period's close
        (``order_id``: that order's documents only, on a per-base market)."""
        with self.lock:
            row = (self.db.execute("SELECT MIN(received_at) FROM outbox").fetchone() if order_id is None else
                   self.db.execute("SELECT MIN(received_at) FROM outbox WHERE order_id=?", (order_id,)).fetchone())
        return None if row is None or row[0] is None else float(row[0])

    async def flush(self, records, job_id: str, observe: Callable[[str, dict], None] = lambda sid, doc: None, *,
                    job_of: Callable[[str], str] | None = None, only_order: str | None = None,
                    held: Callable[[str], bool] = lambda sid: False, limit: int | None = None) -> int:
        """Write the outbox to the job's record store (create-only: a retried write is a no-op). ``job_of``: an
        order's job id (per-base market), for documents that name an order. ``held``: a document that waits (its
        sequence's record is not in the store yet). At most ``limit`` documents, the oldest first."""
        with self.lock:
            rows = (self.db.execute("SELECT submission_id, order_id FROM outbox ORDER BY received_at")
                    if only_order is None else
                    self.db.execute("SELECT submission_id, order_id FROM outbox WHERE order_id=? "
                                    "ORDER BY received_at", (only_order,))).fetchall()
        pending = list(islice((row for row in rows if not held(row[0]) and row[0] not in self._writing), limit))
        self._writing.update(row[0] for row in pending)
        written: list[str] = []

        def drop() -> None:
            """The documents written leave the outbox, many in one transaction: each one waits for the disk."""
            sids, written[:] = list(written), []
            with _Tx(self):
                self.db.executemany("DELETE FROM outbox WHERE submission_id=?", [(sid,) for sid in sids])

        async def write(row) -> None:
            sid, order_id = row
            with self.lock:
                found = self.db.execute("SELECT doc FROM outbox WHERE submission_id=?", (sid,)).fetchone()
            if found is None:
                return                                        # another flush wrote it
            doc = json.loads(found[0])
            await records.write_verdict(job_of(order_id) if order_id and job_of else job_id, store_id(sid), doc)
            observe(store_id(sid), doc)
            written.append(sid)
            if len(written) >= WRITE_CONCURRENCY:
                drop()

        try:
            results = await bounded_gather(pending, write)
        finally:
            if written:
                drop()
            self._writing.difference_update(row[0] for row in pending)
        raise_first(results)                                  # a failed write stays in the outbox, retried next flush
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
