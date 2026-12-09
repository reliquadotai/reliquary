"""The pay ledger of a ``tinker:<base>`` market: verified tokens per miner, settled per 72-min period.

* **Deliveries** (``deliver``): the market records who submitted each sequence of a job and how many tokens. It is
  the only source of the miner and the token count: a verdict names a sample (``meta.job_id``, ``meta.index``) and
  is credited to the miner that delivered it, never to the one the verdict names.
* **Verdicts** (``intake``, from the gateway's ``POST /tinker/verdicts``): the training forward's verdict on a
  sample. The first verdict of a sample counts (a sample trained several times is paid once). ``paid`` (admitted,
  every gap within the pay gap) accrues the delivered tokens at ``max_price`` (pool share per token).
* **Unused samples are not paid**: a sample the customer never trains on (a group with equal rewards, a discarded
  batch) has no verdict. Honest miners lose those at the customers' drop rate whatever they do; the market price
  carries it.
* **Bans** (same spirit as the hosted lease bans): a refused verdict is unpaid; a hotkey whose recent verdicts are
  mostly refused (``ban_rate`` of the last ``ban_window``, at least ``ban_min``) is banned for ``ban_s`` and its
  unsettled accruals are forfeited. Honest refusals (stale samples on the floor) stay far below the rate.
* **Settlement** (``settle``, ``publish``): each closed period's accruals, scaled down to the task's ``cap`` if they
  exceed it, become one period archive (``rewards_by_hotkey``, ``cap``): what the weight setter reads, through the
  same store as the corpus and RL ledgers.
"""
from __future__ import annotations

import json
import logging
import math
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from reliquary.validator import corpus_periods as cp

logger = logging.getLogger(__name__)

TINKER_PERIOD_ARCHIVE_SCHEMA = "reliquary/tinker-period/v1"
ACCRUED, SETTLED, FORFEITED = "accrued", "settled", "forfeited"
_UNATTEMPTED, _ATTEMPTED, _PUBLISHED = -1, 0, 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS deliveries (job_id TEXT, idx INTEGER, miner TEXT NOT NULL, tokens INTEGER NOT NULL,
    at REAL NOT NULL, PRIMARY KEY (job_id, idx));
CREATE TABLE IF NOT EXISTS verdicts (job_id TEXT, idx INTEGER, miner TEXT NOT NULL, admitted INTEGER NOT NULL,
    paid INTEGER NOT NULL, at REAL NOT NULL, PRIMARY KEY (job_id, idx));
CREATE INDEX IF NOT EXISTS verdicts_by_miner ON verdicts (miner, at);
CREATE TABLE IF NOT EXISTS accruals (seq INTEGER PRIMARY KEY AUTOINCREMENT, hotkey TEXT NOT NULL,
    period INTEGER NOT NULL, tokens INTEGER NOT NULL, amount REAL NOT NULL, status TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS bans (hotkey TEXT PRIMARY KEY, until REAL NOT NULL, reason TEXT);
CREATE TABLE IF NOT EXISTS periods (work_period INTEGER PRIMARY KEY, entry_period INTEGER NOT NULL,
    doc TEXT NOT NULL, published INTEGER NOT NULL);
"""


@dataclass(frozen=True)
class LedgerConfig:
    task_id: str
    cap: float                       # pool share per period
    max_price: float                 # pool share per verified token
    ban_window: int = 50
    ban_min: int = 20
    ban_rate: float = 0.5
    ban_s: float = 86_400.0
    delivery_ttl_s: float = 4 * 3600.0   # past the gateway's sample TTL: a later verdict finds nothing
    slack_s: float = 120.0
    genesis: float = cp.PERIOD_EPOCH


class TinkerLedger:
    def __init__(self, path: str | Path, config: LedgerConfig, *, clock: Callable[[], float] = time.time) -> None:
        self.config = config
        self.clock = clock
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(_SCHEMA)

    def close(self) -> None:
        self.db.close()

    def _tx(self):
        return _Transaction(self)

    # ---- intake ---------------------------------------------------------------------------------------------
    def deliver(self, job_id: str, miner: str, token_counts: Iterable[int], now: float | None = None) -> None:
        now = float(self.clock()) if now is None else now
        with self._tx():
            self.db.executemany("INSERT OR IGNORE INTO deliveries(job_id, idx, miner, tokens, at) VALUES(?,?,?,?,?)",
                                [(job_id, i, miner, int(n), now) for i, n in enumerate(token_counts)])

    def intake(self, rows: Iterable[dict], now: float | None = None) -> dict:
        """The gateway's verdicts; returns how many were credited, refused, ignored (unknown or seen)."""
        now = float(self.clock()) if now is None else now
        period = cp.period_of(now, self.config.genesis)
        counts = {"paid": 0, "unpaid": 0, "refused": 0, "ignored": 0}
        touched: set[str] = set()
        with self._tx():
            for row in rows:
                meta = row.get("meta") if isinstance(row, dict) else None
                try:
                    job_id, idx = str(meta["job_id"]), int(meta["index"])
                except (TypeError, KeyError, ValueError):
                    counts["ignored"] += 1
                    continue
                found = self.db.execute("SELECT miner, tokens FROM deliveries WHERE job_id=? AND idx=?",
                                        (job_id, idx)).fetchone()
                if found is None or self.db.execute("SELECT 1 FROM verdicts WHERE job_id=? AND idx=?",
                                                    (job_id, idx)).fetchone():
                    counts["ignored"] += 1
                    continue
                miner, tokens = found
                admitted, paid = bool(row.get("admitted")), bool(row.get("paid")) and bool(row.get("admitted"))
                self.db.execute("INSERT INTO verdicts(job_id, idx, miner, admitted, paid, at) VALUES(?,?,?,?,?,?)",
                                (job_id, idx, miner, int(admitted), int(paid), now))
                touched.add(miner)
                if not admitted:
                    counts["refused"] += 1
                elif not paid:
                    counts["unpaid"] += 1
                elif self.banned_until(miner, now) is None:
                    counts["paid"] += 1
                    self.db.execute("INSERT INTO accruals(hotkey, period, tokens, amount, status) VALUES(?,?,?,?,?)",
                                    (miner, period, tokens, tokens * self.config.max_price, ACCRUED))
            for miner in sorted(touched):
                self._maybe_ban(miner, now)
        return counts

    def _maybe_ban(self, miner: str, now: float) -> None:
        c = self.config
        recent = [a for a, in self.db.execute("SELECT admitted FROM verdicts WHERE miner=? ORDER BY at DESC LIMIT ?",
                                              (miner, c.ban_window)).fetchall()]
        if len(recent) < c.ban_min or self.banned_until(miner, now) is not None:
            return
        refused = sum(1 for a in recent if not a) / len(recent)
        if refused > c.ban_rate:
            self._ban(miner, now + c.ban_s, f"{refused:.0%} of its last {len(recent)} samples refused")

    def ban(self, hotkey: str, until: float, reason: str) -> None:
        """Ban ``hotkey`` until ``until`` and forfeit what it has not been settled yet."""
        with self._tx():
            self._ban(hotkey, until, reason)

    def _ban(self, hotkey: str, until: float, reason: str) -> None:
        self.db.execute("INSERT INTO bans(hotkey, until, reason) VALUES(?,?,?) ON CONFLICT(hotkey) "
                        "DO UPDATE SET until=MAX(until, excluded.until), reason=excluded.reason",
                        (hotkey, float(until), reason))
        self.db.execute("UPDATE accruals SET status=? WHERE hotkey=? AND status=?", (FORFEITED, hotkey, ACCRUED))
        logger.warning("tinker market: %s banned until %.0f (%s)", hotkey, until, reason)

    def banned_until(self, hotkey: str, now: float | None = None) -> float | None:
        now = float(self.clock()) if now is None else now
        with self.lock:
            row = self.db.execute("SELECT until FROM bans WHERE hotkey=?", (hotkey,)).fetchone()
        return None if row is None or row[0] <= now else float(row[0])

    # ---- settlement -----------------------------------------------------------------------------------------
    def settle(self, now: float | None = None) -> list[dict]:
        """Archive every closed period holding accruals (each once, oldest first); prunes old deliveries."""
        now = float(self.clock()) if now is None else now
        c = self.config
        closed = cp.closed_through(now=now, oldest_pending=None, genesis=c.genesis, slack=c.slack_s)
        out = []
        with self._tx():
            db = self.db
            for period, in db.execute("SELECT DISTINCT period FROM accruals WHERE status=? AND period<=? "
                                      "ORDER BY period", (ACCRUED, closed)).fetchall():
                rows = db.execute("SELECT hotkey, tokens, amount FROM accruals WHERE status=? AND period=?",
                                  (ACCRUED, period)).fetchall()
                accrued: dict[str, float] = {}
                tokens: dict[str, int] = {}
                for hotkey, n, amount in rows:
                    accrued[hotkey] = accrued.get(hotkey, 0.0) + amount
                    tokens[hotkey] = tokens.get(hotkey, 0) + n
                total = math.fsum(accrued.values())
                scale = 1.0 if total <= c.cap else c.cap / total
                entered = [e for e, in db.execute("SELECT entry_period FROM periods").fetchall()]
                entry = cp.entry_for(cp.period_of(now, c.genesis) + 1, entered)
                doc = {"schema": TINKER_PERIOD_ARCHIVE_SCHEMA, "task_id": c.task_id, "job_id": c.task_id,
                       "mechanism": "tinker-market", "work_period": period, "entry_period": entry,
                       "rewards_by_hotkey": {h: accrued[h] * scale for h in sorted(accrued) if accrued[h] > 0},
                       "accrued_by_hotkey": {h: accrued[h] for h in sorted(accrued)},
                       "tokens_by_hotkey": {h: tokens[h] for h in sorted(tokens)}, "accrued_total": total,
                       "scale": scale, "cap": c.cap, "max_price_per_token": c.max_price,
                       "matched_tokens": sum(tokens.values())}
                db.execute("INSERT INTO periods(work_period, entry_period, doc, published) VALUES(?,?,?,?)",
                           (period, entry, json.dumps(doc, sort_keys=True), _UNATTEMPTED))
                db.execute("UPDATE accruals SET status=? WHERE status=? AND period=?", (SETTLED, ACCRUED, period))
                out.append(doc)
            db.execute("DELETE FROM deliveries WHERE at<?", (now - c.delivery_ttl_s,))
            db.execute("DELETE FROM verdicts WHERE at<?", (now - max(c.delivery_ttl_s, 7 * 86_400.0),))
        return out

    def unpublished(self) -> list[dict]:
        with self.lock:
            return [json.loads(d) for d, in self.db.execute(
                "SELECT doc FROM periods WHERE published<>? ORDER BY work_period", (_PUBLISHED,)).fetchall()]

    async def publish(self, archives, now: float | None = None) -> int:
        """Write the settled archives (``R2PeriodArchives``); an archive never attempted whose entry period has
        passed moves to the next free one, an attempted one keeps its key (an interrupted write finishes later)."""
        c = self.config
        written = 0
        for doc in self.unpublished():
            existing = await archives.read(c.task_id, doc["work_period"], doc["entry_period"])
            if existing is not None and existing != doc:
                raise RuntimeError("period archive already holds another document")
            if existing is None:
                now_ = float(self.clock()) if now is None else now
                due = cp.period_of(now_, c.genesis) + 1
                with self._tx():
                    state, stored = self.db.execute("SELECT published, doc FROM periods WHERE work_period=?",
                                                    (doc["work_period"],)).fetchone()
                    if state == _PUBLISHED:
                        continue
                    doc = json.loads(stored)
                    if state == _UNATTEMPTED and doc["entry_period"] < due:
                        entered = [e for e, in self.db.execute(
                            "SELECT entry_period FROM periods WHERE work_period<>?", (doc["work_period"],))]
                        doc = {**doc, "entry_period": cp.entry_for(due, entered)}
                        self.db.execute("UPDATE periods SET entry_period=?, doc=? WHERE work_period=?",
                                        (doc["entry_period"], json.dumps(doc, sort_keys=True), doc["work_period"]))
                    self.db.execute("UPDATE periods SET published=? WHERE work_period=?",
                                    (_ATTEMPTED, doc["work_period"]))
                await archives.write(c.task_id, doc["work_period"], doc["entry_period"], doc)
            with self._tx():
                self.db.execute("UPDATE periods SET published=? WHERE work_period=?", (_PUBLISHED, doc["work_period"]))
            written += 1
        return written

    def balances(self) -> dict[str, dict]:
        """Per hotkey: tokens and amount accrued (unsettled), settled, forfeited; the ban's end if any."""
        out: dict[str, dict] = {}
        with self.lock:
            for hotkey, status, n, amount in self.db.execute(
                    "SELECT hotkey, status, SUM(tokens), SUM(amount) FROM accruals GROUP BY hotkey, status"):
                out.setdefault(hotkey, {})[status] = {"tokens": int(n), "amount": float(amount)}
        for hotkey in out:
            until = self.banned_until(hotkey)
            if until is not None:
                out[hotkey]["banned_until"] = until
        return out


class _Transaction:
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
