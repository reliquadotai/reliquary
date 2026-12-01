"""Small durable idempotency and monotonic-replay journal for signer operations."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path


class JournalConflict(RuntimeError):
    pass


class JournalReplay(RuntimeError):
    pass


class JournalUncertain(RuntimeError):
    pass


@dataclass(frozen=True)
class Reservation:
    cached_response: dict | None = None


# A gamma payment that may still change the chain: at most one exists at a time.
GAMMA_OPEN_STATES = ("prepared", "submitting", "review")
# Payments that count against the spending ceiling: everything not proven unsent.
GAMMA_COUNTED_STATES = ("submitting", "finalized", "review")


@dataclass(frozen=True)
class GammaPayment:
    """One attempt to spend gamma at the pinned service. Amounts are in gamma-rao."""

    payment_id: int
    netuid: int
    service: str
    amount_rao: int
    spent_before_rao: int
    block_number: int
    state: str
    extrinsic_hash: str | None
    expires_block: int | None
    detail: str | None
    created_at: float
    updated_at: float


class SignerJournal:
    def __init__(self, path: str, *, recover_pending: bool = True) -> None:
        """``recover_pending=False`` is for a second process, such as an operator command:
        it must not fail the operations the running signer has in progress."""
        journal_path = Path(path)
        journal_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(journal_path.parent, 0o700)
        self._connection = sqlite3.connect(
            journal_path,
            timeout=10.0,
            check_same_thread=False,
            isolation_level=None,
        )
        os.chmod(journal_path, 0o600)
        self._lock = threading.Lock()
        with self._lock:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=FULL")
            self._connection.execute("PRAGMA busy_timeout=10000")
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS operations (
                    operation_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    payload_digest TEXT NOT NULL,
                    state TEXT NOT NULL,
                    response_json TEXT,
                    error_type TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cursors (
                    name TEXT PRIMARY KEY,
                    value INTEGER NOT NULL
                );
                -- Amounts are decimal strings of gamma-rao: a u64 does not fit an SQLite integer.
                CREATE TABLE IF NOT EXISTS gamma_payments (
                    payment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    netuid INTEGER NOT NULL,
                    service TEXT NOT NULL,
                    amount_rao TEXT NOT NULL,
                    spent_before_rao TEXT NOT NULL,
                    block_number INTEGER NOT NULL,
                    state TEXT NOT NULL CHECK(state IN
                        ('prepared', 'submitting', 'finalized', 'failed', 'review')),
                    extrinsic_hash TEXT,
                    expires_block INTEGER,
                    detail TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                -- A second payment cannot start while the outcome of one is unknown.
                CREATE UNIQUE INDEX IF NOT EXISTS gamma_payments_one_open
                    ON gamma_payments((1))
                    WHERE state IN ('prepared', 'submitting', 'review');
                """
            )
            # Only these pure operations may be retried after process loss.
            # Chain writes retain pending/uncertain state: they may have landed.
            if recover_pending:
                self._connection.execute(
                    "UPDATE operations SET state='failed', error_type='signer_restart', "
                    "updated_at=? WHERE kind IN ('checkpoint-sign', 'rl-index-sign', "
                    "'rl-observation-sign', 'gamma-link-sign') "
                    "AND state='pending'",
                    (time.time(),),
                )

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def last_weight_epoch(self) -> int | None:
        """Include pending/uncertain attempts: none of them may be replayed."""
        with self._lock:
            row = self._connection.execute(
                "SELECT value FROM cursors WHERE name='weight_epoch'"
            ).fetchone()
            return int(row[0]) if row is not None else None

    def reserve(
        self,
        *,
        operation_id: str,
        kind: str,
        payload_digest: str,
        cursor_name: str | None = None,
        cursor_value: int | None = None,
        cursor_strict: bool = True,
    ) -> Reservation:
        """``cursor_strict=False``: the cursor may repeat its value (never go back)."""
        now = time.time()
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                row = self._connection.execute(
                    "SELECT kind, payload_digest, state, response_json "
                    "FROM operations WHERE operation_id = ?",
                    (operation_id,),
                ).fetchone()
                if row is not None:
                    existing_kind, existing_digest, state, response_json = row
                    if existing_kind != kind or existing_digest != payload_digest:
                        raise JournalConflict(
                            "operation ID was reused with different content"
                        )
                    if state == "completed":
                        self._connection.execute("COMMIT")
                        return Reservation(cached_response=json.loads(response_json))
                    if state == "uncertain":
                        raise JournalUncertain(
                            "operation outcome is uncertain and cannot be replayed"
                        )
                    if state == "pending":
                        raise JournalConflict("operation is already in progress")
                    # A definite pre-side-effect failure may retry the exact request.
                    self._connection.execute(
                        "UPDATE operations SET state='pending', error_type=NULL, updated_at=? "
                        "WHERE operation_id=?",
                        (now, operation_id),
                    )
                    self._connection.execute("COMMIT")
                    return Reservation()

                if cursor_name is not None:
                    if cursor_value is None:
                        raise ValueError("cursor_value is required with cursor_name")
                    cursor = self._connection.execute(
                        "SELECT value FROM cursors WHERE name=?", (cursor_name,)
                    ).fetchone()
                    if cursor is not None and (
                        int(cursor_value) < int(cursor[0])
                        or (cursor_strict and int(cursor_value) == int(cursor[0]))
                    ):
                        raise JournalReplay(
                            f"{cursor_name} must not go back from {int(cursor[0])}"
                        )
                    self._connection.execute(
                        "INSERT INTO cursors(name, value) VALUES(?, ?) "
                        "ON CONFLICT(name) DO UPDATE SET value=excluded.value",
                        (cursor_name, int(cursor_value)),
                    )

                self._connection.execute(
                    "INSERT INTO operations(operation_id, kind, payload_digest, state, "
                    "created_at, updated_at) VALUES(?, ?, ?, 'pending', ?, ?)",
                    (operation_id, kind, payload_digest, now, now),
                )
                self._connection.execute("COMMIT")
                return Reservation()
            except Exception:
                if self._connection.in_transaction:
                    self._connection.execute("ROLLBACK")
                raise

    def complete(self, operation_id: str, response: dict) -> None:
        encoded = json.dumps(
            response, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        with self._lock:
            updated = self._connection.execute(
                "UPDATE operations SET state='completed', response_json=?, "
                "error_type=NULL, updated_at=? WHERE operation_id=? AND state='pending'",
                (encoded, time.time(), operation_id),
            ).rowcount
            if updated != 1:
                raise JournalConflict("operation was not pending at completion")

    def fail_definite(self, operation_id: str, error_type: str) -> None:
        with self._lock:
            self._connection.execute(
                "UPDATE operations SET state='failed', error_type=?, updated_at=? "
                "WHERE operation_id=? AND state='pending'",
                (error_type[:100], time.time(), operation_id),
            )

    def mark_uncertain(self, operation_id: str, error_type: str) -> None:
        with self._lock:
            self._connection.execute(
                "UPDATE operations SET state='uncertain', error_type=?, updated_at=? "
                "WHERE operation_id=? AND state='pending'",
                (error_type[:100], time.time(), operation_id),
            )

    # --- gamma payments -------------------------------------------------------------------

    _GAMMA_COLUMNS = (
        "payment_id, netuid, service, amount_rao, spent_before_rao, block_number, state, "
        "extrinsic_hash, expires_block, detail, created_at, updated_at"
    )

    @staticmethod
    def _gamma_row(row) -> GammaPayment:
        return GammaPayment(
            payment_id=int(row[0]),
            netuid=int(row[1]),
            service=str(row[2]),
            amount_rao=int(row[3]),
            spent_before_rao=int(row[4]),
            block_number=int(row[5]),
            state=str(row[6]),
            extrinsic_hash=row[7],
            expires_block=None if row[8] is None else int(row[8]),
            detail=row[9],
            created_at=float(row[10]),
            updated_at=float(row[11]),
        )

    def gamma_open_payment(self) -> GammaPayment | None:
        """The payment whose effect on the chain is not settled yet, if there is one."""
        with self._lock:
            row = self._connection.execute(
                f"SELECT {self._GAMMA_COLUMNS} FROM gamma_payments "
                "WHERE state IN ('prepared', 'submitting', 'review')"
            ).fetchone()
        return None if row is None else self._gamma_row(row)

    def gamma_prepare(
        self,
        *,
        netuid: int,
        service: str,
        amount_rao: int,
        spent_before_rao: int,
        block_number: int,
    ) -> int:
        """Record the intent before anything is signed. Refuses while another one is open."""
        if int(amount_rao) <= 0 or int(spent_before_rao) < 0:
            raise ValueError("gamma payment amounts must be positive")
        now = time.time()
        with self._lock:
            try:
                cursor = self._connection.execute(
                    "INSERT INTO gamma_payments(netuid, service, amount_rao, spent_before_rao, "
                    "block_number, state, created_at, updated_at) "
                    "VALUES(?, ?, ?, ?, ?, 'prepared', ?, ?)",
                    (
                        int(netuid),
                        str(service),
                        str(int(amount_rao)),
                        str(int(spent_before_rao)),
                        int(block_number),
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise JournalConflict("a gamma payment is already open") from exc
            return int(cursor.lastrowid)

    def gamma_mark_submitting(
        self, payment_id: int, *, extrinsic_hash: str, expires_block: int
    ) -> None:
        """Called once the extrinsic is signed and before it is sent: it may land from now on."""
        with self._lock:
            updated = self._connection.execute(
                "UPDATE gamma_payments SET state='submitting', extrinsic_hash=?, "
                "expires_block=?, updated_at=? WHERE payment_id=? AND state='prepared'",
                (str(extrinsic_hash)[:100], int(expires_block), time.time(), int(payment_id)),
            ).rowcount
        if updated != 1:
            raise JournalConflict("gamma payment was not prepared")

    def gamma_resolve(
        self,
        payment_id: int,
        *,
        state: str,
        detail: str,
        from_states: tuple[str, ...] = GAMMA_OPEN_STATES,
    ) -> None:
        """Settle an open payment as finalized, failed or needing review."""
        if state not in ("finalized", "failed", "review"):
            raise ValueError("unknown gamma payment state")
        marks = ",".join("?" for _ in from_states)
        with self._lock:
            updated = self._connection.execute(
                f"UPDATE gamma_payments SET state=?, detail=?, updated_at=? "
                f"WHERE payment_id=? AND state IN ({marks})",
                (state, str(detail)[:200], time.time(), int(payment_id), *from_states),
            ).rowcount
        if updated != 1:
            raise JournalConflict("gamma payment was not open")

    def gamma_window_used_rao(self, *, after_block: int) -> int:
        """Gamma-rao committed by payments prepared after ``after_block`` and not proven unsent."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT amount_rao FROM gamma_payments "
                "WHERE state IN ('submitting', 'finalized', 'review') AND block_number > ?",
                (int(after_block),),
            ).fetchall()
        return sum(int(row[0]) for row in rows)

    def gamma_recent_payments(self, limit: int = 5) -> list[GammaPayment]:
        with self._lock:
            rows = self._connection.execute(
                f"SELECT {self._GAMMA_COLUMNS} FROM gamma_payments "
                "ORDER BY payment_id DESC LIMIT ?",
                (max(1, min(int(limit), 100)),),
            ).fetchall()
        return [self._gamma_row(row) for row in rows]
