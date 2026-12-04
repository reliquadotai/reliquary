"""Small durable idempotency and monotonic-replay journal for signer operations."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


class JournalConflict(RuntimeError):
    pass


class JournalReplay(RuntimeError):
    pass


class JournalUncertain(RuntimeError):
    pass


class JournalCeiling(RuntimeError):
    """A payout announcement that would exceed the day's ceiling: nothing was recorded."""


class JournalOpen(RuntimeError):
    """A payout announcement that would take what is still announced above its ceiling: nothing
    was recorded."""


class JournalInFlight(RuntimeError):
    """An earlier announcement of the same call may still be included: nothing was recorded."""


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


@dataclass(frozen=True)
class PayoutAnnouncement:
    """One batch the payer announced, or was about to. Amounts are in alpha-rao."""

    announcement_id: int
    operation_id: str
    netuid: int
    call_hash: str
    total_rao: int
    transfers: tuple[tuple[str, int], ...]
    block_number: int
    # The last block in which its signed announcement could be included.
    expires_block: int
    # The client's own names for the batch and its plan: kept as given, never checked.
    batch_id: str
    plan_digest: str
    state: str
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
                -- A batch the payer announced, or was about to: one row per announce operation.
                -- recorded: written before the signature. signed: the announcement was signed, the
                -- batch may be executed. withdrawn: its removal was signed, it is never executed.
                -- unsigned: nothing was signed. closed: the same call was announced again once
                -- this announcement could no longer be included and the chain did not list it.
                -- Amounts are decimal strings of alpha-rao.
                CREATE TABLE IF NOT EXISTS payout_announcements (
                    announcement_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    operation_id TEXT NOT NULL UNIQUE,
                    netuid INTEGER NOT NULL,
                    call_hash TEXT NOT NULL,
                    total_rao TEXT NOT NULL,
                    transfers_json TEXT NOT NULL,
                    block_number INTEGER NOT NULL,
                    expires_block INTEGER NOT NULL,
                    batch_id TEXT NOT NULL,
                    plan_digest TEXT NOT NULL,
                    state TEXT NOT NULL CHECK(state IN
                        ('recorded', 'signed', 'withdrawn', 'unsigned', 'closed')),
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS payout_announcements_call
                    ON payout_announcements(call_hash);
                """
            )
            # Only these pure operations may be retried after process loss: the signer sends
            # nothing for them, and a pending one never returned its signature.
            # Chain writes retain pending/uncertain state: they may have landed.
            if recover_pending:
                self._connection.execute(
                    "UPDATE operations SET state='failed', error_type='signer_restart', "
                    "updated_at=? WHERE kind IN ('checkpoint-sign', 'rl-index-sign', "
                    "'rl-observation-sign', 'gamma-link-sign', 'payout-sign') "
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

    # --- payout announcements -------------------------------------------------------------

    _PAYOUT_COLUMNS = (
        "announcement_id, operation_id, netuid, call_hash, total_rao, transfers_json, "
        "block_number, expires_block, batch_id, plan_digest, state, created_at, updated_at"
    )

    @staticmethod
    def _payout_row(row) -> PayoutAnnouncement:
        return PayoutAnnouncement(
            announcement_id=int(row[0]),
            operation_id=str(row[1]),
            netuid=int(row[2]),
            call_hash=str(row[3]),
            total_rao=int(row[4]),
            transfers=tuple((str(c), int(a)) for c, a in json.loads(row[5])),
            block_number=int(row[6]),
            expires_block=int(row[7]),
            batch_id=str(row[8]),
            plan_digest=str(row[9]),
            state=str(row[10]),
            created_at=float(row[11]),
            updated_at=float(row[12]),
        )

    def _payout_window_used(self, after_block: int, *, besides: int | None = None) -> int:
        rows = self._connection.execute(
            "SELECT announcement_id, total_rao FROM payout_announcements "
            "WHERE state IN ('recorded', 'signed', 'withdrawn') AND block_number > ?",
            (int(after_block),),
        ).fetchall()
        return sum(int(row[1]) for row in rows if besides is None or int(row[0]) != besides)

    def _payout_open(self, block_number: int, listed_calls, *, besides_call: str | None = None) -> int:
        """Alpha-rao of the calls this journal announced that may still be executed: those the
        chain lists, and those whose announcement may still be included. A call counts once per
        announcement the chain lists of it: an execution removes only the announcements past
        their delay, so two of one call made at different blocks are two executions. This
        journal's rows of one call are one announcement at a time."""
        listed = Counter(str(call) for call in listed_calls)
        rows = self._connection.execute(
            "SELECT call_hash, total_rao, expires_block, state FROM payout_announcements "
            "WHERE state <> 'unsigned'"
        ).fetchall()
        open_calls: dict[str, int] = {}
        for call, total, expires, state in rows:
            if call == besides_call:
                continue
            in_flight = state in ("recorded", "signed", "withdrawn") and int(expires) >= int(block_number)
            copies = max(listed[call], int(in_flight))
            if copies:
                open_calls[call] = max(open_calls.get(call, 0), copies * int(total))
        return sum(open_calls.values())

    def payout_open_rao(self, *, block_number: int, listed_calls) -> int:
        """What ``payout_record`` holds against the open ceiling at ``block_number``, given the
        calls the chain lists there as announced by the payer for the collector."""
        with self._lock:
            return self._payout_open(int(block_number), listed_calls)

    def payout_unknown(self, calls) -> list[str]:
        """Those of ``calls`` no announcement of this journal names. A row for which nothing was
        signed does not name its call: an announcement of it on the chain was signed elsewhere."""
        calls = [str(call) for call in calls]
        if not calls:
            return []
        with self._lock:
            known = {
                row[0]
                for row in self._connection.execute(
                    "SELECT DISTINCT call_hash FROM payout_announcements WHERE state <> 'unsigned'"
                ).fetchall()
            }
        return [call for call in calls if call not in known]

    def payout_record(
        self,
        *,
        operation_id: str,
        netuid: int,
        call_hash: str,
        transfers: list[tuple[str, int]],
        block_number: int,
        expires_block: int,
        batch_id: str,
        plan_digest: str,
        window_blocks: int,
        max_window_rao: int,
        listed_calls=(),
        max_open_rao: int | None = None,
    ) -> int:
        """Record a batch before its announcement is signed, if the day's ceiling has room.

        The check and the write are one transaction. The same operation asked again reuses its
        row, counted once. ``JournalCeiling`` when the batch would take the announcements of
        the last ``window_blocks`` blocks above ``max_window_rao``.

        One call is announced once at a time. While an earlier announcement of the same call
        may still be included (``block_number`` is not past its ``expires_block``), another is
        ``JournalInFlight``, withdrawn since or not: its removal may never be sent, and the two
        would stand on the chain together. Past it, the caller has read the chain and found no
        announcement of this call: the earlier one never landed, or is gone. It is closed, and
        no longer counts. A withdrawn one stays withdrawn: it counts for its day.

        ``max_open_rao`` bounds, in the same transaction, what may still be executed once this
        batch is added: the calls of this journal among ``listed_calls`` (what the chain lists
        as announced by the payer for the collector) and those whose announcement may still be
        included, whatever their age. ``JournalOpen`` above it. The day's ceiling bounds what is
        announced in a day; this one bounds what days of announcements left unexecuted add up to.
        """
        total = sum(int(amount) for _, amount in transfers)
        if total <= 0 or any(int(amount) <= 0 for _, amount in transfers):
            raise ValueError("payout amounts must be positive")
        encoded = json.dumps(
            [[str(coldkey), int(amount)] for coldkey, amount in transfers],
            separators=(",", ":"),
        )
        now = time.time()
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                row = self._connection.execute(
                    "SELECT announcement_id, call_hash, transfers_json, state "
                    "FROM payout_announcements WHERE operation_id=?",
                    (operation_id,),
                ).fetchone()
                if row is not None and (row[1] != call_hash or row[2] != encoded):
                    raise JournalConflict("operation ID was reused with another batch")
                if row is not None and row[3] in ("withdrawn", "closed"):
                    raise JournalConflict("this announcement was withdrawn or closed")
                others = self._connection.execute(
                    "SELECT announcement_id, expires_block, state FROM payout_announcements "
                    "WHERE call_hash=? AND state IN ('recorded', 'signed', 'withdrawn') "
                    "AND operation_id<>?",
                    (call_hash, operation_id),
                ).fetchall()
                if any(int(other[1]) >= int(block_number) for other in others):
                    raise JournalInFlight("an announcement of this call may still be included")
                for other in others:
                    if other[2] == "withdrawn":
                        continue
                    self._connection.execute(
                        "UPDATE payout_announcements SET state='closed', updated_at=? "
                        "WHERE announcement_id=?",
                        (now, int(other[0])),
                    )
                used = self._payout_window_used(
                    int(block_number) - int(window_blocks),
                    besides=None if row is None else int(row[0]),
                )
                if used + total > int(max_window_rao):
                    raise JournalCeiling(
                        f"{used} rao announced in the window, {total} more exceeds "
                        f"{int(max_window_rao)}"
                    )
                if max_open_rao is not None:
                    still_open = self._payout_open(int(block_number), listed_calls, besides_call=call_hash)
                    if still_open + total > int(max_open_rao):
                        raise JournalOpen(
                            f"{still_open} rao still announced, {total} more exceeds {int(max_open_rao)}"
                        )
                if row is None:
                    cursor = self._connection.execute(
                        "INSERT INTO payout_announcements(operation_id, netuid, call_hash, "
                        "total_rao, transfers_json, block_number, expires_block, batch_id, "
                        "plan_digest, state, created_at, updated_at) "
                        "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, 'recorded', ?, ?)",
                        (operation_id, int(netuid), call_hash, str(total), encoded,
                         int(block_number), int(expires_block), str(batch_id), str(plan_digest),
                         now, now),
                    )
                    announcement_id = int(cursor.lastrowid)
                else:
                    announcement_id = int(row[0])
                    self._connection.execute(
                        "UPDATE payout_announcements SET state='recorded', block_number=?, "
                        "expires_block=?, updated_at=? "
                        "WHERE announcement_id=? AND state IN ('recorded', 'unsigned')",
                        (int(block_number), int(expires_block), now, announcement_id),
                    )
                self._connection.execute("COMMIT")
                return announcement_id
            except Exception:
                if self._connection.in_transaction:
                    self._connection.execute("ROLLBACK")
                raise

    def payout_mark(self, announcement_id: int, *, state: str) -> None:
        """``signed`` once the announcement is signed; ``unsigned`` when nothing was.

        Signing the same announcement again, after a restart lost its answer, leaves it signed.
        """
        if state not in ("signed", "unsigned"):
            raise ValueError("unknown payout announcement state")
        with self._lock:
            updated = self._connection.execute(
                "UPDATE payout_announcements SET state=?, updated_at=? "
                "WHERE announcement_id=? AND state IN ('recorded', ?)",
                (state, time.time(), int(announcement_id),
                 "signed" if state == "signed" else "recorded"),
            ).rowcount
        if updated != 1:
            raise JournalConflict("payout announcement was not recorded")

    def payout_state(self, operation_id: str) -> str | None:
        """The state of the announcement this operation recorded; None when it recorded none."""
        with self._lock:
            row = self._connection.execute(
                "SELECT state FROM payout_announcements WHERE operation_id=?", (operation_id,),
            ).fetchone()
        return None if row is None else str(row[0])

    def payout_signed(self, call_hash: str) -> PayoutAnnouncement | None:
        """The latest announcement of this call that was signed and not withdrawn since."""
        with self._lock:
            row = self._connection.execute(
                f"SELECT {self._PAYOUT_COLUMNS} FROM payout_announcements "
                "WHERE call_hash=? AND state='signed' ORDER BY announcement_id DESC LIMIT 1",
                (call_hash,),
            ).fetchone()
        return None if row is None else self._payout_row(row)

    def payout_withdraw(self, call_hash: str) -> int:
        """Mark every announcement of this call withdrawn, before its removal is signed.

        Returns how many rows name the call, withdrawn already or not: 0 is a call this signer
        never announced. A withdrawn announcement is never executed by this signer, but it keeps
        counting for its day: its removal may never be sent, and once the delay has passed any
        account may execute an announcement still on the chain.
        """
        with self._lock:
            self._connection.execute(
                "UPDATE payout_announcements SET state='withdrawn', updated_at=? "
                "WHERE call_hash=? AND state IN ('recorded', 'signed')",
                (time.time(), call_hash),
            )
            row = self._connection.execute(
                "SELECT COUNT(*) FROM payout_announcements "
                "WHERE call_hash=? AND state='withdrawn'",
                (call_hash,),
            ).fetchone()
        return int(row[0])

    def payout_window_used_rao(self, *, after_block: int) -> int:
        """Alpha-rao of the announcements recorded after ``after_block`` that may be on the chain:
        recorded, signed, or withdrawn (a removal signed is not a removal sent)."""
        with self._lock:
            return self._payout_window_used(int(after_block))

    def payout_recent(self, limit: int = 5) -> list[PayoutAnnouncement]:
        with self._lock:
            rows = self._connection.execute(
                f"SELECT {self._PAYOUT_COLUMNS} FROM payout_announcements "
                "ORDER BY announcement_id DESC LIMIT ?",
                (max(1, min(int(limit), 100)),),
            ).fetchall()
        return [self._payout_row(row) for row in rows]
