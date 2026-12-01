"""Paying due obligations: ``transfer_stake`` from the collector's coldkey, each obligation once.

What is paid: the ledger's obligations that are ``due`` at the pass, of tasks
on the collector rail (``payout_rail: collector`` in the registry, chosen when
the task was added), for work periods from the rail's first
(``payout_rail_from``) on, valued at the rate frozen in the order's price
ceiling. Work of a native task, or from before the rail's first period, is
paid by the weights: paying it here too would pay it twice, so it is never
paid here, whatever is asked. Nothing is signed by default: ``run_pass``
plans, and signs and sends only with ``execute=True`` and a signer.

How: one ``transfer_stake`` per destination coldkey, the coldkey that owned
the hotkey at the end of the obligation's work period (noted in the journal
when first reserved, and kept for retries); it moves the collector's alpha
stake on its own hotkey to that coldkey, on the same subnet. At most
``batch_size`` of them (16 by default, never more than ``MAX_BATCH_SIZE``) go
in one ``Utility.batch_all`` (all or nothing), fewer when the batch's declared
weight would not fit the runtime's per-extrinsic limit. A node that refuses a
batch into its pool never sent it: its obligations are due again at once.

The floor: a destination owed less than the chain's minimum stake
(``DefaultMinStake``, 0.002 TAO) in alpha at the subnet's price at the pass,
raised by a margin for price drift, waits for a later pass: its obligations
stay due and add up. An explicit floor may replace it, but never below the
chain's transfer minimum (``DefaultMinTransfer``, 0.0001 TAO, under which the
chain refuses a transfer), at the same price and margin.

Once each: the journal (SQLite, one payer at a time) keeps every obligation
past ``due`` with the amount and destination it was first reserved with (a
retry sends those, never a recomputed amount), every batch's nonce, mortality
window and extrinsic hash, written before the batch is sent, and the
collector's nonce it expects next. There is one journal, on one machine: a
second, restored or rolled-back journal would not know what the first paid.
So a journal pays only once initialised at the chain's nonce (``initialise``),
and every pass stops while the collector's nonce on chain is not the one the
journal expects: another extrinsic was signed with the collector's key, or this
journal is not the one that paid. A person checks, then re-aligns it
(``resync``), with the reason.

Who signs: the collector's coldkey, or a payer account that holds a
``Transfer`` proxy on it with no delay (``PayoutConfig.payer``), so that the
coldkey can stay offline. A payer signs ``Proxy.proxy`` around the same
``batch_all``: the stake still leaves the collector's coldkey, and the fee and
the nonce are the payer's. Wherever this module says the collector's nonce or
key, read the signing account's. The journal belongs to one signing account
and follows its nonce; another takes it over only by a person's decision
(``change_payer``). A proxied batch's outcome is the inner call's, read from
its one ``Proxy.ProxyExecuted`` event: ``Ok`` paid, ``Err`` with no stake
moved failed (due again), anything else waits on a person. The proxy call
itself refused (the payer is not, or no longer, the collector's proxy) paid
nothing: its obligations are due again, no attempt is counted against a
destination, and the pass stops (``blocked``).

A pass first settles every batch whose fate it does not know, from the chain:

- the collector's nonce at the finalized head has not passed the batch's: no
  extrinsic of that nonce is final. Past the batch's window it can never be,
  so its obligations are due again; inside the window the pass waits and
  sends nothing (a send that may still land is never repeated);
- it has passed: the batch's hash is looked up in its window. Not found,
  another extrinsic used the collector's key with that nonce (``foreign``).
  Found, its events say paid (``finalized``, reconciled on one
  ``StakeTransferred`` per transfer from the collector, on its hotkey and
  subnet), failed (``ExtrinsicFailed`` and no stake moved: due again), or
  neither (``unknown``). Paid with events that do not match the plan
  (``mismatch``), ``unknown`` and ``foreign`` stop every pass until a person
  settles the batch (``settle_by_hand``) with what they read on the chain;
- a read that cannot be right (a node's error decodes as an empty default:
  ``ChainReadError``) settles nothing: the pass stops, the next reads again.

Funding: only from the collector's stake at the finalized head, less what is
in flight and an operating reserve, oldest obligations first. The first
destination that does not fit whole is paid the oldest of its obligations
that fit (if they reach the minimum); nothing younger overtakes it.

Held, never paid until a person looks: an obligation valued at anything but
its frozen rate, one whose amount changed since it was first reserved, one to
the subnet owner's coldkey, and every obligation of a coldkey whose transfers
failed on chain ``MAX_ATTEMPTS`` times (the chain refuses it; ``clear_held``
once fixed). A coldkey whose transfer failed before goes in a batch of its
own, so it cannot revert others.

Receipts: every pass returns one (a dry run included), written by the caller
for publication: the plan and its digest, each batch (nonce, extrinsic hash,
block, events, fee in TAO), the collector's stake before and after, and the
totals. Every batch whose fate is known goes in a receipt: the journal marks
it once its receipt is written, and a pass lists any it finds unmarked (after
a crash). A pass stops while a receipt of an earlier one that paid is not in
the published index (``check_published``): the index is what tells a journal
that did not pay from the one that did.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import hashlib
import json
import logging
import sqlite3
import time
import uuid
import math
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Protocol

from reliquary.ledger.obligations import (
    DUE,
    FINALIZED,
    RAO_PER_ALPHA,
    RATE_FROZEN,
    RECONCILED,
    RESERVED,
    SUBMITTED,
    Obligation,
    PayTerms,
    pay_instant,
    state_at,
)

logger = logging.getLogger(__name__)

PAYOUT_RECEIPT_SCHEMA = "reliquary/payout-receipt/v1"
DEFAULT_BATCH_SIZE = 16
# The most transfer_stake calls one batch_all may hold at runtime spec 497: each declares about 91.7 ms of
# weight (its 256-hotkey staking walk bound included), and a Normal extrinsic may weigh about 2.6 s.
MAX_BATCH_SIZE = 28
# A batch's declared weight must stay under this share of the runtime's per-extrinsic limit.
WEIGHT_HEADROOM = Fraction(9, 10)
# The chain's minimum stake (DefaultMinStake) and its minimum transfer value (DefaultMinTransfer: a transfer
# worth less at the current alpha price is refused), in TAO rao (subtensor runtime lib.rs:1038-1039; the
# transfer check in stake_utils.rs:1591-1596).
DEFAULT_MIN_STAKE_TAO_RAO = 2_000_000
DEFAULT_MIN_TRANSFER_TAO_RAO = 100_000
# What a floor converted at the pass's price is raised by, for the price to move before the transfer lands.
DEFAULT_PRICE_MARGIN = 0.25
# Blocks a signed batch stays valid (a power of two, as mortal eras are).
DEFAULT_ERA_PERIOD = 64
# A coldkey whose transfers failed on chain this many times (the chain refuses
# it: a coldkey reserved by a swap announcement, say, and one refused transfer
# reverts a whole batch_all) has all its obligations held until a person
# clears it. A coldkey whose transfer failed before goes alone.
MAX_ATTEMPTS = 3
MODE_DRY_RUN, MODE_EXECUTE = "dry-run", "execute"
# The proxy a payer other than the collector's coldkey must hold on it, with no delay: transfer_stake, the
# balance transfers and Utility.batch_all, nothing else (subtensor runtime/src/proxy_filters at spec 497).
# SmallTransfer admits only transfers under 0.5 alpha each, below the floor a destination is paid from.
PAYER_PROXY_TYPE = "Transfer"

# A batch's states. ``prepared``: reserved, not signed yet (never sent); ``submitted``: its hash is kept and it
# may be on the chain; then ``finalized`` (paid as planned), ``failed`` (included, reverted), ``expired`` (never
# included, its window over), ``blocked`` (a payer's proxy call refused before any transfer ran) and, until a
# person settles them, ``foreign`` (its nonce went to another extrinsic), ``unknown`` (included, its outcome
# unreadable) and ``mismatch`` (paid, not as planned). A person's decision makes ``foreign`` and ``unknown``
# ``finalized`` (they landed) or ``void`` (they paid nothing).
BATCH_PREPARED, BATCH_SUBMITTED = "prepared", "submitted"
BATCH_FINALIZED, BATCH_FAILED, BATCH_EXPIRED, BATCH_BLOCKED = "finalized", "failed", "expired", "blocked"
BATCH_FOREIGN, BATCH_UNKNOWN, BATCH_MISMATCH, BATCH_VOID = "foreign", "unknown", "mismatch", "void"
# Resolutions, never stored: still inside its window and not final; or the chain could not be read.
BATCH_PENDING, BATCH_UNREADABLE = "pending", "unreadable"
UNRESOLVED = (BATCH_PREPARED, BATCH_SUBMITTED)
NEEDS_PERSON = (BATCH_FOREIGN, BATCH_UNKNOWN, BATCH_MISMATCH)
# Batches whose nonce is spent on chain, by their own extrinsic or (``foreign``, ``void``) another's.
NONCE_SPENT = (BATCH_FINALIZED, BATCH_FAILED, BATCH_BLOCKED, BATCH_FOREIGN, BATCH_UNKNOWN, BATCH_MISMATCH,
               BATCH_VOID)
# Batches that moved the collector's stake.
PAID = (BATCH_FINALIZED, BATCH_MISMATCH)
# What an obligation's journal row says once it has left ``due``.
PAST_DUE = (RESERVED, SUBMITTED, FINALIZED, RECONCILED)
IN_FLIGHT = (RESERVED, SUBMITTED)

_TABLES = """
CREATE TABLE IF NOT EXISTS payout_obligations(
    obligation_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, work_period INTEGER NOT NULL, part INTEGER NOT NULL,
    hotkey TEXT NOT NULL, coldkey TEXT NOT NULL, amount_rao INTEGER NOT NULL, state TEXT NOT NULL,
    batch_id TEXT, attempts INTEGER NOT NULL DEFAULT 0, updated_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS payout_obligations_batch ON payout_obligations(batch_id);
CREATE TABLE IF NOT EXISTS payout_batches(
    batch_id TEXT PRIMARY KEY, pass_day TEXT NOT NULL, state TEXT NOT NULL, transfers TEXT NOT NULL,
    nonce INTEGER, era_block INTEGER, era_period INTEGER, extrinsic_hash TEXT, block_number INTEGER,
    block_hash TEXT, fee_rao INTEGER, events TEXT, detail TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS payout_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS payout_decisions(
    at REAL NOT NULL, kind TEXT NOT NULL, target TEXT NOT NULL, decision TEXT NOT NULL, evidence TEXT NOT NULL);
"""
# Columns added to a table after it was first released: (table, column, declaration). A journal that lacks
# them gets them all in one transaction (a read-only journal: in its in-memory snapshot).
_ADDED_COLUMNS = (
    ("payout_batches", "receipted", "INTEGER NOT NULL DEFAULT 0"),
    # The account that signed the batch when it is not the collector's coldkey (its proxy); NULL otherwise.
    ("payout_batches", "payer", "TEXT"),
)


class PayoutError(RuntimeError):
    """The pass cannot go on safely; nothing more is sent."""


class ChainReadError(PayoutError):
    """A chain read that cannot be right (a node's error decodes as the storage's
    empty default, a block that cannot be fetched): nothing is settled on it."""


class PoolRejected(PayoutError):
    """The node refused a signed batch into its transaction pool: it was never
    imported, so never gossiped, and can never land. Its obligations are due
    again at once."""


@dataclass(frozen=True, slots=True)
class PayoutConfig:
    netuid: int
    collector_coldkey: str
    collector_hotkey: str
    # The floor per destination in alpha rao, given; None: the chain's minimum stake at the pass's price
    # (``transfer_floor``). Either way never below the chain's transfer minimum.
    min_transfer_rao: int | None = None
    batch_size: int = DEFAULT_BATCH_SIZE
    reserve_rao: int = 0
    era_period: int = DEFAULT_ERA_PERIOD
    price_margin: float = DEFAULT_PRICE_MARGIN
    # The account that signs when it is not the collector's coldkey: its ``PAYER_PROXY_TYPE`` proxy, with no
    # delay. None: the collector's coldkey signs.
    payer: str | None = None

    @property
    def signing_account(self) -> str:
        """The account whose key signs a batch, and whose nonce the journal follows."""
        return self.payer or self.collector_coldkey

    def __post_init__(self) -> None:
        for name in ("netuid", "batch_size", "reserve_rao", "era_period"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a whole number >= 0, got {value!r}")
        given = self.min_transfer_rao
        if given is not None and (isinstance(given, bool) or not isinstance(given, int) or given < 0):
            raise ValueError(f"min_transfer_rao must be None or a whole number >= 0, got {given!r}")
        if not 1 <= self.batch_size <= MAX_BATCH_SIZE:
            raise ValueError(f"batch_size must be from 1 to {MAX_BATCH_SIZE} (the most a batch_all of transfers "
                             f"may hold at runtime spec 497), got {self.batch_size}")
        if self.era_period < 4 or self.era_period & (self.era_period - 1):
            raise ValueError(f"era_period must be a power of two of at least 4, got {self.era_period}")
        margin = self.price_margin
        if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not 0.0 <= margin <= 10.0:
            raise ValueError(f"price_margin must be a number from 0 to 10, got {margin!r}")  # NaN fails too
        if not self.collector_coldkey or not self.collector_hotkey:
            raise ValueError("the collector's coldkey and hotkey are both needed")
        if self.payer is not None and (not isinstance(self.payer, str) or not self.payer
                                       or self.payer in (self.collector_coldkey, self.collector_hotkey)):
            raise ValueError("payer is None (the collector's coldkey signs) or another account: its proxy, "
                             f"got {self.payer!r}")

    def to_dict(self) -> dict:
        return {"netuid": self.netuid, "collector_coldkey": self.collector_coldkey,
                "collector_hotkey": self.collector_hotkey, "min_transfer_given_rao": self.min_transfer_rao,
                "batch_size": self.batch_size, "reserve_rao": self.reserve_rao, "era_period": self.era_period,
                "price_margin": self.price_margin, "payer": self.payer}


def alpha_worth(tao_rao: int, price_rao: int, margin: float) -> int:
    """The alpha rao worth ``tao_rao`` TAO rao at ``price_rao`` (TAO rao per
    alpha), raised by ``margin``, rounded up: exact."""
    if isinstance(price_rao, bool) or not isinstance(price_rao, int) or price_rao <= 0:
        raise ChainReadError(f"the alpha price must be a positive number of TAO rao, got {price_rao!r}")
    return math.ceil(Fraction(int(tao_rao)) * (1 + Fraction(str(margin))) * RAO_PER_ALPHA / price_rao)


def transfer_floor(given_rao: int | None, price_rao: int, margin: float) -> dict:
    """The floor per destination at a pass, in alpha rao, and where it came
    from: the chain's minimum stake (``DEFAULT_MIN_STAKE_TAO_RAO``) at
    ``price_rao`` raised by ``margin``, or ``given_rao``; never below the
    chain's transfer minimum at the same price and margin."""
    minimum = alpha_worth(DEFAULT_MIN_TRANSFER_TAO_RAO, price_rao, margin)
    if given_rao is None:
        floor = alpha_worth(DEFAULT_MIN_STAKE_TAO_RAO, price_rao, margin)
        source = f"the chain's minimum stake (DefaultMinStake, 0.002 TAO) at the subnet price, +{margin:.0%}"
    else:
        floor, source = int(given_rao), "--min-transfer"
    if floor < minimum:
        floor = minimum
        source += (f", raised to the chain's transfer minimum (DefaultMinTransfer, 0.0001 TAO) at the subnet "
                   f"price, +{margin:.0%}")
    return {"alpha_rao": floor, "tao": float(Fraction(floor * price_rao, RAO_PER_ALPHA * RAO_PER_ALPHA)),
            "source": source, "chain_transfer_minimum_rao": minimum}


@dataclass(frozen=True, slots=True)
class Transfer:
    """One ``transfer_stake`` of the collector's stake to ``coldkey``."""

    coldkey: str
    amount_rao: int
    obligation_ids: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"coldkey": self.coldkey, "amount_rao": self.amount_rao,
                "obligation_ids": list(self.obligation_ids)}


@dataclass(frozen=True, slots=True)
class Inclusion:
    """Where a batch landed and what it did: its events normalized to
    ``{"module", "event", "attributes"}``. ``success``: True with an
    ``ExtrinsicSuccess`` event, False with an ``ExtrinsicFailed`` one, None when
    its events say neither (unreadable). ``fee_rao`` is TAO."""

    block_number: int
    block_hash: str
    success: bool | None
    events: tuple[Mapping, ...] = ()
    fee_rao: int | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class SignedBatch:
    extrinsic_hash: str
    nonce: int
    era_block: int
    era_period: int
    payload: object = None


class PayoutChain(Protocol):
    """What the payer reads of the chain, and the one write: ``submit``. Every
    read raises ``ChainReadError`` rather than return a value it cannot trust."""

    async def finalized_block(self) -> int: ...

    async def collector_stake_rao(self, block: int) -> int: ...

    async def payer_nonce(self, block: int) -> int:
        """The nonce of the account that signs: the collector's coldkey, or its payer."""
        ...

    async def collector_proxies(self, block: int) -> Sequence[Mapping]:
        """The proxies of the collector's coldkey: ``{"delegate", "proxy_type",
        "delay"}`` each. Read only when a payer signs."""
        ...

    async def hotkey_owner(self, hotkey: str, block: int) -> str | None: ...

    async def subnet_owner(self, block: int) -> tuple[str, str | None]: ...

    async def block_at(self, at: float) -> int: ...

    async def find_extrinsic(self, extrinsic_hash: str, first_block: int, last_block: int) -> Inclusion | None: ...

    async def alpha_price_rao(self, block: int) -> int: ...

    async def max_extrinsic_weight(self) -> tuple[int, int | None] | None: ...

    async def submit(self, signed: SignedBatch) -> None: ...


class Signer(Protocol):
    # The collector's coldkey, whose stake the batch moves; and the account whose key signs it: the same
    # one, or its payer (``account`` may be absent on a signer that is the coldkey itself).
    coldkey: str
    account: str

    async def sign(self, transfers: Sequence[Transfer], *, nonce: int, era_block: int,
                   era_period: int) -> SignedBatch: ...

    async def declared_weight(self, transfers: Sequence[Transfer], *, nonce: int, era_block: int,
                              era_period: int) -> tuple[int, int | None]: ...


# -- the journal ---------------------------------------------------------------------------------------------------


def _migrate(db: sqlite3.Connection) -> None:
    db.executescript(_TABLES)
    db.execute("BEGIN IMMEDIATE")
    try:
        for table, column, declaration in _ADDED_COLUMNS:
            if column not in {row[1] for row in db.execute(f"PRAGMA table_info({table})")}:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
    except BaseException:
        db.execute("ROLLBACK")
        raise
    db.execute("COMMIT")


class Journal:
    """Every obligation past ``due`` and every batch, in one SQLite file that one
    payer holds at a time (an exclusive lock beside it). ``read_only`` (a dry
    run) works on a snapshot in memory, never the file and with no lock: a dry
    run settles and plans in it as an execution would, and writes nothing. A
    file that does not exist reads empty (``exists`` says so)."""

    def __init__(self, path: str | Path, *, read_only: bool = False, clock=time.time) -> None:
        self.path, self.read_only, self.clock = Path(path), read_only, clock
        self._lock = None
        self.exists = self.path.exists()
        if read_only:
            self.db = sqlite3.connect(":memory:", isolation_level=None)
            if self.exists:
                source = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
                try:
                    source.backup(self.db)
                finally:
                    source.close()
            _migrate(self.db)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = open(f"{self.path}.lock", "a+")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._lock.close()
            raise PayoutError(f"another payer holds {self.path}") from exc
        self.db = sqlite3.connect(self.path, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        # On macOS fsync() leaves writes in the drive's cache; F_FULLFSYNC does not. A batch's hash must be
        # on disk before the batch is sent.
        self.db.execute("PRAGMA fullfsync=ON")
        self.db.execute("PRAGMA checkpoint_fullfsync=ON")
        _migrate(self.db)

    def snapshot(self) -> Journal:
        """A read-only copy in memory: what a dry run works on."""
        copy = object.__new__(Journal)
        copy.path, copy.read_only, copy.clock, copy._lock, copy.exists = self.path, True, self.clock, None, self.exists
        copy.db = sqlite3.connect(":memory:", isolation_level=None)
        self.db.backup(copy.db)
        _migrate(copy.db)
        return copy

    def close(self) -> None:
        self.db.close()
        if self._lock is not None and not self._lock.closed:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
            self._lock.close()

    @contextlib.contextmanager
    def _transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self.db
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.db.execute("COMMIT")

    def _decide(self, db, kind: str, target: str, decision: str, evidence: str) -> None:
        db.execute("INSERT INTO payout_decisions(at, kind, target, decision, evidence) VALUES(?,?,?,?,?)",
                   (self.clock(), kind, target, decision, evidence))

    # -- what the journal knows of the collector's nonce

    def meta(self) -> dict[str, str]:
        return {key: value for key, value in self.db.execute("SELECT key, value FROM payout_meta")}

    def initialise(self, *, collector_coldkey: str, netuid: int, nonce: int, reason: str,
                   payer: str | None = None) -> None:
        """Start a journal at the signing account's nonce on chain: the only way
        a journal comes to pay. ``payer`` is that account when it is not the
        collector's coldkey. ``reason`` is kept (a first journal, say)."""
        if self.meta():
            raise PayoutError("this journal is initialised already: re-align it with resync")
        if not str(reason).strip():
            raise PayoutError("say why this journal starts here")
        if payer is not None and (not str(payer) or str(payer) == str(collector_coldkey)):
            raise PayoutError("a payer is an account other than the collector's coldkey")
        with self._transaction() as db:
            for key, value in (("collector_coldkey", str(collector_coldkey)), ("netuid", str(int(netuid))),
                               ("base_nonce", str(int(nonce))), ("initialised_at", repr(float(self.clock())))):
                db.execute("INSERT INTO payout_meta(key, value) VALUES(?, ?)", (key, value))
            if payer is not None:
                db.execute("INSERT INTO payout_meta(key, value) VALUES('payer', ?)", (str(payer),))
            self._decide(db, "initialise", str(collector_coldkey),
                         f"nonce {int(nonce)}" + ("" if payer is None else f" of payer {payer}"), str(reason))

    def payer(self) -> str | None:
        """The account this journal's batches are signed by when it is not the
        collector's coldkey; None when the coldkey signs."""
        return self.meta().get("payer") or None

    def change_payer(self, *, payer: str | None, nonce: int, reason: str) -> str | None:
        """A person's decision: another account signs from now on (``payer``,
        or None for the collector's coldkey itself), and its nonce on chain is
        ``nonce``. Refused while a batch's fate is unknown: it is the account
        that signed it that tells. Returns the payer before."""
        meta = self.meta()
        if not meta:
            raise PayoutError("this journal is not initialised")
        if not str(reason).strip():
            raise PayoutError("say why another account signs, and what was checked on the chain")
        if self.unresolved():
            raise PayoutError("batches of unknown fate: run a pass with the account that signed them to settle "
                              "them first")
        before = meta.get("payer") or None
        payer = None if payer is None else str(payer)
        if payer == before:
            raise PayoutError(f"this journal's payer is {before or 'the collector coldkey'} already")
        if payer is not None and (not payer or payer == meta["collector_coldkey"]):
            raise PayoutError("a payer is an account other than the collector's coldkey")
        with self._transaction() as db:
            db.execute("DELETE FROM payout_meta WHERE key='payer'")
            if payer is not None:
                db.execute("INSERT INTO payout_meta(key, value) VALUES('payer', ?)", (payer,))
            db.execute("UPDATE payout_meta SET value=? WHERE key='base_nonce'", (str(int(nonce)),))
            self._decide(db, "change-payer", meta["collector_coldkey"],
                         f"{before or 'the collector coldkey'} -> {payer or 'the collector coldkey'}, "
                         f"nonce {int(nonce)}", str(reason))
        return before

    def resync(self, *, nonce: int, reason: str) -> int:
        """A person's decision, after checking what the collector's key signed
        that this journal did not: expect ``nonce`` next. Returns the nonce it
        expected before."""
        meta = self.meta()
        if not meta:
            raise PayoutError("this journal is not initialised")
        if not str(reason).strip():
            raise PayoutError("say what was checked on the chain")
        if self.unresolved():
            raise PayoutError("batches of unknown fate: run a pass to settle them first")
        expected = self.expected_nonce()
        if int(nonce) < expected:
            raise PayoutError(f"the chain's nonce {nonce} is below the {expected} this journal has seen spent")
        with self._transaction() as db:
            db.execute("UPDATE payout_meta SET value=? WHERE key='base_nonce'", (str(int(nonce)),))
            self._decide(db, "resync", meta["collector_coldkey"], f"nonce {expected} -> {int(nonce)}", str(reason))
        return expected

    def expected_nonce(self) -> int | None:
        """The signing account's nonce on chain once every batch this journal
        knows is settled: None for a journal never initialised. Only batches
        that account signed count: another payer's nonces are another count."""
        meta = self.meta()
        if "base_nonce" not in meta:
            return None
        marks = ",".join("?" * len(NONCE_SPENT))
        payer = meta.get("payer") or None
        mine, args = ("payer IS NULL", ()) if payer is None else ("payer = ?", (payer,))
        spent = self.db.execute(f"SELECT MAX(nonce) FROM payout_batches WHERE nonce IS NOT NULL AND {mine} AND "
                                f"state IN ({marks})", (*args, *NONCE_SPENT)).fetchone()[0]
        return max(int(meta["base_nonce"]), 0 if spent is None else int(spent) + 1)

    def decisions(self) -> list[dict]:
        return [{"at": row[0], "kind": row[1], "target": row[2], "decision": row[3], "evidence": row[4]}
                for row in self.db.execute("SELECT at, kind, target, decision, evidence FROM payout_decisions "
                                           "ORDER BY at")]

    # -- obligations

    def rows(self, obligation_ids: Iterable[str]) -> dict[str, dict]:
        ids = list(obligation_ids)
        out: dict[str, dict] = {}
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            marks = ",".join("?" * len(chunk))
            for row in self.db.execute(
                    f"SELECT obligation_id, coldkey, amount_rao, state, batch_id, attempts FROM payout_obligations "
                    f"WHERE obligation_id IN ({marks})", chunk):
                out[row[0]] = {"coldkey": row[1], "amount_rao": row[2], "state": row[3], "batch_id": row[4],
                               "attempts": row[5]}
        return out

    def due_rows(self) -> dict[str, dict]:
        """Every obligation the journal holds as due again (released by a
        batch that paid nothing), whatever its age."""
        return {row[0]: {"task_id": row[1], "work_period": row[2], "hotkey": row[3], "coldkey": row[4],
                         "amount_rao": row[5], "attempts": row[6]}
                for row in self.db.execute("SELECT obligation_id, task_id, work_period, hotkey, coldkey, amount_rao, "
                                           "attempts FROM payout_obligations WHERE state=?", (DUE,))}

    def in_flight_rao(self) -> int:
        marks = ",".join("?" * len(IN_FLIGHT))
        return int(self.db.execute(f"SELECT COALESCE(SUM(amount_rao), 0) FROM payout_obligations "
                                   f"WHERE state IN ({marks})", IN_FLIGHT).fetchone()[0])

    def coldkey_attempts(self) -> dict[str, int]:
        """Each coldkey with a due obligation whose transfer failed on chain,
        and the most times one failed."""
        return {coldkey: int(count) for coldkey, count in self.db.execute(
            "SELECT coldkey, MAX(attempts) FROM payout_obligations WHERE state=? AND attempts > 0 GROUP BY coldkey",
            (DUE,))}

    def clear_held(self, *, evidence: str, coldkey: str | None = None, obligation_ids: Iterable[str] = ()) -> int:
        """A person's decision on a coldkey held after ``MAX_ATTEMPTS`` failed
        transfers (the destination's problem fixed), or on given obligations:
        plan them again. Returns how many due obligations were cleared."""
        ids = list(obligation_ids)
        if not str(evidence).strip():
            raise PayoutError("say what was checked")
        if coldkey is None and not ids:
            raise PayoutError("name a coldkey or obligations to clear")
        now = self.clock()
        cleared = 0
        with self._transaction() as db:
            if coldkey is not None:
                cleared += db.execute("UPDATE payout_obligations SET attempts=0, updated_at=? WHERE coldkey=? "
                                      "AND state=? AND attempts > 0", (now, coldkey, DUE)).rowcount
            for obligation_id in ids:
                cleared += db.execute("UPDATE payout_obligations SET attempts=0, updated_at=? WHERE obligation_id=? "
                                      "AND state=? AND attempts > 0", (now, obligation_id, DUE)).rowcount
            self._decide(db, "clear", coldkey or ",".join(ids), f"{cleared} obligation(s) cleared", str(evidence))
        return cleared

    # -- batches

    def batch(self, batch_id: str) -> dict | None:
        found = self.batches("batch_id = ?", (batch_id,))
        return found[0] if found else None

    def unresolved(self) -> list[dict]:
        marks = ",".join("?" * len(UNRESOLVED))
        return self.batches(f"state IN ({marks})", UNRESOLVED)

    def needs_person(self) -> list[dict]:
        """Batches waiting on a person's decision (``settle_by_hand``): until
        each is settled, no pass sends anything."""
        marks = ",".join("?" * len(NEEDS_PERSON))
        return self.batches(f"state IN ({marks})", NEEDS_PERSON)

    def unreported(self) -> list[dict]:
        """Batches whose fate is known and that no written receipt lists yet."""
        marks = ",".join("?" * len(UNRESOLVED))
        return self.batches(f"receipted = 0 AND state NOT IN ({marks})", UNRESOLVED)

    def mark_receipted(self, batch_ids: Iterable[str]) -> None:
        """A receipt listing these batches was written."""
        marks = ",".join("?" * len(UNRESOLVED))
        with self._transaction() as db:
            for batch_id in batch_ids:
                db.execute(f"UPDATE payout_batches SET receipted=1 WHERE batch_id=? AND state NOT IN ({marks})",
                           (batch_id, *UNRESOLVED))

    def known_hashes(self) -> set[str]:
        return {str(row[0]).lower() for row in self.db.execute(
            "SELECT extrinsic_hash FROM payout_batches WHERE extrinsic_hash IS NOT NULL")}

    def settle_by_hand(self, batch_id: str, *, landed: bool, evidence: str) -> None:
        """A person's decision on a batch that stopped the payer, after reading
        the chain: it ``landed`` (its transfers were made: paid) or not (it
        paid nothing: its obligations are due again). A ``mismatch`` batch
        landed by definition: it is settled once its destinations are checked."""
        batch = self.batch(batch_id)
        if batch is None or batch["state"] not in NEEDS_PERSON:
            raise PayoutError(f"batch {batch_id} is not waiting on a decision")
        if not str(evidence).strip():
            raise PayoutError("say what was read on the chain (extrinsic, block, events)")
        if batch["state"] == BATCH_MISMATCH and not landed:
            raise PayoutError(f"batch {batch_id} landed (its events are on chain): settle it as landed once its "
                              "destinations are checked")
        now = self.clock()
        with self._transaction() as db:
            if landed:
                db.execute("UPDATE payout_batches SET state=?, detail=?, updated_at=? WHERE batch_id=?",
                           (BATCH_FINALIZED, f"{batch['detail']}; settled by hand as landed: {evidence}", now,
                            batch_id))
                db.execute("UPDATE payout_obligations SET state=?, updated_at=? WHERE batch_id=? AND state IN (?,?)",
                           (FINALIZED, now, batch_id, RESERVED, SUBMITTED))
            else:
                db.execute("UPDATE payout_batches SET state=?, detail=?, updated_at=? WHERE batch_id=?",
                           (BATCH_VOID, f"{batch['detail']}; settled by hand as paying nothing: {evidence}", now,
                            batch_id))
                db.execute("UPDATE payout_obligations SET state=?, batch_id=NULL, updated_at=? WHERE batch_id=?",
                           (DUE, now, batch_id))
            self._decide(db, "settle", batch_id, "landed" if landed else "paid nothing", str(evidence))

    def batches(self, where: str = "1", args: Sequence = ()) -> list[dict]:
        columns = ("batch_id", "pass_day", "state", "transfers", "nonce", "era_block", "era_period",
                   "extrinsic_hash", "block_number", "block_hash", "fee_rao", "events", "detail", "created_at",
                   "receipted", "payer")
        out = []
        for row in self.db.execute(f"SELECT {', '.join(columns)} FROM payout_batches WHERE {where} "
                                   f"ORDER BY created_at, batch_id", tuple(args)):
            item = dict(zip(columns, row))
            item["transfers"] = json.loads(item["transfers"])
            item["events"] = None if item["events"] is None else json.loads(item["events"])
            out.append(item)
        return out

    def reserve(self, batch_id: str, pass_day: date, transfers: Sequence[Transfer],
                obligations: Mapping[str, Obligation], coldkeys: Mapping[str, str]) -> None:
        """Every obligation of ``transfers`` from due to reserved, under a new
        batch, in one transaction. An obligation the journal holds past due,
        or with another amount or destination than it was first reserved
        with, refuses the whole batch."""
        now = self.clock()
        with self._transaction() as db:
            for transfer in transfers:
                for obligation_id in transfer.obligation_ids:
                    o = obligations[obligation_id]
                    changed = db.execute(
                        "INSERT INTO payout_obligations(obligation_id, task_id, work_period, part, hotkey, coldkey, "
                        "amount_rao, state, batch_id, attempts, updated_at) VALUES(?,?,?,?,?,?,?,?,?,0,?) "
                        "ON CONFLICT(obligation_id) DO UPDATE SET state=excluded.state, batch_id=excluded.batch_id, "
                        "updated_at=excluded.updated_at WHERE payout_obligations.state=? "
                        "AND payout_obligations.amount_rao=excluded.amount_rao "
                        "AND payout_obligations.coldkey=excluded.coldkey",
                        (obligation_id, o.task_id, o.work_period, o.part, o.hotkey, coldkeys[obligation_id],
                         o.amount_rao, RESERVED, batch_id, now, DUE)).rowcount
                    if changed != 1:
                        raise PayoutError(f"obligation {obligation_id} is past due in the journal, or its amount "
                                          "or destination is not the one first reserved")
            db.execute("INSERT INTO payout_batches(batch_id, pass_day, state, transfers, created_at, updated_at) "
                       "VALUES(?,?,?,?,?,?)",
                       (batch_id, pass_day.isoformat(), BATCH_PREPARED,
                        json.dumps([t.to_dict() for t in transfers], sort_keys=True), now, now))

    def mark_submitted(self, batch_id: str, signed: SignedBatch) -> None:
        """Before the batch is sent: what will let a later pass find it, and
        the payer that signed it (how its outcome is read, and whose nonce it
        spent)."""
        now = self.clock()
        payer = self.payer()
        with self._transaction() as db:
            changed = db.execute("UPDATE payout_batches SET state=?, nonce=?, era_block=?, era_period=?, "
                                 "extrinsic_hash=?, payer=?, updated_at=? WHERE batch_id=? AND state=?",
                                 (BATCH_SUBMITTED, signed.nonce, signed.era_block, signed.era_period,
                                  signed.extrinsic_hash, payer, now, batch_id, BATCH_PREPARED)).rowcount
            if changed != 1:
                raise PayoutError(f"batch {batch_id} is not prepared")
            db.execute("UPDATE payout_obligations SET state=?, updated_at=? WHERE batch_id=?",
                       (SUBMITTED, now, batch_id))

    def _land(self, db, batch_id: str, state: str, inclusion: Inclusion | None, detail: str, now: float) -> None:
        db.execute("UPDATE payout_batches SET state=?, block_number=?, block_hash=?, fee_rao=?, events=?, "
                   "detail=?, updated_at=? WHERE batch_id=?",
                   (state, None if inclusion is None else inclusion.block_number,
                    None if inclusion is None else inclusion.block_hash,
                    None if inclusion is None else inclusion.fee_rao,
                    None if inclusion is None else json.dumps(list(inclusion.events), sort_keys=True, default=str),
                    detail, now, batch_id))

    def mark_paid(self, batch_id: str, inclusion: Inclusion, *, reconciled: bool, detail: str) -> None:
        """Paid. Events that do not match the plan make it ``mismatch``: paid,
        and a stop for a person."""
        now = self.clock()
        with self._transaction() as db:
            self._land(db, batch_id, BATCH_FINALIZED if reconciled else BATCH_MISMATCH, inclusion, detail, now)
            db.execute("UPDATE payout_obligations SET state=?, updated_at=? WHERE batch_id=?",
                       (RECONCILED if reconciled else FINALIZED, now, batch_id))

    def mark_released(self, batch_id: str, state: str, detail: str, inclusion: Inclusion | None = None) -> None:
        """The batch paid nothing (failed, blocked, expired or never sent): its
        obligations are due again, their destinations and amounts kept. Only
        a failure of the transfers on chain counts as a failed attempt: a
        payer's proxy call refused (``blocked``) says nothing of a destination."""
        now = self.clock()
        with self._transaction() as db:
            self._land(db, batch_id, state, inclusion, detail, now)
            db.execute("UPDATE payout_obligations SET state=?, batch_id=NULL, attempts=attempts+?, updated_at=? "
                       "WHERE batch_id=?", (DUE, 1 if state == BATCH_FAILED else 0, now, batch_id))

    def mark_unknown(self, batch_id: str, inclusion: Inclusion, detail: str) -> None:
        """Included, its outcome unreadable: its obligations stay sent (never
        paid twice) until a person decides."""
        now = self.clock()
        with self._transaction() as db:
            self._land(db, batch_id, BATCH_UNKNOWN, inclusion, detail, now)

    def mark_foreign(self, batch_id: str, detail: str) -> None:
        """The batch's nonce was used by another extrinsic: its obligations stay
        sent (never paid twice) until a person decides."""
        now = self.clock()
        with self._transaction() as db:
            db.execute("UPDATE payout_batches SET state=?, detail=?, updated_at=? WHERE batch_id=?",
                       (BATCH_FOREIGN, detail, now, batch_id))


# -- planning --------------------------------------------------------------------------------------------------------


def _age(obligation: Obligation) -> tuple:
    return (obligation.due_at, obligation.earned_at, obligation.work_period, obligation.part, obligation.task_id,
            obligation.hotkey, obligation.obligation_id)


def plan_transfers(candidates: Sequence[tuple[Obligation, str]], *, available_rao: int,
                   min_transfer_rao: int) -> tuple[list[Transfer], list[Obligation], list[Obligation]]:
    """(transfers, deferred, unfunded) of (obligation, destination coldkey)
    pairs. A destination owed less than ``min_transfer_rao`` in all is
    deferred. The others are funded in the order of their oldest obligation
    while ``available_rao`` lasts. The first that does not fit whole is paid
    the oldest of its obligations that fit, if they reach the minimum, and
    funding stops there: the rest of it, and every destination after, are
    unfunded."""
    groups: dict[str, list[Obligation]] = defaultdict(list)
    for obligation, coldkey in candidates:
        groups[coldkey].append(obligation)
    transfers: list[Transfer] = []
    deferred: list[Obligation] = []
    unfunded: list[Obligation] = []
    left = int(available_rao)
    stopped = False
    for coldkey, group in sorted(groups.items(), key=lambda kv: (min(_age(o) for o in kv[1]), kv[0])):
        group.sort(key=_age)
        total = sum(o.amount_rao for o in group)
        if total < min_transfer_rao:
            deferred.extend(group)
            continue
        if stopped:
            unfunded.extend(group)
            continue
        if total <= left:
            transfers.append(Transfer(coldkey=coldkey, amount_rao=total,
                                      obligation_ids=tuple(o.obligation_id for o in group)))
            left -= total
            continue
        stopped = True
        taken, sum_taken = 0, 0
        while taken < len(group) and sum_taken + group[taken].amount_rao <= left:
            sum_taken += group[taken].amount_rao
            taken += 1
        if taken and sum_taken >= min_transfer_rao:
            transfers.append(Transfer(coldkey=coldkey, amount_rao=sum_taken,
                                      obligation_ids=tuple(o.obligation_id for o in group[:taken])))
            left -= sum_taken
            unfunded.extend(group[taken:])
        else:
            unfunded.extend(group)
    return transfers, deferred, unfunded


def plan_digest(transfers: Sequence[Transfer]) -> str:
    """What the owner confirms besides the total: the destinations, amounts
    and obligations of a plan, hashed (16 hex digits)."""
    body = json.dumps(sorted([t.coldkey, int(t.amount_rao), sorted(t.obligation_ids)] for t in transfers),
                      separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def batches_of(transfers: Sequence[Transfer], size: int, *, alone: Collection[str] = ()) -> list[list[Transfer]]:
    """``transfers`` in batches of at most ``size``; a transfer to a coldkey in
    ``alone`` (one whose transfer failed before) in a batch of its own, so it
    cannot revert the others."""
    solo = [[t] for t in transfers if t.coldkey in alone]
    rest = [t for t in transfers if t.coldkey not in alone]
    return [list(rest[start:start + size]) for start in range(0, len(rest), size)] + solo


def _event_fields(event: Mapping, names: Sequence[str]) -> list | None:
    attributes = event.get("attributes")
    if isinstance(attributes, Mapping):
        return [attributes.get(name) for name in names]
    if isinstance(attributes, (list, tuple)) and len(attributes) >= len(names):
        return list(attributes[:len(names)])
    return None


def reconcile_events(transfers: Sequence[Mapping], inclusion: Inclusion, *, collector_coldkey: str,
                     collector_hotkey: str, netuid: int) -> tuple[bool, str]:
    """Whether a paid batch's events hold one ``StakeTransferred`` per transfer,
    from the collector, on its hotkey and subnet, to each destination. The
    event's fields are (origin coldkey, destination coldkey, hotkey, origin
    netuid, destination netuid, amount); its amount is a TAO value, not the
    alpha sent, so it is kept in the receipt and not compared."""
    want = Counter(str(t["coldkey"]) for t in transfers)
    got: Counter = Counter()
    for event in inclusion.events:
        if event.get("module") != "SubtensorModule" or event.get("event") != "StakeTransferred":
            continue
        fields = _event_fields(event, ("origin_coldkey", "destination_coldkey", "hotkey", "origin_netuid",
                                       "destination_netuid"))
        if fields is None:
            return False, f"a StakeTransferred event could not be read: {event.get('attributes')!r}"
        origin, destination, hotkey = (None if f is None else str(f) for f in fields[:3])
        try:
            subnets = {int(fields[3]), int(fields[4])}
        except (TypeError, ValueError):
            return False, f"a StakeTransferred event's subnets could not be read: {fields!r}"
        if origin != collector_coldkey or hotkey != collector_hotkey or subnets != {int(netuid)}:
            return False, f"a StakeTransferred event is not the collector's on subnet {netuid}: {fields!r}"
        got[destination] += 1
    if got != want:
        return False, f"StakeTransferred destinations {dict(got)} differ from the batch's {dict(want)}"
    return True, f"{sum(got.values())} StakeTransferred event(s), one per transfer"


def moved_stake(inclusion: Inclusion) -> bool:
    """Whether a batch's events show the collector's stake moving."""
    return any(e.get("module") == "SubtensorModule" and e.get("event") in ("StakeTransferred", "AlphaBurned")
               for e in inclusion.events)


def failed_on_chain(inclusion: Inclusion) -> bool:
    return any(e.get("module") == "System" and e.get("event") == "ExtrinsicFailed" for e in inclusion.events)


def _dispatch_ok(result) -> bool | None:
    """A decoded ``DispatchResult``: True for ``Ok``, False for ``Err``, None
    when it reads as neither."""
    if isinstance(result, Mapping) and len(result) == 1:
        return {"Ok": True, "Err": False}.get(next(iter(result)))
    if isinstance(result, (list, tuple)) and result and isinstance(result[0], str):
        return {"Ok": True, "Err": False}.get(result[0])
    if isinstance(result, str):
        return {"Ok": True, "Err": False}.get(result)
    return None


def proxy_results(events: Sequence[Mapping]) -> list[tuple[bool | None, object]]:
    """Each ``Proxy.ProxyExecuted`` event's inner result: (True for ``Ok``,
    False for ``Err``, None when unreadable; the result as decoded). A proxy
    call that ran its inner call succeeds whatever that call did: this event
    alone says whether the transfers were made."""
    found = []
    for event in events:
        if event.get("module") != "Proxy" or event.get("event") != "ProxyExecuted":
            continue
        fields = _event_fields(event, ("result",))
        result = None if fields is None else fields[0]
        found.append((_dispatch_ok(result), result))
    return found


# -- one pass ---------------------------------------------------------------------------------------------------------


async def resolve_batch(batch: Mapping, chain: PayoutChain) -> tuple[str, Inclusion | None, str]:
    """A batch whose fate is unknown, from the chain: ``finalized``, ``failed``,
    ``blocked``, ``expired``, ``foreign``, ``unknown``; or, settling nothing,
    ``pending`` (inside its window) or ``unreadable``. ``chain`` reads the
    nonce of the account that signed the batch."""
    if batch.get("extrinsic_hash") is None:
        # The hash is kept before anything is sent: without one, nothing was.
        return BATCH_EXPIRED, None, "never sent"
    nonce = int(batch["nonce"])
    era = int(batch["era_block"])
    last = era + int(batch["era_period"])
    proxied = batch.get("payer") is not None
    try:
        head = await chain.finalized_block()
        spent = await chain.payer_nonce(head)
        if spent < nonce:
            # The batch was signed at the nonce the chain had then: it can only have grown since.
            return BATCH_UNREADABLE, None, (f"the collector's nonce reads {spent} at finalized block {head}, below "
                                            f"the batch's {nonce}: not a state the chain can be in")
        if spent == nonce:
            if head > last:
                return BATCH_EXPIRED, None, f"nonce {nonce} unused at finalized block {head}, past its window ({last})"
            return BATCH_PENDING, None, f"nonce {nonce} unused at finalized block {head}, window open until {last}"
        found = await chain.find_extrinsic(str(batch["extrinsic_hash"]), era, min(head, last))
    except ChainReadError as exc:
        return BATCH_UNREADABLE, None, f"the chain could not be read: {exc}"
    if found is None:
        return BATCH_FOREIGN, None, (f"nonce {nonce} was spent by an extrinsic other than {batch['extrinsic_hash']}: "
                                     f"blocks {era} to {min(head, last)} do not hold it")
    if found.success is True and not proxied:
        return BATCH_FINALIZED, found, f"included in block {found.block_number}"
    if found.success is True:
        # A proxy call succeeds once it has run its inner call, whatever that call did.
        results = proxy_results(found.events)
        if len(results) == 1 and results[0][0] is True:
            return BATCH_FINALIZED, found, f"included in block {found.block_number}, its proxied call succeeded"
        if len(results) == 1 and results[0][0] is False and not moved_stake(found):
            return BATCH_FAILED, found, (f"included in block {found.block_number}, its proxied call failed and "
                                         f"moved no stake: {results[0][1]!r}")
        return BATCH_UNKNOWN, found, (f"included in block {found.block_number}, but its {len(results)} "
                                      "ProxyExecuted event(s) do not say whether the proxied call paid: a person "
                                      "must read the block")
    if found.success is False and failed_on_chain(found) and not moved_stake(found):
        if proxied:
            return BATCH_BLOCKED, found, (f"refused in block {found.block_number} before any transfer ran: "
                                          f"{found.error}. The payer's proxy call itself failed: check that it "
                                          f"still holds a {PAYER_PROXY_TYPE} proxy on the collector's coldkey, "
                                          "with no delay")
        return BATCH_FAILED, found, f"failed in block {found.block_number}: {found.error}"
    return BATCH_UNKNOWN, found, (f"included in block {found.block_number}, but its events do not say whether it "
                                  "paid: a person must read the block")


def _settle(journal: Journal, batch: Mapping, state: str, inclusion: Inclusion | None, detail: str,
            config: PayoutConfig) -> dict:
    """Write a resolution down; what the receipt says of it."""
    if state == BATCH_FINALIZED:
        reconciled, why = reconcile_events(batch["transfers"], inclusion, collector_coldkey=config.collector_coldkey,
                                           collector_hotkey=config.collector_hotkey, netuid=config.netuid)
        detail = f"{detail}; {why}"
        if not reconciled:
            state = BATCH_MISMATCH
            detail = f"{detail}: paid, not as planned; a person must check where the stake went"
        journal.mark_paid(batch["batch_id"], inclusion, reconciled=reconciled, detail=detail)
    elif state in (BATCH_FAILED, BATCH_BLOCKED, BATCH_EXPIRED):
        journal.mark_released(batch["batch_id"], state, detail, inclusion)
    elif state == BATCH_FOREIGN:
        journal.mark_foreign(batch["batch_id"], detail)
    elif state == BATCH_UNKNOWN:
        journal.mark_unknown(batch["batch_id"], inclusion, detail)
    return _batch_receipt(batch, state, inclusion, detail)


def _batch_receipt(batch: Mapping, state: str, inclusion: Inclusion | None, detail: str) -> dict:
    return {"batch_id": batch["batch_id"], "state": state, "nonce": batch.get("nonce"),
            "payer": batch.get("payer"),
            "extrinsic_hash": batch.get("extrinsic_hash"), "era_block": batch.get("era_block"),
            "era_period": batch.get("era_period"),
            "block_number": None if inclusion is None else inclusion.block_number,
            "block_hash": None if inclusion is None else inclusion.block_hash,
            "fee_tao_rao": None if inclusion is None else inclusion.fee_rao,
            "events": None if inclusion is None else list(inclusion.events),
            "transfers": list(batch["transfers"]), "detail": detail}


def _row_receipt(row: Mapping) -> dict:
    """A journal batch as a receipt lists it."""
    return {"batch_id": row["batch_id"], "state": row["state"], "nonce": row.get("nonce"),
            "payer": row.get("payer"),
            "extrinsic_hash": row.get("extrinsic_hash"), "era_block": row.get("era_block"),
            "era_period": row.get("era_period"), "block_number": row.get("block_number"),
            "block_hash": row.get("block_hash"), "fee_tao_rao": row.get("fee_rao"), "events": row.get("events"),
            "transfers": list(row["transfers"]), "detail": row.get("detail")}


async def destinations(obligations: Sequence[Obligation], chain: PayoutChain,
                       journal: Journal) -> tuple[dict[str, str], list[Obligation]]:
    """Each obligation's destination coldkey: the one the journal noted when it
    was first reserved, else the hotkey's owner at the end of its work period
    (``earn_at``). The obligations whose hotkey had no owner then are
    returned apart."""
    noted = journal.rows(o.obligation_id for o in obligations)
    blocks: dict[float, int] = {}
    owners: dict[tuple[str, int], str | None] = {}
    found: dict[str, str] = {}
    ownerless: list[Obligation] = []
    for obligation in obligations:
        row = noted.get(obligation.obligation_id)
        if row is not None:
            found[obligation.obligation_id] = row["coldkey"]
            continue
        if obligation.earn_at not in blocks:
            blocks[obligation.earn_at] = await chain.block_at(obligation.earn_at)
        key = (obligation.hotkey, blocks[obligation.earn_at])
        if key not in owners:
            owners[key] = await chain.hotkey_owner(*key)
        if owners[key]:
            found[obligation.obligation_id] = str(owners[key])
        else:
            ownerless.append(obligation)
    return found, ownerless


def collector_rails(collector_tasks: Mapping[str, int] | Collection[str]) -> dict[str, int]:
    """Each collector-rail task and its first work period on the rail (0 when
    only the task is named)."""
    if isinstance(collector_tasks, Mapping):
        return {str(task): int(start or 0) for task, start in collector_tasks.items()}
    return {str(task): 0 for task in collector_tasks}


def terms_dict(terms: PayTerms) -> dict:
    return {"lag_days": terms.lag_days, "pay_at_seconds": terms.pay_at_seconds, "hold_seconds": terms.hold_seconds}


async def run_pass(obligations: Iterable[Obligation], *, journal: Journal, execute: bool = False,
                   **kwargs) -> dict:
    """One pass: settle what is unknown, check the journal against the chain,
    then plan, then (``execute``) pay. Returns the receipt. A dry run works on
    a snapshot of the journal: the file is never written and nothing is
    signed. Executing pays only when ``confirm_rao`` and ``confirm_plan`` name
    the pass's total and plan digest exactly (the owner's go, read off a dry
    run); otherwise it stops before reserving anything, and says both."""
    if execute or journal.read_only:
        return await _pass(obligations, journal=journal, execute=execute, **kwargs)
    snapshot = journal.snapshot()
    try:
        return await _pass(obligations, journal=snapshot, execute=False, **kwargs)
    finally:
        snapshot.close()


async def recover(journal: Journal, chain: PayoutChain, config: PayoutConfig, receipt: dict, *,
                  execute: bool) -> tuple[int, int]:
    """Every batch whose fate is unknown, from the chain, before anything new
    is sent; each listed in ``receipt["recovered"]``. A dry run settles them in
    the journal's snapshot, so what it plans next is what an execution would.
    Returns (pending, unreadable): batches still in their window (nothing new
    may be sent) and batches the chain could not tell (nothing is settled or
    sent)."""
    pending = unreadable = 0
    for batch in journal.unresolved():
        state, inclusion, detail = await resolve_batch(batch, chain)
        if state in (BATCH_PENDING, BATCH_UNREADABLE):
            pending += state == BATCH_PENDING
            unreadable += state == BATCH_UNREADABLE
            receipt["recovered"].append(_batch_receipt(batch, state, None, detail))
            continue
        entry = _settle(journal, batch, state, inclusion, detail, config)
        if not execute:
            entry["detail"] = f"(would settle) {entry['detail']}"
        receipt["recovered"].append(entry)
    return pending, unreadable


def _stop(receipt: dict, why: str) -> None:
    if receipt["stopped"] is None:
        receipt["stopped"] = why


def journal_mismatch(journal: Journal, config: PayoutConfig) -> str | None:
    """Why an initialised journal is not this pass's: kept for another
    collector or subnet, or signed by another account. None when it is this
    pass's, or not initialised yet."""
    meta = journal.meta()
    if not meta:
        return None
    if meta.get("collector_coldkey") != config.collector_coldkey or meta.get("netuid") != str(config.netuid):
        return (f"the journal belongs to collector {meta.get('collector_coldkey')} on subnet "
                f"{meta.get('netuid')}, not {config.collector_coldkey} on {config.netuid}")
    kept = meta.get("payer") or None
    if kept != config.payer:
        return (f"the journal's batches are signed by {kept or 'the collector coldkey itself'}, not by "
                f"{config.payer or 'the collector coldkey itself'}: nothing is settled or sent. Name the account "
                "that signs (--payer), or hand the journal over to another with reliquary ledger journal-init "
                "--change-payer --reason ...")
    return None


async def check_journal(journal: Journal, chain: PayoutChain, config: PayoutConfig, receipt: dict, *,
                        pending: int, unreadable: int) -> tuple[int, int | None]:
    """What stops every send: a batch waiting on a person, one the chain could
    not tell, a journal never initialised or kept for another collector or
    signing account, and a signing account's nonce that is not the one the
    journal expects. Returns (the finalized head, the nonce the journal
    expects)."""
    waiting = journal.needs_person()
    if waiting:
        _stop(receipt, f"batch(es) {', '.join(b['batch_id'] + ' (' + b['state'] + ')' for b in waiting)} wait on "
                       "a person: nothing is sent until each is settled by hand (reliquary ledger settle), with what "
                       "the chain shows")
    if unreadable:
        _stop(receipt, f"{unreadable} batch(es) could not be read from the chain: nothing is settled or sent; "
                       "run again")
    meta = journal.meta()
    mismatch = journal_mismatch(journal, config)
    who = "collector" if config.payer is None else "payer"
    head = await chain.finalized_block()
    spent = await chain.payer_nonce(head)
    expected = journal.expected_nonce()
    receipt["nonce"] = {"chain": spent, "journal": expected, "at_block": head}
    if not meta:
        _stop(receipt, f"the journal {journal.path} is not initialised" + ("" if journal.exists else " (no such file)")
                       + ": it knows nothing of what was paid. Initialise it once, at the chain's nonce, with "
                         "reliquary ledger journal-init; restore the journal that paid instead, if there is one")
    elif mismatch is not None:
        _stop(receipt, mismatch)
    elif not pending and spent != expected:
        _stop(receipt, f"the {who}'s nonce is {spent} at block {head}; this journal expects {expected}: the "
                       f"{who}'s key signed an extrinsic this journal did not, or this journal is not the one "
                       f"that paid (restored, copied or new). Nothing is sent. Check the {who}'s extrinsics "
                       "(reliquary ledger find-nonce), then re-align with reliquary ledger journal-init --resync "
                       "--reason ...")
    if pending:
        _stop(receipt, f"{pending} batch(es) sent earlier may still land: nothing new is sent until they are final "
                       "or expired")
    return head, expected


async def check_collector(chain: PayoutChain, config: PayoutConfig, receipt: dict, head: int) -> str:
    """The collector is not the subnet owner's (coldkey or hotkey), its
    coldkey holds its hotkey, and a payer, when one signs, holds the proxy it
    signs through on that coldkey, with no delay; otherwise nothing is sent.
    Returns the subnet owner's coldkey."""
    owner_coldkey, owner_hotkey = await chain.subnet_owner(head)
    hotkey_holder = await chain.hotkey_owner(config.collector_hotkey, head)
    receipt["subnet_owner"] = {"coldkey": owner_coldkey, "hotkey": owner_hotkey}
    if config.collector_coldkey == owner_coldkey or config.collector_hotkey == owner_hotkey:
        _stop(receipt, "the collector is the subnet owner's (coldkey or hotkey): the collector must be a key of its "
                       "own")
    elif hotkey_holder != config.collector_coldkey:
        _stop(receipt, f"the collector's hotkey belongs to {hotkey_holder}, not to the collector's coldkey")
    if config.payer is not None:
        held = [dict(p) for p in await chain.collector_proxies(head) if str(p.get("delegate")) == config.payer]
        receipt["payer_proxies"] = held
        if config.payer == owner_coldkey:
            _stop(receipt, "the payer is the subnet owner's coldkey: the payer must be a key of its own")
        elif not any(str(p.get("proxy_type")) == PAYER_PROXY_TYPE and type(p.get("delay")) is int
                     and p["delay"] == 0 for p in held):
            has = ", ".join(f"{p.get('proxy_type')} (delay {p.get('delay')})" for p in held) or "none"
            _stop(receipt, f"the payer {config.payer} holds no {PAYER_PROXY_TYPE} proxy with no delay on the "
                           f"collector's coldkey at block {head} (it holds: {has}). The coldkey's holder signs "
                           f"Proxy.add_proxy(delegate {config.payer}, type {PAYER_PROXY_TYPE}, delay 0)")
    return owner_coldkey


async def send_batch(journal: Journal, chain: PayoutChain, config: PayoutConfig, batch_id: str,
                     signed: SignedBatch, *, wait_seconds: float, poll_seconds: float, clock,
                     sleep) -> tuple[dict, bool]:
    """Keep a reserved batch's hash, send it, and read its fate from the chain
    until it is known or ``wait_seconds`` pass. Returns (its receipt entry,
    whether its fate is known). A batch the node refuses into its pool was
    never sent: it is released at once (``expired``), its obligations due
    again, no attempt counted."""
    journal.mark_submitted(batch_id, signed)
    try:
        await chain.submit(signed)
    except PoolRejected as exc:
        detail = f"refused by the node's transaction pool, never sent: {exc}"
        journal.mark_released(batch_id, BATCH_EXPIRED, detail)
        return {**_batch_receipt(journal.batch(batch_id), BATCH_EXPIRED, None, detail), "refused_by_pool": True}, True
    except Exception as exc:  # noqa: BLE001 - the send's fate is read from the chain, never assumed
        logger.warning("batch %s: send raised %r; reading the chain for its fate", batch_id, exc)
    deadline = clock() + wait_seconds
    while True:
        batch = journal.batch(batch_id)
        state, inclusion, detail = await resolve_batch(batch, chain)
        if state not in (BATCH_PENDING, BATCH_UNREADABLE):
            return _settle(journal, batch, state, inclusion, detail, config), True
        if clock() >= deadline:
            return _batch_receipt(batch, state, None, f"not final after {wait_seconds:.0f} s ({detail}): the next "
                                                    "pass settles it"), False
        await sleep(poll_seconds)


def _fits(weight: tuple[int, int | None], limit: tuple[int, int | None]) -> bool:
    for used, most in zip(weight, limit):
        if used is not None and most is not None and Fraction(int(used)) > WEIGHT_HEADROOM * int(most):
            return False
    return True


async def fit_batch(group: Sequence[Transfer], signer: Signer, limit: tuple[int, int | None] | None, *,
                    nonce: int, era_block: int, era_period: int) -> tuple[list[Transfer], tuple | None]:
    """The longest head of ``group`` whose ``batch_all`` the runtime would
    admit: its declared weight (``Signer.declared_weight``, the node's fee
    query of the unsigned batch) under ``WEIGHT_HEADROOM`` of the per-extrinsic
    limit, in every dimension. Returns (that head, its declared weight); one
    transfer at least, even over the limit (the node then refuses it, and it
    is never sent)."""
    group = list(group)
    measure = getattr(signer, "declared_weight", None)
    if measure is None or limit is None:
        return group, None
    while True:
        weight = await measure(group, nonce=nonce, era_block=era_block, era_period=era_period)
        if len(group) == 1 or _fits(weight, limit):
            return group, weight
        shrink = min(Fraction(int(most)) * WEIGHT_HEADROOM / int(used)
                     for used, most in zip(weight, limit) if used and most is not None)
        group = group[:max(1, min(len(group) - 1, math.floor(len(group) * shrink)))]


def check_published(receipt: dict, unpublished: Collection[str] | None) -> None:
    """Stop while a receipt of an earlier pass lists a paid batch that the
    public index does not: until it is published, a journal lost or restored
    with it would not know that batch, and nothing would tell journal-init.
    ``unpublished`` None: the index was not read (a dry run without the
    bucket); the receipt says so."""
    receipt["unpublished_paid_batches"] = None if unpublished is None else sorted(unpublished)
    if unpublished:
        _stop(receipt, f"{len(unpublished)} paid batch(es) of earlier passes are in local receipts but not in the "
                       "published index: publish them first (reliquary ledger publish --execute). Until they are, a "
                       "journal lost or restored with them could not tell they were paid")


async def _pass(obligations: Iterable[Obligation], *, journal: Journal, chain: PayoutChain, config: PayoutConfig,
                collector_tasks: Mapping[str, int] | Collection[str], pass_day: date, terms: PayTerms, now: float,
                contract_tasks: Collection[str] = (), execute: bool = False, signer: Signer | None = None,
                confirm_rao: int | None = None,
                confirm_plan: str | None = None, wait_seconds: float = 600.0, poll_seconds: float = 12.0,
                clock=time.time, sleep=asyncio.sleep, unpublished: Collection[str] | None = None) -> dict:
    if execute:
        if signer is None:
            raise PayoutError("executing a pass needs a signer")
        if signer.coldkey != config.collector_coldkey:
            raise PayoutError("the signer's coldkey is not the collector's")
        if getattr(signer, "account", signer.coldkey) != config.signing_account:
            raise PayoutError("the signer's key is not the account this pass names to sign (the collector's "
                              "coldkey, or its payer)")
        if journal.read_only:
            raise PayoutError("executing a pass needs the journal open for writing")
    obligations = list(obligations)
    rails = collector_rails(collector_tasks)
    at = pay_instant(pass_day, terms)
    receipt: dict = {"schema": PAYOUT_RECEIPT_SCHEMA, "mode": MODE_EXECUTE if execute else MODE_DRY_RUN,
                     "pass_day": pass_day.isoformat(), "pass_at": at, "as_of": float(now), **config.to_dict(),
                     "terms": terms_dict(terms), "collector_rails": rails,
                     "unreported": [_row_receipt(b) for b in journal.unreported()],
                     "recovered": [], "batches": [], "stopped": None}

    # 1. What is not known yet, from the chain; then the journal against the chain; then the collector.
    # A journal kept for another collector or signing account is settled on nothing: this pass reads another
    # account's nonce, which says nothing of that journal's batches.
    mismatch = journal_mismatch(journal, config)
    if mismatch is None:
        pending, unreadable = await recover(journal, chain, config, receipt, execute=execute)
    else:
        _stop(receipt, mismatch)
        pending = unreadable = 0
    head, expected = await check_journal(journal, chain, config, receipt, pending=pending, unreadable=unreadable)
    owner_coldkey = await check_collector(chain, config, receipt, head)
    check_published(receipt, unpublished)

    # 2. The floor per destination, at the subnet's price at this head.
    price = await chain.alpha_price_rao(head)
    floor = transfer_floor(config.min_transfer_rao, price, config.price_margin)
    receipt.update({"min_transfer_rao": floor["alpha_rao"], "min_transfer_tao": floor["tao"],
                    "min_transfer_source": floor["source"],
                    "chain_transfer_minimum_rao": floor["chain_transfer_minimum_rao"],
                    "alpha_price_rao": price, "alpha_price_tao": price / RAO_PER_ALPHA,
                    "alpha_price_source": f"SwapRuntimeApi.current_alpha_price({config.netuid}) at finalized block "
                                          f"{head}"})

    # 3. What is due at this pass and the collector pays.
    due = [o for o in obligations if o.due_at <= at and state_at(o, now) == DUE]
    native = [o for o in due if o.task_id not in rails or o.work_period < rails[o.task_id]]
    mine = [o for o in due if o.task_id in rails and o.work_period >= rails[o.task_id]]
    unconfirmed_rail = [o for o in mine if o.archived_rail not in (None, "collector")]
    mine = [o for o in mine if o.archived_rail in (None, "collector")]
    contract_debt_unreconciled = [o for o in mine if o.task_id in contract_tasks]
    mine = [o for o in mine if o.task_id not in contract_tasks]
    unfrozen = [o for o in mine if o.rate_source != RATE_FROZEN]
    mine = [o for o in mine if o.rate_source == RATE_FROZEN]
    rows = journal.rows(o.obligation_id for o in mine)
    past = [o for o in mine if rows.get(o.obligation_id, {}).get("state", DUE) != DUE]
    open_ = [o for o in mine if rows.get(o.obligation_id, {}).get("state", DUE) == DUE]
    changed = [o for o in open_
               if o.obligation_id in rows and int(rows[o.obligation_id]["amount_rao"]) != o.amount_rao]
    changed_ids = {o.obligation_id for o in changed}
    open_ = [o for o in open_ if o.obligation_id not in changed_ids]
    listed = {o.obligation_id for o in obligations}
    journal_only = {oid: row for oid, row in journal.due_rows().items() if oid not in listed}
    found, ownerless = await destinations(open_, chain, journal)
    tried = journal.coldkey_attempts()
    refused = [o for o in open_ if tried.get(found.get(o.obligation_id), 0) >= MAX_ATTEMPTS]
    to_owner = [o for o in open_ if found.get(o.obligation_id) == owner_coldkey]
    held_ids = {o.obligation_id for o in refused + to_owner}
    payable = [o for o in open_ if o.obligation_id in found and o.obligation_id not in held_ids]
    stake = await chain.collector_stake_rao(head)
    in_flight = journal.in_flight_rao()
    available = max(0, stake - in_flight - config.reserve_rao)
    by_id = {o.obligation_id: o for o in payable}
    transfers, deferred, unfunded = plan_transfers([(o, found[o.obligation_id]) for o in payable],
                                                   available_rao=available, min_transfer_rao=floor["alpha_rao"])
    alone = {t.coldkey for t in transfers if tried.get(t.coldkey, 0) > 0}
    digest = plan_digest(transfers)
    receipt.update({
        "finalized_block": head, "collector_stake_rao": stake, "in_flight_rao": in_flight,
        "available_rao": available,
        "due": _count(due), "native_rail": _count(native), "already_past_due": _count(past),
        "deferred_below_minimum": _count(deferred), "unfunded": _count(unfunded), "ownerless": _count(ownerless),
        "held": {"rail_unconfirmed": _listed(unconfirmed_rail),
                 "contract_debt_unreconciled": _listed(contract_debt_unreconciled),
                 "rate_not_frozen": _listed(unfrozen), "amount_changed": _listed(changed),
                 "to_subnet_owner": _listed(to_owner), "coldkey_refused": _listed(refused)},
        "journal_only": {"obligations": len(journal_only),
                         "rao": sum(int(r["amount_rao"]) for r in journal_only.values()),
                         "obligation_ids": sorted(journal_only)},
        "planned": {"transfers": len(transfers), "rao": sum(t.amount_rao for t in transfers),
                    "obligations": sum(len(t.obligation_ids) for t in transfers)},
        "planned_transfers": [t.to_dict() for t in transfers], "plan_digest": digest, "alone": sorted(alone),
        "confirmed_rao": confirm_rao, "confirmed_plan": confirm_plan})
    if receipt["stopped"] is not None or not execute:
        return _close(receipt)
    planned = receipt["planned"]["rao"]
    if planned and (confirm_rao != planned or confirm_plan != digest):
        receipt["stopped"] = (f"this pass would pay {planned} rao ({planned / RAO_PER_ALPHA:.9f} alpha) in "
                              f"{len(transfers)} transfer(s), plan {digest}: confirm both with --confirm-rao "
                              f"{planned} --confirm-plan {digest}")
        return _close(receipt)

    # 4. Pay: one batch at a time, each final before the next takes the following nonce. A shared batch holds
    # at most ``batch_size`` transfers, fewer when its declared weight would not fit the runtime's limit.
    coldkeys = {oid: t.coldkey for t in transfers for oid in t.obligation_ids}
    shared = [t for t in transfers if t.coldkey not in alone]
    solo = [t for t in transfers if t.coldkey in alone]
    limit = await chain.max_extrinsic_weight()
    receipt["max_extrinsic_weight"] = None if limit is None else list(limit)
    while shared or solo:
        tip = await chain.finalized_block()
        nonce = await chain.payer_nonce(tip)
        if nonce != expected:
            who = "collector" if config.payer is None else "payer"
            receipt["stopped"] = (f"the {who}'s nonce is {nonce} at block {tip}; this journal expects {expected}: "
                                  f"another extrinsic was signed with the {who}'s key. Nothing more is sent")
            break
        if shared:
            group, weight = await fit_batch(shared[:config.batch_size], signer, limit, nonce=nonce, era_block=tip,
                                            era_period=config.era_period)
            shared = shared[len(group):]
        else:
            group, weight = [solo.pop(0)], None
        batch_id = f"{pass_day.isoformat()}-{uuid.uuid4().hex[:12]}"
        journal.reserve(batch_id, pass_day, group, by_id, coldkeys)
        signed = await signer.sign(group, nonce=nonce, era_block=tip, era_period=config.era_period)
        entry, known = await send_batch(journal, chain, config, batch_id, signed, wait_seconds=wait_seconds,
                                        poll_seconds=poll_seconds, clock=clock, sleep=sleep)
        entry["declared_weight"] = None if weight is None else list(weight)
        receipt["batches"].append(entry)
        if not known:
            receipt["stopped"] = f"batch {batch_id} {entry['detail']}"
            break
        if entry["state"] in NONCE_SPENT:
            expected = nonce + 1
        if entry["state"] in NEEDS_PERSON:
            receipt["stopped"] = entry["detail"]
            break
        if entry["state"] == BATCH_BLOCKED:
            receipt["stopped"] = (f"batch {batch_id} was {entry['detail']}. Its obligations are due again; nothing "
                                  "more is sent this pass")
            break
        if entry.get("refused_by_pool"):
            receipt["stopped"] = (f"batch {batch_id} was {entry['detail']}; its obligations are due again. Nothing "
                                  "more is sent this pass")
            break
    return _close(receipt, await stake_after(chain))


async def stake_after(chain: PayoutChain) -> int | None:
    """The collector's stake once the pass is done; None if it cannot be read
    (the receipt is written all the same)."""
    try:
        return await chain.collector_stake_rao(await chain.finalized_block())
    except Exception as exc:  # noqa: BLE001 - a receipt is never lost to a last read
        logger.warning("collector stake after the pass could not be read: %r", exc)
        return None


def _count(obligations: Sequence[Obligation]) -> dict:
    return {"obligations": len(obligations), "rao": sum(o.amount_rao for o in obligations),
            "hotkeys": len({o.hotkey for o in obligations})}


def _listed(obligations: Sequence[Obligation]) -> dict:
    return {**_count(obligations), "obligation_ids": [o.obligation_id for o in obligations]}


def close_receipt(receipt: dict, stake_after: int | None = None) -> dict:
    """Totals over every batch the receipt lists (each once), and the batches
    it reports: those whose fate is known."""
    listed: dict[str, dict] = {}
    for batch in receipt["unreported"] + receipt["recovered"] + receipt["batches"]:
        listed.setdefault(batch["batch_id"], batch)
    paid = [b for b in listed.values() if b["state"] in PAID]
    fee = sum(int(b.get("fee_tao_rao") or 0) for b in paid)
    receipt["paid"] = {"batches": len(paid), "transfers": sum(len(b["transfers"]) for b in paid),
                       "rao": sum(int(t["amount_rao"]) for b in paid for t in b["transfers"]),
                       "fee_tao_rao": fee, "fee_tao": fee / RAO_PER_ALPHA}
    receipt["paid"]["alpha"] = receipt["paid"]["rao"] / RAO_PER_ALPHA
    receipt["landed_not_as_planned"] = sorted(b["batch_id"] for b in paid if b["state"] == BATCH_MISMATCH)
    receipt["collector_stake_after_rao"] = stake_after
    receipt["reported_batch_ids"] = sorted(batch_id for batch_id, b in listed.items()
                                           if b["state"] not in (BATCH_PENDING, BATCH_UNREADABLE, *UNRESOLVED))
    return receipt


_close = close_receipt


def incomplete_receipt(journal: Journal, *, config: PayoutConfig, pass_day: date, now: float, execute: bool,
                       error: BaseException) -> dict:
    """What a pass that raised leaves: every batch the journal knows the fate
    of and no receipt lists yet, marked incomplete."""
    receipt = {"schema": PAYOUT_RECEIPT_SCHEMA, "mode": MODE_EXECUTE if execute else MODE_DRY_RUN,
               "pass_day": pass_day.isoformat(), "as_of": float(now), **config.to_dict(), "incomplete": True,
               "stopped": f"the pass raised {error!r}; the batches the journal settled are listed",
               "unreported": [_row_receipt(b) for b in journal.unreported()], "recovered": [], "batches": [],
               "planned_transfers": []}
    return _close(receipt)


def write_receipt(receipt: Mapping, directory: str | Path) -> Path:
    """The receipt as ``<directory>/payout-<pass day>-<mode>-<time>.json``,
    never overwriting one."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(float(receipt["as_of"])))
    path = folder / f"payout-{receipt['pass_day']}-{receipt['mode']}-{stamp}.json"
    serial = 1
    while path.exists():
        serial += 1
        path = folder / f"payout-{receipt['pass_day']}-{receipt['mode']}-{stamp}-{serial}.json"
    path.write_text(json.dumps(receipt, indent=1, sort_keys=True, default=str) + "\n")
    return path


__all__ = [
    "BATCH_BLOCKED",
    "BATCH_EXPIRED",
    "BATCH_FAILED",
    "BATCH_FINALIZED",
    "BATCH_FOREIGN",
    "BATCH_MISMATCH",
    "BATCH_PENDING",
    "BATCH_PREPARED",
    "BATCH_SUBMITTED",
    "BATCH_UNKNOWN",
    "BATCH_UNREADABLE",
    "BATCH_VOID",
    "ChainReadError",
    "Inclusion",
    "Journal",
    "MAX_ATTEMPTS",
    "MODE_DRY_RUN",
    "MODE_EXECUTE",
    "MAX_BATCH_SIZE",
    "NEEDS_PERSON",
    "PAYER_PROXY_TYPE",
    "PAYOUT_RECEIPT_SCHEMA",
    "PoolRejected",
    "PayoutChain",
    "PayoutConfig",
    "PayoutError",
    "SignedBatch",
    "Signer",
    "Transfer",
    "alpha_worth",
    "batches_of",
    "check_collector",
    "check_journal",
    "check_published",
    "close_receipt",
    "collector_rails",
    "destinations",
    "fit_batch",
    "incomplete_receipt",
    "journal_mismatch",
    "plan_digest",
    "plan_transfers",
    "proxy_results",
    "reconcile_events",
    "recover",
    "resolve_batch",
    "run_pass",
    "send_batch",
    "stake_after",
    "transfer_floor",
    "write_receipt",
]
