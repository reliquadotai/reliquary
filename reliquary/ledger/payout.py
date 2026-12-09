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

A payer whose proxy has a delay (``PayoutConfig.payer_delay``, in blocks)
cannot sign ``Proxy.proxy``: the chain makes it announce a call's hash, then
wait. A batch is then two extrinsics of the payer: ``Proxy.announce`` of the
hash of its ``batch_all`` (the journal keeps the call's exact bytes), and,
once the delay has passed and its obligations are due,
``Proxy.proxy_announced`` of those bytes (a pass that finds it a few blocks
short of its delay waits for them). In between the batch is
``announced``: its obligations stay reserved, nothing of it is in flight, later
batches go on, and the collector's coldkey may reject it. An announcement
stands on the chain until it is executed or removed, and any account may
execute it: so an announced batch's obligations are never due again while its
announcement may still be there. A batch whose execution the chain refuses,
whose call the runtime no longer composes to the same bytes, or that a person
withdraws is removed by the payer (``Proxy.remove_announcement``), and
released only once that landed. One whose announcement is no longer on the
chain, though this journal neither executed nor removed it, is read from the
chain: the block the announcement left it in is found, and in it the extrinsic
that carried the announced bytes. A plain ``Proxy.proxy_announced`` of them by
another account settles the batch as its own execution would (paid, or
reverted and due again), under that extrinsic's hash. Anything else waits on
a person: a rejection by the collector's coldkey is a person's no, and is
never answered by announcing again.
Two batches of the same bytes are never announced together: the chain would
execute them as one. And a pass sends nothing while the payer holds, on the
collector's coldkey, an announcement that is not an open batch of this
journal's: an announcement outlives the removal of the proxy it was made
under, and is executable again under the next one the payer is given. From ``DELAYED_FROM_FRACTION`` of the unpaid share routed
to the collector on, only such a payer pays, with a delay of at least
``PAYER_DELAY_BLOCKS``: its key alone then moves nothing without that notice.
That notice counts only while somebody reads it: a pass announces nothing
unless the announcement watch's newest complete observation is less than
three hours old and names its own collector and payer
(``reliquary.ledger.watch_proof``). Removals and miner executions can go ahead.
A burn transfer also needs fresh approval for its exact announcement.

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

A surplus burn (``reliquary.ledger.surplus``) is one more kind of batch in
the same journal: it takes the collector's nonces, and gets the same care. Only
the collector's coldkey signs one, so only a journal that coldkey signs itself
holds one: a payer's journal never does.

Receipts: every pass returns one (a dry run included), written by the caller
for publication: the plan and its digest, each batch (nonce, extrinsic hash,
block, events, fee in TAO), the collector's stake before and after, and the
totals. Every batch whose fate is known goes in a receipt: the journal marks
it once its receipt is written, and a pass lists any it finds unmarked (after
a crash). A pass stops while a receipt of an earlier one that paid is not in
the published index (``check_published``): the index is what tells a journal
that did not pay from the one that did.

An announcement's delay protects only if what it pays can be read while it
stands. So a batch is executed only when the public index shows its
announcement listed less than ``PUBLICATION_GRACE_BLOCKS`` after it landed
(``reliquary.ledger.receipts``). One that was not is never executed, and its
transfers are not published while it stands: the pass removes it, and its
obligations are due again once the removal is final, to be announced anew.
A removal pays nothing: a pass that stopped for anything but its journal
(``check_journal``) still sends the removals, and nothing else.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import functools
import hashlib
import json
import logging
import sqlite3
import time
import uuid
import math
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from typing import Protocol

from reliquary.constants import payout_fraction
from reliquary.ledger import watch_proof
from reliquary.ledger.obligations import (
    CLOSING_MISSING,
    CLOSING_UNREADABLE,
    DUE,
    FINALIZED,
    HELD,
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
from reliquary.payout_era import BIRTH_LAG_BLOCKS, birth_block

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
# From this fraction of the unpaid share routed to the collector on (``constants.PAYOUT_TIERS``), a pass sends
# only through a payer whose proxy has a delay of at least PAYER_DELAY_BLOCKS: 24 h of 12 s blocks. The payer's
# key alone then moves nothing without a day's notice on the chain, in which the collector's coldkey can
# reject the announcement or remove the proxy.
DELAYED_FROM_FRACTION = 0.10
PAYER_DELAY_BLOCKS = 7_200
BLOCK_SECONDS = 12.0
# The most blocks a settlement reads to tell which executions of a batch's call paid (``read_episode``): three
# days of chain. Each is fetched whole, with its events; more is asked for by name. ``SCAN_GROUP``: how many
# are asked of the node at a time.
SCAN_BLOCKS = 3 * PAYER_DELAY_BLOCKS
SCAN_GROUP = 16
# A node that limits how much history it serves refuses reads past a burst (the public archive node: about 1,300
# blocks, then a refusal for about 20 s). A scan waits RATE_LIMIT_PAUSE_SECONDS and asks the whole group again,
# and stops at the RATE_LIMIT_REFUSALS-th refusal in a row. Measured on 2026-12-05: about 60 blocks a minute
# sustained that way, two hours for a delay's 7,200 blocks.
RATE_LIMIT_PAUSE_SECONDS = 30.0
RATE_LIMIT_REFUSALS = 10
# How long after an announcement landed its receipt may be published for the first time, and still count: the
# announcement watch's own grace (``watch.GRACE_BLOCKS``). A pass publishes minutes after it announces; two hours
# leave it room, and leave about 6,600 blocks of the delay to read what the batch pays and to say no. A receipt
# first published later would make a batch executable, by anyone, that nobody could read while it stood.
PUBLICATION_GRACE_BLOCKS = 600

# A batch's states. ``prepared``: reserved, not signed yet (never sent); ``submitted``: its hash is kept and it
# may be on the chain; then ``finalized`` (paid as planned), ``failed`` (included, reverted), ``expired`` (never
# included, its window over), ``blocked`` (a payer's proxy call or announcement refused before any transfer
# ran) and, until a person settles them, ``foreign`` (its nonce went to another extrinsic), ``unknown``
# (included, its outcome unreadable; or its announcement gone from the chain, and not by a plain execution
# another account sent) and ``mismatch`` (paid, not as
# planned). A person's decision makes ``foreign`` and ``unknown`` ``finalized`` (they landed) or ``void`` (they
# paid nothing).
#
# A batch of a payer whose proxy has a delay goes ``prepared``, ``announcing`` (its Proxy.announce may be on the
# chain), ``announced`` (it is: the batch waits its delay, nothing in flight), then ``submitted`` (its
# Proxy.proxy_announced may be on the chain) and the states above; or ``withdrawing`` (its
# Proxy.remove_announcement may be on the chain) then ``withdrawn`` (removed: it pays nothing, its obligations
# are due again).
BATCH_PREPARED, BATCH_SUBMITTED = "prepared", "submitted"
BATCH_ANNOUNCING, BATCH_ANNOUNCED = "announcing", "announced"
BATCH_WITHDRAWING, BATCH_WITHDRAWN = "withdrawing", "withdrawn"
# ``suspended``: its announcement was removed because the chain held an announcement of its call that this
# journal did not make. No copy stands any more and it pays nothing; its obligations stay reserved, never
# announced again, until a person settles it.
BATCH_SUSPENDED = "suspended"
BATCH_FINALIZED, BATCH_FAILED, BATCH_EXPIRED, BATCH_BLOCKED = "finalized", "failed", "expired", "blocked"
BATCH_FOREIGN, BATCH_UNKNOWN, BATCH_MISMATCH, BATCH_VOID = "foreign", "unknown", "mismatch", "void"
# Resolutions, never stored: still inside its window and not final; or the chain could not be read.
BATCH_PENDING, BATCH_UNREADABLE = "pending", "unreadable"
# Resolutions of an announced batch's execution or withdrawal, never stored (the batch is ``announced`` again,
# its announcement standing): the chain refused the execution; or the extrinsic never landed.
BATCH_REFUSED, BATCH_UNSENT = "refused", "unsent"
# Batches with an extrinsic whose fate is not known (or never signed); and every batch that is not settled.
UNRESOLVED = (BATCH_PREPARED, BATCH_ANNOUNCING, BATCH_SUBMITTED, BATCH_WITHDRAWING)
NOT_FINAL = (*UNRESOLVED, BATCH_ANNOUNCED)
NEEDS_PERSON = (BATCH_FOREIGN, BATCH_UNKNOWN, BATCH_MISMATCH)
# Batches whose nonce is spent on chain, by their own extrinsic or (``foreign``, ``void``) another's.
NONCE_SPENT = (BATCH_FINALIZED, BATCH_FAILED, BATCH_BLOCKED, BATCH_FOREIGN, BATCH_UNKNOWN, BATCH_MISMATCH,
               BATCH_VOID, BATCH_WITHDRAWN, BATCH_SUSPENDED)
# What a pass reads off a sent extrinsic that spent its nonce.
SPENT_RESOLUTIONS = (*NONCE_SPENT, BATCH_ANNOUNCED, BATCH_REFUSED)
# What a receipt lists without reporting it as settled.
NOT_REPORTED = (BATCH_PENDING, BATCH_UNREADABLE, *NOT_FINAL, BATCH_REFUSED, BATCH_UNSENT)
# The extrinsics of a batch that is announced: which one its row holds the nonce and hash of.
STAGE_ANNOUNCE, STAGE_EXECUTE, STAGE_WITHDRAW = "announce", "execute", "withdraw"
# What a pass finds of an announced batch: its announcement no longer on the chain; to be removed; not
# executable yet; executable.
ANNOUNCEMENT_GONE, ANNOUNCEMENT_WITHDRAW = "gone", "withdraw"
ANNOUNCEMENT_WAITING, ANNOUNCEMENT_READY = "waiting", "ready"
# ``held``: its call stands announced, and the journal does not hold the block its own announcement was
# finalized in. Which announcement is its own cannot be told: this pass neither executes nor removes it.
ANNOUNCEMENT_HELD = "held"
# The calls that take an announcement off the chain: its execution (by any account, once its delay has
# passed), its rejection (by the collector's coldkey) and its removal (by the payer).
CALL_EXECUTE, CALL_REJECT, CALL_REMOVE = ("Proxy.proxy_announced", "Proxy.reject_announcement",
                                          "Proxy.remove_announcement")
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
CREATE TABLE IF NOT EXISTS payout_extrinsics(
    batch_id TEXT NOT NULL, stage TEXT NOT NULL, outcome TEXT NOT NULL, payer TEXT, nonce INTEGER NOT NULL,
    spent INTEGER NOT NULL, era_block INTEGER, era_period INTEGER, extrinsic_hash TEXT NOT NULL,
    block_number INTEGER, block_hash TEXT, fee_rao INTEGER, detail TEXT, at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS payout_extrinsics_batch ON payout_extrinsics(batch_id);
CREATE TABLE IF NOT EXISTS payout_scan(
    collector TEXT PRIMARY KEY, start_block INTEGER NOT NULL, start_hash TEXT NOT NULL, cursor_block INTEGER NOT NULL,
    cursor_hash TEXT NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS payout_scan_findings(
    collector TEXT NOT NULL, block_hash TEXT NOT NULL, event_index INTEGER NOT NULL, block_number INTEGER NOT NULL,
    extrinsic_index INTEGER, kind TEXT NOT NULL, detail TEXT NOT NULL, reconciled TEXT, at REAL NOT NULL,
    PRIMARY KEY(collector, block_hash, event_index));
CREATE INDEX IF NOT EXISTS payout_scan_findings_block ON payout_scan_findings(collector, block_number);
"""
# ``payout_scan`` and ``payout_scan_findings``: the blocks the scan of the collector holds, and what they hold of
# it (``reliquary.ledger.payout_scan``).
#
# ``payout_extrinsics``: the settled extrinsics of an announced batch other than the one its row holds (its
# announcement once made, an execution or a withdrawal that did not happen): a batch's row holds one extrinsic
# at a time. ``spent``: it was included, so its nonce is gone.
#
# Columns added to a table after it was first released: (table, column, declaration). A journal that lacks
# them gets them all in one transaction (a read-only journal: in its in-memory snapshot).
_ADDED_COLUMNS = (
    ("payout_batches", "receipted", "INTEGER NOT NULL DEFAULT 0"),
    # The account that signed the batch when it is not the collector's coldkey (its proxy); NULL otherwise.
    ("payout_batches", "payer", "TEXT"),
    # A batch that is announced. ``stage``: which of its extrinsics the row's nonce and hash are (NULL: none in
    # flight, or a batch paid in one extrinsic). ``call``: its batch_all, SCALE-encoded, in hex: the bytes
    # Proxy.proxy_announced must carry; ``call_hash``: their BlakeTwo256, which Proxy.announce names.
    # ``delay``: the payer's proxy delay when it was announced. ``not_before``: the latest due date of its
    # obligations. ``announced_block``: where its announcement landed. ``withdraw``: why its announcement is
    # to be removed, never executed. ``gone_block``: the finalized block a pass read the payer's
    # announcements at and did not find it.
    ("payout_batches", "stage", "TEXT"),
    ("payout_batches", "call", "TEXT"),
    ("payout_batches", "call_hash", "TEXT"),
    ("payout_batches", "delay", "INTEGER"),
    ("payout_batches", "not_before", "REAL"),
    ("payout_batches", "announced_block", "INTEGER"),
    ("payout_batches", "withdraw", "TEXT"),
    ("payout_batches", "gone_block", "INTEGER"),
    ("payout_batches", "kind", "TEXT NOT NULL DEFAULT 'transfers'"),
    ("payout_batches", "burn_rao", "INTEGER"),
    # ``burn_left_rao``: for a burn transfer, what the signing service's room left of the surplus its pass would
    # have moved (0: nothing, the move closes its cycle; ``burn_cycle``).
    ("payout_batches", "burn_left_rao", "INTEGER"),
    ("payout_batches", "burn_announcement_evidence", "TEXT"),
    ("payout_batches", "burn_execution_evidence", "TEXT"),
    # ``suspend``: why, once its announcement is removed, its obligations wait on a person instead of being
    # due again: the chain held an announcement of its call that this journal did not make.
    ("payout_batches", "suspend", "TEXT"),
    # ``consumed_blocks``: for a batch settled on an execution read on the chain (``execution_that_paid``), the
    # blocks of the announcements of its call that execution consumed, a JSON list: the journal's own, or an
    # older copy, which ``announced_block`` is not. NULL for any other batch.
    ("payout_batches", "consumed_blocks", "TEXT"),
)
# A batch's kind: transfers to miners (``transfers``), one ``burn_alpha`` of the collector's surplus (``burn``,
# ``reliquary.ledger.surplus``), or one announced transfer of the surplus to the burn account
# (``burn-transfer``: ``constants.PAYOUT_BURN_COLDKEY``, whose key only the burner holds). All take the signing
# account's nonces, so all share one journal.
KIND_TRANSFERS, KIND_BURN, KIND_BURN_TRANSFER = "transfers", "burn", "burn-transfer"
# A burn whose fate a person must read may have burned: its amount stays spoken for.
BURN_IN_FLIGHT = (BATCH_PREPARED, BATCH_SUBMITTED, BATCH_UNKNOWN, BATCH_FOREIGN)
# What counts against a day's burn cap: every burn that burned, or may have.
BURN_COUNTED = (*BURN_IN_FLIGHT, BATCH_FINALIZED, BATCH_MISMATCH)
# A burn transfer whose stake may still leave the collector, or that waits on a person: its amount stays spoken
# for, and no other is planned while it stands (one in transit at a time). Any account may execute an
# announcement once its delay has passed, so an announced one counts until it is settled, not until a pass
# executes it.
BURN_TRANSFER_OPEN = (*NOT_FINAL, *NEEDS_PERSON, BATCH_SUSPENDED)
# What may stay on the burn account, on the collector's hotkey, once its transfers are burned: a position is
# stored as pool shares, and reading it back may truncate a rao per credit (subtensor move_stake.rs, spec 498).
# The burner burns a transfer's credit, never the account's whole balance; past this residue a pass plans no
# burn transfer, and a person reads the account.
BURN_RESIDUE_RAO = 1_000
# Only a burn keeps this buffer. Miner payments can use the whole collector position.
BURN_BUFFER_RAO = 1_000 * RAO_PER_ALPHA
# When a pass moves the surplus: one cycle a week, from this weekday 00:00 UTC (0 Monday ... 6 Sunday), the owner's
# weekly Monday burn; None, one cycle a day (only on the owner's word naming it). ``burn_cycle``.
BURN_WEEKDAY = 0
# Leave time for a daily announcement to mature before the next day's 13:40 UTC pass.
DAILY_BURN_ANNOUNCE_CUTOFF_HOUR = 13
BURN_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


class PayoutError(RuntimeError):
    """The pass cannot go on safely; nothing more is sent."""


class JournalBusy(PayoutError):
    """Another process holds the journal's lock: this one opened nothing, and wrote nothing. Only that: a lock
    the system could not take for another reason (``ENOLCK``, say) is that error, a failure."""


class ChainReadError(PayoutError):
    """A chain read that cannot be right (a node's error decodes as the storage's
    empty default, a block that cannot be fetched): nothing is settled on it."""


class ChainRateLimited(ChainReadError):
    """The node refused a read for its rate limit: nothing was read. The same read can
    be asked again once the node has had time (``RATE_LIMIT_PAUSE_SECONDS``)."""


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
    # The account that signs when it is not the collector's coldkey: its ``PAYER_PROXY_TYPE`` proxy. None: the
    # collector's coldkey signs.
    payer: str | None = None
    # The least delay, in blocks, the payer's proxy must have. 0: a proxy with no delay, each batch one
    # ``Proxy.proxy``. Above 0: each batch is announced, then executed once the proxy's delay has passed.
    payer_delay: int = 0

    @property
    def signing_account(self) -> str:
        """The account whose key signs a batch, and whose nonce the journal follows."""
        return self.payer or self.collector_coldkey

    def __post_init__(self) -> None:
        for name in ("netuid", "batch_size", "reserve_rao", "era_period", "payer_delay"):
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
        if self.payer_delay and self.payer is None:
            raise ValueError("payer_delay is the delay of a payer's proxy: the collector's coldkey, signing "
                             "itself, has none")

    def birth_block(self, tip: int) -> int:
        """The first block of the era of an extrinsic signed on what was read at finalized block ``tip``:
        BIRTH_LAG_BLOCKS before it, and at most an eighth of the era, so that a short one is not spent before it
        is sent (at 4 blocks, ``tip`` itself)."""
        return birth_block(tip, self.era_period)

    def to_dict(self) -> dict:
        return {"netuid": self.netuid, "collector_coldkey": self.collector_coldkey,
                "collector_hotkey": self.collector_hotkey, "min_transfer_given_rao": self.min_transfer_rao,
                "batch_size": self.batch_size, "reserve_rao": self.reserve_rao, "era_period": self.era_period,
                "price_margin": self.price_margin, "payer": self.payer, "payer_delay_min": self.payer_delay}


@dataclass(frozen=True)
class BurnRule:
    """What a pass needs to move the collector's surplus to the burn account (``_pass``, ``burn=``).

    ``account``: the burn account, ``constants.PAYOUT_BURN_COLDKEY``. ``max_rao``: the most one pass moves,
    the owner's figure; the payer's signing service bounds it again with what its day and its open ceiling
    have left. ``bounds``, ``unsettled``, ``cannot_know`` and ``verify_rails``: as for a surplus burn
    (``reliquary.ledger.surplus.run_burn``), read before the pass; the surplus itself is computed by the pass,
    after its payments, from the journal and the chain as they then stand. ``weekday``: the day each weekly
    cycle opens (``burn_cycle``; None: one a day). ``residue_rao``: what may stay on the burn account once its
    transfers are burned."""

    account: str
    max_rao: int
    bounds: Mapping = field(default_factory=dict)
    unsettled: Mapping | int = 0
    cannot_know: tuple[str, ...] = ()
    verify_rails: Callable[[], Awaitable[bool]] | None = None
    weekday: int | None = BURN_WEEKDAY
    residue_rao: int = BURN_RESIDUE_RAO
    obligations: Sequence[Obligation] | None = None
    release_evidence: Mapping[str, Mapping] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.account, str) or not self.account:
            raise ValueError("a burn rule names the burn account")
        for name in ("max_rao", "residue_rao"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a whole number of rao >= 0, got {value!r}")
        day = self.weekday
        if day is not None and (isinstance(day, bool) or not isinstance(day, int) or not 0 <= day <= 6):
            raise ValueError(f"weekday must be 0 (Monday) to 6 (Sunday), or None for every day, got {day!r}")


def burn_cycle(at: float, weekday: int | None) -> int:
    """The cycle of moves to the burn account the instant ``at`` (seconds, UTC) falls in: one a week from
    ``weekday`` 00:00 UTC (0 Monday ... 6 Sunday), or one a UTC day with None. Counted in calendar days, not
    from the last move: a pass that starts a little earlier than last week's is in the next cycle all the same."""
    day = math.floor(at / 86_400)
    return day if weekday is None else (day - 4 - weekday) // 7  # 1970-01-05, day 4, was a Monday


def burn_cycle_opens(cycle: int, weekday: int | None) -> float:
    """The instant (seconds, UTC) cycle ``cycle`` opens: ``burn_cycle``'s inverse."""
    return float(cycle if weekday is None else cycle * 7 + 4 + weekday) * 86_400


def burn_day_name(weekday: int | None) -> str:
    """``--burn-day``'s word for a cycle: the weekday it opens on, or ``daily``."""
    return "daily" if weekday is None else BURN_DAYS[weekday]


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
    # The signing service gave this extrinsic's signature before and reads its announcement on
    # the chain: it is not sent again, and its fate is read from the chain like any other's.
    on_chain: bool = False


class PayoutChain(Protocol):
    """What the payer reads of the chain, and the one write: ``submit``. Every
    read raises ``ChainReadError`` rather than return a value it cannot trust."""

    async def finalized_block(self) -> int: ...

    async def collector_stake_rao(self, block: int) -> int: ...

    async def payer_nonce(self, block: int) -> int:
        """The nonce of the account that signs: the collector's coldkey, or its payer."""
        ...

    async def account_nonce(self, account: str, block: int) -> int:
        """The nonce of any account: how many extrinsics it has signed. Read only for the burn account."""
        ...

    async def account_stake_rao(self, coldkey: str, block: int) -> int:
        """The α ``coldkey`` stakes on the collector's hotkey in its subnet, in rao. Read only for the
        burn account."""
        ...

    async def collector_proxies(self, block: int) -> Sequence[Mapping]:
        """The proxies of the collector's coldkey: ``{"delegate", "proxy_type",
        "delay"}`` each. Read only when a payer signs."""
        ...

    async def payer_announcements(self, block: int) -> Sequence[Mapping]:
        """The calls the payer has announced and that stand on the chain
        (``Proxy.Announcements``): ``{"real", "call_hash", "height"}`` each,
        the hash in lower-case hex. Read only when a batch is announced."""
        ...

    async def hotkey_owner(self, hotkey: str, block: int) -> str | None: ...

    async def subnet_owner(self, block: int) -> tuple[str, str | None]: ...

    async def block_at(self, at: float) -> int: ...

    async def block_time(self, block: int) -> float:
        """The time block ``block`` was produced at, in seconds since the epoch."""
        ...

    async def extrinsic_origin(self, extrinsic_hash: str, block: int) -> Mapping | None:
        """Who signed the extrinsic of this hash in block ``block``, and the call
        it carries: ``{"signer", "call", "nonce"}``; None when the block does
        not hold it."""
        ...

    async def find_extrinsic(self, extrinsic_hash: str, first_block: int, last_block: int) -> Inclusion | None: ...

    async def extrinsics_holding(self, block: int, needles: Sequence[str]) -> Sequence[Mapping]:
        """The extrinsics of block ``block`` whose bytes hold one of ``needles``
        (hex), in the block's order: ``{"extrinsic_hash", "signer", "call",
        "delegate", "real", "bytes", "inclusion"}`` each. ``call``: the
        outermost one, as ``Module.function``; ``delegate`` and ``real``: the
        accounts that call names as such, decoded (None where it names
        none); ``bytes``: the extrinsic as the block holds it, in hex;
        ``inclusion``: its events and outcome, with no fee (another account
        paid it)."""
        ...

    async def block_read(self, block: int) -> Mapping:
        """Block ``block`` as a settlement scans it, with nothing decoded but
        its events: ``{"hash", "parent_hash", "extrinsics": [{"extrinsic_hash",
        "bytes"}], "events": [{"index", "module", "event", "attributes"}]}``.
        ``hash``: the one the node gives for its number, which it was read
        by; ``parent_hash``: the one its header names. Every extrinsic, in
        the block's order, with its bytes in hex; every event of the block,
        with the index of the extrinsic it belongs to, None for one that
        belongs to none (the block's own, before or after its extrinsics)."""
        ...

    async def block_hash(self, block: int) -> str:
        """The hash the node gives for block ``block``; refused when it has none."""
        ...

    async def proxy_calls(self, block: int, index: int) -> Sequence[Mapping] | None:
        """The proxy calls (``Proxy.proxy``, ``Proxy.proxy_announced``) of the
        extrinsic at ``index`` in block ``block``, in the order their
        executions are told (an inner one before the call that holds it):
        ``{"call", "real", "delegate", "call_hash"}`` each, ``call_hash`` the
        hash of the call it runs, encoded again by the block's runtime and
        found in the extrinsic's bytes. None when the extrinsic does not
        decode to calls that can be attributed so."""
        ...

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

    async def sign_burn(self, amount_rao: int, *, nonce: int, era_block: int, era_period: int) -> SignedBatch: ...
    async def declared_weight(self, transfers: Sequence[Transfer], *, nonce: int, era_block: int,
                              era_period: int) -> tuple[int, int | None]: ...


class AnnouncingSigner(Signer, Protocol):
    """What a payer whose proxy has a delay signs besides: the announcement of
    a batch's call, its execution once announced, and its removal."""

    async def inner_call(self, transfers: Sequence[Transfer]) -> tuple[str, str]:
        """(the batch's ``batch_all`` SCALE-encoded, its BlakeTwo256), both in
        lower-case hex: the bytes an execution carries and the hash an
        announcement names. Nothing is signed."""
        ...

    async def sign_announcement(self, call_hash: str, *, nonce: int, era_block: int,
                                era_period: int) -> SignedBatch: ...

    async def sign_announced(self, transfers: Sequence[Transfer], *, nonce: int, era_block: int,
                             era_period: int) -> SignedBatch: ...

    async def sign_withdrawal(self, call_hash: str, *, nonce: int, era_block: int,
                              era_period: int) -> SignedBatch: ...

    async def announced_weight(self, transfers: Sequence[Transfer], *, nonce: int, era_block: int,
                               era_period: int) -> tuple[int, int | None]: ...


_ANNOUNCING = ("inner_call", "sign_announcement", "sign_announced", "sign_withdrawal")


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
        lock = open(f"{self.path}.lock", "a+")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            # EWOULDBLOCK: another process holds it. Any other error is raised as it is.
            lock.close()
            raise JournalBusy(f"another payer holds {self.path}") from exc
        except BaseException:
            lock.close()
            raise
        db = None
        try:
            db = sqlite3.connect(self.path, isolation_level=None)
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            # On macOS fsync() leaves writes in the drive's cache; F_FULLFSYNC does not. A batch's hash must be
            # on disk before the batch is sent.
            db.execute("PRAGMA fullfsync=ON")
            db.execute("PRAGMA checkpoint_fullfsync=ON")
            _migrate(db)
        except BaseException:
            # Released before the error goes up: an exception kept referenced must not keep the lock held.
            try:
                if db is not None:
                    db.close()
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
                lock.close()
            raise
        self.db, self._lock = db, lock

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
        if self.announced():
            raise PayoutError("batches announced by this payer wait on the chain: only it can execute or remove "
                              "them. Run its passes until each is paid or withdrawn first")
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
        # An announced batch's earlier extrinsics (its announcement, a refused execution) are in the log.
        logged = self.db.execute(f"SELECT MAX(nonce) FROM payout_extrinsics WHERE spent = 1 AND {mine}",
                                 args).fetchone()[0]
        return max([int(meta["base_nonce"])] + [int(nonce) + 1 for nonce in (spent, logged) if nonce is not None])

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

    def paid_tasks(self) -> set[str]:
        """Every task the journal holds an obligation of."""
        return {str(row[0]) for row in self.db.execute("SELECT DISTINCT task_id FROM payout_obligations")}

    def in_flight_rao(self) -> int:
        """Transfers reserved or sent, burns that may still burn, and burn
        transfers that may still leave: stake already spoken for."""
        marks = ",".join("?" * len(IN_FLIGHT))
        transfers = int(self.db.execute(f"SELECT COALESCE(SUM(amount_rao), 0) FROM payout_obligations "
                                        f"WHERE state IN ({marks})", IN_FLIGHT).fetchone()[0])
        burning = ",".join("?" * len(BURN_IN_FLIGHT))
        burns = int(self.db.execute(f"SELECT COALESCE(SUM(burn_rao), 0) FROM payout_batches WHERE kind=? "
                                    f"AND state IN ({burning})", (KIND_BURN, *BURN_IN_FLIGHT)).fetchone()[0])
        return transfers + burns + sum(int(b["burn_rao"]) for b in self.open_burn_transfers()
                                       if not burn_needs_review(b))

    # -- transfers of the surplus to the burn account

    def reserve_burn_transfer(self, batch_id: str, pass_day: date, transfer: Transfer, left_rao: int = 0, *,
                              release_evidence: Mapping | None = None) -> None:
        """One transfer of the collector's surplus to the burn account, reserved (not signed yet), as a batch
        of its own (``KIND_BURN_TRANSFER``). It names no obligation: whatever becomes of it, no miner's
        obligation is settled, released or held by it. Refused while another stands (``open_burn_transfers``):
        one is in transit at a time. ``left_rao``: what the signing service's room left of the surplus the pass
        would have moved; above 0, a later pass of the same cycle moves the rest (``burn_cycle``)."""
        amount = transfer.amount_rao
        if isinstance(left_rao, bool) or not isinstance(left_rao, int) or left_rao < 0:
            raise PayoutError(f"what a burn transfer leaves is a whole number of rao >= 0, got {left_rao!r}")
        if transfer.obligation_ids:
            raise PayoutError("a burn transfer names no obligation")
        if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
            raise PayoutError(f"a burn transfer needs a positive whole amount of rao, got {amount!r}")
        now = self.clock()
        marks = ",".join("?" * len(BURN_TRANSFER_OPEN))
        with self._transaction() as db:
            standing = db.execute(f"SELECT batch_id FROM payout_batches WHERE kind=? AND state IN ({marks})",
                                  (KIND_BURN_TRANSFER, *BURN_TRANSFER_OPEN)).fetchone()
            if standing is not None:
                raise PayoutError(f"burn transfer {standing[0]} is not settled: one is in transit at a time")
            db.execute("INSERT INTO payout_batches(batch_id, pass_day, state, transfers, created_at, updated_at, kind, "
                       "burn_rao, burn_left_rao, burn_announcement_evidence) VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (batch_id, pass_day.isoformat(), BATCH_PREPARED,
                        json.dumps([transfer.to_dict()], sort_keys=True), now, now, KIND_BURN_TRANSFER, amount,
                        left_rao, None if release_evidence is None else json.dumps(release_evidence, sort_keys=True)))

    def burn_transfers(self) -> list[dict]:
        """Every burn transfer the journal holds, oldest first."""
        return self.batches("kind = ?", (KIND_BURN_TRANSFER,))

    def open_burn_transfers(self) -> list[dict]:
        """The burn transfers whose stake may still leave the collector, or that wait on a person."""
        marks = ",".join("?" * len(BURN_TRANSFER_OPEN))
        return self.batches(f"kind = ? AND state IN ({marks})", (KIND_BURN_TRANSFER, *BURN_TRANSFER_OPEN))

    def moved_to_burn(self) -> list[dict]:
        """The burn transfers that moved the collector's stake to the burn account (``PAID``): each gives the
        burner one credit to burn, and the burn account one signature."""
        marks = ",".join("?" * len(PAID))
        return self.batches(f"kind = ? AND state IN ({marks})", (KIND_BURN_TRANSFER, *PAID))

    def burn_signatures_allowed(self) -> int:
        """Signatures of the burn account a person explained beyond one burn per transfer moved (a burn the
        chain refused, then made again): ``allow_burn_signatures``."""
        return sum(int(row[0]) for row in self.db.execute(
            "SELECT decision FROM payout_decisions WHERE kind=?", ("burn-signatures",)))

    def allow_burn_signatures(self, *, count: int, evidence: str) -> int:
        """A person's decision: ``count`` more signatures of the burn account are explained (each named in
        ``evidence``: its block and its call, read on the chain). Returns the total allowed."""
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise PayoutError(f"say how many signatures are explained, a whole number >= 1, got {count!r}")
        if not str(evidence).strip():
            raise PayoutError("say which extrinsics of the burn account were read, and where")
        with self._transaction() as db:
            self._decide(db, "burn-signatures", "burn account", str(count), str(evidence))
        return self.burn_signatures_allowed()

    def burned_on(self, day: date) -> int:
        """The rao asked of every burn reserved on UTC ``day`` that burned or
        may have: what counts against that day's cap."""
        marks = ",".join("?" * len(BURN_COUNTED))
        return int(self.db.execute(f"SELECT COALESCE(SUM(burn_rao), 0) FROM payout_batches WHERE kind=? AND "
                                   f"pass_day=? AND state IN ({marks})",
                                   (KIND_BURN, day.isoformat(), *BURN_COUNTED)).fetchone()[0])

    def record_burn(self, batch_id: str, day: date, inclusion: Inclusion, *, extrinsic_hash: str,
                    burned_rao: int, detail: str) -> None:
        """A burn of the collector's stake that this journal did not send (the
        collector's coldkey signed it, when a payer signs the payouts), as
        read on the chain: final at once, counted against UTC ``day``'s cap,
        and with no nonce: it spent none of this journal's signing account.
        An extrinsic the journal already holds is refused."""
        if isinstance(burned_rao, bool) or not isinstance(burned_rao, int) or burned_rao <= 0:
            raise PayoutError(f"a recorded burn needs a positive whole amount of rao, got {burned_rao!r}")
        digest = str(extrinsic_hash).lower()
        if digest in self.known_hashes():
            raise PayoutError(f"extrinsic {extrinsic_hash} is in the journal already")
        if not self.meta():
            raise PayoutError("this journal is not initialised")
        now = self.clock()
        with self._transaction() as db:
            db.execute("INSERT INTO payout_batches(batch_id, pass_day, state, transfers, created_at, updated_at, kind, "
                       "burn_rao, extrinsic_hash, block_number, block_hash, fee_rao, events, detail) "
                       "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (batch_id, day.isoformat(), BATCH_FINALIZED, "[]", now, now, KIND_BURN, burned_rao, digest,
                        inclusion.block_number, inclusion.block_hash, inclusion.fee_rao,
                        json.dumps(list(inclusion.events), sort_keys=True, default=str), detail))
            self._decide(db, "record-burn", batch_id, f"{burned_rao} rao burned in block {inclusion.block_number}",
                         detail)

    def reserve_burn(self, batch_id: str, day: date, amount_rao: int) -> None:
        """A burn of ``amount_rao`` of the collector's stake, prepared (not
        signed yet), counted against UTC ``day``'s cap."""
        if isinstance(amount_rao, bool) or not isinstance(amount_rao, int) or amount_rao <= 0:
            raise PayoutError(f"a burn needs a positive whole amount of rao, got {amount_rao!r}")
        now = self.clock()
        with self._transaction() as db:
            db.execute("INSERT INTO payout_batches(batch_id, pass_day, state, transfers, created_at, updated_at, kind, "
                       "burn_rao) VALUES(?,?,?,?,?,?,?,?)",
                       (batch_id, day.isoformat(), BATCH_PREPARED, "[]", now, now, KIND_BURN, amount_rao))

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

    def announced(self) -> list[dict]:
        """Batches whose announcement stands on the chain, nothing of them in
        flight, oldest first: each waits its delay, or its removal."""
        return self.batches("state = ?", (BATCH_ANNOUNCED,))

    def open_calls(self) -> dict[str, str]:
        """The hash of every call whose announcement may be on the chain, and
        its batch: batches not settled, and those that wait on a person."""
        states = (*NOT_FINAL, BATCH_FOREIGN, BATCH_UNKNOWN)
        marks = ",".join("?" * len(states))
        return {str(row[0]).lower(): row[1] for row in self.db.execute(
            f"SELECT call_hash, batch_id FROM payout_batches WHERE call_hash IS NOT NULL AND state IN ({marks})",
            states)}

    def history(self, batch_id: str) -> list[dict]:
        """An announced batch's settled extrinsics other than the one its row
        holds, oldest first."""
        columns = ("stage", "outcome", "nonce", "spent", "extrinsic_hash", "block_number", "block_hash", "fee_rao",
                   "detail")
        return [dict(zip(columns, row)) for row in self.db.execute(
            f"SELECT {', '.join(columns)} FROM payout_extrinsics WHERE batch_id=? ORDER BY rowid", (batch_id,))]

    def unreported(self) -> list[dict]:
        """Batches whose fate is known and that no written receipt lists yet."""
        marks = ",".join("?" * len(NOT_FINAL))
        return self.batches(f"receipted = 0 AND state NOT IN ({marks})", NOT_FINAL)

    def mark_receipted(self, batch_ids: Iterable[str]) -> None:
        """A receipt listing these batches was written."""
        marks = ",".join("?" * len(NOT_FINAL))
        with self._transaction() as db:
            for batch_id in batch_ids:
                db.execute(f"UPDATE payout_batches SET receipted=1 WHERE batch_id=? AND state NOT IN ({marks})",
                           (batch_id, *NOT_FINAL))

    def known_hashes(self) -> set[str]:
        return {str(row[0]).lower() for row in self.db.execute(
            "SELECT extrinsic_hash FROM payout_batches WHERE extrinsic_hash IS NOT NULL "
            "UNION SELECT extrinsic_hash FROM payout_extrinsics")}

    def paid_elsewhere(self, batch_id: str) -> dict[str, dict]:
        """The extrinsics that paid this journal's other batches as planned,
        each with what the journal holds of that payment: ``{extrinsic hash:
        {"batch_id", "block_number", "transfers"}}``. Only batches settled as
        paid as planned (``finalized``; a ``mismatch`` one paid what the
        journal did not plan, and waits on a person) none of whose obligations
        is one of ``batch_id``'s: what one of those paid is its own, also when
        its call is the same as this batch's. A scan leaves one out only where
        the block it reads shows that payment as the journal holds it
        (``read_episode``)."""
        mine = self.batch(batch_id)
        held = {i for t in (mine or {}).get("transfers") or () for i in t.get("obligation_ids") or ()}
        found = {}
        for other in self.batches("state=? AND batch_id != ? AND extrinsic_hash IS NOT NULL",
                                  (BATCH_FINALIZED, batch_id)):
            theirs = {i for t in other["transfers"] for i in t.get("obligation_ids") or ()}
            if other.get("stage") in (None, STAGE_EXECUTE) and not held & theirs:
                found[str(other["extrinsic_hash"]).lower()] = {"batch_id": other["batch_id"],
                                                               "block_number": other.get("block_number"),
                                                               "transfers": other["transfers"]}
        return found

    def settle_by_hand(self, batch_id: str, *, landed: bool, evidence: str,
                       execution: Mapping | None = None, absence: Mapping | None = None) -> None:
        """A person's decision on a batch that stopped the payer, after reading
        the chain: it ``landed`` (its transfers were made: paid) or not (it
        paid nothing: its obligations are due again). A ``mismatch`` batch
        landed by definition: it is settled once its destinations are checked.
        Also on a ``suspended`` batch, which stops no pass: its announcement
        was removed beside one this journal did not make, and the person says
        whether an execution of that call paid its transfers meanwhile
        (``landed``) or not (they are due again, and announced again).

        A batch whose row holds no execution of its own, and whose
        announcement was removed or left the chain beside one this journal
        did not make (``needs_execution_proof``), landed only on the proof of
        the finalized execution that paid it: ``execution``, read on the chain
        (``execution_that_paid``). The removal its row holds moves to the
        batch's history with its nonce; the row then holds that execution, and
        no nonce (it spent none of the payer's through this journal); a
        receipt lists the batch again.

        Such a batch paid nothing on the person's word and on what the chain
        shows, both: ``absence``, the read of this batch that no copy of its
        announcement stands and that no execution of its call paid
        (``no_execution_paid``). What was read is kept with the decision."""
        batch = self.batch(batch_id)
        if batch is None or batch["state"] not in (*NEEDS_PERSON, BATCH_SUSPENDED):
            raise PayoutError(f"batch {batch_id} is not waiting on a decision")
        if not str(evidence).strip():
            raise PayoutError("say what was read on the chain (extrinsic, block, events)")
        proved = needs_execution_proof(batch)
        if execution is not None and not (landed and proved):
            raise PayoutError(f"batch {batch_id} is not settled on another execution: "
                              + ("an execution proves that a batch landed" if not landed else
                                 "its row holds its own extrinsic, and it is settled on what was read of that one"))
        if landed and proved and execution is None:
            raise PayoutError(f"batch {batch_id}: its announcement was removed, or left the chain, beside one this "
                              "journal did not make, and its row holds no execution. It landed only if an "
                              "execution of its call paid its transfers: name the finalized block of that "
                              f"execution (reliquary ledger settle {batch_id} --landed --execution-block N), and "
                              "the command reads it on the chain")
        if absence is not None and (landed or not proved):
            raise PayoutError(f"batch {batch_id} is not settled on a read that no execution paid: "
                              + ("that read is of a batch that paid nothing" if landed else
                                 "its announcement did not stand beside one this journal did not make"))
        if not landed and proved and batch.get("gone_block") is not None:
            if absence is None:
                raise PayoutError(f"batch {batch_id}: its announcement was removed, or left the chain, beside one "
                                  "this journal did not make. It paid nothing only if no copy of it stands and "
                                  "no execution of its call paid: the command reads both on the chain "
                                  f"(reliquary ledger settle {batch_id} --not-landed)")
            if absence.get("batch_id") != batch_id or absence.get("call_hash") != str(batch["call_hash"]).lower() \
                    or absence.get("gone_block") != batch["gone_block"] or absence.get("executions") != [] \
                    or not str(absence.get("detail") or "").strip():
                raise PayoutError(f"what was read on the chain is not that batch {batch_id}, as the journal holds "
                                  "it now, paid nothing: read it again")
        if execution is not None:
            paid = str(execution.get("extrinsic_hash") or "").strip().lower()
            if not paid or execution.get("state") not in (BATCH_FINALIZED, BATCH_MISMATCH):
                raise PayoutError("an execution that paid has a hash, and was read as paid")
            if paid in self.known_hashes():
                raise PayoutError(f"extrinsic {paid} is one this journal already holds: it does not settle "
                                  f"batch {batch_id} too")
            consumed, executed = execution.get("consumed"), getattr(execution.get("inclusion"), "block_number", None)
            if not isinstance(consumed, (list, tuple)) or not consumed or not all(
                    isinstance(b, int) and not isinstance(b, bool) and isinstance(executed, int)
                    and 0 <= b < executed for b in consumed):
                raise PayoutError("an execution that paid consumed one announcement or more, each in a block "
                                  "before its own: the blocks of those it consumed are not told")
        if batch["state"] == BATCH_MISMATCH and not landed:
            raise PayoutError(f"batch {batch_id} landed (its events are on chain): settle it as landed once its "
                              "destinations are checked")
        if landed and batch.get("stage") == STAGE_ANNOUNCE:
            raise PayoutError(f"batch {batch_id} stopped at its announcement: an announcement pays nothing, so the "
                              "batch cannot have landed. Withdraw it (reliquary ledger withdraw): the next pass "
                              "removes its announcement if one stands, or reads it gone")
        if not landed and batch.get("call_hash") is not None and batch.get("gone_block") is None:
            raise PayoutError(f"batch {batch_id} was announced, and no pass has read its announcement gone from the "
                              "chain: while it stands, any account may execute it. Withdraw it (reliquary ledger "
                              "withdraw): the next pass removes it from the chain, or reads it gone, and its "
                              "obligations are due again only then")
        now = self.clock()
        with self._transaction() as db:
            if execution is not None:
                state, inclusion = execution["state"], execution["inclusion"]
                # The removal the row holds is settled: it goes to the batch's history with its nonce, and
                # the row is free for the execution that paid.
                self._log_extrinsic(db, batch_id,
                                    BATCH_WITHDRAWN if batch["state"] == BATCH_SUSPENDED else batch["state"],
                                    spent=True, inclusion=None, detail=batch.get("detail"), now=now)
                db.execute("UPDATE payout_batches SET stage=?, nonce=NULL, era_block=NULL, era_period=NULL, "
                           "extrinsic_hash=?, consumed_blocks=?, receipted=0 WHERE batch_id=?",
                           (STAGE_EXECUTE, paid, json.dumps(sorted(consumed)), batch_id))
                self._land(db, batch_id, state, inclusion,
                           f"{batch['detail']}; settled by hand as landed, on the execution read on the chain: "
                           f"{execution.get('detail')}: {evidence}", now)
                db.execute("UPDATE payout_obligations SET state=?, updated_at=? WHERE batch_id=? AND state IN (?,?)",
                           (RECONCILED if state == BATCH_FINALIZED else FINALIZED, now, batch_id, RESERVED,
                            SUBMITTED))
            elif landed:
                db.execute("UPDATE payout_batches SET state=?, detail=?, updated_at=? WHERE batch_id=?",
                           (BATCH_FINALIZED, f"{batch['detail']}; settled by hand as landed: {evidence}", now,
                            batch_id))
                db.execute("UPDATE payout_obligations SET state=?, updated_at=? WHERE batch_id=? AND state IN (?,?)",
                           (FINALIZED, now, batch_id, RESERVED, SUBMITTED))
            else:
                read = "" if absence is None else f", on the chain read ({absence['detail']})"
                db.execute("UPDATE payout_batches SET state=?, detail=?, updated_at=? WHERE batch_id=?",
                           (BATCH_VOID, f"{batch['detail']}; settled by hand as paying nothing{read}: {evidence}",
                            now, batch_id))
                db.execute("UPDATE payout_obligations SET state=?, batch_id=NULL, updated_at=? WHERE batch_id=?",
                           (DUE, now, batch_id))
            self._decide(db, "settle", batch_id, "landed" if landed else "paid nothing", str(evidence))

    def batches(self, where: str = "1", args: Sequence = ()) -> list[dict]:
        columns = ("batch_id", "pass_day", "state", "transfers", "nonce", "era_block", "era_period",
                   "extrinsic_hash", "block_number", "block_hash", "fee_rao", "events", "detail", "created_at",
                   "receipted", "payer", "stage", "call", "call_hash", "delay", "not_before", "announced_block",
                   "withdraw", "gone_block", "kind", "burn_rao", "suspend", "consumed_blocks", "burn_left_rao",
                   "updated_at", "burn_announcement_evidence", "burn_execution_evidence")
        out = []
        for row in self.db.execute(f"SELECT {', '.join(columns)} FROM payout_batches WHERE {where} "
                                   f"ORDER BY created_at, batch_id", tuple(args)).fetchall():
            item = dict(zip(columns, row))
            item["transfers"] = json.loads(item["transfers"])
            item["events"] = None if item["events"] is None else json.loads(item["events"])
            item["consumed_blocks"] = None if item["consumed_blocks"] is None else json.loads(item["consumed_blocks"])
            for key in ("burn_announcement_evidence", "burn_execution_evidence"):
                value = item.pop(key)
                if value is not None:
                    item[key] = json.loads(value)
            item["history"] = [] if item["call_hash"] is None else self.history(item["batch_id"])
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

    # -- batches that are announced, then executed (a payer whose proxy has a delay)

    def mark_announcing(self, batch_id: str, signed: SignedBatch, *, call: str, call_hash: str, delay: int,
                        not_before: float) -> None:
        """Before a batch's announcement is sent: the call it names, whose
        exact bytes its execution must carry, and what will let a later pass
        find the announcing extrinsic. Its obligations stay reserved."""
        now = self.clock()
        payer = self.payer()
        if payer is None:
            raise PayoutError("only a payer announces a batch: the collector's coldkey signs its own directly")
        with self._transaction() as db:
            changed = db.execute(
                "UPDATE payout_batches SET state=?, stage=?, nonce=?, era_block=?, era_period=?, extrinsic_hash=?, "
                "payer=?, call=?, call_hash=?, delay=?, not_before=?, updated_at=? WHERE batch_id=? AND state=?",
                (BATCH_ANNOUNCING, STAGE_ANNOUNCE, signed.nonce, signed.era_block, signed.era_period,
                 signed.extrinsic_hash, payer, str(call).lower(), str(call_hash).lower(), int(delay),
                 float(not_before), now, batch_id, BATCH_PREPARED)).rowcount
            if changed != 1:
                raise PayoutError(f"batch {batch_id} is not prepared")

    def _log_extrinsic(self, db, batch_id: str, outcome: str, *, spent: bool, inclusion: Inclusion | None,
                       detail: str | None, now: float) -> None:
        """Move the extrinsic an announced batch's row holds, settled, to the
        log: the row is free for the batch's next one."""
        row = db.execute("SELECT stage, payer, nonce, era_block, era_period, extrinsic_hash, block_number, "
                         "block_hash, fee_rao FROM payout_batches WHERE batch_id=?", (batch_id,)).fetchone()
        if row is None or row[2] is None or row[5] is None:
            return
        where = (row[6], row[7], row[8]) if inclusion is None else (inclusion.block_number, inclusion.block_hash,
                                                                    inclusion.fee_rao)
        db.execute("INSERT INTO payout_extrinsics(batch_id, stage, outcome, payer, nonce, spent, era_block, "
                   "era_period, extrinsic_hash, block_number, block_hash, fee_rao, detail, at) "
                   "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (batch_id, row[0] or STAGE_EXECUTE, outcome, row[1], row[2], 1 if spent else 0, row[3], row[4],
                    row[5], *where, detail, now))

    _NOTHING_IN_FLIGHT = ("stage=NULL, nonce=NULL, era_block=NULL, era_period=NULL, extrinsic_hash=NULL, "
                          "block_number=NULL, block_hash=NULL, fee_rao=NULL, events=NULL")

    def mark_announced(self, batch_id: str, inclusion: Inclusion, detail: str) -> None:
        """The announcement is final on the chain, in ``inclusion``'s block:
        the batch waits its proxy's delay from there, nothing of it in flight."""
        now = self.clock()
        with self._transaction() as db:
            self._log_extrinsic(db, batch_id, "landed", spent=True, inclusion=inclusion, detail=detail, now=now)
            changed = db.execute(
                f"UPDATE payout_batches SET state=?, announced_block=?, {self._NOTHING_IN_FLIGHT}, detail=?, "
                "updated_at=? WHERE batch_id=? AND state=?",
                (BATCH_ANNOUNCED, inclusion.block_number, detail, now, batch_id, BATCH_ANNOUNCING)).rowcount
            if changed != 1:
                raise PayoutError(f"batch {batch_id} is not being announced")

    def _step(self, batch_id: str, signed: SignedBatch, state: str, stage: str, *,
              release_evidence: Mapping | None = None) -> None:
        now = self.clock()
        wants = "withdraw IS NOT NULL" if stage == STAGE_WITHDRAW else "withdraw IS NULL"
        evidence = None if release_evidence is None else json.dumps(
            {**release_evidence, "extrinsic_hash": signed.extrinsic_hash}, sort_keys=True)
        with self._transaction() as db:
            changed = db.execute(
                "UPDATE payout_batches SET state=?, stage=?, nonce=?, era_block=?, era_period=?, extrinsic_hash=?, "
                "burn_execution_evidence=COALESCE(?, burn_execution_evidence), "
                f"updated_at=? WHERE batch_id=? AND state=? AND call_hash IS NOT NULL AND {wants}",
                (state, stage, signed.nonce, signed.era_block, signed.era_period, signed.extrinsic_hash,
                 evidence, now, batch_id, BATCH_ANNOUNCED)).rowcount
            if changed != 1:
                raise PayoutError(f"batch {batch_id} is not an announced batch to {stage}")
            if stage == STAGE_EXECUTE:
                db.execute("UPDATE payout_obligations SET state=?, updated_at=? WHERE batch_id=?",
                           (SUBMITTED, now, batch_id))

    def mark_executing(self, batch_id: str, signed: SignedBatch, *, release_evidence: Mapping | None = None) -> None:
        """Before an announced batch's execution is sent. Refused for a batch
        whose announcement is to be removed."""
        self._step(batch_id, signed, BATCH_SUBMITTED, STAGE_EXECUTE, release_evidence=release_evidence)

    def mark_withdrawing(self, batch_id: str, signed: SignedBatch) -> None:
        """Before the removal of a batch's announcement is sent."""
        self._step(batch_id, signed, BATCH_WITHDRAWING, STAGE_WITHDRAW)

    def keep_announced(self, batch_id: str, outcome: str, *, spent: bool, detail: str,
                       inclusion: Inclusion | None = None, withdraw: str | None = None) -> None:
        """An execution or a withdrawal that did not happen: the batch's
        announcement stands, so its obligations stay reserved and the batch
        waits again. ``spent``: the extrinsic was included (its nonce is
        gone). ``withdraw``: why the announcement is now to be removed."""
        now = self.clock()
        with self._transaction() as db:
            self._log_extrinsic(db, batch_id, outcome, spent=spent, inclusion=inclusion, detail=detail, now=now)
            changed = db.execute(
                f"UPDATE payout_batches SET state=?, {self._NOTHING_IN_FLIGHT}, detail=?, "
                "withdraw=COALESCE(withdraw, ?), updated_at=? WHERE batch_id=? AND state IN (?,?) "
                "AND call_hash IS NOT NULL",
                (BATCH_ANNOUNCED, detail, withdraw, now, batch_id, BATCH_SUBMITTED, BATCH_WITHDRAWING)).rowcount
            if changed != 1:
                raise PayoutError(f"batch {batch_id} is not an announced batch being executed or withdrawn")
            db.execute("UPDATE payout_obligations SET state=?, updated_at=? WHERE batch_id=?",
                       (RESERVED, now, batch_id))

    def withdraw(self, batch_id: str, *, reason: str, by_person: bool = False, suspend: str | None = None) -> None:
        """A batch's announcement is to be removed from the chain, never
        executed: the next pass sends the removal, and the batch's
        obligations are due again once it landed. Asked by a pass (the
        runtime no longer composes the call announced), or by a person: then
        also on a batch that waits on one (``foreign``, ``unknown``), whose
        announcement may still stand. ``suspend``: why its obligations are
        not due again once it landed, and wait on a person instead
        (``mark_suspended``); once said, it is kept."""
        batch = self.batch(batch_id)
        states = (BATCH_ANNOUNCED, BATCH_FOREIGN, BATCH_UNKNOWN) if by_person else (BATCH_ANNOUNCED,)
        if batch is None or batch.get("call_hash") is None or batch["state"] not in states:
            raise PayoutError(f"batch {batch_id} is not an announced batch that can be withdrawn")
        if not str(reason).strip():
            raise PayoutError("say why its announcement is removed")
        now = self.clock()
        with self._transaction() as db:
            if batch["state"] != BATCH_ANNOUNCED:
                # The extrinsic that stopped the payer was included, or another took its nonce: it is spent.
                self._log_extrinsic(db, batch_id, batch["state"], spent=True, inclusion=None,
                                    detail=batch.get("detail"), now=now)
            db.execute(f"UPDATE payout_batches SET state=?, {self._NOTHING_IN_FLIGHT}, withdraw=?, "
                       "suspend=COALESCE(?, suspend), gone_block=NULL, receipted=0, updated_at=? WHERE batch_id=?",
                       (BATCH_ANNOUNCED, str(reason), suspend, now, batch_id))
            db.execute("UPDATE payout_obligations SET state=?, updated_at=? WHERE batch_id=?",
                       (RESERVED, now, batch_id))
            if by_person:
                self._decide(db, "withdraw", batch_id, "remove its announcement", str(reason))

    def mark_gone(self, batch_id: str, block: int, detail: str) -> None:
        """An announced batch's announcement is not on the chain at finalized
        block ``block``, and this journal neither executed nor removed it:
        its obligations stay reserved (never paid twice) until a person
        settles it."""
        now = self.clock()
        with self._transaction() as db:
            changed = db.execute("UPDATE payout_batches SET state=?, gone_block=?, detail=?, updated_at=? "
                                 "WHERE batch_id=? AND state=?",
                                 (BATCH_UNKNOWN, int(block), detail, now, batch_id, BATCH_ANNOUNCED)).rowcount
            if changed != 1:
                raise PayoutError(f"batch {batch_id} is not announced")

    def settle_elsewhere(self, batch_id: str, state: str, inclusion: Inclusion, *, extrinsic_hash: str,
                         detail: str) -> None:
        """An announced batch that an extrinsic this journal did not send
        executed (``Proxy.proxy_announced`` is open to any account once the
        delay has passed): ``finalized`` or ``mismatch`` (its transfers were
        made: paid), or ``failed`` (they reverted: the announcement is
        consumed, its obligations are due again and the attempt counts). The
        row holds that extrinsic's hash and block, and no nonce: it spent
        none of the payer's through this journal."""
        if state not in (BATCH_FINALIZED, BATCH_MISMATCH, BATCH_FAILED):
            raise PayoutError(f"an execution settles a batch as paid or failed, not as {state}")
        if not str(extrinsic_hash or "").strip():
            raise PayoutError("the extrinsic that executed the batch has no hash")
        now = self.clock()
        with self._transaction() as db:
            changed = db.execute(
                "UPDATE payout_batches SET stage=?, extrinsic_hash=?, gone_block=?, updated_at=? "
                "WHERE batch_id=? AND state=? AND call_hash IS NOT NULL",
                (STAGE_EXECUTE, str(extrinsic_hash).lower(), inclusion.block_number, now, batch_id,
                 BATCH_ANNOUNCED)).rowcount
            if changed != 1:
                raise PayoutError(f"batch {batch_id} is not an announced batch with nothing in flight")
            self._land(db, batch_id, state, inclusion, detail, now)
            if state == BATCH_FAILED:
                db.execute("UPDATE payout_obligations SET state=?, batch_id=NULL, attempts=attempts+1, updated_at=? "
                           "WHERE batch_id=?", (DUE, now, batch_id))
            else:
                db.execute("UPDATE payout_obligations SET state=?, updated_at=? WHERE batch_id=?",
                           (RECONCILED if state == BATCH_FINALIZED else FINALIZED, now, batch_id))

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
        """The batch paid nothing (failed, blocked, expired, never sent, or its
        announcement removed): its obligations are due again, their
        destinations and amounts kept. Only a failure of the transfers on
        chain counts as a failed attempt: a payer's proxy call refused
        (``blocked``) or an announcement removed says nothing of a destination."""
        now = self.clock()
        with self._transaction() as db:
            self._land(db, batch_id, state, inclusion, detail, now)
            db.execute("UPDATE payout_obligations SET state=?, batch_id=NULL, attempts=attempts+?, updated_at=? "
                       "WHERE batch_id=?", (DUE, 1 if state == BATCH_FAILED else 0, now, batch_id))

    def keep_reserved(self, batch_id: str, *, suspend: str) -> None:
        """An announced batch's obligations are not due again once its
        announcement is gone, whatever takes it off the chain: they wait on a
        person (``suspend``: why). Said without asking for its removal."""
        with self._transaction() as db:
            changed = db.execute("UPDATE payout_batches SET suspend=?, updated_at=? WHERE batch_id=? AND state=? "
                                 "AND call_hash IS NOT NULL",
                                 (str(suspend), self.clock(), batch_id, BATCH_ANNOUNCED)).rowcount
            if changed != 1:
                raise PayoutError(f"batch {batch_id} is not an announced batch")

    def mark_suspended(self, batch_id: str, detail: str, inclusion: Inclusion | None, *, gone_block: int) -> None:
        """The batch's announcement was removed, and no announcement of its
        call stands at finalized block ``gone_block``; the chain had held one
        this journal did not make. It pays nothing. Its obligations stay
        reserved, never announced again, until a person settles the batch
        (``settle_by_hand``)."""
        now = self.clock()
        with self._transaction() as db:
            self._land(db, batch_id, BATCH_SUSPENDED, inclusion, detail, now)
            db.execute("UPDATE payout_batches SET gone_block=? WHERE batch_id=?", (int(gone_block), batch_id))
            db.execute("UPDATE payout_obligations SET state=?, updated_at=? WHERE batch_id=?",
                       (RESERVED, now, batch_id))

    def suspended(self) -> list[dict]:
        """Batches whose announcement was removed beside one this journal did
        not make: each holds its obligations until a person settles it."""
        return self.batches("state = ?", (BATCH_SUSPENDED,))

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


def reconcile_burn(batch: Mapping, inclusion: Inclusion, *, collector_coldkey: str, collector_hotkey: str,
                   netuid: int) -> tuple[bool, str]:
    """Whether a burn's events hold one ``AlphaBurned`` of the collector's stake
    on its hotkey and subnet, of at most the amount asked (the chain burns
    what is there, at most). Its fields are (coldkey, hotkey, amount, netuid)."""
    burned = [e for e in inclusion.events
              if e.get("module") == "SubtensorModule" and e.get("event") == "AlphaBurned"]
    if len(burned) != 1:
        return False, f"{len(burned)} AlphaBurned event(s), one expected"
    fields = _event_fields(burned[0], ("coldkey", "hotkey", "amount", "netuid"))
    if fields is None:
        return False, f"an AlphaBurned event could not be read: {burned[0].get('attributes')!r}"
    coldkey, hotkey, amount, subnet = fields
    if str(coldkey) != collector_coldkey or str(hotkey) != collector_hotkey:
        return False, f"the AlphaBurned event is not the collector's: {fields!r}"
    try:
        amount, subnet = int(amount), int(subnet)
    except (TypeError, ValueError):
        return False, f"the AlphaBurned amount or subnet could not be read: {fields!r}"
    asked = int(batch.get("burn_rao") or 0)
    if subnet != int(netuid) or amount > asked:
        return False, f"AlphaBurned {amount} rao on subnet {subnet}: not at most the {asked} asked on {netuid}"
    return True, f"AlphaBurned {amount} rao of the {asked} asked"


def burned_rao(batch: Mapping) -> int:
    """What a final burn burned: its reconciled ``AlphaBurned`` amount, else 0
    (a burn the chain's events do not show is never counted as burned)."""
    if batch.get("state") != BATCH_FINALIZED:
        return 0
    for event in batch.get("events") or []:
        if event.get("module") == "SubtensorModule" and event.get("event") == "AlphaBurned":
            fields = _event_fields(event, ("coldkey", "hotkey", "amount", "netuid"))
            try:
                return int(fields[2]) if fields else 0
            except (TypeError, ValueError):
                return 0
    return 0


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


async def _locate(batch: Mapping, chain: PayoutChain) -> tuple[str | None, Inclusion | None, str]:
    """A sent extrinsic, from the chain: (``pending``, ``unreadable``,
    ``expired`` or ``foreign``, None, why) while it is not found; else (None,
    where it landed, "")."""
    nonce = int(batch["nonce"])
    era = int(batch["era_block"])
    last = era + int(batch["era_period"])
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
    return None, found, ""


def _announcement_outcome(found: Inclusion) -> tuple[str, Inclusion, str]:
    """What a ``Proxy.announce`` that was included did."""
    announced = [e for e in found.events if e.get("module") == "Proxy" and e.get("event") == "Announced"]
    if found.success is True and len(announced) == 1:
        return BATCH_ANNOUNCED, found, f"announced in block {found.block_number}"
    if found.success is False and failed_on_chain(found) and not announced:
        return BATCH_BLOCKED, found, (f"its announcement was refused in block {found.block_number}: {found.error}. "
                                      "Nothing was announced: check that the payer still holds its proxy on the "
                                      "collector's coldkey, and the TAO an announcement's deposit takes")
    return BATCH_UNKNOWN, found, (f"its announcement was included in block {found.block_number}, but its events do "
                                  "not say whether it was made: a person must read the block")


def _withdrawal_outcome(found: Inclusion) -> tuple[str, Inclusion, str]:
    """What a ``Proxy.remove_announcement`` that was included did."""
    if found.success is True and not moved_stake(found) and not proxy_results(found.events):
        return BATCH_WITHDRAWN, found, (f"its announcement was removed in block {found.block_number}: it can no "
                                        "longer be executed")
    if found.success is False and failed_on_chain(found) and not moved_stake(found):
        return BATCH_UNKNOWN, found, (f"the removal of its announcement was refused in block {found.block_number}: "
                                      f"{found.error}. The announcement was no longer there: the collector's "
                                      "coldkey rejected it, or another account executed it. A person must read "
                                      "the chain")
    return BATCH_UNKNOWN, found, (f"the removal of its announcement was included in block {found.block_number}, "
                                  "but its events do not say what it did: a person must read the block")


async def resolve_batch(batch: Mapping, chain: PayoutChain) -> tuple[str, Inclusion | None, str]:
    """A batch whose fate is unknown, from the chain: ``finalized``, ``failed``,
    ``blocked``, ``expired``, ``foreign``, ``unknown``; or, settling nothing,
    ``pending`` (inside its window) or ``unreadable``. ``chain`` reads the
    nonce of the account that signed the batch.

    Of an announced batch it is the extrinsic its row holds that is resolved
    (``stage``). Its announcement: ``announced``, ``blocked`` (refused: nothing
    was announced), ``expired``. Its execution: ``finalized``, ``failed`` (the
    transfers reverted: the announcement is consumed), ``refused`` (the chain
    refused it before any transfer ran) or ``unsent`` (it never landed): for
    these two the announcement stands. Its withdrawal: ``withdrawn``,
    ``unsent``, or ``unknown`` (there was nothing left to remove)."""
    if batch.get("extrinsic_hash") is None:
        # The hash is kept before anything is sent: without one, nothing was.
        return BATCH_EXPIRED, None, "never sent"
    stage = batch.get("stage")
    state, found, detail = await _locate(batch, chain)
    if state is not None:
        if state == BATCH_EXPIRED and stage in (STAGE_EXECUTE, STAGE_WITHDRAW):
            return BATCH_UNSENT, None, f"{detail}: its announcement stands"
        return state, None, detail
    if stage == STAGE_ANNOUNCE:
        return _announcement_outcome(found)
    if stage == STAGE_WITHDRAW:
        return _withdrawal_outcome(found)
    proxied = batch.get("payer") is not None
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
        if stage == STAGE_EXECUTE:
            return BATCH_REFUSED, found, (f"its execution was refused in block {found.block_number} before any "
                                          f"transfer ran: {found.error}. Its announcement may still stand")
        if proxied:
            return BATCH_BLOCKED, found, (f"refused in block {found.block_number} before any transfer ran: "
                                          f"{found.error}. The payer's proxy call itself failed: check that it "
                                          f"still holds a {PAYER_PROXY_TYPE} proxy on the collector's coldkey, "
                                          "with no delay")
        return BATCH_FAILED, found, f"failed in block {found.block_number}: {found.error}"
    return BATCH_UNKNOWN, found, (f"included in block {found.block_number}, but its events do not say whether it "
                                  "paid: a person must read the block")


def announcement_copies(batch: Mapping, on_chain: Sequence[Mapping], *, collector_coldkey: str) -> list[int]:
    """The block of every announcement of a batch's call the payer holds for
    the collector (``on_chain``), oldest first."""
    want = str(batch["call_hash"]).lower()
    return sorted(int(entry["height"]) for entry in on_chain
                  if str(entry.get("real")) == collector_coldkey and str(entry.get("call_hash")).lower() == want)


def announced_in(batch: Mapping) -> int | None:
    """The block this journal's own announcement of a batch was finalized in: the one its row
    keeps, else the one its log keeps for the announcement extrinsic that landed. None: the
    journal does not hold it, and no announcement on the chain can be attached to it."""
    own = batch.get("announced_block")
    if own is not None:
        return int(own)
    landed = [entry["block_number"] for entry in batch.get("history") or ()
              if entry.get("stage") == STAGE_ANNOUNCE and entry.get("outcome") == "landed"
              and entry.get("block_number") is not None]
    return int(landed[-1]) if landed else None


def copies_not_made(batch: Mapping, copies: Sequence[int]) -> list[int]:
    """Among the blocks a batch's call stands announced in (``copies``, one
    entry for each announcement), those of the announcements this journal
    did not make. The journal announces a batch once, in the block its
    announcement was finalized in (``announced_in``): at most one
    announcement in that block is its own, and a second one there is not. A
    journal that does not hold that block has none it can name: the age of a
    copy does not say whose it is. ``Proxy.announce`` adds a copy each time
    it is called, and an execution consumes only the copies past their
    delay: a younger one stays, executable again by any account with the
    same transfers."""
    left = list(copies)
    own = announced_in(batch)
    if own is not None and own in left:
        left.remove(own)
    return left


# What an announcement of a batch's call that this journal did not make is, beside the journal's own.
COPY_DUPLICATE = "duplicate"        # the journal's announcement stands, and the same call stands again
COPY_REPLACEMENT = "replacement"    # the journal's announcement is gone, and the same call stands elsewhere
# The journal does not hold the block its announcement was finalized in: whose each copy is cannot be told.
COPY_UNDETERMINED = "undetermined"


def copy_kind(batch: Mapping, copies: Sequence[int]) -> str | None:
    """What the announcements of a batch's call that the journal did not make are (``copies``: the
    blocks its call stands in): a ``duplicate`` while the journal's own announcement stands among
    them (a second one in the journal's own block included), a ``replacement`` when it does not:
    the journal's is gone and another of the same call stands in its place, in a block that does
    not match the journal's. Both are removed and suspend the batch; the reason kept says which.
    ``undetermined``: the journal does not hold the block its own announcement was finalized in
    (``announced_in``), so no copy can be attached to it. None: the one copy is the journal's, or
    none stands."""
    if not copies_not_made(batch, copies):
        return None
    own = announced_in(batch)
    if own is None:
        return COPY_UNDETERMINED
    return COPY_DUPLICATE if own in copies else COPY_REPLACEMENT


def needs_execution_proof(batch: Mapping) -> bool:
    """Whether an announced batch is settled as landed only on the proof of the execution that paid
    it: its row holds no execution, and its announcement was removed or left the chain beside one
    this journal did not make (``suspend``), or the row holds that removal."""
    return (batch.get("call_hash") is not None and batch.get("stage") != STAGE_EXECUTE
            and (bool(batch.get("suspend")) or batch.get("stage") == STAGE_WITHDRAW))


def episode(batch: Mapping) -> tuple[int, int]:
    """The two blocks that attach what the chain holds to a batch: the one this journal announced
    it in (``announced_in``), and the finalized one a pass read every copy of its announcement
    gone at (``gone_block``), which closes its episode. Raises ``PayoutError`` when the journal
    does not hold one of them: nothing on the chain is then attached to the batch, it is not
    settled, and its obligations stay reserved."""
    name, own, gone = batch.get("batch_id"), announced_in(batch), batch.get("gone_block")
    if own is None:
        raise PayoutError(f"batch {name}: this journal does not hold the block its announcement was finalized "
                          "in, so nothing on the chain can be attached to it. It is not settled, and its "
                          "obligations stay reserved")
    if gone is None:
        raise PayoutError(f"batch {name}: no pass has read every copy of its announcement gone from the chain, "
                          "so the blocks an execution of it can be in have no end. Withdraw it (reliquary "
                          "ledger withdraw): the next pass removes its announcement, or reads it gone")
    if int(gone) < own:
        raise PayoutError(f"batch {name}: the journal holds its announcement in block {own} and read it gone at "
                          f"block {int(gone)}, before it: nothing is settled on blocks that do not follow")
    return own, int(gone)


async def _copies(batch: Mapping, chain: PayoutChain, config: PayoutConfig, block: int) -> list[int]:
    return announcement_copies(batch, await chain.payer_announcements(block),
                               collector_coldkey=config.collector_coldkey)


async def episode_blocks(batch: Mapping, chain: PayoutChain, config: PayoutConfig) -> tuple[int, int, list[int]]:
    """Where a batch's episode begins and ends on the chain: (its first block, the block that
    closes it, the older copies). It begins where ``episode_start`` reads, and ends at
    ``gone_block``.

    Raises ``PayoutError`` when the journal does not hold those two blocks (``episode``), or when
    the chain does not show where the episode begins: the batch stays as it is. Reads state at
    past blocks."""
    own, gone = episode(batch)
    first, older = await episode_start(batch, chain, config, own)
    return first, gone, older


async def episode_start(batch: Mapping, chain: PayoutChain, config: PayoutConfig, own: int) -> tuple[int, list[int]]:
    """Where a batch's episode begins on the chain: (its first block, the older copies). It
    begins at the block this journal announced the batch in (``own``), or, when copies of its
    call already stood then (``older``: the blocks they were announced in), at the oldest of
    them: one of those can be executed before the journal's own, in that very block included.

    The announcements read are those of the payer that announced the batch: the chain is read for
    that payer (``config.payer``), or nothing is attached.

    Raises ``PayoutError`` when the chain does not show the journal's announcement in its block,
    or when the call stood announced before the oldest of those copies too: the episode then has
    no beginning the chain shows, and the batch stays as it is. Reads state at past blocks."""
    name = batch.get("batch_id")
    if not batch.get("payer") or batch["payer"] != config.payer:
        raise PayoutError(f"batch {name} was announced by payer {batch.get('payer')}, and the chain is read here "
                          f"for payer {config.payer}: an announcement is attached to a batch under the payer that "
                          "made it. Nothing is settled")
    at_own = await _copies(batch, chain, config, own)
    if own not in at_own:
        raise PayoutError(f"batch {name}: at block {own}, where this journal holds its announcement, the chain "
                          f"shows its call announced in block(s) {', '.join(map(str, at_own)) or 'none'}: what "
                          "the journal holds and what the chain holds differ, and nothing is settled on them")
    older = await _copies(batch, chain, config, own - 1)
    first = min([own, *older])
    if older:
        earlier = await _copies(batch, chain, config, first - 1)
        if earlier:
            raise PayoutError(f"batch {name}: its call already stood announced when this journal announced it "
                              f"(block(s) {', '.join(map(str, older))}), and before the oldest of those too "
                              f"(block(s) {', '.join(map(str, earlier))} at block {first - 1}): where its "
                              "episode begins is not told, and the batch stays as it is")
    return first, older


async def closed_episode(batch: Mapping, chain: PayoutChain, config: PayoutConfig, *,
                         head: int | None = None) -> tuple[int, int, list[int], int]:
    """A batch's episode (``episode_blocks``), as the chain shows it closed: ``(first, gone,
    older, head)``, ``head`` the finalized block (read, unless handed in). The finalized block is
    at or past ``gone_block``, and no copy of the batch's announcement stands at ``gone_block``,
    where a pass read every copy gone, nor at the finalized block.

    Raises ``PayoutError`` otherwise: a node behind proves nothing, a copy at ``gone_block``
    says the journal and the chain differ, and a copy standing now may still be executed.
    Nothing is then settled, and the batch's obligations stay reserved."""
    name = batch.get("batch_id")
    first, gone, older = await episode_blocks(batch, chain, config)
    head = int(await chain.finalized_block()) if head is None else int(head)
    if head < gone:
        raise PayoutError(f"the finalized block read is {head}, before block {gone}, where a pass read the copies "
                          f"of batch {name} gone: this node is behind, and proves nothing")
    at_gone = await _copies(batch, chain, config, gone)
    if at_gone:
        raise PayoutError(f"batch {name}: at block {gone}, where a pass read every copy of its announcement gone, "
                          f"the chain shows its call announced in block(s) {', '.join(map(str, at_gone))}: what the "
                          "journal holds and what the chain holds differ, and nothing is settled on them")
    standing = at_gone if head == gone else await _copies(batch, chain, config, head)
    if standing:
        raise PayoutError(f"batch {name}: its call stands announced again at finalized block {head} (block(s) "
                          f"{', '.join(map(str, standing))}). While it stands, any account may execute it once "
                          "it is past its delay: the collector's coldkey rejects it "
                          "(Proxy.reject_announcement), and the batch is settled once it is gone")
    return first, gone, older, head


async def read_episode(batch: Mapping, chain: PayoutChain, config: PayoutConfig, *, first: int, last: int,
                       others: Mapping[str, Mapping], max_blocks: int = SCAN_BLOCKS) -> dict:
    """Every execution of a batch's call that paid in blocks ``first`` to ``last``, both included,
    each read whole (``PayoutChain.block_read``), none skipped: ``{"first", "last", "blocks",
    "executions": [{"block", "extrinsic_hash", "signer"}]}``.

    In each block, two things are looked for. An extrinsic whose bytes hold the batch's call:
    it is read decoded (``PayoutChain.extrinsics_holding``), and is a plain execution of the
    call for this payer and this collector (``Proxy.proxy_announced``, whoever signed it), or
    it is not told apart. A plain execution paid (one ``ProxyExecuted`` that says so), or it
    moved nothing: it failed outright, or its proxied call failed. And any transfer of the
    collector's stake to one of the batch's destinations (``StakeTransferred``), among all the
    block's events, those of no extrinsic included: it must be the doing of one of those
    executions.

    ``others``: the payments of this journal's other batches (``Journal.paid_elsewhere``). What
    one of them carries or transfers is its own batch's, and is left out, where the block shows
    that payment as the journal holds it: in the block the journal holds it in, once, successful,
    its events that batch's transfers (``reconcile_events``).

    Raises ``PayoutError`` for anything else, which is not told apart from here: the call
    wrapped in another call, sent as it is, or executed for another delegate or another account;
    an execution whose events do not say what it did; a transfer to one of the batch's
    destinations that no such extrinsic explains; another batch's payment that the block does not
    show as the journal holds it; a block that cannot be read; more than ``max_blocks`` blocks.
    Nothing is then settled."""
    name = batch.get("batch_id")
    if isinstance(max_blocks, bool) or not isinstance(max_blocks, int) or max_blocks < 0:
        raise PayoutError(f"the most blocks to read is a whole number >= 0, got {max_blocks!r}")
    blocks = last - first + 1
    if blocks > max_blocks:
        raise PayoutError(f"batch {name}: {blocks} blocks are to be read (blocks {first} to {last}) to tell "
                          f"which executions of its call paid, more than {max_blocks}. Run the command again "
                          f"with --scan-blocks {blocks}: each block is fetched whole, which takes time")
    call = _raw(batch["call"])
    destinations = {str(t["coldkey"]) for t in batch["transfers"]}
    theirs = {str(digest).lower(): other for digest, other in others.items()}
    paid: list[dict] = []
    for start in range(first, last + 1, SCAN_GROUP):
        numbers = range(start, min(start + SCAN_GROUP, last + 1))
        reads = await _patiently(functools.partial(_group_read, chain, numbers),
                                 f"batch {name}: blocks {numbers[0]} to {numbers[-1]}")
        for number, read in zip(numbers, reads):
            paid += await _patiently(functools.partial(_paid_in_block, batch, chain, config, number, read, call=call,
                                                       destinations=destinations, others=theirs),
                                     f"batch {name}: block {number}")
    return {"first": first, "last": last, "blocks": blocks, "executions": paid}


async def _group_read(chain: PayoutChain, numbers: Sequence[int]) -> list[dict]:
    """Blocks ``numbers``, read at once (``PayoutChain.block_read``). Every read of the group has
    finished before anything is judged, so that none is still running when the group is asked
    again. An error other than the node's rate limit is raised first."""
    results = await asyncio.gather(*(chain.block_read(n) for n in numbers), return_exceptions=True)
    errors = [result for result in results if isinstance(result, BaseException)]
    for error in errors:
        if not isinstance(error, ChainRateLimited):
            raise error
    if errors:
        raise errors[0]
    return results


async def _patiently(read, what: str):
    """``await read()``, asked again while the node refuses it for its rate limit
    (``ChainRateLimited``): RATE_LIMIT_PAUSE_SECONDS after each refusal, until the
    RATE_LIMIT_REFUSALS-th in a row, which stops the scan (``PayoutError``). Any other error stops
    it at once. Nothing read before a refusal is kept: the read is asked again whole."""
    refused = 0
    while True:
        try:
            return await read()
        except ChainRateLimited as exc:
            refused += 1
            if refused >= RATE_LIMIT_REFUSALS:
                raise PayoutError(f"{what}: the node refused the read for its rate limit {refused} times in a row, "
                                  f"{RATE_LIMIT_PAUSE_SECONDS:g} s apart. Nothing is settled: run the command "
                                  "again later, or on a node without that limit") from exc
            logger.warning("%s: the node refused the read for its rate limit (%d in a row); asked again in %g s",
                           what, refused, RATE_LIMIT_PAUSE_SECONDS)
            await asyncio.sleep(RATE_LIMIT_PAUSE_SECONDS)


def _other_payment(other: Mapping, digest: str, number: int, hashes: Sequence[str], events: Sequence[Mapping],
                   config: PayoutConfig) -> str | None:
    """None when extrinsic ``digest`` of block ``number`` reads as the payment this journal holds
    for another batch (``other``, from ``Journal.paid_elsewhere``): the journal holds it in this
    block, the block holds it once, and its events there say that it succeeded and are that
    batch's transfers (``reconcile_events``). Else why it does not."""
    if other.get("block_number") != number:
        return f"the journal holds that payment in block {other.get('block_number')}, not in this one"
    places = [index for index, held in enumerate(hashes) if held == digest]
    if len(places) != 1:
        return f"this block holds it {len(places)} times"
    own = tuple(event for event in events if event.get("index") == places[0])
    if not any(event.get("module") == "System" and event.get("event") == "ExtrinsicSuccess" for event in own):
        return "its events in this block do not say that it succeeded"
    if not other.get("transfers"):
        return "the journal holds no transfer of that batch"
    reconciled, how = reconcile_events(other["transfers"], Inclusion(block_number=number, block_hash="",
                                                                     success=True, events=own),
                                       collector_coldkey=config.collector_coldkey,
                                       collector_hotkey=config.collector_hotkey, netuid=config.netuid)
    return None if reconciled else f"its events in this block are not that batch's transfers ({how})"


async def _paid_in_block(batch: Mapping, chain: PayoutChain, config: PayoutConfig, number: int, read: Mapping, *,
                         call: bytes, destinations: Collection[str], others: Mapping[str, Mapping]) -> list[dict]:
    """The executions of a batch's call that paid in one block (``read_episode``)."""
    name = batch.get("batch_id")
    extrinsics, events = read.get("extrinsics"), read.get("events")
    if not isinstance(extrinsics, (list, tuple)) or not extrinsics or not isinstance(events, (list, tuple)) \
            or not events:
        raise ChainReadError(f"block {number} does not read as a block with its extrinsics and its events")
    hashes = [str(x.get("extrinsic_hash")).lower() for x in extrinsics]
    carriers = sorted(digest for digest, x in zip(hashes, extrinsics) if call in _raw(x.get("bytes") or ""))
    moves = []
    for event in events:
        if event.get("module") != "SubtensorModule" or event.get("event") != "StakeTransferred":
            continue
        fields = _event_fields(event, ("origin_coldkey", "destination_coldkey"))
        if fields is None or fields[0] is None or fields[1] is None:
            raise PayoutError(f"batch {name}: a StakeTransferred event of block {number} could not be read "
                              f"({event.get('attributes')!r}): whether it paid the batch is not told, and the "
                              "batch stays as it is")
        if str(fields[0]) == config.collector_coldkey and str(fields[1]) in destinations:
            index = event.get("index")
            inside = isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(hashes)
            moves.append((hashes[index] if inside else None, str(fields[1])))
    if not carriers and not moves:
        return []
    # What paid another batch of this journal is left out where this block shows that payment as the journal
    # holds it (None); otherwise, why it does not.
    theirs = {digest: _other_payment(others[digest], digest, number, hashes, events, config)
              for digest in {*carriers, *(digest for digest, _ in moves)} if digest in others}
    paid, explained = [], set()
    if carriers:
        found = await chain.extrinsics_holding(number, (batch["call"],))
        if sorted(str(x.get("extrinsic_hash")).lower() for x in found) != carriers:
            raise ChainReadError(f"block {number}, read twice, does not hold the same extrinsics with the "
                                 "batch's call")
        for extrinsic in found:
            digest = str(extrinsic["extrinsic_hash"]).lower()
            named = f"extrinsic {digest} of block {number}, signed by {extrinsic.get('signer')}"
            if digest in theirs:
                if theirs[digest] is None:
                    continue
                raise PayoutError(f"batch {name}: {named}, holds its call and is the payment this journal holds for "
                                  f"batch {others[digest].get('batch_id')}, and {theirs[digest]}: what it paid is "
                                  "not told apart from here. A person reads that block, and the batch stays as it is")
            if not (extrinsic.get("call") == CALL_EXECUTE and _raw(extrinsic.get("bytes") or "").endswith(call)
                    and config.payer is not None and extrinsic.get("delegate") == config.payer
                    and extrinsic.get("real") == config.collector_coldkey):
                raise PayoutError(f"batch {name}: {named}, holds its call and is not a plain execution of it as "
                                  f"an announcement of payer {config.payer} for the collector's coldkey "
                                  f"({extrinsic.get('call')}). What it did is not told from here: a person "
                                  "reads it, and the batch stays as it is")
            inclusion = extrinsic["inclusion"]
            results = proxy_results(inclusion.events)
            if inclusion.success is True and len(results) == 1 and results[0][0] is True:
                paid.append({"block": number, "extrinsic_hash": digest, "signer": extrinsic.get("signer")})
                explained.add(digest)
                continue
            failed = inclusion.success is False and not results and failed_on_chain(inclusion)
            reverted = inclusion.success is True and len(results) == 1 and results[0][0] is False
            if not (failed or reverted) or moved_stake(inclusion):
                raise PayoutError(f"batch {name}: {named}, executed its call, and its {len(results)} "
                                  "ProxyExecuted event(s) do not say whether the proxied call paid: a person "
                                  "reads that block, and the batch stays as it is")
    for digest, destination in moves:
        if digest is not None and (digest in explained or (digest in theirs and theirs[digest] is None)):
            continue
        if digest is None:
            what = "that belongs to no extrinsic"
        elif digest in theirs:
            what = (f"made by extrinsic {digest}, the payment this journal holds for batch "
                    f"{others[digest].get('batch_id')}, and {theirs[digest]}")
        else:
            what = (f"made by extrinsic {digest}, which is neither an execution of its call that paid nor the "
                    "payment of another batch of this journal")
        raise PayoutError(f"batch {name}: block {number} holds a transfer of the collector's stake to {destination}, "
                          f"one of its destinations, {what}. It may have paid the batch: a person reads that block, "
                          "and the batch stays as it is")
    return paid


def _paid_as(executions: Sequence[Mapping]) -> str:
    return ", ".join(f"extrinsic {e['extrinsic_hash']} of block {e['block']}" for e in executions) or "none"


async def execution_that_paid(batch: Mapping, chain: PayoutChain, config: PayoutConfig, *, block: int,
                              others: Mapping[str, Mapping] | None = None, max_blocks: int = SCAN_BLOCKS) -> dict:
    """The proof that a batch whose announcement was removed or left the chain landed all the same:
    the one plain execution of its call in finalized block ``block``, read on the chain. It is an
    extrinsic whose outermost call is ``Proxy.proxy_announced``, which names the payer as its
    delegate and the collector's coldkey as its real account (whoever signed it), whose bytes end
    with the announced call's, and whose one ``ProxyExecuted`` event says the transfers were made.

    It is attached to the batch by three reads more. The block is one of the batch's episode
    (``episode_blocks``): from the first announcement of its call, the journal's or an older copy
    that stood when the journal announced it, to the block a pass read every copy gone at; the
    chain shows that episode closed (``closed_episode``): no copy stands at that block, nor at
    the finalized one. An announcement of the call that stood in the block before left the chain
    in ``block``, past the batch's delay: that is the one the execution consumed. And every block
    from the episode's first to the finalized one is read (``read_episode``): this execution is
    the only one of the call that paid in them, and no transfer there is left unexplained.
    ``others``: the payments of the journal's other batches, which are left out where the block
    shows them as the journal holds them.

    Returns ``{"state", "extrinsic_hash", "inclusion", "signer", "consumed", "episode", "detail"}``:
    ``finalized`` when its events are the batch's transfers, ``mismatch`` when they are not (paid,
    not as planned). Raises ``PayoutError`` when the chain does not prove it, or the journal does
    not hold the two blocks of the episode: nothing is then settled, and the batch's obligations
    stay reserved."""
    name = batch.get("batch_id")
    if batch.get("call") is None or batch.get("call_hash") is None:
        raise PayoutError(f"batch {name} was never announced: no execution of an announcement paid it")
    block = int(block)
    head = int(await chain.finalized_block())
    if not 0 <= block <= head:
        raise PayoutError(f"block {block} is not finalized (the finalized block is {head}): it proves nothing yet")
    first, gone, older, head = await closed_episode(batch, chain, config, head=head)
    if not first <= block <= gone:
        raise PayoutError(f"block {block} is not one of blocks {first} to {gone}, from the first announcement of "
                          "the batch's call to the block a pass read every copy of it gone at: an execution "
                          "there is of another announcement")
    found = await chain.extrinsics_holding(block, (batch["call"], batch["call_hash"]))
    call = _raw(batch["call"])
    ran = [x for x in found
           if x.get("call") == CALL_EXECUTE and x.get("extrinsic_hash") and _raw(x.get("bytes") or "").endswith(call)
           and config.payer is not None and x.get("delegate") == config.payer
           and x.get("real") == config.collector_coldkey]
    if len(ran) != 1:
        raise PayoutError(f"block {block} holds {len(ran)} plain execution(s) of the batch's call as an "
                          f"announcement of payer {config.payer} for the collector's coldkey: one, and only one, "
                          "proves that it landed")
    inclusion = ran[0]["inclusion"]
    results = proxy_results(inclusion.events)
    named = f"extrinsic {ran[0]['extrinsic_hash']} of block {block}, signed by {ran[0].get('signer')}"
    if not (inclusion.success is True and len(results) == 1 and results[0][0] is True):
        raise PayoutError(f"{named}, executed the batch's call and does not show that it paid: its "
                          f"{len(results)} ProxyExecuted event(s) do not say that the proxied call succeeded")
    # The announcement it consumed: one that stood in the block before, and does not in this one.
    delay = batch.get("delay")
    if isinstance(delay, bool) or not isinstance(delay, int) or delay <= 0:
        raise PayoutError(f"batch {name}: the journal does not hold the delay its announcement had, so the "
                          "announcement an execution consumed is not told. It is not settled")
    before, after = await _copies(batch, chain, config, block - 1), await _copies(batch, chain, config, block)
    consumed = sorted((Counter(before) - Counter(after)).elements())
    stood = f"it stood in block(s) {', '.join(map(str, before)) or 'none'} at block {block - 1}"
    if not consumed or [copy for copy in consumed if block - copy < delay]:
        raise PayoutError(f"{named}, executed the batch's call, and the chain does not show which announcement "
                          f"of it that consumed: {stood} and in block(s) {', '.join(map(str, after)) or 'none'} "
                          f"at block {block}, with a delay of {delay} blocks. The execution is not attached to "
                          "the batch")
    scan = await read_episode(batch, chain, config, first=first, last=head, others=others or {},
                              max_blocks=max_blocks)
    digest = str(ran[0]["extrinsic_hash"]).lower()
    if [(e["block"], e["extrinsic_hash"]) for e in scan["executions"]] != [(block, digest)]:
        raise PayoutError(f"blocks {first} to {head}, the batch's episode ({first} to {gone}) and every block since, "
                          f"up to the finalized one, hold {len(scan['executions'])} execution(s) of its call that "
                          f"paid ({_paid_as(scan['executions'])}): one, and only one, the one of block {block}, "
                          "proves that it landed once. The batch stays as it is, and its obligations stay reserved")
    reconciled, how = reconcile_events(batch["transfers"], inclusion, collector_coldkey=config.collector_coldkey,
                                       collector_hotkey=config.collector_hotkey, netuid=config.netuid)
    detail = (f"{named}, executed its announcement and its proxied call succeeded; {how}; it consumed the "
              f"announcement of block(s) {', '.join(map(str, consumed))}, and is the one execution of the call "
              f"that paid in the {scan['blocks']} block(s) read, {first} to {head}: the batch's episode ({first} to "
              f"{gone}) and every block since, up to the finalized one")
    if not reconciled:
        detail = f"{detail}: landed, not as planned; a person must check where the stake went"
    return {"state": BATCH_FINALIZED if reconciled else BATCH_MISMATCH, "extrinsic_hash": digest,
            "inclusion": inclusion, "signer": ran[0].get("signer"), "consumed": consumed,
            "episode": {"first": first, "gone": gone, "older": older, "head": head, "blocks": scan["blocks"]},
            "detail": detail}


async def settle_on_execution(journal: Journal, chain: PayoutChain, config: PayoutConfig, batch_id: str, *,
                              block: int, evidence: str, max_blocks: int = SCAN_BLOCKS) -> dict:
    """A person settles as landed a batch whose announcement was removed or left the chain, on the
    execution of its call in finalized block ``block``: read on the chain (``execution_that_paid``),
    then written (``Journal.settle_by_hand``). Returns what was read."""
    batch = journal.batch(batch_id)
    if batch is None:
        raise PayoutError(f"batch {batch_id} is not waiting on a decision")
    if not str(evidence).strip():
        raise PayoutError("say what was read on the chain (extrinsic, block, events)")
    execution = await execution_that_paid(batch, chain, config, block=block,
                                          others=journal.paid_elsewhere(batch_id), max_blocks=max_blocks)
    journal.settle_by_hand(batch_id, landed=True, evidence=evidence, execution=execution)
    return execution


async def no_execution_paid(batch: Mapping, chain: PayoutChain, config: PayoutConfig, *,
                            others: Mapping[str, Mapping], max_blocks: int = SCAN_BLOCKS) -> dict:
    """What the chain shows before a person settles as paying nothing a batch whose announcement
    was removed or left the chain beside one this journal did not make: its episode closed
    (``closed_episode``: no copy of its announcement stands at the block a pass read them gone
    at, nor at the finalized one), and no execution of its call paid, in the batch's episode or
    since: every block from its first to the finalized one is read (``read_episode``), none
    skipped. ``others``: the payments of the journal's other batches, which are left out where
    the block shows them as the journal holds them.

    Returns what was read: ``{"batch_id", "call_hash", "announced_block", "gone_block", "head",
    "first", "older", "blocks", "executions", "detail"}``, ``executions`` empty. Raises
    ``PayoutError`` when a copy stands, when an execution paid (in the episode: the batch landed,
    ``settle_on_execution``; after it: it is attached to no batch), or when the chain or the
    journal does not say: nothing is settled, and the batch's obligations stay reserved."""
    name = batch.get("batch_id")
    if batch.get("call") is None or batch.get("call_hash") is None:
        raise PayoutError(f"batch {name} was never announced: the chain holds no announcement of it to read")
    first, gone, older, head = await closed_episode(batch, chain, config)
    scan = await read_episode(batch, chain, config, first=first, last=head, others=others, max_blocks=max_blocks)
    for execution in scan["executions"]:
        said = (f"batch {name}: extrinsic {execution['extrinsic_hash']} of block {execution['block']}, signed by "
                f"{execution['signer']}, executed its call and its proxied call succeeded")
        if execution["block"] <= gone:
            raise PayoutError(f"{said}: the batch did not pay nothing. Settle it as landed on that execution "
                              f"(reliquary ledger settle {name} --landed --execution-block {execution['block']})")
        raise PayoutError(f"{said}, after block {gone}, where a pass read every copy of its announcement gone: "
                          "that payment is attached to no batch of this journal, and may be this one's "
                          "transfers made once. The batch stays as it is: a person reads that block")
    own = announced_in(batch)
    detail = (f"at finalized block {head} no announcement of its call stands, and no execution of it paid in "
              f"the {scan['blocks']} block(s) read, {first} to {head}: from the first announcement of its call "
              + (f"(an older copy, announced in block(s) {', '.join(map(str, older))}; this journal's in block "
                 f"{own})" if older else f"(this journal's, in block {own})")
              + f", past block {gone}, where every copy was read gone")
    return {"batch_id": name, "call_hash": str(batch["call_hash"]).lower(), "announced_block": own,
            "gone_block": gone, "head": head, "first": first, "older": older, "blocks": scan["blocks"],
            "executions": [], "detail": detail}


async def settle_on_no_execution(journal: Journal, chain: PayoutChain, config: PayoutConfig, batch_id: str, *,
                                 evidence: str, max_blocks: int = SCAN_BLOCKS) -> dict:
    """A person settles as paying nothing a batch whose announcement was removed or left the chain
    beside one this journal did not make: the chain is read first (``no_execution_paid``), then
    the decision is written (``Journal.settle_by_hand``). Returns what was read."""
    batch = journal.batch(batch_id)
    if batch is None:
        raise PayoutError(f"batch {batch_id} is not waiting on a decision")
    if not str(evidence).strip():
        raise PayoutError("say what was read on the chain (extrinsic, block, events)")
    read = await no_execution_paid(batch, chain, config, others=journal.paid_elsewhere(batch_id),
                                   max_blocks=max_blocks)
    journal.settle_by_hand(batch_id, landed=False, evidence=evidence, absence=read)
    return read


async def checked_removal(batch: Mapping, chain: PayoutChain, config: PayoutConfig, state: str,
                          inclusion: Inclusion | None, detail: str) -> tuple[str, str, int | None]:
    """A removal that landed, of a batch whose call stood announced in a
    block this journal did not announce it in (``suspend``): every copy must
    be gone at a finalized block at or after the removal's. Then the batch
    is ``suspended``. A copy that still stands leaves it to a person
    (``unknown``); a chain that cannot say leaves the removal unsettled, and
    the next pass reads again. Any other resolution is returned as it is.
    Returns (the state, why, the finalized block read)."""
    if state != BATCH_WITHDRAWN or not batch.get("suspend") or inclusion is None:
        return state, detail, None
    try:
        head = int(await chain.finalized_block())
        left = announcement_copies(batch, await chain.payer_announcements(head),
                                   collector_coldkey=config.collector_coldkey)
    except Exception as exc:  # noqa: BLE001 - what cannot be read settles nothing
        return BATCH_UNREADABLE, f"{detail}; whether a copy of it still stands could not be read ({exc})", None
    if head < int(inclusion.block_number):
        return BATCH_UNREADABLE, (f"{detail}; the finalized block read ({head}) is before that removal: whether a "
                                  "copy of it still stands is not known yet"), None
    if left:
        return BATCH_UNKNOWN, (f"{detail}; yet its call still stands announced at finalized block {head} (block(s) "
                               f"{', '.join(map(str, left))}): a person must read the chain, and the collector's "
                               "coldkey rejects it (Proxy.reject_announcement)"), head
    return BATCH_SUSPENDED, (f"{detail}; no announcement of its call stands at finalized block {head}. Its "
                             f"obligations are not announced again ({batch['suspend']}) until a person settles "
                             "the batch (reliquary ledger settle)"), head


def announcement_status(batch: Mapping, on_chain: Sequence[Mapping], *, collector_coldkey: str, head: int,
                        delay: int | None, now: float) -> tuple[str, str, int | None]:
    """What a pass does with an announced batch at finalized block ``head``:
    (``gone``, ``withdraw``, ``waiting`` or ``ready``, why, the block it is
    executable from). ``on_chain``: the payer's announcements at ``head``;
    ``delay``: the delay of its proxy there, which is the one the chain will
    apply (None: it could not be read)."""
    want = str(batch["call_hash"]).lower()
    heights = [int(entry["height"]) for entry in on_chain
               if str(entry.get("real")) == collector_coldkey and str(entry.get("call_hash")).lower() == want]
    if not heights:
        return ANNOUNCEMENT_GONE, (f"its announcement is not among the payer's at finalized block {head}, and this "
                                   "journal neither executed nor removed it: the collector's coldkey rejected it, "
                                   "or another account executed it. A person must read the chain, then settle the "
                                   "batch (reliquary ledger settle)"), None
    if batch.get("withdraw"):
        return ANNOUNCEMENT_WITHDRAW, f"its announcement is to be removed: {batch['withdraw']}", None
    if type(delay) is not int or delay < 0:
        return ANNOUNCEMENT_WAITING, "the delay of the payer's proxy could not be read", None
    announced = min(heights)
    matures = announced + delay
    if head < matures:
        return ANNOUNCEMENT_WAITING, (f"announced in block {announced}: executable from block {matures} "
                                      f"(finalized block {head})"), matures
    not_before = batch.get("not_before")
    if not_before is not None and now < float(not_before):
        return ANNOUNCEMENT_WAITING, (f"announced in block {announced} and past its delay, but its obligations are "
                                      f"due only at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(float(not_before)))}"
                                      ), matures
    return ANNOUNCEMENT_READY, f"announced in block {announced}, executable since block {matures}", matures


def _raw(value) -> bytes:
    """Hex, with or without ``0x``, as bytes."""
    text = str(value).strip()
    try:
        return bytes.fromhex(text[2:] if text[:2] in ("0x", "0X") else text)
    except ValueError as exc:
        raise ChainReadError(f"not hex: {text[:40]!r}") from exc


async def announcement_left_at(batch: Mapping, chain: PayoutChain, *, head: int,
                               collector_coldkey: str) -> int | None:
    """The first block in which the payer no longer held the batch's
    announcement, between the block it landed in (where it stands) and
    ``head`` (where a pass read it gone): what took it off the chain is an
    extrinsic of that block. None when the journal does not say where it
    landed, or it does not stand there either: there is nothing to search
    between. Reads state at past blocks: an archive node."""
    want = str(batch["call_hash"]).lower()

    async def stands(block: int) -> bool:
        return any(str(entry.get("real")) == collector_coldkey and str(entry.get("call_hash")).lower() == want
                   for entry in await chain.payer_announcements(block))

    landed = batch.get("announced_block")
    if landed is None or not int(landed) < int(head) or not await stands(int(landed)):
        return None
    low, high = int(landed), int(head)
    while high - low > 1:
        middle = (low + high) // 2
        if await stands(middle):
            low = middle
        else:
            high = middle
    return high


def gone_outcome(batch: Mapping, block: int, found: Sequence[Mapping], *, payer: str | None,
                 collector_coldkey: str) -> tuple[str, Mapping | None, str]:
    """What took a batch's announcement off the chain, from the extrinsics of
    the block it left in that hold its call or its hash
    (``PayoutChain.extrinsics_holding``): (``finalized``, ``failed`` or
    ``unknown``; the extrinsic that settles it, or None; why).

    Only a plain execution of this announcement settles a batch: the one
    extrinsic of that block whose outermost call is ``Proxy.proxy_announced``,
    whose decoded call names ``payer`` as its delegate and the collector's
    coldkey as its real account, whose bytes end with the announced call's (a
    call is an extrinsic's last field, and the proxied call is that call's
    last argument), and that ran it. Its one ``ProxyExecuted`` event then
    says what the transfers did, as for an execution of this journal's. The
    same bytes executed for another delegate or another account are another
    announcement's: they say nothing of this one.

    And only when nothing else in that block could have taken the announcement
    off the chain or says no to it: a rejection or a removal naming its hash,
    whether it took effect or not, and any other extrinsic holding its call
    or its hash that did not fail outright. With one of these beside the
    execution the block alone does not say what happened: ``unknown``, for a
    person, the obligations still reserved. So are an execution wrapped in
    another call, a rejection, a removal, and nothing found."""
    call, call_hash = _raw(batch["call"]), _raw(batch["call_hash"])

    def names(extrinsic: Mapping) -> str:
        return f"{extrinsic.get('call')} signed by {extrinsic.get('signer')} (extrinsic {extrinsic.get('extrinsic_hash')})"

    ran = [x for x in found
           if x.get("call") == CALL_EXECUTE and x.get("extrinsic_hash") and _raw(x.get("bytes") or "").endswith(call)
           and proxy_results(x["inclusion"].events)
           and payer is not None and x.get("delegate") == payer and x.get("real") == collector_coldkey]
    vetoes = [x for x in found if x.get("call") in (CALL_REJECT, CALL_REMOVE) and call_hash in _raw(x.get("bytes") or "")]
    # What else holds the call or its hash and may have acted: an extrinsic that failed outright changed nothing.
    beside = [x for x in found if not any(x is one for one in (*ran, *vetoes)) and x["inclusion"].success is not False]
    if len(ran) == 1 and (vetoes or beside):
        return BATCH_UNKNOWN, None, (
            f"In block {block}, {names(ran[0])} executed it, and the same block holds "
            + "; ".join(names(x) for x in (*vetoes, *beside))
            + ": the block alone does not say what took the announcement off the chain"
            + (". A rejection or a removal is a no: its obligations are not announced again until a person "
               "settles the batch" if vetoes else ""))
    if len(ran) == 1:
        inclusion = ran[0]["inclusion"]
        results = proxy_results(inclusion.events)
        who = (f"its announcement was executed in block {block} by {ran[0].get('signer')} (extrinsic "
               f"{ran[0]['extrinsic_hash']}), not by this journal")
        if inclusion.success is True and len(results) == 1 and results[0][0] is True:
            return BATCH_FINALIZED, ran[0], f"{who}: its proxied call succeeded"
        if inclusion.success is True and len(results) == 1 and results[0][0] is False and not moved_stake(inclusion):
            return BATCH_FAILED, ran[0], (f"{who}: its proxied call failed and moved no stake: {results[0][1]!r}. "
                                          "The announcement is consumed")
        return BATCH_UNKNOWN, None, (f"In block {block}, {names(ran[0])} executed it, but its {len(results)} "
                                     "ProxyExecuted event(s) do not say whether the proxied call paid")
    if ran:
        return BATCH_UNKNOWN, None, (f"In block {block}, {len(ran)} extrinsics executed its call: "
                                     + "; ".join(names(x) for x in ran))
    removed = [x for x in vetoes if x["inclusion"].success is True]
    if removed:
        return BATCH_UNKNOWN, None, (f"In block {block}, it was taken off the chain by "
                                     + "; ".join(names(x) for x in removed)
                                     + ". Nothing was paid by that. A rejection is the collector's coldkey saying "
                                       "no: its obligations are not announced again until a person settles the "
                                       "batch as not landed")
    if found:
        return BATCH_UNKNOWN, None, (f"In block {block}, where it left the chain, these hold its call or its hash, "
                                     "and none is a plain execution, rejection or removal of it: "
                                     + "; ".join(names(x) for x in found))
    return BATCH_UNKNOWN, None, (f"No extrinsic of block {block}, where it left the chain, holds its call or its "
                                 "hash")


async def settle_gone(journal: Journal, chain: PayoutChain, config: PayoutConfig, batch: Mapping, block: int,
                      why: str, *, execute: bool) -> tuple[dict | None, str]:
    """An announced batch whose announcement a pass read gone at finalized
    block ``block``, though this journal neither executed nor removed it.
    Any account may execute an announcement once its delay has passed: when
    the chain shows another account's plain execution of it
    (``gone_outcome``), the batch is settled as its own execution would be,
    and its receipt entry is returned with why. Otherwise it is marked gone
    and waits on a person: (None, why). A read that cannot be right settles
    nothing, and leaves it to a person too."""
    extrinsic, state, detail = None, BATCH_UNKNOWN, why
    try:
        left = await announcement_left_at(batch, chain, head=block, collector_coldkey=config.collector_coldkey)
        if left is None:
            detail = (f"{why}. The block it left the chain in could not be searched for: it does not stand at the "
                      f"block the journal holds for its announcement ({batch.get('announced_block')})")
        else:
            found = await chain.extrinsics_holding(left, (batch["call"], batch["call_hash"]))
            state, extrinsic, what = gone_outcome(batch, left, found, payer=config.payer,
                                                  collector_coldkey=config.collector_coldkey)
            detail = what if extrinsic is not None else f"{why}. {what}"
    except ChainReadError as exc:
        extrinsic, detail = None, f"{why}. What took it off the chain could not be read: {exc}"
    if extrinsic is not None and batch.get("suspend"):
        # The chain held an announcement of its call that this journal did not make. One execution read
        # here does not say that no other ran: whatever took the last copy off the chain, a failure
        # included, its obligations are neither paid nor due again by this pass.
        extrinsic, detail = None, (f"{detail}. It is not settled by this pass ({batch['suspend']}): its "
                                   "obligations stay reserved until a person settles the batch (reliquary "
                                   "ledger settle), as landed only on the execution that paid it")
    if extrinsic is None:
        journal.mark_gone(batch["batch_id"], block, detail)
        return None, detail
    inclusion = extrinsic["inclusion"]
    if state == BATCH_FINALIZED:
        reconciled, how = reconcile_events(batch["transfers"], inclusion, collector_coldkey=config.collector_coldkey,
                                           collector_hotkey=config.collector_hotkey, netuid=config.netuid)
        detail = f"{detail}; {how}"
        if not reconciled:
            state = BATCH_MISMATCH
            detail = f"{detail}: landed, not as planned; a person must check where the stake went"
    journal.settle_elsewhere(batch["batch_id"], state, inclusion, extrinsic_hash=str(extrinsic["extrinsic_hash"]),
                             detail=detail)
    entry = _batch_receipt(journal.batch(batch["batch_id"]), state, inclusion,
                           detail if execute else f"(would settle) {detail}")
    entry["executed_by"] = extrinsic.get("signer")
    return entry, detail


async def wait_for_block(chain: PayoutChain, block: int, *, wait_seconds: float, poll_seconds: float, clock,
                         sleep) -> int | None:
    """The finalized head once it has reached ``block``; None when it has not
    within ``wait_seconds``."""
    deadline = clock() + wait_seconds
    while True:
        head = await chain.finalized_block()
        if head >= int(block):
            return head
        if clock() >= deadline:
            return None
        await sleep(poll_seconds)


def _settle(journal: Journal, batch: Mapping, state: str, inclusion: Inclusion | None, detail: str,
            config: PayoutConfig, *, gone_block: int | None = None) -> dict:
    """Write a resolution down; what the receipt says of it. ``gone_block``:
    for a ``suspended`` batch, the finalized block no copy of its
    announcement stood at (``checked_removal``)."""
    if state == BATCH_FINALIZED:
        if batch.get("kind") == KIND_BURN:
            reconciled, why = reconcile_burn(batch, inclusion, collector_coldkey=config.collector_coldkey,
                                             collector_hotkey=config.collector_hotkey, netuid=config.netuid)
        else:
            reconciled, why = reconcile_events(batch["transfers"], inclusion,
                                               collector_coldkey=config.collector_coldkey,
                                               collector_hotkey=config.collector_hotkey, netuid=config.netuid)
        detail = f"{detail}; {why}"
        if not reconciled:
            state = BATCH_MISMATCH
            detail = f"{detail}: landed, not as planned; a person must check where the stake went"
        journal.mark_paid(batch["batch_id"], inclusion, reconciled=reconciled, detail=detail)
    elif state == BATCH_SUSPENDED:
        journal.mark_suspended(batch["batch_id"], detail, inclusion, gone_block=gone_block)
        # The receipt of the pass that suspends it says where its copies were read gone, as the journal now does.
        batch = {**batch, "gone_block": int(gone_block)}
    elif state in (BATCH_FAILED, BATCH_BLOCKED, BATCH_EXPIRED, BATCH_WITHDRAWN):
        journal.mark_released(batch["batch_id"], state, detail, inclusion)
    elif state == BATCH_ANNOUNCED:
        journal.mark_announced(batch["batch_id"], inclusion, detail)
    elif state == BATCH_REFUSED:
        # The chain will not run it: its announcement is removed, never retried.
        journal.keep_announced(batch["batch_id"], "refused", spent=True, inclusion=inclusion, detail=detail,
                               withdraw=f"the chain refused its execution in block {inclusion.block_number}: "
                                        f"{inclusion.error}")
    elif state == BATCH_UNSENT:
        journal.keep_announced(batch["batch_id"], "expired", spent=False, detail=detail)
    elif state == BATCH_FOREIGN:
        journal.mark_foreign(batch["batch_id"], detail)
    elif state == BATCH_UNKNOWN:
        journal.mark_unknown(batch["batch_id"], inclusion, detail)
    return _batch_receipt(batch, state, inclusion, detail)


def _announcement(batch: Mapping, announced_block: int | None = None) -> dict | None:
    """What a receipt says of a batch's announcement: the hash anyone can
    compare with the payer's announcements on the chain, where it landed, the
    delay its proxy had then, and its other extrinsics. ``announced_block`` is
    the block this journal's announcement landed in; ``consumed_blocks``, for
    a batch settled on an execution read on the chain, the blocks of the
    announcements of its call that execution consumed (an older copy's
    included), and None for any other. None for a batch paid in one
    extrinsic."""
    if batch.get("call_hash") is None:
        return None
    announced = batch.get("announced_block") if announced_block is None else announced_block
    delay = batch.get("delay")
    return {"call_hash": batch["call_hash"], "delay": delay, "announced_block": announced,
            "executable_from_block": None if announced is None or delay is None else int(announced) + int(delay),
            "not_before": batch.get("not_before"), "withdraw": batch.get("withdraw"),
            "gone_block": batch.get("gone_block"), "consumed_blocks": batch.get("consumed_blocks"),
            "extrinsics": [{"stage": e["stage"], "outcome": e["outcome"], "nonce": e["nonce"],
                            "extrinsic_hash": e["extrinsic_hash"], "block_number": e["block_number"],
                            "fee_tao_rao": e["fee_rao"], "detail": e["detail"]}
                           for e in batch.get("history") or []]}


def _burn_release_evidence(batch: Mapping) -> dict:
    evidence = {}
    if "burn_announcement_evidence" in batch:
        evidence["announcement"] = batch["burn_announcement_evidence"]
    execution = batch.get("burn_execution_evidence")
    if execution is not None and execution["extrinsic_hash"] == batch.get("extrinsic_hash"):
        evidence["execution"] = execution
    return {"burn_release_evidence": evidence} if evidence else {}


def _batch_receipt(batch: Mapping, state: str, inclusion: Inclusion | None, detail: str) -> dict:
    return {"batch_id": batch["batch_id"], "kind": batch.get("kind") or KIND_TRANSFERS,
            "burn_rao": batch.get("burn_rao"), "state": state, "nonce": batch.get("nonce"),
            "payer": batch.get("payer"), "stage": batch.get("stage"),
            "extrinsic_hash": batch.get("extrinsic_hash"), "era_block": batch.get("era_block"),
            "era_period": batch.get("era_period"),
            "block_number": None if inclusion is None else inclusion.block_number,
            "block_hash": None if inclusion is None else inclusion.block_hash,
            "fee_tao_rao": None if inclusion is None else inclusion.fee_rao,
            "events": None if inclusion is None else list(inclusion.events),
            "announcement": _announcement(batch, inclusion.block_number if state == BATCH_ANNOUNCED else None),
            "transfers": list(batch["transfers"]), "detail": detail, **_burn_release_evidence(batch)}


def _row_receipt(row: Mapping) -> dict:
    """A journal batch as a receipt lists it."""
    return {"batch_id": row["batch_id"], "kind": row.get("kind") or KIND_TRANSFERS, "burn_rao": row.get("burn_rao"),
            "state": row["state"], "nonce": row.get("nonce"),
            "payer": row.get("payer"), "stage": row.get("stage"),
            "extrinsic_hash": row.get("extrinsic_hash"), "era_block": row.get("era_block"),
            "era_period": row.get("era_period"), "block_number": row.get("block_number"),
            "block_hash": row.get("block_hash"), "fee_tao_rao": row.get("fee_rao"), "events": row.get("events"),
            "announcement": _announcement(row),
            "transfers": list(row["transfers"]), "detail": row.get("detail"), **_burn_release_evidence(row)}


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
    """Every batch (transfers or burn) whose fate is unknown, from the chain,
    before anything new is sent; each listed in ``receipt["recovered"]``. A
    dry run settles them in the journal's snapshot, so what it plans next is
    what an execution would. Returns (pending, unreadable): batches still in
    their window (nothing new may be sent) and batches the chain could not
    tell (nothing is settled or sent)."""
    pending = unreadable = 0
    for batch in journal.unresolved():
        state, inclusion, detail = await resolve_batch(batch, chain)
        state, detail, gone = await checked_removal(batch, chain, config, state, inclusion, detail)
        if state in (BATCH_PENDING, BATCH_UNREADABLE):
            pending += state == BATCH_PENDING
            unreadable += state == BATCH_UNREADABLE
            receipt["recovered"].append(_batch_receipt(batch, state, None, detail))
            continue
        entry = _settle(journal, batch, state, inclusion, detail, config, gone_block=gone)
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


def burn_needs_review(batch: Mapping) -> bool:
    """A burn transfer that needs review but has no ambiguous payer extrinsic."""
    if batch.get("kind") != KIND_BURN_TRANSFER:
        return False
    landed = batch.get("block_number") is not None
    return ((batch["state"] == BATCH_UNKNOWN and
             (batch.get("gone_block") is not None or (landed and batch.get("stage") == STAGE_WITHDRAW)))
            or (batch["state"] == BATCH_MISMATCH and landed))


async def check_journal(journal: Journal, chain: PayoutChain, config: PayoutConfig, receipt: dict, *,
                        pending: int, unreadable: int, separate_burn: bool = False) -> tuple[int, int | None]:
    """What stops every send: a batch waiting on a person, one the chain could
    not tell, a journal never initialised or kept for another collector or
    signing account, and a signing account's nonce that is not the one the
    journal expects. Returns (the finalized head, the nonce the journal
    expects)."""
    waiting = [batch for batch in journal.needs_person() if not (separate_burn and burn_needs_review(batch))]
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


async def check_collector(chain: PayoutChain, config: PayoutConfig, receipt: dict, head: int, *,
                          collector_fraction: float = 0.0) -> str:
    """The collector is not the subnet owner's (coldkey or hotkey), its
    coldkey holds its hotkey, and a payer, when one signs, holds on that
    coldkey the one proxy it signs through and no other: of type
    ``PAYER_PROXY_TYPE``, with no delay, or with one of at least
    ``config.payer_delay`` blocks. From ``DELAYED_FROM_FRACTION`` of the
    unpaid share routed to the collector (``collector_fraction``) on, only a
    payer whose proxy has a delay of ``PAYER_DELAY_BLOCKS`` at least sends.
    Otherwise nothing is sent. Returns the subnet owner's coldkey; the delay
    read is ``receipt["payer_delay"]``."""
    owner_coldkey, owner_hotkey = await chain.subnet_owner(head)
    hotkey_holder = await chain.hotkey_owner(config.collector_hotkey, head)
    receipt["subnet_owner"] = {"coldkey": owner_coldkey, "hotkey": owner_hotkey}
    receipt["collector_fraction"] = float(collector_fraction)
    if config.collector_coldkey == owner_coldkey or config.collector_hotkey == owner_hotkey:
        _stop(receipt, "the collector is the subnet owner's (coldkey or hotkey): the collector must be a key of its "
                       "own")
    elif hotkey_holder != config.collector_coldkey:
        _stop(receipt, f"the collector's hotkey belongs to {hotkey_holder}, not to the collector's coldkey")
    delay = None
    if config.payer is not None:
        proxies = [dict(p) for p in await chain.collector_proxies(head)]
        held = [p for p in proxies if str(p.get("delegate")) == config.payer]
        # The runtime runs a call under the first of a delegate's proxies that fits: a second one, of any
        # type or delay, could let the payer's key skip the delay of the first.
        if len(held) == 1 and str(held[0].get("proxy_type")) == PAYER_PROXY_TYPE \
                and type(held[0].get("delay")) is int and held[0]["delay"] >= 0:
            delay = held[0]["delay"]
        receipt.update({"collector_proxies": proxies, "payer_proxies": held, "payer_delay": delay})
        has = ", ".join(f"{p.get('proxy_type')} (delay {p.get('delay')})" for p in held) or "none"
        if config.payer == owner_coldkey:
            _stop(receipt, "the payer is the subnet owner's coldkey: the payer must be a key of its own")
        elif delay is None:
            _stop(receipt, f"the payer {config.payer} must hold one proxy on the collector's coldkey, of type "
                           f"{PAYER_PROXY_TYPE}, and no other; at block {head} it holds: {has}. The coldkey's "
                           f"holder signs Proxy.add_proxy(delegate {config.payer}, type {PAYER_PROXY_TYPE}, delay "
                           f"{config.payer_delay}), and removes any other proxy of that delegate")
        elif config.payer_delay == 0 and delay != 0:
            _stop(receipt, f"the payer {config.payer} holds no {PAYER_PROXY_TYPE} proxy with no delay on the "
                           f"collector's coldkey at block {head} (it holds: {has}). A proxy with a delay announces "
                           f"each batch, then executes it: name its delay (--payer-delay {delay})")
        elif delay < config.payer_delay:
            _stop(receipt, f"the payer's {PAYER_PROXY_TYPE} proxy has a delay of {delay} block(s) at block {head}, "
                           f"under the {config.payer_delay} this pass asks for (it holds: {has})")
    if collector_fraction >= DELAYED_FROM_FRACTION and (
            delay is None or delay < PAYER_DELAY_BLOCKS or config.payer_delay < PAYER_DELAY_BLOCKS):
        _stop(receipt, f"the collector receives {collector_fraction:.0%} of the unpaid share at block {head}: from "
                       f"{DELAYED_FROM_FRACTION:.0%} on, a pass sends only through a payer whose "
                       f"{PAYER_PROXY_TYPE} proxy has a delay of at least {PAYER_DELAY_BLOCKS} blocks (24 h), "
                       f"named with --payer and --payer-delay {PAYER_DELAY_BLOCKS}. This pass names "
                       + ("no payer" if config.payer is None else
                          f"a delay of {config.payer_delay}; the chain shows {delay}"))
    return owner_coldkey


async def send_batch(journal: Journal, chain: PayoutChain, config: PayoutConfig, batch_id: str,
                     signed: SignedBatch, *, wait_seconds: float, poll_seconds: float, clock,
                     sleep, mark=None) -> tuple[dict, bool]:
    """Keep a batch's extrinsic (``mark``: how the journal notes it before it
    is sent; by default as a reserved batch's payment), send it, and read its
    fate from the chain until it is known or ``wait_seconds`` pass. Returns
    (its receipt entry, whether its fate is known). An extrinsic the node
    refuses into its pool was never sent: a payment or an announcement is
    released at once (``expired``), its obligations due again, no attempt
    counted; an announced batch's execution or withdrawal leaves it
    announced (``unsent``). An extrinsic the signing service reads on the chain
    already (``on_chain``) is kept and not sent: the pool would refuse it as
    spent, and its announcement would be released while it stands."""
    (mark or journal.mark_submitted)(batch_id, signed)
    try:
        if not signed.on_chain:
            await chain.submit(signed)
    except PoolRejected as exc:
        detail = f"refused by the node's transaction pool, never sent: {exc}"
        batch = journal.batch(batch_id)
        if batch.get("stage") in (STAGE_EXECUTE, STAGE_WITHDRAW):
            detail = f"{detail}: its announcement stands"
            journal.keep_announced(batch_id, "refused by the pool", spent=False, detail=detail)
            return {**_batch_receipt(batch, BATCH_UNSENT, None, detail), "refused_by_pool": True}, True
        journal.mark_released(batch_id, BATCH_EXPIRED, detail)
        return {**_batch_receipt(journal.batch(batch_id), BATCH_EXPIRED, None, detail), "refused_by_pool": True}, True
    except Exception as exc:  # noqa: BLE001 - the send's fate is read from the chain, never assumed
        logger.warning("batch %s: send raised %r; reading the chain for its fate", batch_id, exc)
    deadline = clock() + wait_seconds
    while True:
        batch = journal.batch(batch_id)
        state, inclusion, detail = await resolve_batch(batch, chain)
        state, detail, gone = await checked_removal(batch, chain, config, state, inclusion, detail)
        if state not in (BATCH_PENDING, BATCH_UNREADABLE):
            return _settle(journal, batch, state, inclusion, detail, config, gone_block=gone), True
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
                    nonce: int, era_block: int, era_period: int, measure=None) -> tuple[list[Transfer], tuple | None]:
    """The longest head of ``group`` whose ``batch_all`` the runtime would
    admit: its declared weight (``Signer.declared_weight``, the node's fee
    query of the unsigned batch) under ``WEIGHT_HEADROOM`` of the per-extrinsic
    limit, in every dimension. Returns (that head, its declared weight); one
    transfer at least, even over the limit (the node then refuses it, and it
    is never sent). ``measure``: the weight of another extrinsic that carries
    the batch (an announced batch's execution)."""
    group = list(group)
    measure = measure or getattr(signer, "declared_weight", None)
    if measure is None or limit is None:
        return group, None
    while True:
        weight = await measure(group, nonce=nonce, era_block=era_block, era_period=era_period)
        if len(group) == 1 or _fits(weight, limit):
            return group, weight
        shrink = min(Fraction(int(most)) * WEIGHT_HEADROOM / int(used)
                     for used, most in zip(weight, limit) if used and most is not None)
        group = group[:max(1, min(len(group) - 1, math.floor(len(group) * shrink)))]


# -- the collector's surplus, moved to the burn account ------------------------------------------------------------


async def burn_facts(journal: Journal, chain: PayoutChain, config: PayoutConfig, burn: BurnRule, *,
                     obligations: Sequence[Obligation], rails: Mapping[str, int], now: float, head: int,
                     besides: Mapping | None = None) -> dict:
    """What the collector holds at ``head`` and keeps, read from the chain and the journal as they then stand:
    its stake, what is in flight, what its collector-rail tasks keep (``surplus.kept``: task by task, what is
    owed in detail, what its work awaiting audit may owe and its periods to come) and the surplus beyond all
    three and the operating reserve. ``besides``: a burn transfer whose own amount is left out of what is in flight (the
    one a pass is about to execute)."""
    from reliquary.ledger.surplus import kept

    stake = await chain.collector_stake_rao(head)
    in_flight = journal.in_flight_rao() - (int(besides["burn_rao"]) if besides is not None else 0)
    valued = obligations if burn.obligations is None else burn.obligations
    held = kept(valued, journal, rails, now, unsettled=burn.unsettled, bounds=burn.bounds)
    reserve = max(config.reserve_rao, BURN_BUFFER_RAO)
    surplus = max(0, stake - held["kept_rao"] - in_flight - reserve)
    return {"finalized_block": head, "collector_stake_rao": stake, "in_flight_rao": in_flight, **held,
            "reserve_rao": reserve, "surplus_rao": surplus}


def _unknowable(burn: BurnRule, rails: Mapping[str, int]) -> list[str]:
    """Why what the collector owes is not known, as the burn rule was read: each one holds every burn transfer."""
    return [*burn.cannot_know, *(f"nothing bounds what collector-rail task {task} may still be owed"
                                 for task in sorted(set(rails) - set(burn.bounds)))]


async def burn_account_state(journal: Journal, chain: PayoutChain, burn: BurnRule,
                             head: int) -> tuple[dict, str | None]:
    """The burn account at ``head`` against the journal, and why no burn transfer may be planned now (None:
    nothing stands in the way). The burner signs one ``burn_alpha`` per transfer moved to the account, of
    that transfer's credit: so the account's nonce is the number of transfers it has burned, and once the last
    one is burned it holds no more than the residue a read back of its position may leave. A nonce past the
    transfers moved (and the signatures a person explained) is a signature of something else, or a burn the
    chain refused; a stake past the residue is a credit still in transit, or one no transfer explains; a nonce
    short of them, with no stake left, is a credit gone without a burn."""
    nonce = await chain.account_nonce(burn.account, head)
    stake = await chain.account_stake_rao(burn.account, head)
    moved = len(journal.moved_to_burn())
    allowed = moved + journal.burn_signatures_allowed()
    state = {"account": burn.account, "finalized_block": head, "nonce": nonce, "stake_rao": stake,
             "transfers_moved": moved, "signatures_allowed": allowed, "residue_rao": burn.residue_rao}
    if nonce > allowed:
        return state, (f"the burn account has signed {nonce} extrinsic(s) at block {head}, and the {moved} "
                       f"transfer(s) moved to it explain {allowed}: one burn each, and those a person explained. It "
                       "signed something other than the burn of a credit, or a burn the chain refused. A person reads "
                       "its extrinsics on the chain and explains them (reliquary ledger burn-allow), or takes its key "
                       "out of service")
    if stake > burn.residue_rao:
        return state, (f"the burn account holds {stake} rao on the collector's hotkey at block {head}, past the "
                       f"residue of {burn.residue_rao}: the credit of the last transfer is not burned yet, or a credit "
                       "no transfer explains. The burner burns what each transfer credited, never the balance")
    if nonce < moved:
        return state, (f"the burn account has signed {nonce} extrinsic(s) at block {head}, for {moved} transfer(s) "
                       "moved to it, and holds no more than the residue: a credit left it without a burn of its key. A "
                       "person reads the account on the chain")
    return state, None


def next_pass_due_rao(obligations: Iterable[Obligation], journal: Journal, rails: Mapping[str, int], *,
                      by: float) -> int:
    """What the next pass is expected to announce, as known now: every collector-rail obligation due by ``by``
    (that pass's instant, its lead included) that is in no batch yet, and the journal's due rows that no
    obligation lists. An obligation held back (no owner found, a rate not frozen, a closing missing) counts too:
    the next pass tries it again."""
    obligations = list(obligations)
    mine = [o for o in obligations if o.task_id in rails and o.work_period >= rails[o.task_id] and o.due_at <= by]
    rows = journal.rows(o.obligation_id for o in mine)
    due = 0
    for obligation in mine:
        row = rows.get(obligation.obligation_id)
        if row is None:
            due += obligation.amount_rao
        elif row["state"] == DUE:
            due += max(obligation.amount_rao, int(row["amount_rao"]))
    listed = {o.obligation_id for o in obligations}
    return due + sum(int(row["amount_rao"]) for oid, row in journal.due_rows().items() if oid not in listed)


def daily_burn_announcement_refusal(burn: BurnRule, at: float) -> str | None:
    if burn.weekday is None and datetime.fromtimestamp(at, timezone.utc).hour >= DAILY_BURN_ANNOUNCE_CUTOFF_HOUR:
        return f"new daily burn announcements close at {DAILY_BURN_ANNOUNCE_CUTOFF_HOUR:02d}:00 UTC"
    return None


async def plan_burn_transfer(journal: Journal, chain: PayoutChain, config: PayoutConfig, burn: BurnRule, *,
                             obligations: Sequence[Obligation], rails: Mapping[str, int], now: float, head: int,
                             floor_rao: int, next_due_by: float, room=None) -> dict:
    """What a pass moves to the burn account now, and what held it back: ``planned_rao`` (0: nothing) and
    ``held`` (why, or None), with what was read. The miners go first: it is computed once the pass's payments
    are reserved, from the stake less everything in flight (those payments included), what the collector-rail
    tasks keep, and the reserve; then bounded by the owner's figure (``burn.max_rao``) and by what the payer's
    signing service has left under its ceilings (``room``: an awaitable that reads it, None when it cannot be
    asked) less known payments due by ``next_due_by`` and the provision for work that may still settle. The
    move's announcement counts in the service's day for a day of blocks: if its execution has not passed its
    delay when the next pass announces, the next pass's payments still fit beside it. A dry run plans it on a
    copy of its journal in which its planned payments are reserved."""
    plan: dict = {"account": burn.account, "max_rao": burn.max_rao, "day": burn_day_name(burn.weekday),
                  "planned_rao": 0, "left_rao": 0, "held": None}

    def hold(why: str) -> dict:
        plan["held"] = why
        return plan

    if config.payer is None or config.payer_delay < PAYER_DELAY_BLOCKS:
        return hold(f"the surplus moves to the burn account only through a payer whose proxy has a delay of "
                    f"{PAYER_DELAY_BLOCKS} blocks at least: what it announces stands that long before anyone can "
                    "execute it")
    if burn.account in (config.collector_coldkey, config.collector_hotkey, config.payer):
        raise PayoutError("the burn account is an account of its own, not the collector's or the payer's")
    standing = journal.open_burn_transfers()
    if standing:
        return hold(f"burn transfer {standing[0]['batch_id']} is {standing[0]['state']}: one is in transit at a "
                    "time, until it is settled")
    if (why := daily_burn_announcement_refusal(burn, now)) is not None:
        return hold(why)
    # A daily cycle closes when a move settles, even if it was announced a day earlier. The next announcement
    # can then use a new cap, and a second pass cannot start another move at the previous trial cap.
    cycle = burn_cycle(journal.clock(), burn.weekday)
    when = "updated_at" if burn.weekday is None else "created_at"
    made = [b for b in journal.moved_to_burn() if burn_cycle(float(b[when]), burn.weekday) == cycle]
    if made and (burn.weekday is None or not int(made[-1].get("burn_left_rao") or 0)):
        opens = datetime.fromtimestamp(burn_cycle_opens(cycle + 1, burn.weekday), timezone.utc)
        return hold(f"burn transfer {made[-1]['batch_id']} closed this cycle's move ({burn_day_name(burn.weekday)}): "
                    f"the next cycle opens {opens:%Y-%m-%d} 00:00 UTC")
    unknown = _unknowable(burn, rails)
    if unknown:
        return hold(f"what the collector owes cannot be known: {unknown[0]}")
    try:
        plan["burn_account"], why = await burn_account_state(journal, chain, burn, head)
        if why is not None:
            return hold(why)
        facts = await burn_facts(journal, chain, config, burn, obligations=obligations, rails=rails, now=now,
                                 head=head)
    except ChainReadError as exc:
        # The payments of the pass are sent: the burn transfer waits for a pass that reads the chain.
        return hold(f"the chain could not be read at block {head}: {exc}")
    plan.update(facts)
    # The registry is read again after the balance: a rail declared, or a ceiling or a rate changed, between
    # the two reads is not in the bounds computed from the first.
    why = await burn_rails_refusal(burn)
    if why is not None:
        return hold(why)
    try:
        left = None if room is None else await room()
    except Exception as exc:  # noqa: BLE001 - the payments are sent: the burn transfer waits for a later pass
        return hold(f"the payer's signing service did not say what its ceilings leave: {exc}")
    plan["signer_room_rao"] = left
    valued = obligations if burn.obligations is None else burn.obligations
    plan["next_pass_due_rao"] = due_next = next_pass_due_rao(valued, journal, rails, by=next_due_by)
    plan["next_pass_provision_rao"] = provision = facts["unsettled_rao"] + facts["ahead_rao"]
    if room is not None and left is None:
        return hold("the payer's signing service has read no head since it started: what its ceilings leave is "
                    "not known, nor whether the next pass's payments would still fit under them beside this move")
    wanted = min(facts["surplus_rao"], burn.max_rao)
    amount = wanted if left is None else min(wanted, max(0, int(left) - due_next - provision))
    if amount < floor_rao:
        return hold(f"{amount} rao is less than the {floor_rao} rao a transfer must be worth")
    plan["planned_rao"] = amount
    # Cut short by the signing service's room: the next pass of the cycle moves the rest, once this is burned.
    plan["left_rao"] = wanted - amount
    return plan


async def burn_transfer_check(journal: Journal, chain: PayoutChain, config: PayoutConfig, burn: BurnRule | None,
                              batch: Mapping, *, obligations: Sequence[Obligation], rails: Mapping[str, int],
                              now: float, head: int) -> tuple[str | None, str | None]:
    """Whether an announced burn transfer may be executed at ``head``: ``(None, None)``, it may;
    ``("defer", why)``, the surplus could not be established; ``("withdraw", why)``, the transfer was refused.
    The pass removes a mature announcement in either case.

    It was announced out of a surplus computed when it was reserved, over a bound that holds every period up to
    some days ahead, and its amount has been counted in flight since: no payment was funded from it. It is
    executed only when the surplus is still there now, the transfer itself left out of what is in flight.
    Otherwise it is withdrawn, never executed short. A pass that reads no burn rule withdraws it: a burn
    transfer is executed only by a pass that recomputes the surplus. Any account may still execute it before
    the removal lands: the amount was surplus when it was announced, and stays counted until it is settled."""
    if burn is None:
        return "withdraw", ("this pass reads no burn rule: a burn transfer is executed only by a pass that computes "
                            "the collector's surplus again first")
    transfers = [(str(t.get("coldkey")), int(t.get("amount_rao") or 0), list(t.get("obligation_ids") or []))
                 for t in batch.get("transfers") or []]
    if transfers != [(burn.account, int(batch.get("burn_rao") or 0), [])]:
        return "withdraw", (f"it moves {transfers!r}, not one transfer of its {batch.get('burn_rao')} rao to the burn "
                            f"account this release names ({burn.account})")
    amount = int(batch["burn_rao"])
    if amount > burn.max_rao:
        return "withdraw", f"the burn transfer of {amount} rao exceeds this pass's cap of {burn.max_rao} rao"
    unknown = _unknowable(burn, rails)
    if unknown:
        return "defer", f"what the collector owes cannot be known: {unknown[0]}"
    try:
        _, why = await burn_account_state(journal, chain, burn, head)
        if why is not None:
            return "withdraw", why
        facts = await burn_facts(journal, chain, config, burn, obligations=obligations, rails=rails, now=now,
                                 head=head, besides=batch)
    except ChainReadError as exc:
        return "defer", f"the chain could not be read at block {head}: {exc}"
    why = await burn_rails_refusal(burn)
    if why is not None:
        return "defer", why
    if amount > facts["surplus_rao"]:
        return "withdraw", (f"at block {head} the collector's surplus besides this transfer is {facts['surplus_rao']} "
                            f"rao (stake {facts['collector_stake_rao']}, kept {facts['kept_rao']}, in flight "
                            f"{facts['in_flight_rao']}, reserve {facts['reserve_rao']}), under the {amount} it moves: "
                            "it is never executed short of its surplus")
    return None, None


async def burn_rails_refusal(burn: BurnRule) -> str | None:
    try:
        if burn.verify_rails is not None and not await burn.verify_rails():
            return "the collector rails changed in the registry while the balance was read"
    except Exception as exc:  # noqa: BLE001 - miner payments do not depend on this extra registry read
        return f"the collector rails could not be reread ({type(exc).__name__})"
    return None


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
                closing_late: Collection[str] = (), contract_holds: Mapping[str, str] | None = None,
                contract_offsets: Iterable[Obligation] = (), execute: bool = False, signer: Signer | None = None,
                confirm_rao: int | None = None,
                confirm_plan: str | None = None, wait_seconds: float = 600.0, poll_seconds: float = 12.0,
                clock=time.time, sleep=asyncio.sleep, unpublished: Collection[str] | None = None,
                payout_tiers: Sequence[tuple[int, float]] = (), announce_lead_seconds: float = 0.0,
                auto_confirm_rao: int | None = None,
                published_announcements: Collection[tuple[str, int]] | None = None,
                watch: Mapping | None = None, timer=watch_proof.boot_clock, burn: BurnRule | None = None,
                read_burn: Callable[[], Awaitable[BurnRule]] | None = None) -> dict:
    """``watch``: what the announcement watch last observed, as read on GitHub
    just before the pass (``watch_proof.read``). A payer whose proxy has a
    delay announces a batch only while that observation, and the run that
    made it, are less than ``watch_proof.MAX_AGE_SECONDS`` old less a margin,
    on GitHub's own clock when it was read plus the time passed since on the
    host's boot clock (``timer``), and names this pass's collector and payer.
    The wall clock (``clock``) must have gone on as the boot clock did since
    the reading: if it went back, or the two differ by more than
    ``watch_proof.CLOCK_TOLERANCE_SECONDS``, nothing more is announced.
    It is judged three times for a batch: before the batch is composed, once
    it is, just before it is reserved, and once it is reserved and its
    announcement composed, just before its signature is asked for. Refused
    before the reservation, the batch is neither reserved nor signed. Refused
    after it, the batch is released (``expired``, with the reason), its
    obligations due again in the same transaction, and no signature is asked
    for. Either way the pass announces nothing more, and what it
    removed or executed before stands. A signature asked for in time goes its
    way. None, it was not read: nothing is
    announced.
    ``published_announcements``: the announcements the public index shows
    listed less than ``PUBLICATION_GRACE_BLOCKS`` after they landed, as (call
    hash, block) (``receipts.published_announcements``). An announced batch
    is executed only when its own is among them: what it pays was then public
    for nearly all the time it stood. One that is not, ``PUBLICATION_GRACE_BLOCKS``
    after it landed, is removed by this pass, never executed. Younger, it
    waits for its receipt. None, the index was not read: no announced batch
    is executed, and none is removed for it.
    ``contract_holds``: each contract order with no valid closing read, and
    why (``Ledger.contract_holds``): every one of its collector-rail
    obligations is held, whatever its due time, until a valid closing lets its
    debts be taken (the watch holds them by the same rule). A closing absent or
    unreadable holds that order only. ``closing_late``: the retired ones among
    them with no closing yet (``sources.closing_late``), listed.
    ``contract_offsets``: every obligation a contract debt was taken from
    (``Ledger.offsets``), dropped ones included; those due at this pass are
    listed in the receipt with what they earned and what was taken.
    ``payout_tiers``: the collector's fraction of the unpaid share by block
    (``constants.PAYOUT_TIERS``), for the delay a payer must have.
    ``auto_confirm_rao``: an unattended pass. No person confirms its plan: a
    plan of at most this many rao is announced under this rule, a larger one
    stops the pass. It announces only, through a payer whose proxy has a delay
    of ``PAYER_DELAY_BLOCKS`` at least: what it announces stands on the chain
    for that long before it can be executed.
    ``announce_lead_seconds``: how long before they are due a payer whose
    proxy has a delay announces obligations, so that they are executed when
    due, not a delay later; an obligation is announced only once its work day
    has closed, and never executed before it is due.
    ``burn``: the collector's surplus is moved to the burn account
    (``BurnRule``). Once the pass's payments are announced, and only then, it
    announces one transfer of what is left beyond what the collector keeps
    (``plan_burn_transfer``), as a batch of its own that names no
    obligation; one stands at a time. An announced burn transfer is executed
    only when the surplus is still there (``burn_transfer_check``), and
    withdrawn otherwise, or by a pass with no ``burn``. A dry run says what it
    would move."""
    if burn is not None and burn.account in (config.collector_coldkey, config.collector_hotkey, config.payer):
        raise PayoutError("the burn account is an account of its own, not the collector's or the payer's")
    if auto_confirm_rao is not None:
        if isinstance(auto_confirm_rao, bool) or not isinstance(auto_confirm_rao, int) or auto_confirm_rao < 0:
            raise PayoutError("the ceiling of an unattended pass is a number of rao >= 0")
        if confirm_rao is not None or confirm_plan is not None:
            raise PayoutError("a pass is confirmed by a person or by its ceiling, not both")
        if config.payer is None or config.payer_delay < PAYER_DELAY_BLOCKS:
            raise PayoutError(f"an unattended pass announces only: it needs a payer whose proxy has a delay of "
                              f"{PAYER_DELAY_BLOCKS} blocks at least")
    lead = float(announce_lead_seconds)
    if not 0.0 <= lead < math.inf:      # NaN fails too
        raise PayoutError(f"announce_lead_seconds must be a number of seconds >= 0, got {announce_lead_seconds!r}")
    if lead and not config.payer_delay:
        raise PayoutError("obligations are announced ahead only by a payer whose proxy has a delay")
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
    # What the next pass announces is due by its instant and its lead: a move to the burn account leaves it room.
    next_due_by = pay_instant(pass_day + timedelta(days=1), terms) + lead
    receipt: dict = {"schema": PAYOUT_RECEIPT_SCHEMA, "mode": MODE_EXECUTE if execute else MODE_DRY_RUN,
                     "pass_day": pass_day.isoformat(), "pass_at": at, "as_of": float(now), **config.to_dict(),
                     "terms": terms_dict(terms), "announce_lead_seconds": lead, "collector_rails": rails,
                     "unreported": [_row_receipt(b) for b in journal.unreported()],
                     "recovered": [], "announced": [], "batches": [], "stopped": None}

    # 1. What is not known yet, from the chain; then the journal against the chain; then the collector.
    # A journal kept for another collector or signing account is settled on nothing: this pass reads another
    # account's nonce, which says nothing of that journal's batches.
    mismatch = journal_mismatch(journal, config)
    if mismatch is None:
        pending, unreadable = await recover(journal, chain, config, receipt, execute=execute)
    else:
        _stop(receipt, mismatch)
        pending = unreadable = 0
    head, expected = await check_journal(journal, chain, config, receipt, pending=pending, unreadable=unreadable,
                                         separate_burn=True)
    # A journal that does not know its batches or its nonce sends nothing, a removal included. Any later stop
    # holds executions and announcements only.
    blind = receipt["stopped"] is not None
    owner_coldkey = await check_collector(chain, config, receipt, head,
                                          collector_fraction=payout_fraction(payout_tiers, head))
    chain_delay = receipt.get("payer_delay")
    check_published(receipt, unpublished)

    # 2. Batches announced by earlier passes: what the chain still holds of each, and what this pass does
    # with it. One whose announcement is gone, though this journal neither executed nor removed it, is read
    # from the block it left the chain in: another account's plain execution settles it, before anything is
    # planned; anything else waits on a person, and stops the pass.
    waiting = journal.announced() if mismatch is None else []
    if mismatch is None and config.payer is not None and (config.payer_delay > 0 or journal.open_calls()):
        on_chain = await chain.payer_announcements(head)
        # An announcement stands until it is executed or removed, even through the removal of the payer's
        # proxy, and any account may execute it once it is past the delay of the proxy the payer then holds.
        # So every one the payer holds on the collector's coldkey must be a batch this journal holds as open.
        known = journal.open_calls()
        for batch in journal.needs_person():
            if burn_needs_review(batch):
                known.pop(str(batch.get("call_hash")).lower(), None)
        strays = [dict(a) for a in on_chain
                  if str(a.get("real")) == config.collector_coldkey and str(a.get("call_hash")).lower() not in known]
        receipt["stray_announcements"] = strays
        receipt["foreign_copies"] = []
        if strays:
            _stop(receipt, f"the payer holds {len(strays)} announcement(s) on the collector's coldkey at block "
                           f"{head} that this journal does not hold as open "
                           f"({', '.join(str(a.get('call_hash')) for a in strays)}): made with the payer's key "
                           "outside this journal, or left by a batch settled by hand. Past the proxy's delay, "
                           "any account may execute them. The collector's coldkey rejects each "
                           "(Proxy.reject_announcement), or the payer removes it "
                           "(Proxy.remove_announcement); nothing is executed or announced while one is left")
        for batch in waiting:
            status, why, executable = announcement_status(batch, on_chain, collector_coldkey=config.collector_coldkey,
                                                          head=head, delay=chain_delay, now=now)
            if status == ANNOUNCEMENT_GONE:
                entry, why = await settle_gone(journal, chain, config, batch, head, why, execute=execute)
                if entry is not None:
                    receipt["recovered"].append(entry)
                if (entry is None or entry["state"] in NEEDS_PERSON) and not burn_needs_review(
                        journal.batch(batch["batch_id"])):
                    _stop(receipt, f"batch {batch['batch_id']}: {why}")
            key = announcement_key(batch)
            published = None if published_announcements is None else key in published_announcements
            if (status in (ANNOUNCEMENT_WAITING, ANNOUNCEMENT_READY) and published is False and key is not None
                    and head - key[1] >= PUBLICATION_GRACE_BLOCKS):
                # Nobody could read what it pays while it was young: it is never executed. Its transfers stay
                # out of the public receipts while it stands (``receipts.publish``), and it is removed now.
                reason = (f"the public index does not show its announcement (block {key[1]}) listed within "
                          f"{PUBLICATION_GRACE_BLOCKS} blocks: at finalized block {head} it is {head - key[1]} "
                          "blocks old, and what it pays was not public while it stood")
                if not blind:       # a dry run marks its snapshot of the journal, never the file
                    journal.withdraw(batch["batch_id"], reason=reason)
                    batch = journal.batch(batch["batch_id"])
                status, why, executable = ANNOUNCEMENT_WITHDRAW, f"its announcement is to be removed: {reason}", None
            copies = [] if status == ANNOUNCEMENT_GONE else announcement_copies(
                batch, on_chain, collector_coldkey=config.collector_coldkey)
            foreign = copies_not_made(batch, copies)
            kind = copy_kind(batch, copies)
            own = announced_in(batch)
            if kind == COPY_UNDETERMINED:
                # The journal does not hold the block its own announcement was finalized in: no copy can be
                # attached to it, and the age of one does not say whose it is. It is not executed, and this
                # pass removes nothing by itself. Whatever then takes the copies off the chain, its
                # obligations stay reserved until a person settles the batch. (A dry run marks its snapshot
                # of the journal, never the file.)
                reason = (f"undetermined: its call stands announced at finalized block {head} in block(s) "
                          f"{', '.join(map(str, copies))}, and this journal does not hold the block its own "
                          "announcement was finalized in. Which announcement is its own cannot be told: the age "
                          "of a copy does not say")
                journal.keep_reserved(batch["batch_id"], suspend=reason)
                batch = journal.batch(batch["batch_id"])
                if status != ANNOUNCEMENT_WITHDRAW:     # a removal a person asked for goes on
                    status, why, executable = ANNOUNCEMENT_HELD, f"it is neither executed nor removed: {reason}", None
            elif kind is not None:
                # The chain holds an announcement of this call that this journal did not make. One execution
                # would consume only the copies past their delay, and any other could be executed again: every
                # copy is removed now, whatever its age, and the batch is not announced again by itself.
                if kind == COPY_REPLACEMENT:
                    reason = (f"a replacement that does not match: its call stands announced at finalized block "
                              f"{head} in block(s) {', '.join(map(str, foreign))}, not in block "
                              f"{own} where this journal announced it. The journal's "
                              "announcement is gone, and another of the same call stands in its place, made "
                              "with the payer's key outside this journal")
                else:
                    reason = (f"a duplicate: its call stands announced {len(copies)} time(s) at finalized block "
                              f"{head}, in block(s) {', '.join(map(str, copies))}, and this journal announced it "
                              f"once, in block {own}: block(s) "
                              f"{', '.join(map(str, foreign))} hold an announcement made with the payer's key "
                              "outside this journal")
                # Said in the journal even when this pass sends nothing (a journal that does not know its
                # nonce): whatever then takes the copies off the chain, the batch's obligations stay reserved.
                # (A dry run marks its snapshot of the journal, never the file.)
                journal.withdraw(batch["batch_id"], reason=reason, suspend=reason)
                batch = journal.batch(batch["batch_id"])
                status, why, executable = ANNOUNCEMENT_WITHDRAW, f"its announcement is to be removed: {reason}", None
            if kind is not None:
                receipt["foreign_copies"].append({
                    "batch_id": batch["batch_id"], "call_hash": batch["call_hash"], "kind": kind,
                    "announced_block": own, "standing_blocks": copies,
                    # None: the journal cannot tell which of them it did not make.
                    "not_made_blocks": None if kind == COPY_UNDETERMINED else foreign})
            receipt["announced"].append({
                "batch_id": batch["batch_id"], "status": status, "detail": why, "payer": batch.get("payer"),
                "announcement": {**_announcement(batch), "executable_from_block": executable},
                "blocks_left": None if executable is None else max(0, executable - head),
                # Whether the public index shows its announcement listed in time; None: the index was not read.
                "published": published, "kind": batch.get("kind") or KIND_TRANSFERS,
                "transfers": list(batch["transfers"])})
    untold = [item for item in receipt.get("foreign_copies") or () if item["kind"] == COPY_UNDETERMINED]
    told = [item for item in receipt.get("foreign_copies") or () if item["kind"] != COPY_UNDETERMINED]
    if untold:
        named = ", ".join(f"batch {item['batch_id']} (call {item['call_hash']}, standing in block(s) "
                          f"{', '.join(map(str, item['standing_blocks']))})" for item in untold)
        unattached = (f"{len(untold)} announced batch(es) stand on the chain and this journal does not hold the "
                      f"block it announced them in: {named}. Which announcement is the journal's own cannot be "
                      "told (the age of one does not say), so none is executed, and this pass removes none by "
                      "itself. Their obligations stay reserved. A person reads the chain, has the announcement "
                      "removed (reliquary ledger withdraw: the removal takes every copy off the chain), then "
                      "settles the batch (reliquary ledger settle). Nothing is executed or announced this pass")
        receipt["stopped"] = unattached if receipt["stopped"] is None else f"{receipt['stopped']}. Also: {unattached}"
    if told:
        named = ", ".join(f"batch {item['batch_id']} (call {item['call_hash']}, "
                          + ("replaced by an announcement that does not match the journal's, in"
                             if item["kind"] == COPY_REPLACEMENT else "announced again, in")
                          + f" block(s) {', '.join(map(str, item['not_made_blocks']))})"
                          for item in told)
        copied = (f"{len(told)} announced batch(es) stand on the chain in a block this "
                  f"journal did not announce them in: {named}. Made with the payer's key outside this journal; an "
                  "execution consumes only the copies past their delay, and any account could execute another, "
                  "again or in the journal's place. "
                  + ("This pass sends nothing: the collector's coldkey rejects the announcement "
                     "(Proxy.reject_announcement), which takes every copy off the chain" if blind else
                     "Every copy is removed now (Proxy.remove_announcement removes them all), and the batch's "
                     "obligations are not announced again until a person settles it (reliquary ledger settle). "
                     "If the removal fails, the collector's coldkey rejects the announcement "
                     "(Proxy.reject_announcement)")
                  + ". Nothing is executed or announced this pass")
        # Said whatever stopped the pass first: this one is an alert of its own.
        receipt["stopped"] = copied if receipt["stopped"] is None else f"{receipt['stopped']}. Also: {copied}"
    # Batches removed beside an announcement this journal did not make: said by every pass until a person
    # settles each. They stop nothing.
    receipt["suspended_batches"] = [] if mismatch is not None else [
        {"batch_id": b["batch_id"], "call_hash": b.get("call_hash"), "transfers": len(b["transfers"]),
         "rao": sum(int(t["amount_rao"]) for t in b["transfers"]), "why": b.get("suspend"),
         "gone_block": b.get("gone_block")} for b in journal.suspended()]
    receipt["unpublished_announcements"] = (None if published_announcements is None else sorted(
        item["batch_id"] for item in receipt["announced"] if not item["published"]))

    # 3. The floor per destination, at the subnet's price at this head.
    price = await chain.alpha_price_rao(head)
    floor = transfer_floor(config.min_transfer_rao, price, config.price_margin)
    receipt.update({"min_transfer_rao": floor["alpha_rao"], "min_transfer_tao": floor["tao"],
                    "min_transfer_source": floor["source"],
                    "chain_transfer_minimum_rao": floor["chain_transfer_minimum_rao"],
                    "alpha_price_rao": price, "alpha_price_tao": price / RAO_PER_ALPHA,
                    "alpha_price_source": f"SwapRuntimeApi.current_alpha_price({config.netuid}) at finalized block "
                                          f"{head}"})

    # 4. What is due at this pass and the collector pays. With a lead, what will be due within it and whose
    # work day has closed: it is announced now, and executed once due.
    due = [o for o in obligations
           if o.due_at <= at + lead and state_at(o, now + lead) == DUE and state_at(o, now) in (HELD, DUE)]
    offset = [o for o in contract_offsets
              if o.due_at <= at + lead and state_at(o, now + lead) == DUE and state_at(o, now) in (HELD, DUE)]
    native = [o for o in due if o.task_id not in rails or o.work_period < rails[o.task_id]]
    mine = [o for o in due if o.task_id in rails and o.work_period >= rails[o.task_id]]
    unconfirmed_rail = [o for o in mine if o.archived_rail not in (None, "collector")]
    mine = [o for o in mine if o.archived_rail in (None, "collector")]
    holds = contract_holds or {}
    no_closing = [o for o in mine if holds.get(o.task_id) == CLOSING_MISSING]
    closing_unreadable = [o for o in mine if holds.get(o.task_id) == CLOSING_UNREADABLE]
    mine = [o for o in mine if o.task_id not in holds]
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
                 CLOSING_MISSING: _listed(no_closing), CLOSING_UNREADABLE: _listed(closing_unreadable),
                 "rate_not_frozen": _listed(unfrozen), "amount_changed": _listed(changed),
                 "to_subnet_owner": _listed(to_owner), "coldkey_refused": _listed(refused)},
        "contract_closing_late": sorted(map(str, closing_late)),
        # What contract debts took from the obligations due: a fully offset one is in no transfer.
        "contract_offsets": [{"obligation_id": o.obligation_id, "task_id": o.task_id, "hotkey": o.hotkey,
                              "gross_rao": o.gross_rao, "offset_rao": o.offset_rao}
                             for o in sorted(offset, key=lambda o: o.obligation_id)],
        "journal_only": {"obligations": len(journal_only),
                         "rao": sum(int(r["amount_rao"]) for r in journal_only.values()),
                         "obligation_ids": sorted(journal_only)},
        "valued_under": valued_under(transfers, by_id),
        "planned": {"transfers": len(transfers), "rao": sum(t.amount_rao for t in transfers),
                    "obligations": sum(len(t.obligation_ids) for t in transfers)},
        "planned_transfers": [t.to_dict() for t in transfers], "plan_digest": digest, "alone": sorted(alone),
        "confirmed_rao": confirm_rao, "confirmed_plan": confirm_plan,
        # Who confirmed the plan, once it is: "person" (both figures given) or "rule" (an unattended pass,
        # under its ceiling). None: nothing was planned, or nothing was confirmed.
        "auto_confirm_rao": auto_confirm_rao, "confirmed_by": None})

    delayed = config.payer_delay > 0
    judged: dict = {"elapsed": None}        # the boot clock's time since the reading, when the watch was last judged

    def unwatched() -> str | None:
        """Why nothing is announced now; None: the watch is watching. The receipt keeps what was
        read and how it was judged. The observation's age counts on GitHub's own clock when it
        was read (``github_at``), plus the time passed since on the host's boot clock: never on
        the host's wall clock, nor on the instant the pass pays for. The wall clock is only
        compared with the boot clock."""
        elapsed = watch_proof.elapsed_since(watch, timer)
        wall = watch_proof.wall_since(watch, clock)
        read_at = None if watch is None else watch.get("read_at")
        github_at = None if watch is None else watch.get("github_at")
        why = watch_proof.refusal(watch, collector_coldkey=config.collector_coldkey, payer=config.payer,
                                  elapsed=elapsed, wall_elapsed=wall, earlier=judged["elapsed"])
        if elapsed is not None:
            judged["elapsed"] = elapsed
        timed = isinstance(github_at, (int, float)) and not isinstance(github_at, bool) and elapsed is not None
        receipt["watch"] = {"read_at": read_at, "github_at": github_at,
                            "clock_skew_seconds": None if watch is None else watch.get("clock_skew_seconds"),
                            "source": None if watch is None else watch.get("source"),
                            "observation": None if watch is None else watch.get("observation"),
                            "error": None if watch is None else watch.get("error"),
                            "max_age_seconds": watch_proof.MAX_AGE_SECONDS,
                            "margin_seconds": (watch_proof.DATE_MARGIN_SECONDS
                                               + watch_proof.CLOCK_TOLERANCE_SECONDS),
                            "elapsed_seconds": elapsed, "wall_elapsed_seconds": wall,
                            "judged_at": float(github_at) + elapsed if timed else None, "refusal": why}
        return why

    # Only a payer with a delay announces: any other asks nothing of the watch.
    receipt["watch"] = None
    if delayed:
        unwatched()
    receipt["burn"] = None
    if read_burn is not None and not blind and not execute:
        burn = await read_burn()
    if burn is not None and not blind and not execute:
        # What this pass would move: planned on a copy of its journal in which its planned payments are reserved,
        # as an execution reserves them before it plans the move (no longer owed, in flight instead).
        preview = journal.snapshot()
        try:
            unreserved = None
            if transfers:
                try:
                    preview.reserve(f"{pass_day.isoformat()}-preview", pass_day, transfers, by_id,
                                    {oid: t.coldkey for t in transfers for oid in t.obligation_ids})
                except PayoutError as exc:
                    unreserved = f"the planned payments could not be reserved: {exc}"
            receipt["burn"] = (await plan_burn_transfer(preview, chain, config, burn, obligations=obligations,
                                                        rails=rails, now=now, head=head, floor_rao=floor["alpha_rao"],
                                                        next_due_by=next_due_by)
                               if unreserved is None else
                               {"account": burn.account, "max_rao": burn.max_rao, "day": burn_day_name(burn.weekday),
                                "planned_rao": 0, "left_rao": 0, "held": unreserved})
        finally:
            preview.close()
    if blind or not execute:
        return _close(receipt)
    # Stopped for anything but its journal: nothing is executed or announced, and the removals go on. A removal
    # pays nothing and takes an announcement off the chain.
    removals_only = receipt["stopped"] is not None
    if removals_only and not any(item["status"] == ANNOUNCEMENT_WITHDRAW for item in receipt["announced"]):
        return _close(receipt)
    if (delayed or receipt["announced"]) and not all(hasattr(signer, name) for name in _ANNOUNCING):
        raise PayoutError("this signer cannot announce a batch, execute an announced one or remove an announcement")

    def halt(why: str) -> None:
        """Nothing more is sent, and the receipt says why: after what already stopped the pass, if anything."""
        receipt["stopped"] = why if receipt["stopped"] is None else f"{receipt['stopped']}. Then: {why}"

    async def next_nonce(at: int | None = None) -> tuple[int, int] | None:
        """(the finalized head, or block ``at``, the signing account's nonce there), or None, the pass stopped:
        the nonce is not the one the journal expects."""
        tip = await chain.finalized_block() if at is None else int(at)
        nonce = await chain.payer_nonce(tip)
        if nonce == expected:
            return tip, nonce
        who = "collector" if config.payer is None else "payer"
        halt(f"the {who}'s nonce is {nonce} at block {tip}; this journal expects {expected}: another extrinsic "
             f"was signed with the {who}'s key. Nothing more is sent")
        return None

    def goes_on(batch_id: str, entry: dict, known: bool, nonce: int) -> bool:
        """List a sent extrinsic's fate; whether the pass sends the next one."""
        nonlocal expected
        receipt["batches"].append(entry)
        if not known:
            halt(f"batch {batch_id} {entry['detail']}")
            return False
        if entry["state"] in SPENT_RESOLUTIONS:
            expected = nonce + 1
        why = None
        if entry["state"] in NEEDS_PERSON and not burn_needs_review(journal.batch(batch_id)):
            why = entry["detail"]
        elif entry["state"] == BATCH_BLOCKED:
            why = (f"batch {batch_id}: {entry['detail']}. Its obligations are due again; nothing more is sent "
                   "this pass")
        elif entry["state"] == BATCH_REFUSED:
            why = (f"batch {batch_id}: {entry['detail']}. The next pass removes its announcement, and its "
                   "obligations are due again once that landed; nothing more is sent this pass")
        elif entry.get("refused_by_pool"):
            why = (f"batch {batch_id} was {entry['detail']}"
                   + ("" if entry["state"] == BATCH_UNSENT else "; its obligations are due again")
                   + ". Nothing more is sent this pass")
        if why is not None:
            halt(why)
        return why is None

    send = {"wait_seconds": wait_seconds, "poll_seconds": poll_seconds, "clock": clock, "sleep": sleep}

    def move_verdict(batch: Mapping, tip: int) -> tuple[str | None, str]:
        return watch_proof.burn_transfer_verdict(
            watch, collector_coldkey=config.collector_coldkey, payer=config.payer,
            elapsed=watch_proof.elapsed_since(watch, timer), wall_elapsed=watch_proof.wall_since(watch, clock),
            earlier=judged["elapsed"], call_hash=batch["call_hash"], announced_block=batch["announced_block"],
            amount_rao=int(batch["burn_rao"]), head=tip)

    def withdraw_burn(batch: Mapping, item: dict, why: str) -> None:
        journal.withdraw(batch["batch_id"], reason=why)
        item.update({"status": ANNOUNCEMENT_WITHDRAW, "detail": why})

    def release_evidence() -> dict | None:
        if burn is None or burn.release_evidence is None:
            return None
        return {"as_of": float(now), "orders": burn.release_evidence}

    # Miner executions and announcements both take priority over the burn. Each group preserves journal order.
    unlisted: list[dict] = []
    miner_items, burn_items = [], []
    for item in receipt["announced"]:
        (burn_items if item["kind"] == KIND_BURN_TRANSFER else miner_items).append(item)

    async def send_announced(items: Sequence[dict]) -> None:
        for item in items:
            if removals_only and item["status"] != ANNOUNCEMENT_WITHDRAW:
                continue
            batch = journal.batch(item["batch_id"])
            moving = batch.get("kind") == KIND_BURN_TRANSFER
            due = batch.get("not_before") is None or now >= float(batch["not_before"])
            if moving and item["status"] in (ANNOUNCEMENT_WAITING, ANNOUNCEMENT_READY):
                matures = item["announcement"]["executable_from_block"]
                if burn is None:
                    verdict, why = "rejected", "this pass reads no burn rule: it withdraws the burn transfer"
                    mature = False
                else:
                    tip = await chain.finalized_block()
                    verdict, why = move_verdict(batch, tip)
                    mature = matures is not None and tip >= matures
                    item["burn_watch"] = verdict
                item["burn_check"] = why
                if verdict == "rejected" or (verdict != "approved" and mature):
                    item["hold_burn_announcement"] = True
                    withdraw_burn(batch, item, why)
                elif verdict != "approved":
                    item["detail"] = f"not executed this pass: {why}"
                    continue
            if item["status"] in (ANNOUNCEMENT_WAITING, ANNOUNCEMENT_READY) and item["published"] is not True:
                # No published receipt lists its announcement: nobody outside this journal could read what it
                # pays while it stood. It is not executed, nor waited for; its removal stays possible.
                if item["status"] == ANNOUNCEMENT_READY and not moving:
                    unlisted.append(item)
                continue
            if (item["status"] == ANNOUNCEMENT_WAITING and due and item["blocks_left"]
                    and item["blocks_left"] * BLOCK_SECONDS <= wait_seconds):
                # A pass run a day after the one that announced it finds the batch a few blocks short of its
                # delay (it was included after that pass began): it waits for those blocks, then reads again.
                reached = await wait_for_block(chain, item["announcement"]["executable_from_block"], **send)
                if reached is None:
                    continue
                status, why, _ = announcement_status(batch, await chain.payer_announcements(reached),
                                                     collector_coldkey=config.collector_coldkey, head=reached,
                                                     delay=chain_delay, now=now)
                item.update({"status": status, "detail": why, "blocks_left": 0})
                if status == ANNOUNCEMENT_GONE:
                    # Gone while this pass waited for it: read the same way.
                    entry, why = await settle_gone(journal, chain, config, batch, reached, why, execute=execute)
                    item["detail"] = why
                    if entry is not None:
                        receipt["recovered"].append(entry)
                    if (entry is None or entry["state"] in NEEDS_PERSON) and not burn_needs_review(
                            journal.batch(batch["batch_id"])):
                        receipt["stopped"] = f"batch {batch['batch_id']}: {why}"
                        break
            if item["status"] not in (ANNOUNCEMENT_READY, ANNOUNCEMENT_WITHDRAW):
                continue
            where = await next_nonce()
            if where is None:
                break
            tip, nonce = where
            group = [Transfer(coldkey=str(t["coldkey"]), amount_rao=int(t["amount_rao"]),
                              obligation_ids=tuple(t["obligation_ids"])) for t in batch["transfers"]]
            withdraw = item["status"] == ANNOUNCEMENT_WITHDRAW
            if not withdraw:
                # What the chain would run is what these bytes decode to under today's runtime: only the bytes
                # this runtime composes for the batch's transfers are sent.
                call, call_hash = await signer.inner_call(group)
                if str(call).lower() != batch["call"] or str(call_hash).lower() != batch["call_hash"]:
                    journal.withdraw(batch["batch_id"], reason="the call this runtime composes for its transfers is "
                                     "not the one announced (the runtime changed since)")
                    withdraw = True
            if moving and not withdraw:
                action, why = await burn_transfer_check(journal, chain, config, burn, batch, obligations=obligations,
                                                        rails=rails, now=now, head=tip)
                if why is not None:
                    item["burn_check"] = why
                if action in ("defer", "withdraw"):
                    if action == "defer":
                        item["hold_burn_announcement"] = True
                    withdraw_burn(batch, item, why)
                    withdraw = True
            if not withdraw:
                # Nothing the journal and the head's storage show says whether the collector paid this batch's
                # destinations otherwise since it was announced: the scan of every block since does.
                from reliquary.ledger.payout_scan import DEFER, HOLD, SUSPEND, gate

                scanned, head = await gate(journal, chain, config, batch, tip)
                if scanned is not None:
                    kind, why = scanned
                    item.update({"scan": kind, "detail": why})
                    if kind in (DEFER, HOLD):
                        # Not executed this pass: the batch stays announced and its obligations reserved.
                        continue
                    if kind != SUSPEND:
                        halt(why)
                        break
                    journal.withdraw(batch["batch_id"], reason=why, suspend=why)
                    withdraw = True
                if head != tip:
                    # The scan covers the blocks up to a finalized head past the one this pass read: the extrinsic
                    # is signed on that head (its era begins ``birth_block`` of it), with the signing account's nonce
                    # read there.
                    where = await next_nonce(head)
                    if where is None:
                        break
                    tip, nonce = where
            if moving and not withdraw:
                why = await burn_rails_refusal(burn)
                if why is None:
                    verdict, reason = move_verdict(batch, tip)
                    why = reason if verdict != "approved" else None
                if why is not None:
                    item["hold_burn_announcement"] = True
                    withdraw_burn(batch, item, why)
                    withdraw = True
            try:
                if withdraw:
                    signed = await signer.sign_withdrawal(batch["call_hash"], nonce=nonce,
                                                          era_block=config.birth_block(tip), era_period=config.era_period)
                else:
                    signed = await signer.sign_announced(group, nonce=nonce, era_block=config.birth_block(tip),
                                                         era_period=config.era_period)
            except PayoutError as exc:
                if not moving:
                    raise
                item["detail"] = f"the burn signature was not obtained: {exc}"
                continue
            mark = journal.mark_withdrawing if withdraw else journal.mark_executing
            if moving and not withdraw:
                mark = functools.partial(journal.mark_executing, release_evidence=release_evidence())
            entry, known = await send_batch(journal, chain, config, batch["batch_id"], signed, **send, mark=mark)
            if not goes_on(batch["batch_id"], entry, known, nonce):
                break

    await send_announced(miner_items)
    if removals_only:
        await send_announced(burn_items)
    if unlisted:
        named = ", ".join(f"batch {item['batch_id']} (call {item['announcement']['call_hash']}, announced in "
                          f"block {item['announcement']['announced_block']})" for item in unlisted)
        _stop(receipt, f"{len(unlisted)} announced batch(es) past the delay and due are not executed: the "
                       f"published index does not show the announcement of {named} listed within "
                       f"{PUBLICATION_GRACE_BLOCKS} blocks of its block. Until a published receipt names it, "
                       "nobody outside this journal could read what it pays. Within those blocks, publish the "
                       "receipt that lists it (reliquary ledger publish --execute; an execution rebuilds one "
                       "from the journal when no pass wrote it), and the next pass executes the batch; past "
                       "them, the next pass that reads the index removes its announcement. Nothing is "
                       "announced this pass")
    if receipt["stopped"] is not None:
        return _close(receipt, await stake_after(chain))
    planned = receipt["planned"]["rao"]
    if planned and auto_confirm_rao is not None:
        if planned > auto_confirm_rao:
            receipt["stopped"] = (f"this pass would announce {planned} rao ({planned / RAO_PER_ALPHA:.9f} alpha) "
                                  f"in {len(transfers)} transfer(s), plan {digest}: more than the {auto_confirm_rao} "
                                  f"rao ({auto_confirm_rao / RAO_PER_ALPHA:.9f} alpha) an unattended pass announces. "
                                  "Nothing is announced. A person reads the plan and confirms it (reliquary ledger "
                                  f"pay --execute --confirm-rao {planned} --confirm-plan {digest}), or raises the "
                                  "ceiling")
            return _close(receipt, await stake_after(chain) if receipt["batches"] else None)
        receipt["confirmed_by"] = "rule"
    elif planned and (confirm_rao != planned or confirm_plan != digest):
        receipt["stopped"] = (f"this pass would pay {planned} rao ({planned / RAO_PER_ALPHA:.9f} alpha) in "
                              f"{len(transfers)} transfer(s), plan {digest}: confirm both with --confirm-rao "
                              f"{planned} --confirm-plan {digest}")
        return _close(receipt, await stake_after(chain) if receipt["batches"] else None)
    elif planned:
        receipt["confirmed_by"] = "person"

    # 6. Pay, or announce: one batch at a time, each final before the next takes the following nonce. A
    # shared batch holds at most ``batch_size`` transfers, fewer when its declared weight would not fit the
    # runtime's limit.
    coldkeys = {oid: t.coldkey for t in transfers for oid in t.obligation_ids}
    shared = [t for t in transfers if t.coldkey not in alone]
    solo = [t for t in transfers if t.coldkey in alone]
    limit = await chain.max_extrinsic_weight()
    receipt["max_extrinsic_weight"] = None if limit is None else list(limit)
    measure = getattr(signer, "announced_weight", None) if delayed else None

    def unannounced(left: Sequence[Transfer]) -> str | None:
        """Why the watch refuses an announcement now; None: it does not. Refused, the pass is stopped: ``left``
        is not announced."""
        why = unwatched() if delayed else None
        if why is None:
            return None
        halt(f"nothing more is announced: {why}. An announcement stands {PAYER_DELAY_BLOCKS} blocks so that "
             "it can be read and refused: a pass makes one only while the watch's newest complete "
             f"observation is less than {watch_proof.MAX_AGE_SECONDS // 3600} hours old and names this "
             f"pass's collector and payer. {len(left)} transfer(s), {sum(t.amount_rao for t in left)} rao, "
             "are not announced; their obligations stay due. Read the last runs of "
             f".github/workflows/{watch_proof.WORKFLOW} and its variables, run it by hand, then run the "
             "pass again")
        return why

    while shared or solo:
        if unannounced(shared + solo) is not None:
            break
        where = await next_nonce()
        if where is None:
            break
        tip, nonce = where
        if shared:
            group, weight = await fit_batch(shared[:config.batch_size], signer, limit, nonce=nonce,
                                            era_block=config.birth_block(tip), era_period=config.era_period,
                                            measure=measure)
            shared = shared[len(group):]
        else:
            group, weight = [solo.pop(0)], None
        batch_id = f"{pass_day.isoformat()}-{uuid.uuid4().hex[:12]}"
        mark = None
        if delayed:
            call, call_hash = await signer.inner_call(group)
            twin = journal.open_calls().get(str(call_hash).lower())
            if twin is not None:
                receipt["stopped"] = (f"{len(group)} transfer(s) make the very call batch {twin} announced, and "
                                      "that one is not settled: the chain would execute two announcements of one "
                                      "call as one. They are announced once that batch is settled; nothing more "
                                      "is sent this pass")
                break
            mark = functools.partial(journal.mark_announcing, call=call, call_hash=call_hash, delay=chain_delay,
                                     not_before=max(by_id[oid].due_at for t in group for oid in t.obligation_ids))
        # Composing the batch asked the chain and the signer, and took time. The watch is judged again just
        # before the batch is reserved and signed: refused, it is neither, and its obligations stay due.
        if unannounced(group + shared + solo) is not None:
            break
        journal.reserve(batch_id, pass_day, group, by_id, coldkeys)
        if delayed:
            # A signer that keeps its own record of what it announces (the signing service) is told what
            # this journal calls the batch. The name stays on this machine until a signature is asked for.
            label = getattr(signer, "label_batch", None)
            if label is not None:
                label(call_hash, batch_id=batch_id, plan_digest=digest)
            # What the signer has to compose before it signs is composed now, so that nothing is awaited
            # between the last look at the watch and the request for a signature.
            prepare = getattr(signer, "prepare_announcement", None)
            if prepare is not None:
                await prepare(call_hash)
            # Reserving the batch and composing its announcement took time. The watch is judged a last time,
            # immediately before the signature is asked for. Refused, no signature is asked for: the batch
            # is released with the reason, and its obligations are due again in the same transaction.
            why = unannounced(group + shared + solo)
            if why is not None:
                detail = ("never signed: the watch's proof expired after the batch was reserved, before its "
                          f"signature was asked for ({why})")
                journal.mark_released(batch_id, BATCH_EXPIRED, detail)
                receipt["batches"].append(_batch_receipt(journal.batch(batch_id), BATCH_EXPIRED, None, detail))
                halt(f"batch {batch_id} was reserved and never signed: it is released ({BATCH_EXPIRED}), and its "
                     "obligations are due again")
                break
            signed = await signer.sign_announcement(call_hash, nonce=nonce, era_block=config.birth_block(tip),
                                                    era_period=config.era_period)
        else:
            signed = await signer.sign(group, nonce=nonce, era_block=config.birth_block(tip),
                                       era_period=config.era_period)
        entry, known = await send_batch(journal, chain, config, batch_id, signed, **send, mark=mark)
        entry["declared_weight"] = None if weight is None else list(weight)
        if not goes_on(batch_id, entry, known, nonce):
            break

    if receipt["stopped"] is None and not removals_only:
        if read_burn is not None:
            burn = await read_burn()
        await send_announced(burn_items)

    # 7. The collector's surplus, to the burn account: once every payment of this pass is announced, out of
    # what the stake holds beyond everything in flight (those payments included), what the collector-rail
    # tasks keep and the reserve. One transfer, alone in its batch, announced like a payment, and executed by a
    # later pass only while that surplus is still there.
    if burn is not None and receipt["stopped"] is None and not any(
            item.get("hold_burn_announcement") for item in burn_items):
        receipt["burn"] = await plan_burn_transfer(journal, chain, config, burn, obligations=obligations, rails=rails,
                                                   now=now, head=await chain.finalized_block(),
                                                   floor_rao=floor["alpha_rao"], next_due_by=next_due_by,
                                                   room=getattr(signer, "burn_room", None))
        amount = receipt["burn"]["planned_rao"]
        group = [Transfer(coldkey=burn.account, amount_rao=amount, obligation_ids=())] if amount else []
        where = None if not group or unannounced(group) is not None else await next_nonce()
        if where is not None:
            tip, nonce = where
            call, call_hash = await signer.inner_call(group)
            twin = journal.open_calls().get(str(call_hash).lower())
            batch_id = f"{pass_day.isoformat()}-burn-{uuid.uuid4().hex[:12]}"
            if twin is not None:
                halt(f"the burn transfer makes the very call batch {twin} announced, and that one is not settled: "
                     "nothing is moved to the burn account this pass")
            elif unannounced(group) is None:
                journal.reserve_burn_transfer(batch_id, pass_day, group[0], left_rao=receipt["burn"]["left_rao"],
                                              release_evidence=release_evidence())
                receipt["burn"]["batch_id"] = batch_id
                label = getattr(signer, "label_batch", None)
                if label is not None:
                    label(call_hash, batch_id=batch_id, plan_digest=plan_digest(group))
                prepare = getattr(signer, "prepare_announcement", None)
                if prepare is not None:
                    await prepare(call_hash)
                why = daily_burn_announcement_refusal(burn, clock()) or unannounced(group)
                if why is not None:
                    detail = f"never signed the reserved burn transfer: {why}"
                    receipt["burn"]["held"] = why
                    receipt["burn"]["planned_rao"] = 0
                    journal.mark_released(batch_id, BATCH_EXPIRED, detail)
                    receipt["batches"].append(_batch_receipt(journal.batch(batch_id), BATCH_EXPIRED, None, detail))
                else:
                    signed = await signer.sign_announcement(call_hash, nonce=nonce, era_block=config.birth_block(tip),
                                                            era_period=config.era_period)
                    entry, known = await send_batch(
                        journal, chain, config, batch_id, signed, **send,
                        mark=functools.partial(journal.mark_announcing, call=call, call_hash=call_hash,
                                               delay=chain_delay, not_before=float(now)))
                    goes_on(batch_id, entry, known, nonce)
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


def valued_under(transfers: Sequence[Transfer], obligations: Mapping[str, Obligation]) -> list[dict]:
    """What the planned obligations are valued under, for the receipt: one line per order and
    price ceiling, with the rate (miner alpha per period), where it came from, the ceiling as the
    registry held it when the pass read it, and the ids and the total of the obligations it
    values. Every planned obligation is in one line, once. An order keeps one ceiling
    (``task_registry.require_order_terms_unchanged``), so it has one line.

    A publication, for anyone to check a payout against the terms of its order. Nothing reads it
    back to pay or to reconcile: the payer and the watch read the registry themselves."""
    lines: dict[tuple, dict] = {}
    for transfer in transfers:
        for obligation_id in transfer.obligation_ids:
            o = obligations[obligation_id]
            ceiling = None if o.price_ceiling is None else o.price_ceiling.to_dict()
            key = (o.task_id, float(o.alpha_per_share), o.rate_source, json.dumps(ceiling, sort_keys=True))
            line = lines.setdefault(key, {"task_id": o.task_id, "alpha_per_share": float(o.alpha_per_share),
                                          "rate_source": o.rate_source, "price_ceiling": ceiling,
                                          "obligations": 0, "rao": 0, "obligation_ids": []})
            line["obligations"] += 1
            line["rao"] += int(o.amount_rao)
            line["obligation_ids"].append(obligation_id)
    return [{**line, "obligation_ids": sorted(line["obligation_ids"])} for _, line in sorted(lines.items())]


def close_receipt(receipt: dict, stake_after: int | None = None) -> dict:
    """Totals over every batch the receipt lists, each once, of both kinds:
    ``paid`` (transfers) and ``burned`` (burns, as their events show them);
    the batches that landed not as planned; and the batches it reports (those
    whose fate is known)."""
    listed: dict[str, dict] = {}
    for batch in receipt["unreported"] + receipt["recovered"] + receipt["batches"]:
        listed.setdefault(batch["batch_id"], batch)
    landed = [b for b in listed.values() if b["state"] in PAID]
    paid = [b for b in landed if (b.get("kind") or KIND_TRANSFERS) == KIND_TRANSFERS]
    burns = [b for b in landed if b.get("kind") == KIND_BURN]

    def fees(batches) -> dict:
        # A batch that was announced cost its announcement too.
        total = sum(int(b.get("fee_tao_rao") or 0)
                    + sum(int(e.get("fee_tao_rao") or 0) for e in (b.get("announcement") or {}).get("extrinsics") or [])
                    for b in batches)
        return {"fee_tao_rao": total, "fee_tao": total / RAO_PER_ALPHA}

    receipt["paid"] = {"batches": len(paid), "transfers": sum(len(b["transfers"]) for b in paid),
                       "rao": sum(int(t["amount_rao"]) for b in paid for t in b["transfers"]), **fees(paid)}
    receipt["paid"]["alpha"] = receipt["paid"]["rao"] / RAO_PER_ALPHA
    receipt["burned"] = {"burns": len(burns), "rao": sum(burned_rao(b) for b in burns), **fees(burns)}
    receipt["burned"]["alpha"] = receipt["burned"]["rao"] / RAO_PER_ALPHA
    # Transfers of the surplus to the burn account: neither a payment to a miner nor a burn yet (the burner
    # burns each credit on its own).
    moved = [b for b in landed if b.get("kind") == KIND_BURN_TRANSFER]
    receipt["moved_to_burn"] = {"batches": len(moved),
                                "rao": sum(int(t["amount_rao"]) for b in moved for t in b["transfers"]), **fees(moved)}
    receipt["moved_to_burn"]["alpha"] = receipt["moved_to_burn"]["rao"] / RAO_PER_ALPHA
    receipt["landed_not_as_planned"] = sorted(b["batch_id"] for b in landed if b["state"] == BATCH_MISMATCH)
    receipt["collector_stake_after_rao"] = stake_after
    receipt["reported_batch_ids"] = sorted(batch_id for batch_id, b in listed.items()
                                           if b["state"] not in NOT_REPORTED)
    return receipt


_close = close_receipt


def incomplete_receipt(journal: Journal, *, config: PayoutConfig, pass_day: date, now: float, execute: bool,
                       error: BaseException, schema: str = PAYOUT_RECEIPT_SCHEMA) -> dict:
    """What a pass that raised leaves: every batch the journal knows the fate
    of and no receipt lists yet, marked incomplete."""
    receipt = {"schema": schema, "mode": MODE_EXECUTE if execute else MODE_DRY_RUN,
               "pass_day": pass_day.isoformat(), "as_of": float(now), **config.to_dict(), "incomplete": True,
               "stopped": f"the pass raised {error!r}; the batches the journal settled are listed",
               "unreported": [_row_receipt(b) for b in journal.unreported()], "recovered": [], "announced": [],
               "batches": [], "planned_transfers": []}
    return _close(receipt)


def announcement_key(batch: Mapping) -> tuple[str, int] | None:
    """What names a batch's announcement in the public index: its call's hash
    and the block the announcement landed in. None for a batch that has no
    announcement on the chain."""
    call_hash, block = batch.get("call_hash"), batch.get("announced_block")
    if call_hash is None or block is None:
        return None
    return str(call_hash).lower(), int(block)


def announcement_receipt(batch: Mapping, meta: Mapping) -> dict:
    """A publishable receipt of one standing announcement, rebuilt from the
    journal alone: for a batch whose announcement landed and that no
    published receipt lists (the pass that announced it stopped between the
    announcement's inclusion and its receipt). It says what anyone needs to
    read the announcement on the chain and what it will pay: the call's hash,
    the block it landed in, the delay, the block it is executable from, and
    the transfers.

    Only what was settled when the announcement landed goes in it, and no
    clock or chain is read: the same journal gives the same receipt, whatever
    happened to the batch since."""
    settled = {name: batch.get(name) for name in ("batch_id", "kind", "burn_rao", "payer", "call_hash", "delay",
                                                  "not_before", "announced_block", "transfers")}
    if "burn_announcement_evidence" in batch:
        settled["burn_announcement_evidence"] = batch["burn_announcement_evidence"]
    entry = _row_receipt({**settled, "state": BATCH_ANNOUNCED,
                          "history": [e for e in batch.get("history") or [] if e["stage"] == STAGE_ANNOUNCE],
                          "detail": f"announced in block {batch.get('announced_block')}; no receipt listed the "
                                    "announcement, this one is rebuilt from the payer's journal"})
    receipt = {"schema": PAYOUT_RECEIPT_SCHEMA, "mode": MODE_EXECUTE, "pass_day": str(batch["pass_day"]),
               "as_of": float(batch["created_at"]), "rebuilt_from_journal": True,
               "netuid": None if meta.get("netuid") is None else int(meta["netuid"]),
               "collector_coldkey": meta.get("collector_coldkey"), "payer": batch.get("payer"), "stopped": None,
               "unreported": [entry], "recovered": [], "announced": [], "batches": [], "planned_transfers": []}
    return _close(receipt)


def rebuild_announcement_receipts(journal: Journal, directory: str | Path, *,
                                  published: Collection[tuple[str, int]], head: int) -> list[Path]:
    """A receipt rebuilt from the journal (``announcement_receipt``) for every
    standing announcement of the journal that ``published``, the public
    index's announcements, does not list, and that is less than
    ``PUBLICATION_GRACE_BLOCKS`` old at finalized block ``head``: it can
    still be published in time. An older one gets none: its transfers stay in
    the journal, and the pass removes it. Each is written once, as
    ``<directory>/payout-<pass day>-announcement-<batch>.json``, and never
    rewritten; returns their paths, written now or by an earlier call."""
    folder, meta, paths = Path(directory), journal.meta(), []
    for batch in journal.announced():
        key = announcement_key(batch)
        if key is None or key in published or int(head) - key[1] >= PUBLICATION_GRACE_BLOCKS:
            continue
        receipt = announcement_receipt(batch, meta)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"payout-{receipt['pass_day']}-announcement-{batch['batch_id']}.json"
        if not path.exists():
            path.write_text(json.dumps(receipt, indent=1, sort_keys=True, default=str) + "\n")
        paths.append(path)
    return paths


def write_receipt(receipt: Mapping, directory: str | Path, *, prefix: str = "payout") -> Path:
    """The receipt as ``<directory>/<prefix>-<pass day>-<mode>-<time>.json``,
    never overwriting one."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(float(receipt["as_of"])))
    path = folder / f"{prefix}-{receipt['pass_day']}-{receipt['mode']}-{stamp}.json"
    serial = 1
    while path.exists():
        serial += 1
        path = folder / f"{prefix}-{receipt['pass_day']}-{receipt['mode']}-{stamp}-{serial}.json"
    path.write_text(json.dumps(receipt, indent=1, sort_keys=True, default=str) + "\n")
    return path


__all__ = [
    "ANNOUNCEMENT_GONE",
    "ANNOUNCEMENT_HELD",
    "ANNOUNCEMENT_READY",
    "ANNOUNCEMENT_WAITING",
    "ANNOUNCEMENT_WITHDRAW",
    "AnnouncingSigner",
    "BATCH_ANNOUNCED",
    "BATCH_ANNOUNCING",
    "BATCH_BLOCKED",
    "BATCH_EXPIRED",
    "BATCH_FAILED",
    "BATCH_FINALIZED",
    "BATCH_FOREIGN",
    "BATCH_MISMATCH",
    "BATCH_PENDING",
    "BATCH_PREPARED",
    "BATCH_REFUSED",
    "BATCH_SUBMITTED",
    "BATCH_SUSPENDED",
    "BATCH_UNKNOWN",
    "BATCH_UNREADABLE",
    "BATCH_UNSENT",
    "BATCH_VOID",
    "BATCH_WITHDRAWING",
    "BATCH_WITHDRAWN",
    "BURN_DAYS",
    "BURN_WEEKDAY",
    "BURN_RESIDUE_RAO",
    "BURN_TRANSFER_OPEN",
    "BurnRule",
    "CALL_EXECUTE",
    "CALL_REJECT",
    "CALL_REMOVE",
    "DELAYED_FROM_FRACTION",
    "ChainRateLimited",
    "ChainReadError",
    "Inclusion",
    "Journal",
    "JournalBusy",
    "KIND_BURN",
    "KIND_BURN_TRANSFER",
    "KIND_TRANSFERS",
    "MAX_ATTEMPTS",
    "MODE_DRY_RUN",
    "MODE_EXECUTE",
    "MAX_BATCH_SIZE",
    "NEEDS_PERSON",
    "NOT_FINAL",
    "PAYER_DELAY_BLOCKS",
    "PUBLICATION_GRACE_BLOCKS",
    "PAYER_PROXY_TYPE",
    "SCAN_BLOCKS",
    "PAYOUT_RECEIPT_SCHEMA",
    "PoolRejected",
    "PayoutChain",
    "PayoutConfig",
    "PayoutError",
    "SignedBatch",
    "Signer",
    "Transfer",
    "alpha_worth",
    "announcement_key",
    "announcement_left_at",
    "announcement_receipt",
    "announcement_status",
    "batches_of",
    "burn_account_state",
    "burn_cycle",
    "burn_cycle_opens",
    "burn_day_name",
    "burn_facts",
    "burn_transfer_check",
    "burned_rao",
    "check_collector",
    "check_journal",
    "check_published",
    "close_receipt",
    "collector_rails",
    "destinations",
    "fit_batch",
    "gone_outcome",
    "incomplete_receipt",
    "journal_mismatch",
    "plan_burn_transfer",
    "plan_digest",
    "plan_transfers",
    "proxy_results",
    "rebuild_announcement_receipts",
    "reconcile_burn",
    "reconcile_events",
    "recover",
    "resolve_batch",
    "run_pass",
    "send_batch",
    "settle_gone",
    "stake_after",
    "transfer_floor",
    "valued_under",
    "wait_for_block",
    "write_receipt",
]
