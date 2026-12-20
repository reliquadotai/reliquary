"""An independent watch on the collector's payer: what it has announced, against what it published.

The payer moves the collector's stake only through announcements: its proxy on the collector's
coldkey has a delay of at least 7,200 blocks, so every payout stands on the chain, as a hash in
``Proxy.Announcements``, for about a day before anyone can execute it. This watch reads, at the
finalized head and with no credential:

- the payer's announcements that stand on the chain, and the collector's proxies;
- the public receipts (``reliquary.ledger.receipts``), where each pass publishes the batches it
  announced: their transfers and their call hash.

It recomposes each published batch's call from its transfers, with the node's own metadata, and
says what is wrong:

- an announcement no receipt names, once the pass has had ``grace_blocks`` to publish it;
- an announcement whose published transfers do not compose to the announced hash: what would be
  executed is not what was published (another amount, another miner);
- an announcement for another account than the collector's coldkey;
- one call announced more than once: an execution removes every copy whose delay has passed, so
  copies listed in different blocks can be paid once per block;
- an announcement still standing ``late_blocks`` after its delay: the pass did not execute it;
- stake left on the burn account ``late_blocks`` after the last move to it landed, or with no move published:
  the burner did not burn it (``burn_account_check``; it blocks nothing, the payer's pass holds the next move);
- more alpha open at once than ``max_open_rao`` (the payer service's ``MAX_OPEN``);
- any proxy of the collector's coldkey but the payer's one ``Transfer`` proxy with its delay:
  another proxy, or a shorter delay, could move stake without an announcement this watch sees;
- the receipts themselves, read alone (``reliquary.ledger.verify``);
- with a payer, each standing batch's published transfers against a plan the watch recomputes itself
  from the archives, the registry and an archive node (``reliquary.ledger.plan_check``), whatever its
  receipt says of it; what is owed and in no batch; and a receipt that says paid what the chain does not
  bear out as the execution of that batch's announcement. The delay that makes a batch executable is the
  payer proxy's, read on the chain.

Before there is a payer (no ``--payer``), it reads the collector's proxies alone, and any proxy is
an alert: nothing should hold one yet. Each read stands alone: when the payer's announcements or
the receipts cannot be read, the collector's proxies are still checked, and an announcement for
another account than the collector stays an alert.

Each alert also says whether the payer's pass may announce new batches (``Watch.verdict``, published by
the report as the run's step ``New announcements: allowed`` or ``New announcements: blocked (<classes>)``):
an unexpected proxy, an unknown or duplicated announcement, a difference in a reconciliation, the open
ceiling passed or receipts that disagree with themselves block it (``BLOCKING_CLASSES``); a debt late alone,
or a checked batch only late in its execution, leaves the pass free to announce what settles it, and so does a
contract order's closing that takes less from a coldkey than the order's archives last observed it owed
(``plan_check.closing_crosscheck``).

A read that fails is reported too: a watch that cannot see says so, and never passes for a quiet
day. It vetoes nothing: stopping an announcement is the collector's coldkey's
``Proxy.reject_announcement``, or removing the payer's proxy, both signed by a person.

``python -m reliquary.ledger.watch --help``. Exit 0: nothing wrong; 1: something is wrong (whatever
else could not be read); 2: nothing wrong in what was read, but the chain or the receipts could not
all be read; 64: the watch is not configured to run.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import math
import sys
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field

from reliquary.ledger import archive_node
from reliquary.ledger.payout import (
    BATCH_ANNOUNCED, BATCH_ANNOUNCING, BATCH_BLOCKED, BATCH_EXPIRED, BATCH_FAILED, BATCH_FINALIZED, BATCH_FOREIGN,
    BATCH_MISMATCH, BATCH_PENDING, BATCH_PREPARED, BATCH_REFUSED, BATCH_SUBMITTED, BATCH_SUSPENDED, BATCH_UNKNOWN,
    BATCH_UNREADABLE, BATCH_UNSENT, BATCH_VOID, BATCH_WITHDRAWING, BATCH_WITHDRAWN, BURN_RESIDUE_RAO,
    KIND_BURN_TRANSFER, PAID, PAYER_DELAY_BLOCKS, PAYER_PROXY_TYPE, STAGE_ANNOUNCE)
from reliquary.ledger.plan_check import (
    LATE_SECONDS, Plan, batch_alerts, late, named_obligations, redact)
from reliquary.ledger.receipts import (
    CALL_HASH, INDEX_SCHEMA, RECEIPT_KINDS, announcements_problem, receipt_batches)
from reliquary.ledger.verify import fetch_json, read_public, verify

# A pass publishes its receipt minutes after its announcement lands; two hours leave it room and
# still leave about 6,600 blocks (22 hours) of the delay to say no.
GRACE_BLOCKS = 600
# The day's passes run every hour from 12:10 to 23:10 UTC: six hours past its delay, an announcement still
# standing was not executed by them.
LATE_BLOCKS = 1_800
CHAIN_TIMEOUT_SECONDS = 300.0
# Reading the archives and the owners at an archive node (which limits historical reads) takes longer than the head's.
PLAN_TIMEOUT_SECONDS = 1200.0
# The head is read on one node and the plan recomputed on another, the archive node, which may not have that block yet
# (2026-12-07, block 9668721). It is asked ARCHIVE_ASKS times, with ARCHIVE_PAUSE_SECONDS after each empty answer:
# three blocks' time in all.
ARCHIVE_ASKS = 9
ARCHIVE_PAUSE_SECONDS = 4.0
RAO_PER_ALPHA = 10**9
RAO_PER_TAO = 10**9
PAYER_FEE_BUFFER_RAO = 11_000_000
PAYER_FEE_READ_TIMEOUT_SECONDS = 15.0
EXIT_OK, EXIT_ALERT, EXIT_UNREAD, EXIT_MISCONFIGURED = 0, 1, 2, 64

# The hash of a batch's call, composed from its transfers: ``(coldkey, alpha-rao)`` each.
Composer = Callable[[Sequence[tuple[str, int]]], Awaitable[str]]
# The watch's own plan at a head (``plan_check.recompute``, bound to its sources): ``head``, ``wanted`` and
# ``covered`` obligation ids, the ``receipts`` and the standing announcements' ``heights``.
PlanReader = Callable[..., Awaitable[Plan]]


# What stops the payer's pass from announcing new batches, each alert by its class: the closed set the step
# "New announcements: blocked (<classes>)" names (scripts/payout_watch_report.py, ``VERDICT_CLASSES``), in its order.
UNEXPECTED_PROXY = "unexpected proxy"
DUPLICATE_ANNOUNCEMENT = "duplicate announcement"
UNKNOWN_ANNOUNCEMENT = "unknown announcement"
RECONCILIATION = "reconciliation"
OPEN_CAP = "open cap"
RECEIPTS = "receipts"
BLOCKING_CLASSES = tuple(sorted((UNEXPECTED_PROXY, DUPLICATE_ANNOUNCEMENT, UNKNOWN_ANNOUNCEMENT, RECONCILIATION,
                                 OPEN_CAP, RECEIPTS)))


@dataclass
class Watch:
    head: int | None = None
    announcements: int = 0
    open_rao: int = 0
    alerts: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    unread: list[str] = field(default_factory=list)
    # The classes of the alerts that block new announcements, and the alerts that do not: a debt late alone, a checked
    # batch only late in its execution, a closing that takes less than its order owed. An alert in neither leaves no
    # verdict.
    blocked_by: set[str] = field(default_factory=set)
    overdue: list[str] = field(default_factory=list)
    burn: dict | None = None

    def alert(self, text: str, blocks: str | None) -> None:
        """Says ``text``; ``blocks``, one of ``BLOCKING_CLASSES``, stops new announcements, None does not."""
        if blocks is not None and blocks not in BLOCKING_CLASSES:
            raise ValueError(f"{blocks!r} is not a class that blocks new announcements")
        self.alerts.append(text)
        if blocks is None:
            self.overdue.append(text)
        else:
            self.blocked_by.add(blocks)

    @property
    def code(self) -> int:
        # Something found wrong is said first; what could not be read is listed with it.
        return EXIT_ALERT if self.alerts else EXIT_UNREAD if self.unread else EXIT_OK

    def verdict(self) -> str | None:
        """What the payer's pass may do next: ``allowed``, or ``blocked (<classes>)`` with the classes of what
        blocks it, in ``BLOCKING_CLASSES``'s order. None when an alert was said without its class: no verdict, and
        the pass announces nothing. It means something only beside a complete observation."""
        if self.blocked_by:
            return f"blocked ({', '.join(c for c in BLOCKING_CLASSES if c in self.blocked_by)})"
        return "allowed" if sorted(self.alerts) == sorted(self.overdue) else None

    def to_dict(self) -> dict:
        return {"ok": self.code == EXIT_OK, "code": self.code, "head": self.head,
                "announcements": self.announcements, "open_alpha": self.open_rao / RAO_PER_ALPHA,
                "alerts": list(self.alerts), "unread": list(self.unread), "notes": list(self.notes),
                "new_announcements": self.verdict(), "burn": self.burn}


def _alpha(rao: int) -> str:
    return f"{rao / RAO_PER_ALPHA:.9f}".rstrip("0").rstrip(".") + " alpha"


def published_announcements(receipts: Mapping[str, Mapping]) -> dict[str, list[dict]]:
    """Every batch a receipt shows announced, by its call hash (lower-case), with the receipt's key."""
    found: dict[str, list[dict]] = {}
    for key, receipt in receipts.items():
        for batch in receipt_batches(receipt):
            announcement = batch.get("announcement") or {}
            call_hash = announcement.get("call_hash")
            if isinstance(call_hash, str) and call_hash.startswith("0x"):
                found.setdefault(call_hash.lower(), []).append({**batch, "_receipt": key})
    return found


def _listed(value) -> list:
    """A receipt's list as written; anything else as one item, so a malformed field is compared, never iterated."""
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _says(batch: Mapping) -> tuple:
    """What a published batch says it pays, transfer by transfer, with the obligations each names: two receipts that
    say the same make one claim, whatever state each shows it in."""
    return tuple((repr(t.get("coldkey")), repr(t.get("amount_rao")),
                  tuple(sorted(str(o) for o in _listed(t.get("obligation_ids")))))
                 if isinstance(t, Mapping) else repr(t) for t in _listed(batch.get("transfers")))


def _names(batch: Mapping) -> set[str]:
    """The obligations a published batch's transfers name, whatever their form."""
    return {str(o) for t in _listed(batch.get("transfers")) if isinstance(t, Mapping)
            for o in _listed(t.get("obligation_ids"))}


# The sections of a receipt that show a batch's announcement: the batches it lists, and the announcements its pass
# found standing (``announced``).
RECEIPT_SECTIONS = ("unreported", "recovered", "batches", "announced")
# States a batch with an announcement reaches only once that announcement landed (``payout``): standing, being
# executed or removed, executed (paid or reverted), removed (beside a copy the journal did not make included:
# ``suspended``), or kept after an execution refused or never sent.
LANDED_STATES = (BATCH_ANNOUNCED, BATCH_SUBMITTED, BATCH_WITHDRAWING, BATCH_WITHDRAWN, BATCH_SUSPENDED, BATCH_FAILED,
                 BATCH_REFUSED, BATCH_UNSENT, *PAID)
# Every state a pass writes of a batch it lists (``payout``): stored in its journal, or a resolution its receipt
# shows. The entries of ``announced`` carry a status instead.
BATCH_STATES = frozenset({
    BATCH_PREPARED, BATCH_SUBMITTED, BATCH_ANNOUNCING, BATCH_ANNOUNCED, BATCH_WITHDRAWING, BATCH_WITHDRAWN,
    BATCH_FINALIZED, BATCH_FAILED, BATCH_EXPIRED, BATCH_BLOCKED, BATCH_FOREIGN, BATCH_UNKNOWN, BATCH_MISMATCH,
    BATCH_VOID, BATCH_PENDING, BATCH_UNREADABLE, BATCH_REFUSED, BATCH_UNSENT, BATCH_SUSPENDED})


def published_entries(receipts: Mapping[str, Mapping]) -> dict[str, list[dict]]:
    """Every entry that shows an announced call, by its call hash (lower-case), in every section of every receipt,
    ``announced`` included, each as written, with its receipt's key and section: nothing is merged by batch id, so two
    entries of one batch that say different things are both read."""
    found: dict[str, list[dict]] = {}
    for key, receipt in receipts.items():
        if not isinstance(receipt, Mapping):
            continue
        for section in RECEIPT_SECTIONS:
            for entry in _listed(receipt.get(section)):
                announcement = entry.get("announcement") if isinstance(entry, Mapping) else None
                call_hash = announcement.get("call_hash") if isinstance(announcement, Mapping) else None
                if isinstance(call_hash, str) and call_hash.startswith("0x"):
                    found.setdefault(call_hash.lower(), []).append({**entry, "_receipt": key, "_section": section})
    return found


def _placed(batch: Mapping) -> int | None:
    """The block a published batch places its announcement in: a whole number from 1 to the head, or None for an
    attempt that did not land (``valid_receipts`` takes out every other)."""
    return (batch.get("announcement") or {}).get("announced_block")


def _landed(entry: Mapping) -> bool:
    """Whether a published entry says its announcement landed: listed among the announcements its pass found standing,
    in a state only a landed announcement leads to, or with the block it left the chain, the block it is executable
    from, or a landed announcing extrinsic."""
    if entry.get("_section") == "announced" or entry.get("state") in LANDED_STATES:
        return True
    announcement = entry.get("announcement") or {}
    return (announcement.get("gone_block") is not None or announcement.get("executable_from_block") is not None
            or any(isinstance(e, Mapping) and e.get("stage") == STAGE_ANNOUNCE and e.get("outcome") == "landed"
                   for e in _listed(announcement.get("extrinsics"))))


def _whole(value, *, least: int = 0) -> bool:
    """Whether ``value`` is a whole number (a boolean is not) of at least ``least``."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= least


def _seconds(value) -> bool:
    """Whether ``value`` is a time the index can be sorted by (``merge_index``): a number (a boolean is not) that
    reads as a finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _entry_problem(entry, section: str, head: int) -> str | None:
    """What is wrong with the form of one entry of a receipt's ``section``; None: nothing. It names its batch, and,
    but in ``announced``, a state a pass writes. Its transfers are a list
    of objects, each with a coldkey, a positive whole amount and a list of obligation ids; an announcement it claims
    (any in ``announced``) has its call hash and, once it says it landed, its block: a whole number from 1 to the
    finalized ``head``, and the blocks of the announcements its execution consumed, if it names them, are a list of
    such numbers. An attempt whose announcement did not land names no block, and none is wanted."""
    if not isinstance(entry, Mapping):
        return f"it is a {type(entry).__name__}, not an object"
    batch_id, state = entry.get("batch_id"), entry.get("state")
    if not isinstance(batch_id, str) or not batch_id:
        return f"its batch id is {batch_id!r}, not a text"
    if section != "announced" and (not isinstance(state, str) or state not in BATCH_STATES):
        return f"its state is {state!r}, not one a pass writes"
    transfers = entry.get("transfers")
    if not isinstance(transfers, list):
        return f"its transfers are {transfers!r}, not a list"
    for n, transfer in enumerate(transfers, 1):
        if not isinstance(transfer, Mapping):
            return f"its transfer {n} is {transfer!r}, not an object"
        coldkey, amount, ids = transfer.get("coldkey"), transfer.get("amount_rao"), transfer.get("obligation_ids")
        if not isinstance(coldkey, str) or not coldkey:
            return f"its transfer {n} names no coldkey ({coldkey!r})"
        if not isinstance(amount, int) or isinstance(amount, bool) or amount <= 0:
            return f"its transfer {n} pays {amount!r}, not a positive whole number of rao"
        if not isinstance(ids, list) or not all(isinstance(oid, str) and oid for oid in ids):
            return f"its transfer {n} names obligations {ids!r}, not a list of obligation ids"
    announcement = entry.get("announcement")
    if announcement is None:
        return "it is listed among the announcements found standing, with none" if section == "announced" else None
    if not isinstance(announcement, Mapping):
        return f"its announcement is {announcement!r}, not an object"
    call_hash = announcement.get("call_hash")
    if not isinstance(call_hash, str) or not CALL_HASH.fullmatch(call_hash):
        return f"its announcement's call hash is {call_hash!r}, not 0x and 64 hexadecimal digits"
    block = announcement.get("announced_block")
    if block is None:
        if _landed({**entry, "_section": section}):
            return (f"it names no block for its announcement, though it shows it landed "
                    f"({entry.get('state') if section != 'announced' else section})")
        return None
    if not isinstance(block, int) or isinstance(block, bool) or not 0 < block <= head:
        return (f"its announcement's block is {block!r}, not a whole number from 1 to the finalized head "
                f"{head}")
    consumed = announcement.get("consumed_blocks")
    if consumed is not None and (not isinstance(consumed, list) or not consumed
                                 or not all(_whole(b, least=1) and b <= head for b in consumed)):
        return (f"its announcement's consumed blocks are {consumed!r}, not a list of one whole number or more from "
                f"1 to the finalized head {head}")
    return None


def _receipt_problem(receipt: Mapping) -> str | None:
    """What is wrong with what a receipt says of itself that its verification reads (``verify``): its schema, one of
    a payout receipt's, and its totals, objects whose amounts and counts are whole numbers. None: nothing."""
    schema = receipt.get("schema")
    if not isinstance(schema, str) or schema not in RECEIPT_KINDS:
        return f"its schema is {schema!r}, not a payout receipt's"
    for name, fields, needed in (("paid", ("rao", "transfers"), True), ("burned", ("rao",), False)):
        totals = receipt.get(name)
        if totals is None and not needed:
            continue
        if not isinstance(totals, Mapping):
            return f"its {name} totals are {totals!r}, not an object"
        for part in fields:
            if not _whole(totals.get(part)):
                return f"its {name} {part} is {totals.get(part)!r}, not a whole number"
    return None


def _line_problem(line: Mapping) -> str | None:
    """What is wrong with a receipt's index line where its verification reads it (``verify``) or a publication merges
    it (``merge_index``): the key it names, its totals (whole numbers), its time (``as_of``, if any: a finite number),
    the paid extrinsics it lists (a list of hashes) and its announcements, by the rule the pass's own reading of the
    index applies (``announcements_problem``, one place for it). None: nothing."""
    key = line.get("key")
    if not isinstance(key, str) or not key:
        return f"names the key {key!r}, not a text"
    for part in ("rao", "transfers"):
        if not _whole(line.get(part)):
            return f"says {part} {line.get(part)!r}, not a whole number"
    if line.get("as_of") is not None and not _seconds(line["as_of"]):
        return f"says as_of {line['as_of']!r}, not a finite number of seconds"
    paid = line.get("paid_batches")
    if not isinstance(paid, list) or not all(isinstance(h, str) and h for h in paid):
        return f"lists the paid extrinsics {paid!r}, not a list of hashes"
    return announcements_problem(line)


def valid_index(index: Mapping, receipts: Mapping[str, dict], gone: Collection[str] = ()
                ) -> tuple[dict, dict[str, dict], list[str]]:
    """The index as the watch verifies it, the receipts as it reads them, and what is wrong. An index whose receipts
    are not a list (absent, null, anything else) names none to read: that is a receipt problem, and no receipt is read.
    So is one whose schema is not the publisher's (``INDEX_SCHEMA``), unless it has no schema and lists nothing: what
    the bucket reads as before its first index.
    A key listed more than once, even on identical lines, is said once, and every line of it and its receipt are taken
    out: no line of it is chosen. A line whose form is wrong (``_line_problem``) is taken out with its receipt. What is
    taken out covers and settles nothing; the other receipts are read and verified. The lines of a receipt already
    taken out (``gone``) go with it: that was said."""
    lines = index.get("receipts")
    if not isinstance(lines, list):
        listed = "absent" if "receipts" not in index else repr(lines)
        return {**index, "receipts": []}, {}, [
            f"the index's receipts are {listed}, not a list: no receipt it names is read, and none covers or settles "
            "anything"]
    if index.get("schema") != INDEX_SCHEMA and ("schema" in index or lines):
        schema = "absent" if "schema" not in index else repr(index["schema"])
        return {**index, "receipts": []}, {}, [
            f"the index's schema is {schema}, not {INDEX_SCHEMA!r}: no receipt it names is read, and none covers or "
            "settles anything"]
    kept_lines: list = []
    kept = dict(receipts)
    problems: list[str] = []
    times = Counter(key for line in lines if isinstance(key := line.get("key"), str))
    twice = {key for key, count in times.items() if count > 1}
    for key in sorted(twice):
        kept.pop(key, None)
        if key not in gone:
            problems.append(f"{key}: the index lists it {times[key]} times. Its receipt is not read: it covers and "
                            "settles nothing")
    for n, line in enumerate(lines, 1):
        key = line.get("key")
        if isinstance(key, str) and (key in gone or key in twice):
            continue
        wrong = _line_problem(line)
        if wrong is None:
            kept_lines.append(line)
            continue
        named = key if isinstance(key, str) and key else f"index line {n}"
        problems.append(f"{named}: its index line {wrong}. Its receipt is not read: it covers and settles nothing")
        if isinstance(key, str):
            kept.pop(key, None)
    return {**index, "receipts": kept_lines}, kept, problems


def valid_receipts(receipts: Mapping, head: int) -> tuple[dict[str, dict], list[str]]:
    """The receipts as the watch reads them, every entry whose form is wrong taken out, before anything is merged or
    filtered; and what is wrong with each. A receipt that is not an object, or whose schema or totals are wrong
    (``_receipt_problem``), is taken out whole, and a section of one that is not a list is. What is taken out is
    compared with nothing, covers nothing and settles nothing: each is a receipt problem, and the rest is read."""
    kept: dict[str, dict] = {}
    problems: list[str] = []
    for key, receipt in receipts.items():
        if not isinstance(receipt, Mapping):
            problems.append(f"{key}: it is a {type(receipt).__name__}, not a receipt object: nothing in it is read")
            continue
        wrong = _receipt_problem(receipt)
        if wrong is not None:
            problems.append(f"{key}: {wrong}. Nothing in it is read: it covers and settles nothing")
            continue
        clean = dict(receipt)
        for section in RECEIPT_SECTIONS:
            listed = receipt.get(section)
            if listed is None:
                continue
            if not isinstance(listed, list):
                problems.append(f"{key}: its {section} are a {type(listed).__name__}, not a list: none is read")
                clean[section] = []
                continue
            clean[section] = []
            for n, entry in enumerate(listed, 1):
                wrong = _entry_problem(entry, section, head)
                if wrong is None:
                    clean[section].append(entry)
                    continue
                batch = entry.get("batch_id") if isinstance(entry, Mapping) else None
                problems.append(f"{key}, {section} entry {n} (batch {batch}): {wrong}. It is not read: it covers and "
                                "settles nothing")
        kept[key] = clean
    return kept, problems


def published_claims(entries: Mapping[str, Sequence[Mapping]]) -> dict[tuple[str, int], dict[tuple, dict]]:
    """Every announcement the receipts publish (``valid_receipts`` read first), by its call hash and the block they
    place it in, with each distinct claim on it once (``_says``): standing, withdrawn or executed, a receipt that says
    the same as another is the same claim; one call announced in two blocks is two announcements. An attempt whose
    announcement did not land names no block: it is not grouped."""
    found: dict[tuple[str, int], dict[tuple, dict]] = {}
    for call_hash, listed in entries.items():
        for entry in listed:
            block = _placed(entry)
            if block is not None:
                found.setdefault((call_hash, block), {}).setdefault(_says(entry), entry)
    return found


def _reconciled(batches: Sequence[Mapping], height: int) -> tuple[list, list]:
    """Of a standing announcement's published batches, those placed in its block, and those reconciled: the same, or
    the last published when none is (``check`` says it once the grace is over)."""
    same_block = [b for b in batches if _placed(b) == height]
    return same_block, same_block or list(batches[-1:])


def _transfers(batch: Mapping) -> list[tuple[str, int]] | None:
    """A published batch's transfers as ``(coldkey, alpha-rao)``; None when one is not readable."""
    transfers = []
    for transfer in batch.get("transfers") or []:
        coldkey, amount = transfer.get("coldkey"), transfer.get("amount_rao")
        if not isinstance(coldkey, str) or not coldkey or isinstance(amount, bool) or not isinstance(amount, int) \
                or amount <= 0:
            return None
        transfers.append((coldkey, amount))
    return transfers or None


def check_proxies(proxies: Sequence[Mapping], *, payer: str | None, min_delay: int) -> tuple[list[str], list[str]]:
    """(alerts, notes) on the collector's proxies: the payer's one ``Transfer`` proxy with at least
    ``min_delay``, and nothing else; with no payer, nothing at all."""
    alerts, notes = [], []
    if payer is None:
        alerts += [f"the collector's coldkey has a proxy, and this watch knows no payer yet: {p.get('delegate')} "
                   f"({p.get('proxy_type')}, delay {p.get('delay')}). It may move stake; if it is the payer's, set "
                   "the watch's payer; if it is not meant, remove it from the collector's coldkey" for p in proxies]
        if not proxies:
            notes.append("no payer is configured: the collector's coldkey holds no proxy")
        return alerts, notes
    held = [p for p in proxies if p.get("delegate") == payer]
    for proxy in proxies:
        if proxy.get("delegate") != payer:
            alerts.append(f"the collector's coldkey has a proxy this watch does not expect: {proxy.get('delegate')} "
                          f"({proxy.get('proxy_type')}, delay {proxy.get('delay')}). It may move stake without an "
                          "announcement; if it is not meant, remove it from the collector's coldkey")
    if not held:
        notes.append("the payer holds no proxy on the collector's coldkey: nothing it announced can be executed")
    elif len(held) > 1:
        alerts.append(f"the payer holds {len(held)} proxies on the collector's coldkey: the runtime runs a call "
                      "under the first that fits, so one of them may skip the delay")
    else:
        kind, delay = held[0].get("proxy_type"), held[0].get("delay")
        if kind != PAYER_PROXY_TYPE or isinstance(delay, bool) or not isinstance(delay, int) or delay < min_delay:
            alerts.append(f"the payer's proxy is {kind} with delay {delay}, not {PAYER_PROXY_TYPE} with at least "
                          f"{min_delay}: an announcement may not stand a day, or may not be needed at all")
    return alerts, notes


async def check(*, head: int, announcements: Sequence[Mapping], proxies: Sequence[Mapping] | None,
                receipts: Mapping[str, Mapping] | None, payer: str | None, collector_coldkey: str,
                compose: Composer, min_delay: int = PAYER_DELAY_BLOCKS, grace_blocks: int = GRACE_BLOCKS,
                late_blocks: int = LATE_BLOCKS, max_open_rao: int | None = None, plan: Plan | None = None,
                late_seconds: float = LATE_SECONDS) -> Watch:
    """What is wrong at finalized block ``head`` between the payer's ``announcements`` (``{"real",
    "call_hash", "height"}``), the collector's ``proxies`` and the published ``receipts``. ``proxies``
    or ``receipts`` None: they could not be read, and what does not need them is still checked. With the
    watch's own ``plan`` (``reliquary.ledger.plan_check.recompute``), each published batch's transfers are
    checked against what the rules owe, and what is owed in no batch is said. ``receipts`` are read as
    ``valid_receipts`` leaves them: ``watch`` checks their form first."""
    watch = Watch(head=head, announcements=len(announcements))
    if proxies is not None:
        alerts, watch.notes = check_proxies(proxies, payer=payer, min_delay=min_delay)
        for text in alerts:
            watch.alert(text, UNEXPECTED_PROXY)
    published = None if receipts is None else published_announcements(receipts)
    # The delay an announcement waits: the payer's proxy's, read on the chain, else the least allowed. Never the one a
    # receipt publishes: that is the payer's word.
    held = [p.get("delay") for p in proxies or () if p.get("delegate") == payer]
    proxy_delay = held[0] if len(held) == 1 and isinstance(held[0], int) and not isinstance(held[0], bool) \
        and held[0] >= min_delay else min_delay
    # An execution (Proxy.proxy_announced) removes every listed copy of the call whose delay has passed: copies
    # listed in different blocks can each be executed, once per block. The payer never announces a call it has
    # listed already, so a second copy is wrong from the block it lands, grace or not.
    copies: dict[str, list] = {}
    for announcement in announcements:
        if announcement.get("real") == collector_coldkey:
            copies.setdefault(str(announcement.get("call_hash") or "").lower(), []).append(
                int(announcement.get("height") or 0))
    # What the standing batches name, each by its call: an obligation named by two is paid twice.
    named: dict[str, set[str]] = {}
    for announcement in announcements:
        if announcement.get("real") == collector_coldkey:
            call_hash = str(announcement.get("call_hash") or "").lower()
            for batch in _reconciled((published or {}).get(call_hash) or [], int(announcement.get("height") or 0))[1]:
                for oid in named_obligations(batch):
                    named.setdefault(oid, set()).add(call_hash)
    # What covers a debt: a claim of a standing announcement placed in its block on the chain that bore out every
    # check below, and is not contested (``contested`` is taken out of it). A receipt that places the call elsewhere,
    # or nowhere, covers nothing.
    covering: set[str] = set()
    checked_open: set[tuple[str, int]] = set()
    moves: list[tuple[str, int, Mapping]] = []
    # Receipts that publish different claims on one announcement, whether it still stands, was withdrawn or was
    # executed: one execution pays one call, so neither says what was paid. Every entry of every section is read, the
    # announcements a pass found standing included, before any is merged by batch id. Blocking until a receipt is
    # corrected, at every pass; none of the obligations they name counts as covered or paid when what is owed is
    # checked (a standing batch that names one an execution paid is still said to pay it again). An entry whose block
    # is not a whole number, or that names none though it says its announcement landed, is a receipt problem itself.
    claims_at = published_claims(published_entries(receipts or {}))
    contested: set[str] = set()
    for (call_hash, block), claims in sorted(claims_at.items(), key=str):
        if len(claims) > 1:
            disputed = {oid for batch in claims.values() for oid in _names(batch)}
            contested |= disputed
            shown = "; ".join(f"batch {b.get('batch_id')} in {b['_section']} of {b['_receipt']}"
                              for b in claims.values())
            watch.alert(f"announcement {call_hash} (block {block}): its receipts publish {len(claims)} different sets "
                        f"of transfers and obligations for it ({shown}). One execution pays one call: none of the "
                        f"{len(disputed)} obligation(s) they name counts as covered or paid until a receipt is "
                        "corrected", RECEIPTS)
    for call_hash, heights in copies.items():
        if len(heights) > 1:
            blocks = len(set(heights))
            paid = (f"an execution removes the copies whose delay has passed, so copies from {blocks} blocks can be "
                    f"paid up to {blocks} times" if blocks > 1 else
                    "they were listed in one block, so one execution removes them all and pays once; the payer "
                    "never announces a call twice")
            watch.alert(
                f"announcement {call_hash} is listed {len(heights)} times (blocks {sorted(heights)}): {paid}. "
                "Proxy.reject_announcement with this hash, from the collector's coldkey, removes every copy, the "
                f"intended one included; the first can be executed from block {min(heights) + proxy_delay}",
                DUPLICATE_ANNOUNCEMENT)
    for announcement in announcements:
        call_hash = str(announcement.get("call_hash") or "").lower()
        height = int(announcement.get("height") or 0)
        age, name = head - height, f"announcement {call_hash} (block {announcement.get('height')})"
        if announcement.get("real") != collector_coldkey:
            watch.alert(f"{name} is for {announcement.get('real')}, not the collector's coldkey", UNKNOWN_ANNOUNCEMENT)
            continue
        if published is None:
            if head >= height + proxy_delay + late_blocks:
                # Late in its execution only. Never beside a complete observation with a payer: its receipts are
                # unread.
                watch.alert(f"{name}: executable since block {height + proxy_delay} and still standing: the payer's "
                            "passes are not running, and any account may execute it", None)
            else:
                watch.notes.append(f"{name} stands, unchecked: the receipts could not be read")
            continue
        batches = published.get(call_hash) or []
        if not batches:
            if age < grace_blocks:
                watch.notes.append(f"{name} is {age} blocks old and not published yet")
            else:
                watch.alert(
                    f"{name} is in no published receipt, {age} blocks after it was made. It can be executed from "
                    f"block {height + min_delay}: until then the collector's coldkey can reject it "
                    "(Proxy.reject_announcement) or remove the payer's proxy", UNKNOWN_ANNOUNCEMENT)
            continue
        same_block, chosen = _reconciled(batches, height)
        if not same_block and age >= grace_blocks:
            batch = batches[-1]
            blocks: list = []
            for b in batches:
                # Compared, never hashed: a receipt may place it at a list.
                placed_at = (b.get("announcement") or {}).get("announced_block")
                if placed_at not in blocks:
                    blocks.append(placed_at)
            blocks.sort(key=str)
            watch.alert(f"{name}, batch {batch.get('batch_id')} of {batch['_receipt']}: the receipts publish this call "
                        f"as announced at block(s) {blocks}, not at {height}: an announcement of it no receipt names",
                        UNKNOWN_ANNOUNCEMENT)
        # Every distinct claim of this announcement's receipts is reconciled (two that differ were said above).
        claims: dict[tuple, dict] = {}
        for batch in chosen:
            claims.setdefault(_says(batch), batch)
        delay, opened, late_said = proxy_delay, None, False
        for batch in claims.values():
            label = f"{name}, batch {batch.get('batch_id')} of {batch['_receipt']}"
            # Reconciled while it stands, whatever its receipt says: a receipt that says paid is the payer's word, and
            # an execution would have removed the announcement.
            bore_out = True
            if plan is not None:
                elsewhere = {oid: f"the batch announced as {other}" for oid, calls in named.items()
                             for other in sorted(calls) if other != call_hash}
                for problem in batch_alerts(batch, plan=plan, announced_block=height,
                                            collector_coldkey=collector_coldkey, paid=plan.paid, elsewhere=elsewhere):
                    bore_out = False
                    watch.alert(f"{label}: {problem}. Reject it from the collector's coldkey before block "
                                f"{height + delay}", RECONCILIATION)
            transfers = _transfers(batch)
            if transfers is None:
                watch.alert(f"{label}: its published transfers are not readable, so what it pays is unknown",
                            RECONCILIATION)
                continue
            try:
                composed = str(await compose(transfers)).lower()
            except Exception as exc:  # noqa: BLE001 - the node's metadata or its connection
                watch.unread.append(f"{label}: its call could not be composed from its transfers: {exc}")
                continue
            if composed != call_hash:
                watch.alert(
                    f"{label}: its published transfers compose to {composed}, not to the announced hash: what would be "
                    "executed is not what was published. Reject it from the collector's coldkey before block "
                    f"{height + min_delay}", RECONCILIATION)
                continue
            # One call, open once: every claim that composes to it names the same transfers.
            opened = sum(amount for _, amount in transfers)
            if bore_out and same_block:
                covering |= named_obligations(batch)
                if len(claims) == len(copies[call_hash]) == 1:
                    checked_open.add((call_hash, height))
                    if batch.get("kind") == KIND_BURN_TRANSFER:
                        moves.append((call_hash, height, batch))
            if batch.get("state") in PAID:
                watch.notes.append(f"{label}: shown paid, and its announcement still stands: reconciled as standing")
            if head >= height + delay + late_blocks:
                # A batch every check above bore out, only late in its execution: the next pass executes it.
                if not late_said:
                    watch.alert(f"{label}: executable since block {height + delay} and still not executed: the "
                                "payer's passes are not running, and any account may execute it", None)
                late_said = True
            elif batch.get("state") not in (BATCH_ANNOUNCED, *PAID):
                watch.notes.append(f"{label}: published as {batch.get('state')!r}")
        watch.open_rao += opened or 0
    if plan is not None and receipts is not None:
        late_alerts, late_notes = late(plan, covered=(set(plan.paid) | covering) - contested,
                                       late_seconds=late_seconds)
        # The paid batches' reconciliation blocks; a debt late alone does not: the pass may announce what settles it.
        for text in plan.alerts:
            watch.alert(text, RECONCILIATION)
        # Nor does a closing that takes less than its order's archives last observed owed: the pass pays that
        # order's net, which the collector's coldkey can still reject.
        for text in plan.closing_alerts:
            watch.alert(text, None)
        for text in late_alerts:
            watch.alert(text, None)
        watch.notes += plan.notes + late_notes
    if max_open_rao is not None and watch.open_rao > max_open_rao:
        watch.alert(f"{_alpha(watch.open_rao)} announced and open at once, above the {_alpha(max_open_rao)} this watch "
                    "allows", OPEN_CAP)
    if plan is not None and moves:
        from reliquary.constants import PAYOUT_BURN_COLDKEY
        from reliquary.ledger.plan_check import check_burn_transfer

        if len(moves) != 1 or len(checked_open) != len(announcements) or watch.blocked_by or watch.unread:
            watch.alert("the burn transfer cannot be approved while the standing announcements do not reconcile", None)
        elif plan.closing_alerts:
            watch.alert("the burn transfer cannot be approved while a collector-rail closing does not reconcile", None)
        elif plan.burn_surplus_rao is None:
            watch.alert(f"the burn surplus could not be checked: {plan.burn_unread or 'no independent balance'}", None)
        else:
            call_hash, height, batch = moves[0]
            problems = check_burn_transfer(batch["transfers"], burn_account=PAYOUT_BURN_COLDKEY,
                                           surplus_rao=plan.burn_surplus_rao)
            for problem in problems:
                watch.alert(f"burn announcement {call_hash} (block {height}): {problem}", None)
            watch.burn = {"hash": call_hash, "block": height, "amount_rao": batch["transfers"][0]["amount_rao"],
                          "verdict": "rejected" if problems else "approved"}
    return watch


def batch_composer(subtensor, *, netuid: int, collector_hotkey: str) -> Composer:
    """The hash of the call the payer announces for some transfers (``Utility.batch_all`` of
    ``SubtensorModule.transfer_stake``), composed with the node's metadata as the ledger composes it
    (``reliquary.ledger.payout_chain.WalletSigner``, ``ProxySigner.inner_call``)."""

    async def compose(transfers: Sequence[tuple[str, int]]) -> str:
        calls = [await subtensor.compose_call("SubtensorModule", "transfer_stake", {
            "destination_coldkey": coldkey, "hotkey": collector_hotkey, "origin_netuid": int(netuid),
            "destination_netuid": int(netuid), "alpha_amount": int(amount)}) for coldkey, amount in transfers]
        batch = await subtensor.compose_call("Utility", "batch_all", {"calls": calls})
        data = getattr(getattr(batch, "data", None), "data", None)
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise ValueError(f"the batch's encoding could not be read: {data!r}")
        return "0x" + hashlib.blake2b(bytes(data), digest_size=32).hexdigest()

    return compose


async def watch(*, base_url: str | None, chain, compose: Composer, payer: str | None, collector_coldkey: str,
                fetch=fetch_json, min_delay: int = PAYER_DELAY_BLOCKS, grace_blocks: int = GRACE_BLOCKS,
                late_blocks: int = LATE_BLOCKS, max_open_rao: int | None = None,
                timeout: float = CHAIN_TIMEOUT_SECONDS, plan: PlanReader | None = None,
                plan_timeout: float = PLAN_TIMEOUT_SECONDS, late_seconds: float = LATE_SECONDS,
                burn_account: str | None = None, payer_fee_announcements: int = 0,
                payer_fee_buffer_rao: int = PAYER_FEE_BUFFER_RAO,
                observe_plan: Callable[[Plan], None] | None = None) -> Watch:
    """One look: the receipts at ``base_url`` (none given: not read), the chain through ``chain``
    (``finalized_block``, ``collector_proxies``, ``payer_announcements``, as ``SubtensorPayoutChain``
    reads them; the payer's announcements only with a ``payer``). Each read stands alone, within
    ``timeout`` seconds for all of the chain's. With a payer and a ``plan`` reader
    (``reliquary.ledger.plan_check.recompute``, bound to the archives, the registry and an archive
    node), the watch recomputes the plan itself, within ``plan_timeout`` seconds; a plan that cannot
    be recomputed is reported, and checks nothing. ``burn_account``: the burn account this release pins, read
    against the moves to it the receipts publish (``burn_account_check``); None: not read.
    ``payer_fee_announcements``: if positive, warn when the payer cannot fund this many new announcements
    and keep the fee buffer, using only TAO available at the observed block."""
    unread: list[str] = []
    index, receipts = None, None
    if base_url:
        try:
            index, receipts = read_public(base_url, fetch=fetch)
        except Exception as exc:  # noqa: BLE001 - any failure to read is reported, never silent
            unread.append(f"the published receipts could not be read at {base_url}: {type(exc).__name__}: {exc}")
    deadline = asyncio.get_running_loop().time() + timeout

    async def read(what: str, coro, errors: list[str] = unread):
        try:
            return await asyncio.wait_for(coro, timeout=max(0.0, deadline - asyncio.get_running_loop().time()))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"the chain could not be read ({what}): {type(exc).__name__}: {exc}")
            return None

    head = await read("its finalized head", chain.finalized_block())
    if head is None:
        return Watch(unread=unread)
    proxies = await read("the collector's proxies", chain.collector_proxies(head))
    announcements = (await read("the payer's announcements", chain.payer_announcements(head)) if payer else []) or []
    burn_errors: list[str] = []
    burned = None if burn_account is None else (
        await read("the burn account's stake", chain.account_stake_rao(burn_account, head), burn_errors),
        await read("the burn account's nonce", chain.account_nonce(burn_account, head), burn_errors))
    fee_errors: list[str] = []
    funds = None
    if payer and payer_fee_announcements:
        funds = await read("the payer's TAO balance and announcement deposits", asyncio.wait_for(
            chain.payer_announcement_funds(head, payer_fee_announcements), timeout=PAYER_FEE_READ_TIMEOUT_SECONDS),
            fee_errors)
    # The form of every receipt's entries, before anything reads them: the plan, the checks and the receipts' own
    # verification read only what is well formed.
    malformed: list[str] = []
    if receipts is not None:
        served = set(receipts)
        receipts, malformed = valid_receipts(receipts, head)
        # Its index line as ``verify`` compares it: a receipt whose line is wrong is read no more than one that is.
        index, receipts, unlisted = valid_index(index, receipts, gone=served - set(receipts))
        malformed += unlisted
    recomputed = None
    if plan is not None and payer and receipts is not None:
        published = published_announcements(receipts)
        standing = {str(a.get("call_hash") or "").lower() for a in announcements
                    if a.get("real") == collector_coldkey}
        wanted = {oid for call_hash in standing for batch in published.get(call_hash) or []
                  for oid in named_obligations(batch)}
        heights = {int(a.get("height") or 0) for a in announcements if a.get("real") == collector_coldkey}
        burn_check = {"check_surplus": True} if burn_account and any(
            batch.get("kind") == KIND_BURN_TRANSFER
            for call_hash in standing for batch in published.get(call_hash) or ()) else {}
        try:
            recomputed = await asyncio.wait_for(
                plan(head=head, wanted=wanted, covered=wanted, receipts=receipts, heights=heights, **burn_check),
                timeout=plan_timeout)
        except Exception as exc:  # noqa: BLE001 - the archives, the registry or the archive node
            said = redact(str(exc)) or "no message"
            unread.append(f"the plan could not be recomputed from the archives: {type(exc).__name__}: {said}")
    result = await check(head=head, announcements=announcements, proxies=proxies, receipts=receipts, payer=payer,
                         collector_coldkey=collector_coldkey, compose=compose, min_delay=min_delay,
                         grace_blocks=grace_blocks, late_blocks=late_blocks, max_open_rao=max_open_rao,
                         plan=recomputed, late_seconds=late_seconds)
    burn_alerts_before = len(result.alerts)
    for error in burn_errors:
        result.alert(error, None)
    if burned is not None and None not in burned and receipts is not None:
        burn_account_check(result, head=head, account=burn_account, stake_rao=burned[0], nonce=burned[1],
                           receipts=receipts, late_blocks=late_blocks)
    if len(result.alerts) != burn_alerts_before and (result.burn or {}).get("verdict") == "approved":
        result.burn = None
    result.unread = unread + result.unread
    for text in malformed:
        result.alert(f"receipts: {text}", RECEIPTS)
    if receipts is not None:
        verdict = await verify(index, receipts)
        for problem in verdict.problems:
            result.alert(f"receipts: {problem}", RECEIPTS)
    if result.unread or result.blocked_by:
        result.burn = None
    # This warning is advisory. The usual observations and burn approval keep their own checks.
    if fee_errors:
        result.alert("payer fee headroom could not be checked", None)
    if funds is not None:
        available, deposit = funds
        required = deposit + payer_fee_buffer_rao
        if available < required:
            result.alert(f"payer fee headroom: {available / RAO_PER_TAO:.9f} TAO available, "
                         f"{required / RAO_PER_TAO:.9f} TAO needed for {payer_fee_announcements} new "
                         "announcements and fees", None)
    if observe_plan and recomputed and not result.unread and result.verdict() == "allowed" and not recomputed.alerts:
        observe_plan(recomputed)
    return result


def burn_account_check(result: Watch, *, head: int, account: str, stake_rao: int, nonce: int,
                       receipts: Mapping[str, Mapping], late_blocks: int = LATE_BLOCKS,
                       residue_rao: int = BURN_RESIDUE_RAO) -> None:
    """The burn account (``constants.PAYOUT_BURN_COLDKEY``) against the moves to it the receipts publish. The burner
    burns each move's credit: stake past the residue ``late_blocks`` after the last move landed, or with no move
    published, was not burned, and is an alert. It blocks nothing here: the payer's pass moves nothing more to the
    account while it holds that stake, or while its nonce is past one burn per move and what a person explained
    (``payout.burn_account_state``), which the journal holds and the receipts do not. The nonce is said, as a note."""
    moved: dict[str, int] = {}
    for receipt in receipts.values():
        for batch in receipt_batches(receipt):
            block, digest = batch.get("block_number"), str(batch.get("extrinsic_hash") or "").lower()
            if batch.get("kind") == KIND_BURN_TRANSFER and batch.get("state") in PAID and digest \
                    and _whole(block, least=1):
                moved.setdefault(digest, int(block))
    last = max(moved.values(), default=None)
    result.notes.append(f"burn account {account}: {_alpha(stake_rao)} alpha staked on the collector's hotkey and "
                        f"{nonce} signature(s) at block {head}; {len(moved)} move(s) to it published"
                        + (f", the last landed in block {last}" if last is not None else ""))
    if stake_rao <= residue_rao:
        return
    if last is None:
        result.alert(f"the burn account {account} holds {_alpha(stake_rao)} alpha at block {head} and no published "
                     "receipt moved any to it", None)
    elif head - last >= late_blocks:
        result.alert(f"the burn account {account} holds {_alpha(stake_rao)} alpha at block {head}, {head - last} "
                     f"blocks after the last move to it landed (block {last}): the burner has not burned it", None)
    else:
        result.notes.append(f"the burn account holds the credit of the move of block {last}: the burner burns it")


class ConfigurationError(Exception):
    """The command's arguments do not let the watch run (exit 64)."""


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse would exit 2, which says "could not read"
        raise ConfigurationError(message)


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="python -m reliquary.ledger.watch", description=__doc__.split("\n\n")[0])
    parser.add_argument("--payer", default=None,
                        help="the payer's address (SS58); none: only the collector's proxies are read, and any is an "
                             "alert")
    parser.add_argument("--collector-coldkey", required=True, help="the collector's coldkey (SS58)")
    parser.add_argument("--collector-hotkey", required=True, help="the collector's hotkey (SS58)")
    parser.add_argument("--base-url", default=None,
                        help="the public address of the receipts (required with --payer)")
    parser.add_argument("--network", default="finney", help="the node to read (default: finney)")
    parser.add_argument("--netuid", type=int, default=81)
    parser.add_argument("--min-delay", type=int, default=PAYER_DELAY_BLOCKS)
    parser.add_argument("--grace-blocks", type=int, default=GRACE_BLOCKS)
    parser.add_argument("--late-blocks", type=int, default=LATE_BLOCKS)
    parser.add_argument("--max-open", type=float, default=None,
                        help="alpha announced and open at once above which to alert: the payer service's MAX_OPEN "
                             "(required with --payer)")
    parser.add_argument("--payer-fee-announcements", type=int, default=0,
                        help="warn if spendable TAO cannot fund this many new announcements (0 disables the check)")
    parser.add_argument("--payer-fee-buffer-rao", type=int, default=PAYER_FEE_BUFFER_RAO,
                        help="TAO in rao to keep for the next pass's fees, in addition to announcement deposits")
    parser.add_argument("--archives", default=None,
                        help="where the watch reads the period archives and the task registry to recompute the "
                             "plan: 'r2' (the bucket, read-only, R2_* credentials) or a directory of archives "
                             "(required with --payer)")
    parser.add_argument("--archive-network", default="archive",
                        help="the archive node for the hotkeys' owners at the end of their work period "
                             "(default: archive)")
    parser.add_argument("--history-days", type=int, default=16,
                        help="days of other tasks' archives read back, as the pass reads them (default: 16)")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    return parser


async def archive_reaches(chain, head: int) -> None:
    """Wait, a short while, for the archive node behind ``chain`` (``plan_check.ArchiveChain``) to have block
    ``head``. Only an empty answer for its hash is asked again; an error is raised at once. A node that still has none
    after the last pause is left to the plan's own first read, which asks once more and says it: the plan is
    recomputed at ``head`` or not at all."""
    for _ in range(ARCHIVE_ASKS):
        if await chain._read(chain.subtensor.substrate.get_block_hash(int(head))):
            return
        await asyncio.sleep(ARCHIVE_PAUSE_SECONDS)


class _ReadOnce:
    """The archives as one watch reads them: each ``refs`` or ``closings`` read answered once, so that a plan the
    second archive node recomputes does not read the bucket again. A read that raises is not kept."""

    def __init__(self, archives) -> None:
        self._archives, self._kept = archives, {}

    async def _once(self, name: str, *args, **kwargs):
        key = (name, repr(args), repr(sorted(kwargs.items())))
        if key not in self._kept:
            self._kept[key] = await getattr(self._archives, name)(*args, **kwargs)
        return self._kept[key]

    async def refs(self, *args, **kwargs):
        return await self._once("refs", *args, **kwargs)

    async def closings(self, *args, **kwargs):
        return await self._once("closings", *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._archives, name)


async def _run(args, *, observe_plan: Callable[[Plan], None] | None = None, archive_reader=None) -> Watch:
    import bittensor as bt

    from reliquary.constants import PAYOUT_BURN_COLDKEY
    from reliquary.ledger.payout_chain import SubtensorPayoutChain

    subtensor = bt.AsyncSubtensor(network=args.network)
    try:
        await asyncio.wait_for(subtensor.initialize(), timeout=CHAIN_TIMEOUT_SECONDS)
    except Exception as exc:  # noqa: BLE001
        return Watch(unread=[f"the node {args.network} could not be reached: {type(exc).__name__}: {exc}"])
    nodes, plan, tries = [subtensor], None, 1 if archive_node.backup_address() is None else 2
    try:
        chain = SubtensorPayoutChain(subtensor, netuid=args.netuid, collector_coldkey=args.collector_coldkey,
                                     collector_hotkey=args.collector_hotkey, payer=args.payer)
        if args.archives:
            from reliquary.ledger import sources
            from reliquary.ledger.plan_check import ArchiveChain, recompute

            archives = _ReadOnce(sources.BucketArchives() if args.archives == "r2"
                                 else sources.DirectoryArchives(args.archives))

            async def plan_at(node, reads: Mapping) -> Plan:
                nodes.append(node)
                reader = archive_reader or ArchiveChain
                archive_chain = reader(node, netuid=args.netuid, collector_coldkey=args.collector_coldkey,
                                             collector_hotkey=args.collector_hotkey, payer=args.payer)
                await node.initialize()
                await archive_reaches(archive_chain, reads["head"])
                return await recompute(archives=archives, registry=sources.read_registry_ceilings,
                                       chain=archive_chain, history_days=args.history_days, payer=args.payer,
                                       collector_coldkey=args.collector_coldkey,
                                       collector_hotkey=args.collector_hotkey, netuid=args.netuid, **reads)

            async def plan(**reads):
                first = bt.AsyncSubtensor(network=args.archive_network)
                if tries == 1:
                    return await plan_at(first, reads)
                try:
                    return await asyncio.wait_for(plan_at(first, reads), timeout=PLAN_TIMEOUT_SECONDS)
                except Exception as exc:  # noqa: BLE001 - late, silent or wrong: the whole plan is the second node's
                    said = f"{type(exc).__name__}: {str(exc) or 'no message'}"
                try:
                    found = await plan_at(archive_node.backup_node(), reads)
                except Exception as exc:  # noqa: BLE001
                    raise LookupError(f"neither archive node gave it. {args.archive_network}: {said}. The second: "
                                      f"{type(exc).__name__}: {str(exc) or 'no message'}") from exc
                found.notes.append(f"the plan was recomputed on the second archive node: {args.archive_network} did "
                                   f"not give it ({redact(said)})")
                return found
        return await watch(
            base_url=args.base_url, chain=chain, payer=args.payer, collector_coldkey=args.collector_coldkey,
            compose=batch_composer(subtensor, netuid=args.netuid, collector_hotkey=args.collector_hotkey),
            min_delay=args.min_delay, grace_blocks=args.grace_blocks, late_blocks=args.late_blocks,
            max_open_rao=None if args.max_open is None else round(args.max_open * RAO_PER_ALPHA), plan=plan,
            plan_timeout=PLAN_TIMEOUT_SECONDS * tries,
            burn_account=PAYOUT_BURN_COLDKEY if args.payer else None,
            payer_fee_announcements=args.payer_fee_announcements, payer_fee_buffer_rao=args.payer_fee_buffer_rao,
            observe_plan=observe_plan)
    finally:
        for node in nodes:
            with contextlib.suppress(Exception):
                await node.close()


def render(result: Watch) -> str:
    lines = [f"head {result.head}: {result.announcements} announcement(s) standing, "
             f"{_alpha(result.open_rao)} open and published"]
    lines += [f"  CANNOT READ: {line}" for line in result.unread]
    lines += [f"  ALERT: {line}" for line in result.alerts]
    lines += [f"  note: {line}" for line in result.notes]
    lines.append({EXIT_OK: "OK", EXIT_ALERT: "ALERT", EXIT_UNREAD: "CANNOT READ"}[result.code])
    return "\n".join(lines)


def _configuration(args) -> None:
    """Refuse what would let the watch run blind: a payer watched with no receipts or no ceiling."""
    from reliquary.constants import is_ss58_account

    names = ("payer", "collector_coldkey", "collector_hotkey") if args.payer is not None else \
        ("collector_coldkey", "collector_hotkey")
    for name in names:
        if not is_ss58_account(getattr(args, name)):
            raise ConfigurationError(f"--{name.replace('_', '-')} is not an SS58 address")
    if len({getattr(args, name) for name in names}) != len(names):
        raise ConfigurationError(f"{', '.join('--' + n.replace('_', '-') for n in names)} are different accounts")
    if args.payer_fee_announcements < 0 or args.payer_fee_buffer_rao < 0:
        raise ConfigurationError("payer fee announcements and fee buffer must both be nonnegative")
    if args.payer_fee_announcements and args.payer is None:
        raise ConfigurationError("--payer-fee-announcements requires --payer")
    if args.payer is not None:
        if not args.base_url:
            raise ConfigurationError("--base-url is required with --payer: its announcements are checked against "
                                     "the published receipts")
        if not args.archives:
            raise ConfigurationError("--archives is required with --payer: each announced batch is checked against "
                                     "a plan the watch recomputes from the archives, never against the payer's")
        if args.max_open is None or not args.max_open > 0:
            raise ConfigurationError("--max-open is required with --payer, above 0: the payer service's MAX_OPEN, "
                                     "or a published announcement of any amount raises no alert")


def main(argv: Sequence[str] | None = None, *, run=_run) -> int:
    as_json = "--json" in (sys.argv[1:] if argv is None else argv)
    try:
        args = _parser().parse_args(argv)
        _configuration(args)
    except ConfigurationError as exc:
        print(f"the watch is not configured to run: {exc}", file=sys.stderr)
        if as_json:  # the report says what is wrong in the issue, not just that nothing was printed
            print(json.dumps({"ok": False, "code": EXIT_MISCONFIGURED, "head": None, "announcements": 0,
                              "open_alpha": 0, "alerts": [f"the watch is not configured to run: {exc}"],
                              "unread": [], "notes": []}, indent=2, sort_keys=True), flush=True)
        return EXIT_MISCONFIGURED
    result = asyncio.run(run(args))
    # What was watched, with what was found: the report names them in the run's Observed step.
    watched = {"collector_coldkey": args.collector_coldkey, "payer": args.payer}
    print(json.dumps({**result.to_dict(), **watched}, indent=2, sort_keys=True) if args.json else render(result),
          flush=True)
    return result.code


if __name__ == "__main__":
    sys.exit(main())
