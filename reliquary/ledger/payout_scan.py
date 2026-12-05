"""What the collector's coldkey did on the chain, block by block: the scan a pass reads before it signs an execution.

A pass settles a batch from its journal and from the storage it reads at the finalized head. Neither shows an
execution of the batch's call made through another announcement, nor the collector's stake moved by another
delegate or by the coldkey itself: an announcement is gone once executed, and stake moves whoever signs. So the
scan reads every finalized block, once, from the first block an open batch needs to the head, and keeps in the
pass's journal what those blocks hold of the collector:

- ``payout_scan``: one row per collector. Its blocks run from ``start_block`` to ``cursor_block`` without a gap.
  Each block is read by the hash the node gives for its number, and its parent hash must be the hash kept for the
  block before it; a run begins by reading the hash of the cursor's block again, which must be the one kept. The
  cursor moves only once a whole group of blocks is read and checked, in one transaction, with what the group
  holds. A block joins before ``start_block`` only once the block after it names it as its parent.
- ``payout_scan_findings``: one row per event of the collector, keyed by the collector, its block's hash and its
  index in the block. Each account an event names must read as SS58: an event whose origin does not read is kept
  as one that cannot be told, whoever it names, and so is an event of the collector whose destination, amount,
  subnet, delegate or call hash does not read. An execution through a proxy names only its result (``Proxy.ProxyExecuted``): where its
  extrinsic moved the collector's funds, the extrinsic is decoded, nested calls included, to tell whose call ran
  and the hash of the call it ran. One that moved nothing of the collector's paid nothing for it, and is passed
  over: no extrinsic can make another account's events. The calls decoded are paired with the executions one by
  one only where nothing in the extrinsic failed without failing it: every proxy call then left exactly one
  ``ProxyExecuted``, and as many executions as proxy calls means none came from a call the scan cannot read (an
  EVM or contract call, for one).

Before it signs a batch's execution, a pass brings the scan to the head it signs at and reads it (``gate``). The
execution is signed only when the scan covers every block of the batch's episode up to that head: from the first
block the chain shows it begins at (the block its announcement landed in, or the oldest copy of its call that
stood then, ``payout.episode_start``) to the head, by its number and its hash, with no finalized head past it seen;
and finds there no execution of the batch's call, no proxy execution that moved the collector's funds and cannot
be attributed, no change of the collector's coldkey, no event that cannot be told, and no transfer of the
collector's stake or TAO to one of the batch's destinations that the journal does not explain. Another batch's
payment explains one only as a settlement reads it (``payout._other_payment``): settled as paid as planned, with no
obligation of this batch's, and read again in its block as the journal holds it. Where the head moved on while
the scan read, the scan reads on to the new one and the execution is signed there. A gap, a read that failed, the
node's rate limit, an episode whose beginning the chain does not show or a head that does not stop moving defers
the execution: the batch stays announced with its obligations reserved, and the receipt says why. An
execution of the batch's call already made, or a proxy execution that may be one and cannot be told, suspends the
batch: its announcement is removed and its obligations wait on a person. A transfer that nothing explains holds the
batch until a person reconciles it (``reliquary ledger scan --reconcile``). A change of the collector's coldkey
stops the pass. None of these settles an obligation.

``reliquary ledger scan`` runs the same reading on its own (a timer every 15 minutes), bounded per run, under the
journal's lock: the pass goes first, and a scan that finds the journal held does nothing.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from reliquary.ledger.payout import (
    NOT_FINAL,
    SCAN_GROUP,
    Journal,
    PayoutConfig,
    PayoutError,
    _dispatch_ok,
    _event_fields,
    _other_payment,
    _patiently,
    announced_in,
    episode_start,
)

# What a run of ``reliquary ledger scan`` reads at most: a timer every 15 minutes finds about 75 new blocks, and
# a run that catches up is bounded so that a pass never waits long behind it.
SCAN_RUN_BLOCKS = 1_200
# What a pass reads at most to bring the scan to the head it signs at. Past that, the execution is deferred.
SCAN_CATCH_UP_BLOCKS = 600
# How many times a pass brings the scan to the finalized head before it signs: each time the head moved on while
# the scan read, it reads on to the new one. Past that, the execution is deferred.
GATE_ROUNDS = 3

KIND_EXECUTED = "executed"      # a proxy call for the collector that ran and succeeded: its inner call's hash
KIND_AMBIGUOUS = "ambiguous"    # an event of the collector the scan cannot read or attribute
KIND_ANNOUNCED = "announced"    # an announcement of a call for the collector, by any delegate
KIND_MOVED = "moved"            # the collector's stake or TAO sent to another coldkey
KIND_POSITION = "position"      # the collector's position changed under its own coldkey
KIND_COLDKEY = "coldkey"        # the collector's coldkey swapped, or everything it held moved to a new one
KINDS = (KIND_EXECUTED, KIND_AMBIGUOUS, KIND_ANNOUNCED, KIND_MOVED, KIND_POSITION, KIND_COLDKEY)
# The kinds that say the collector's funds moved in an extrinsic: its proxy executions are then attributed.
MOVING = (KIND_MOVED, KIND_POSITION, KIND_COLDKEY)

# The events of the collector the scan keeps, with their fields in the runtime's order (spec 498): where the
# event comes as a list, its fields are read by position.
STAKE_SENT = {
    "StakeTransferred": ("origin_coldkey", "destination_coldkey", "hotkey", "origin_netuid", "destination_netuid",
                         "amount"),
    "StakeAndHotkeyTransferred": ("origin_coldkey", "destination_coldkey", "origin_hotkey", "destination_hotkey",
                                  "origin_netuid", "destination_netuid", "amount"),
}
POSITION = {
    "StakeRemoved": ("coldkey", "hotkey", "tao", "alpha", "netuid"),
    "StakeMoved": ("coldkey", "origin_hotkey", "origin_netuid", "destination_hotkey", "destination_netuid", "amount"),
    "StakeSwapped": ("coldkey", "hotkey", "origin_netuid", "destination_netuid", "amount"),
    "AlphaBurned": ("coldkey", "hotkey", "amount", "netuid"),
    "AlphaRecycled": ("coldkey", "hotkey", "amount", "netuid"),
}
COLDKEY = {
    "ColdkeySwapped": ("old_coldkey", "new_coldkey"),
    "AllBalanceUnstakedAndTransferredToNewColdkey": ("current_coldkey", "new_coldkey", "total_balance"),
}

# The events of a batch of the Utility pallet that say one of its calls failed and the batch went on, or stopped,
# without failing the extrinsic.
FAILED_INSIDE = ("BatchInterrupted", "ItemFailed")

# Every event the scan reads, by (pallet, event), with the fields it reads of it.
_KEPT = {("Proxy", "Announced"): ("real", "proxy", "call_hash"), ("Balances", "Transfer"): ("from", "to", "amount"),
         **{("SubtensorModule", name): fields for table in (STAKE_SENT, POSITION, COLDKEY)
            for name, fields in table.items()}}

# What a pass does with a batch the scan does not clear: defer its execution to the next pass; suspend it (its
# announcement removed, its obligations waiting on a person); hold it until a person reconciles what the scan
# found; stop the pass, until a person reads the chain.
DEFER, SUSPEND, HOLD, STOP = "defer", "suspend", "hold", "stop"


class ScanBroken(PayoutError):
    """The kept blocks do not link to the chain the node reads: the hash of the cursor's block is not the one
    kept, or a block's parent is not the block before it. Nothing is read past it; a person looks."""


@dataclass(frozen=True, slots=True)
class Coverage:
    start_block: int
    start_hash: str
    cursor_block: int
    cursor_hash: str


def coverage(journal: Journal, collector: str) -> Coverage | None:
    """The blocks the scan holds for this collector; None before its first run."""
    row = journal.db.execute("SELECT start_block, start_hash, cursor_block, cursor_hash FROM payout_scan "
                             "WHERE collector=?", (str(collector),)).fetchone()
    return None if row is None else Coverage(int(row[0]), str(row[1]), int(row[2]), str(row[3]))


def findings(journal: Journal, collector: str, first: int, last: int) -> list[dict]:
    """What the scan found of this collector in blocks ``first`` to ``last``, in the chain's order."""
    rows = journal.db.execute(
        "SELECT block_number, block_hash, event_index, extrinsic_index, kind, detail, reconciled "
        "FROM payout_scan_findings WHERE collector=? AND block_number BETWEEN ? AND ? "
        "ORDER BY block_number, event_index", (str(collector), int(first), int(last)))
    return [{**json.loads(r[5]), "block_number": r[0], "block_hash": r[1], "event_index": r[2],
             "extrinsic_index": r[3], "kind": r[4], "reconciled": r[6]} for r in rows]


def first_needed(journal: Journal) -> int | None:
    """The first block an open batch needs read: the earliest block an announced batch that is not settled was
    announced in (``announced_in``), None with none. The gate asks for more where a batch's episode begins at an
    older copy of its announcement (``scan``'s ``since``)."""
    marks = ",".join("?" * len(NOT_FINAL))
    blocks = [announced_in(batch) for batch in journal.batches(f"state IN ({marks})", NOT_FINAL)]
    known = [block for block in blocks if block is not None]
    return min(known) if known else None


# -- reading a block ------------------------------------------------------------------------------------------------


def _fields(event: Mapping, names: Sequence[str]) -> dict | None:
    values = _event_fields(event, names)
    return None if values is None else dict(zip(names, values))


def account(value) -> str | None:
    """The account ``value`` names, as SS58 (format 42), or None where it is not one: a form ``normalize_event``
    does not convert, text that is not SS58, or SS58 whose checksum fails."""
    if not isinstance(value, str) or not value:
        return None
    try:
        from scalecodec.utils.ss58 import ss58_decode, ss58_encode

        key = ss58_decode(value)
        return ss58_encode(key, ss58_format=42) if isinstance(key, str) and len(key) == 64 else None
    except Exception:
        return None


def _hash32(value) -> str | None:
    """A 32-byte hash as lower-case hex with ``0x``, or None."""
    text = value.lower() if isinstance(value, str) else ""
    return text if re.fullmatch(r"0x[0-9a-f]{64}", text) else None


def _whole(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _collectors(module: str, name: str, fields: Mapping, mine: str) -> dict:
    """What an event of the collector says, each field it needs read; one that cannot be told where one does not
    read."""
    if module == "Proxy":
        delegate, call_hash = account(fields["proxy"]), _hash32(fields["call_hash"])
        if delegate is None or call_hash is None:
            return {"kind": KIND_AMBIGUOUS, "why": f"{name} of the collector whose delegate or call hash does not read"}
        return {"kind": KIND_ANNOUNCED, "delegate": delegate, "call_hash": call_hash}
    if name in STAKE_SENT or module == "Balances":
        sent = name in STAKE_SENT
        to = account(fields["destination_coldkey" if sent else "to"])
        amount, netuid = _whole(fields["amount"]), _whole(fields["origin_netuid"]) if sent else None
        if to is None or amount is None or (sent and netuid is None):
            return {"kind": KIND_AMBIGUOUS,
                    "why": f"{name} of the collector whose destination, amount or subnet does not read"}
        return {"kind": KIND_POSITION if to == mine else KIND_MOVED, "to": to, "amount": amount, "netuid": netuid}
    if name in POSITION:
        return {"kind": KIND_POSITION}
    return {"kind": KIND_COLDKEY, "to": account(fields["new_coldkey"])}


async def classify(chain, collector: str, number: int, read: Mapping) -> list[dict]:
    """What block ``number`` holds of the collector: one finding per event, ``{"event_index", "extrinsic_index",
    "kind", ...}``. The proxy executions of an extrinsic that moved the collector's funds are attributed by
    decoding it (``chain.proxy_calls``). An event whose origin (its first field) does not read as an account
    cannot be told: it may be the collector's."""
    mine = account(collector)
    if mine is None:
        raise PayoutError(f"the collector's coldkey {collector} does not read as an account: no block is read for it")
    extrinsics, events = read["extrinsics"], read["events"]
    found: list[dict] = []
    executed: dict[int | None, list[int]] = {}
    for position, event in enumerate(events):
        module, name, index = event.get("module"), event.get("event"), event.get("index")
        base = {"event_index": position, "extrinsic_index": index, "event": f"{module}.{name}",
                "extrinsic_hash": None if index is None else extrinsics[index]["extrinsic_hash"]}
        names = _KEPT.get((module, name))
        if module == "Proxy" and name == "ProxyExecuted":
            executed.setdefault(index, []).append(position)
            continue
        if names is None:
            continue
        fields = _fields(event, names)
        origin = None if fields is None else account(fields[names[0]])
        if origin is None:
            # Whose event this is cannot be told: it may be the collector's.
            why = "fields do not read" if fields is None else f"{names[0]} does not read as an account"
            found.append({**base, "kind": KIND_AMBIGUOUS, "why": f"{name} whose {why}"})
        elif origin == mine:
            found.append({**base, **_collectors(module, name, fields, mine)})
    moved = {item["extrinsic_index"] for item in found if item["kind"] in MOVING}
    for index, positions in executed.items():
        if index in moved:
            found.extend(await _attributed(chain, mine, number, index, positions, events, extrinsics))
    return sorted(found, key=lambda f: f["event_index"])


async def _attributed(chain, collector: str, number: int, index: int | None, positions: list[int],
                      events: Sequence[Mapping], extrinsics: Sequence[Mapping]) -> list[dict]:
    """The proxy executions of one extrinsic that moved the collector's funds, attributed: an execution for the
    collector names the hash of the call it ran. Where the calls the extrinsic decodes to cannot be paired with
    its executions one by one (executions that belong to no extrinsic, a call that failed without failing the
    extrinsic, a call the runtime does not decode, a call of another pallet that runs a call for an account, more
    or fewer executions than proxy calls), each one is ambiguous."""
    base = {"extrinsic_index": index, "event": "Proxy.ProxyExecuted",
            "extrinsic_hash": None if index is None else extrinsics[index]["extrinsic_hash"]}
    failed = [e for e in events if e.get("index") == index and e.get("module") == "Utility"
              and e.get("event") in FAILED_INSIDE]
    results = [_fields(events[p], ("result",)) for p in positions]
    calls = None
    if index is None:
        why = "they belong to no extrinsic"
    elif failed or any(r is None or _dispatch_ok(r["result"]) is not True for r in results):
        why = (f"a call in its extrinsic failed without failing it ({failed[0]['module']}.{failed[0]['event']})"
               if failed else "an execution in its extrinsic did not succeed or does not read")
    else:
        calls = await chain.proxy_calls(number, index)
        why = ("its extrinsic does not decode to calls that can be attributed" if calls is None
               else f"its extrinsic decodes to {len(calls)} proxy call(s) for {len(positions)} execution(s)")
    if calls is None or len(calls) != len(positions):
        return [{**base, "event_index": p, "kind": KIND_AMBIGUOUS, "why": why} for p in positions]
    paired = []
    for call, position in zip(calls, positions):
        real, call_hash = account(call.get("real")), _hash32(call.get("call_hash"))
        if real is None or (real == collector and call_hash is None):
            paired.append({**base, "event_index": position, "kind": KIND_AMBIGUOUS,
                           "why": "the account its call ran for, or the hash of that call, does not read"})
        elif real == collector:
            paired.append({**base, "event_index": position, "kind": KIND_EXECUTED, "call": call.get("call"),
                           "delegate": call.get("delegate"), "call_hash": call_hash})
    return paired


# -- the scan --------------------------------------------------------------------------------------------------


async def _read_block(chain, number: int) -> Mapping:
    return await _patiently(lambda: chain.block_read(number), f"scan: block {number}")


def _linked(reads: Sequence[Mapping], numbers: Sequence[int], before: str) -> None:
    """Each block read is the child of the one before it (``before``: the hash kept for the block before the
    first)."""
    for number, read in zip(numbers, reads):
        if read.get("parent_hash") != before:
            raise ScanBroken(f"block {number}'s parent is {read.get('parent_hash')}, not {before}, the block the "
                             "scan holds before it: nothing is read past it")
        before = read["hash"]


def _store(journal: Journal, collector: str, numbers: Sequence[int], reads: Sequence[Mapping],
           found: Sequence[Sequence[dict]], *, start: tuple[int, str] | None = None,
           cursor: tuple[int, str] | None = None) -> None:
    """What a group of blocks holds, and the scan's new ends, in one transaction."""
    now = journal.clock()
    with journal._transaction() as db:
        for number, read, items in zip(numbers, reads, found):
            for item in items:
                detail = {k: v for k, v in item.items() if k not in ("event_index", "extrinsic_index", "kind")}
                db.execute("INSERT OR IGNORE INTO payout_scan_findings(collector, block_hash, event_index, "
                           "block_number, extrinsic_index, kind, detail, reconciled, at) VALUES(?,?,?,?,?,?,?,NULL,?)",
                           (collector, read["hash"], item["event_index"], number, item["extrinsic_index"],
                            item["kind"], json.dumps(detail, sort_keys=True, default=str), now))
        if start is not None and cursor is not None:
            db.execute("INSERT INTO payout_scan(collector, start_block, start_hash, cursor_block, cursor_hash, "
                       "updated_at) VALUES(?,?,?,?,?,?)", (collector, *start, *cursor, now))
        elif start is not None:
            db.execute("UPDATE payout_scan SET start_block=?, start_hash=?, updated_at=? WHERE collector=?",
                       (*start, now, collector))
        elif cursor is not None:
            db.execute("UPDATE payout_scan SET cursor_block=?, cursor_hash=?, updated_at=? WHERE collector=?",
                       (*cursor, now, collector))


async def _group(chain, collector: str, numbers: Sequence[int]):
    reads = await asyncio.gather(*(_read_block(chain, n) for n in numbers))
    found = [await classify(chain, collector, n, r) for n, r in zip(numbers, reads)]
    return list(reads), found


async def scan(journal: Journal, chain, config: PayoutConfig, *, until: int | None = None,
               max_blocks: int = SCAN_RUN_BLOCKS, since: int | None = None) -> dict:
    """Read the blocks the scan does not hold yet, at most ``max_blocks``: back to the first one an open batch
    needs, or to ``since`` where it is earlier, then forward to ``until`` (the finalized head by default, never
    past it). Returns what it read and where it stands, and the finalized head it read (``head``). Raises
    ``ChainReadError`` (nothing kept but the groups already checked) or ``ScanBroken``."""
    collector = str(config.collector_coldkey)
    head = await chain.finalized_block()
    until = head if until is None else min(int(until), head)
    budget = int(max_blocks)
    held = coverage(journal, collector)
    wanted = first_needed(journal)
    if since is not None:
        wanted = int(since) if wanted is None else min(wanted, int(since))
    if held is None:
        # A first run reads its first block too, even when it begins at the head for want of an open batch.
        first = until if wanted is None else min(wanted, until)
        read = await _read_block(chain, first)
        found = await classify(chain, collector, first, read)
        _store(journal, collector, [first], [read], [found], start=(first, read["hash"]),
               cursor=(first, read["hash"]))
        budget -= 1
        held = coverage(journal, collector)
    else:
        kept = await chain.block_hash(held.cursor_block)
        if kept != held.cursor_hash:
            raise ScanBroken(f"the node's hash of block {held.cursor_block} is {kept}, not {held.cursor_hash}, the "
                             "one the scan holds: nothing is read past it")
    read_back = 0
    while wanted is not None and wanted < held.start_block and budget > 0:
        top = held.start_block
        numbers = list(range(max(wanted, top - SCAN_GROUP, top - budget), top))
        after = await _read_block(chain, top)
        if after["hash"] != held.start_hash:
            raise ScanBroken(f"the node's block {top} is {after['hash']}, not {held.start_hash}, the one the scan "
                             "begins at: nothing is read before it")
        reads, found = await _group(chain, collector, numbers)
        _linked([*reads[1:], after], [*numbers[1:], top], reads[0]["hash"])
        _store(journal, collector, numbers, reads, found, start=(numbers[0], reads[0]["hash"]))
        budget -= len(numbers)
        read_back += len(numbers)
        held = coverage(journal, collector)
    read_forward = 0
    while held.cursor_block < until and budget > 0:
        last = min(until, held.cursor_block + SCAN_GROUP, held.cursor_block + budget)
        numbers = list(range(held.cursor_block + 1, last + 1))
        reads, found = await _group(chain, collector, numbers)
        _linked(reads, numbers, held.cursor_hash)
        _store(journal, collector, numbers, reads, found, cursor=(numbers[-1], reads[-1]["hash"]))
        budget -= len(numbers)
        read_forward += len(numbers)
        held = coverage(journal, collector)
    return {"start_block": held.start_block, "cursor_block": held.cursor_block, "cursor_hash": held.cursor_hash,
            "head": head, "until": until, "read_back": read_back, "read_forward": read_forward,
            "caught_up": held.cursor_block >= until and (wanted is None or held.start_block <= wanted)}


# -- what a pass reads before it signs an execution ------------------------------------------------------------------


async def explained(journal: Journal, chain, config: PayoutConfig, batch: Mapping,
                    items: Sequence[Mapping]) -> set[tuple[str, int]]:
    """The transfers among ``items`` that another batch's payment explains, read as a settlement reads its
    episode: a batch of this journal settled as paid as planned (``finalized``), none of whose obligations is one
    of ``batch``'s (``Journal.paid_elsewhere``), whose payment is the transfer's extrinsic, in the block the journal
    holds it in, once, successful, its events that batch's transfers (``payout._other_payment``). Each block is
    read again, and must be the one the scan holds. Returns their (block hash, event index). Raises
    ``ChainReadError`` or ``ScanBroken``."""
    others = journal.paid_elsewhere(batch["batch_id"])
    wanted: dict[tuple[int, str], list[Mapping]] = {}
    for item in items:
        if item["kind"] == KIND_MOVED and item["event"] == "SubtensorModule.StakeTransferred" \
                and str(item["extrinsic_hash"]).lower() in others:
            wanted.setdefault((item["block_number"], item["block_hash"]), []).append(item)
    found: set[tuple[str, int]] = set()
    for (number, block_hash), group in sorted(wanted.items()):
        read = await _read_block(chain, number)
        if read.get("hash") != block_hash:
            raise ScanBroken(f"the node's block {number} is {read.get('hash')}, not {block_hash}, the one the scan "
                             "holds: nothing is explained by it")
        hashes = [str(x.get("extrinsic_hash")).lower() for x in read["extrinsics"]]
        for item in group:
            digest = str(item["extrinsic_hash"]).lower()
            if _other_payment(others[digest], digest, number, hashes, read["events"], config) is None:
                found.add((block_hash, item["event_index"]))
    return found


def verdict(journal: Journal, config: PayoutConfig, batch: Mapping, *, first: int, tip: int, tip_hash: str,
            explained: Collection[tuple[str, int]] = ()) -> tuple[str, str] | None:
    """Whether a pass may sign the execution of ``batch`` at the finalized head ``tip``, whose hash is
    ``tip_hash``: None, or (``DEFER``, ``SUSPEND``, ``HOLD`` or ``STOP``, why). ``first``: the first block of its
    episode (``payout.episode_start``). ``explained``: the transfers another batch's payment explains, by (block
    hash, event index)."""
    name, collector = batch["batch_id"], str(config.collector_coldkey)
    held = coverage(journal, collector)
    if held is None or held.start_block > first or held.cursor_block != tip or held.cursor_hash != tip_hash:
        where = "no block" if held is None else f"blocks {held.start_block} to {held.cursor_block}"
        return DEFER, (f"batch {name}: the scan of the collector holds {where}, not every block from {first} to the "
                       f"head {tip} ({tip_hash}) it would be executed at. It is not executed this pass, its "
                       "obligations stay reserved, and the next pass reads again")
    destinations = {str(t["coldkey"]) for t in batch["transfers"]}
    call_hash = str(batch["call_hash"]).lower()
    held_by: list[str] = []
    for item in findings(journal, collector, first, tip):
        where = f"block {item['block_number']}, event {item['event_index']}"
        if item["kind"] == KIND_COLDKEY:
            return STOP, (f"batch {name}: the collector's coldkey was swapped or emptied ({item['event']}, {where}): "
                          "nothing is executed for it until a person reads the chain")
        if item["kind"] == KIND_AMBIGUOUS and item["reconciled"] is None:
            return SUSPEND, (f"batch {name}: {item['event']} in {where} may be an execution for the collector, and "
                             f"cannot be told ({item.get('why')}). Its announcement is removed and its obligations "
                             "wait on a person (reliquary ledger settle)")
        if item["kind"] == KIND_EXECUTED and item["call_hash"] == call_hash:
            return SUSPEND, (f"batch {name}: its call was executed for the collector in {where} (extrinsic "
                             f"{item['extrinsic_hash']}, by {item.get('delegate')}). Its announcement is removed "
                             "and its obligations wait on a person (reliquary ledger settle)")
        if item["kind"] == KIND_MOVED and item.get("to") in destinations and item["reconciled"] is None \
                and (item["block_hash"], item["event_index"]) not in explained:
            held_by.append(f"{item['event']} to {item['to']} in {where}")
    if held_by:
        return HOLD, (f"batch {name}: the collector sent stake or TAO to its destinations and the journal does not "
                      f"explain it: {'; '.join(held_by)}. It is not executed until a person reconciles each "
                      "(reliquary ledger scan --reconcile BLOCK:EVENT --evidence ...); its obligations stay "
                      "reserved")
    return None


async def gate(journal: Journal, chain, config: PayoutConfig, batch: Mapping,
               tip: int) -> tuple[tuple[str, str] | None, int]:
    """What a pass reads before it signs the execution of ``batch``: (``verdict``, the finalized head the
    execution is signed at, its era's block). ``tip``: the finalized head the pass read.

    The batch's episode begins where the chain shows it (``payout.episode_start``). The scan is brought from there
    to the head (at most ``SCAN_CATCH_UP_BLOCKS`` read), the transfers another batch's payment explains are read
    (``explained``), and the head is read again: where the scan or the node shows a finalized head past it, the
    scan reads on to that one, at most ``GATE_ROUNDS`` times. Then ``verdict``, on every block from the episode's
    first to the head, by its number and its hash. A read that fails, the node's rate limit, blocks that do not
    link, an episode whose beginning the chain does not show, or a head that does not stop moving defer it."""
    name, collector, head = batch["batch_id"], str(config.collector_coldkey), int(tip)
    first = announced_in(batch)
    if first is None:
        return (DEFER, (f"batch {name}: the journal does not hold the block its announcement landed in, so the scan "
                        "cannot say what happened since. It is not executed this pass")), head
    later = ("It is not executed this pass, its obligations stay reserved, and the next pass reads again")
    try:
        start, _ = await episode_start(batch, chain, config, first)
    except PayoutError as exc:
        return (DEFER, f"batch {name}: the chain does not show where its episode begins ({exc}). {later}"), head
    budget, cleared = SCAN_CATCH_UP_BLOCKS, set()
    for _ in range(GATE_ROUNDS):
        try:
            head_hash = await chain.block_hash(head)
            ran = await scan(journal, chain, config, until=head, max_blocks=budget, since=start)
            budget -= ran["read_back"] + ran["read_forward"]
            if ran["start_block"] > start or ran["cursor_block"] < head:
                break                       # the scan does not cover the episode to the head: verdict defers
            cleared = await explained(journal, chain, config, batch, findings(journal, collector, start, head))
            seen = max(int(ran["head"]), int(await chain.finalized_block()))
        except PayoutError as exc:
            return (DEFER, (f"batch {name}: the scan of the collector could not be brought to the head {head} "
                            f"({exc}). {later}")), head
        if seen <= head:
            break
        head = seen
    else:
        return (DEFER, (f"batch {name}: the finalized head moved past the blocks the scan read each of the "
                        f"{GATE_ROUNDS} times it was brought to it (it is at {head} now): an execution is signed "
                        f"only at a head the scan covers. {later}")), head
    return verdict(journal, config, batch, first=start, tip=head, tip_hash=head_hash, explained=cleared), head


def reconcile(journal: Journal, config: PayoutConfig, block: int | str, event_index: int, *, evidence: str) -> dict:
    """A person's word on one finding, a transfer or an event that could not be told: read, and explained by
    ``evidence``. It no longer holds or suspends a batch. ``block``: the block's hash, or its number as the
    pass's receipt names it."""
    collector, said = str(config.collector_coldkey), str(evidence).strip()
    if not said:
        raise PayoutError("say what explains it (--evidence)")
    if isinstance(block, int) and not isinstance(block, bool):
        hashes = [r[0] for r in journal.db.execute(
            "SELECT DISTINCT block_hash FROM payout_scan_findings WHERE collector=? AND block_number=? "
            "AND event_index=?", (collector, block, int(event_index)))]
        if len(hashes) != 1:
            raise PayoutError(f"the scan holds no finding of the collector at block {block}, event {event_index}"
                              if not hashes else f"block {block} names {len(hashes)} blocks: give its hash")
        block = hashes[0]
    key = (collector, str(block).lower(), int(event_index))
    with journal._transaction() as db:
        row = db.execute("SELECT kind, reconciled FROM payout_scan_findings WHERE collector=? AND block_hash=? "
                         "AND event_index=?", key).fetchone()
        if row is None:
            raise PayoutError(f"the scan holds no finding of the collector at block {key[1]}, event {key[2]}")
        if row[0] not in (KIND_MOVED, KIND_AMBIGUOUS):
            raise PayoutError(f"a finding of kind {row[0]} is not reconciled by a person's word")
        if row[1] is not None:
            raise PayoutError(f"block {key[1]}, event {key[2]} is reconciled already: {row[1]}")
        db.execute("UPDATE payout_scan_findings SET reconciled=? WHERE collector=? AND block_hash=? AND event_index=?",
                   (said, *key))
        journal._decide(db, "scan", f"{key[1]}:{key[2]}", "reconciled", said)
    return {"collector": collector, "block_hash": key[1], "event_index": key[2], "reconciled": said}
