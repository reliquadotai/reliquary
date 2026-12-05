"""Anyone can check the collector's payouts: the public receipts against themselves, and against the chain.

The payer publishes each executed pass's receipt as public JSON, with an index
(``reliquary.ledger.receipts``). This module reads them back with no credential, from the public
address of that prefix, and checks:

- each index line against its receipt: the same paid total, transfer count, paid extrinsic hashes and
  announcements;
- each receipt against itself: its totals are the sum of the transfers of the batches it shows paid,
  each transfer names a coldkey and a positive amount, and an announced batch names its call hash,
  its block and the block it becomes executable from (the announcement block plus the proxy's delay);
- the contract offsets each receipt lists (``contract_offsets``): each names one obligation once, with
  its order and hotkey, what it earned and what a contract debt took from it (a whole number from 1 to
  what it earned); one taken whole is in no transfer; and an obligation two receipts list shows the same
  in both: what a debt takes never moves once published;
- with a chain reader: every paid batch's extrinsic, and every announcement's, is in the block the
  receipt names. A receipt whose extrinsic is not where it says is not what the chain did.

It reads only. ``reliquary ledger verify-receipts`` is the command.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field

from reliquary.ledger.payout import BATCH_ANNOUNCED, KIND_TRANSFERS, MODE_EXECUTE, PAID
from reliquary.ledger.receipts import (
    INDEX_KEY,
    PUBLIC_PREFIX,
    RECEIPT_KINDS,
    announced_batches,
    index_announcements,
    paid_hashes,
    receipt_batches,
)

FETCH_TIMEOUT_SECONDS = 30.0
# Where an extrinsic a receipt names is looked for: its block. ``None``: the block could not be read.
BlockReader = Callable[[int], Awaitable[set[str] | None]]


@dataclass
class Verdict:
    receipts: int = 0
    paid_batches: int = 0
    announced_batches: int = 0
    extrinsics_found: int = 0
    problems: list[str] = field(default_factory=list)
    unread: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict:
        return {"ok": self.ok, "receipts": self.receipts, "paid_batches": self.paid_batches,
                "announced_batches": self.announced_batches, "extrinsics_found": self.extrinsics_found,
                "problems": list(self.problems), "unread": list(self.unread)}


def _rao(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def contract_offsets(receipt: Mapping) -> dict[str, tuple[int, int]]:
    """The well-formed contract offsets a receipt lists: obligation id -> (what it earned, what was taken)."""
    listed = receipt.get("contract_offsets")
    found: dict[str, tuple[int, int]] = {}
    for entry in listed if isinstance(listed, list) else []:
        if isinstance(entry, Mapping) and _offset_problem(entry) is None:
            found.setdefault(entry["obligation_id"], (entry["gross_rao"], entry["offset_rao"]))
    return found


def _offset_problem(entry: Mapping) -> str | None:
    for part in ("obligation_id", "task_id", "hotkey"):
        if not isinstance(entry.get(part), str) or not entry[part]:
            return f"names the {part.replace('_', ' ')} {entry.get(part)!r}, not a text"
    gross, taken = _rao(entry.get("gross_rao")), _rao(entry.get("offset_rao"))
    if gross is None or gross <= 0 or taken is None or not 0 < taken <= gross:
        return (f"says it earned {entry.get('gross_rao')!r} rao and {entry.get('offset_rao')!r} were taken: not "
                "whole numbers, with something taken and no more than it earned")
    return None


def _offsets_problems(name: str, receipt: Mapping, batches) -> list[str]:
    """What is wrong with the contract offsets a receipt lists. A receipt older than them lists none."""
    if "contract_offsets" not in receipt:
        return []
    listed = receipt["contract_offsets"]
    if not isinstance(listed, list):
        return [f"{name}: its contract offsets are {listed!r}, not a list"]
    problems: list[str] = []
    seen: set[str] = set()
    whole: set[str] = set()
    for n, entry in enumerate(listed, 1):
        label = f"{name} contract offset {n}"
        if not isinstance(entry, Mapping):
            problems.append(f"{label}: it is {entry!r}, not an object")
            continue
        wrong = _offset_problem(entry)
        if wrong is not None:
            problems.append(f"{label}: it {wrong}")
            continue
        oid = entry["obligation_id"]
        if oid in seen:
            problems.append(f"{label}: obligation {oid} is listed more than once")
        seen.add(oid)
        if entry["offset_rao"] == entry["gross_rao"]:
            whole.add(oid)
    named = {str(oid) for batch in batches for transfer in batch.get("transfers") or []
             if isinstance(transfer, Mapping) for oid in transfer.get("obligation_ids") or []}
    for oid in sorted(whole & named):
        problems.append(f"{name}: obligation {oid} was taken whole by a contract debt, and a transfer of the "
                        "receipt pays it")
    return problems


def check_receipt(receipt: Mapping, entry: Mapping | None = None) -> list[str]:
    """What is wrong with one receipt, read alone and against its index line (none: nothing)."""
    name = (entry or {}).get("key") or receipt.get("pass_day") or "receipt"
    problems: list[str] = []
    if receipt.get("schema") not in RECEIPT_KINDS:
        return [f"{name}: not a payout receipt ({receipt.get('schema')!r})"]
    if receipt.get("mode") != MODE_EXECUTE:
        problems.append(f"{name}: a published receipt is an execution's, not a {receipt.get('mode')!r}")
    batches = receipt_batches(receipt)
    paid = [b for b in batches if b.get("state") in PAID and (b.get("kind") or KIND_TRANSFERS) == KIND_TRANSFERS]
    problems += _offsets_problems(name, receipt, batches)
    for batch in batches:
        label = f"{name} batch {batch.get('batch_id')}"
        if (batch.get("kind") or KIND_TRANSFERS) != KIND_TRANSFERS:
            continue
        for transfer in batch.get("transfers") or []:
            amount = _rao(transfer.get("amount_rao"))
            if not isinstance(transfer.get("coldkey"), str) or not transfer.get("coldkey") or not amount \
                    or amount <= 0:
                problems.append(f"{label}: a transfer without a coldkey or a positive amount: {transfer!r}")
        if batch.get("state") in PAID and not batch.get("extrinsic_hash"):
            problems.append(f"{label}: shown paid with no extrinsic hash")
        announcement = batch.get("announcement")
        if announcement:
            call_hash, block = announcement.get("call_hash"), _rao(announcement.get("announced_block"))
            delay, executable = _rao(announcement.get("delay")), _rao(announcement.get("executable_from_block"))
            if not isinstance(call_hash, str) or not call_hash.startswith("0x"):
                problems.append(f"{label}: an announcement without its call hash")
            if block is not None and delay is not None and executable != block + delay:
                problems.append(f"{label}: executable from {executable}, not announcement {block} + delay {delay}")
            if batch.get("state") in PAID and (block is None or _rao(batch.get("block_number")) is None
                                               or executable is None or batch["block_number"] < executable):
                problems.append(f"{label}: paid at block {batch.get('block_number')}, before its announcement's "
                                f"delay had passed (executable from {executable})")
    totals = receipt.get("paid") or {}
    rao = sum(int(t.get("amount_rao") or 0) for b in paid for t in b.get("transfers") or [])
    count = sum(len(b.get("transfers") or []) for b in paid)
    if _rao(totals.get("rao")) != rao or _rao(totals.get("transfers")) != count:
        problems.append(f"{name}: totals say {totals.get('rao')} rao in {totals.get('transfers')} transfer(s); "
                        f"its paid batches add up to {rao} rao in {count}")
    if entry is not None:
        if entry.get("rao") != totals.get("rao") or entry.get("transfers") != totals.get("transfers"):
            problems.append(f"{name}: the index says {entry.get('rao')} rao in {entry.get('transfers')} "
                            f"transfer(s), the receipt {totals.get('rao')} in {totals.get('transfers')}")
        if sorted(str(h).lower() for h in entry.get("paid_batches") or []) != paid_hashes(receipt):
            problems.append(f"{name}: the index and the receipt list different paid extrinsics")
        # A line written before the index listed announcements has none to compare.
        if "announced_batches" in entry and index_announcements({"receipts": [entry]}) != {
                (a["call_hash"], a["announced_block"]) for a in announced_batches(receipt)}:
            problems.append(f"{name}: the index and the receipt list different announcements")
    return problems


def _extrinsics(receipt: Mapping) -> list[tuple[str, str, int]]:
    """(what, extrinsic hash, block) of every extrinsic a receipt says landed: paid batches, and the
    announcements of batches announced or paid."""
    found: list[tuple[str, str, int]] = []
    for batch in receipt_batches(receipt):
        label = f"batch {batch.get('batch_id')}"
        if batch.get("state") in PAID and batch.get("extrinsic_hash") and _rao(batch.get("block_number")):
            found.append((f"{label} payment", str(batch["extrinsic_hash"]).lower(), batch["block_number"]))
        for extrinsic in (batch.get("announcement") or {}).get("extrinsics") or []:
            if extrinsic.get("stage") == "announce" and extrinsic.get("extrinsic_hash") \
                    and _rao(extrinsic.get("block_number")) and batch.get("state") in (*PAID, BATCH_ANNOUNCED):
                found.append((f"{label} announcement", str(extrinsic["extrinsic_hash"]).lower(),
                              extrinsic["block_number"]))
    return found


async def verify(index: Mapping, receipts: Mapping[str, Mapping], *, blocks: BlockReader | None = None) -> Verdict:
    """Every receipt the index lists, alone, against its line, and (``blocks``) against the chain. An index whose
    receipts are not a list (absent, null, anything else) lists none to verify: that is a problem."""
    verdict = Verdict()
    cache: dict[int, set[str] | None] = {}
    # Obligation id -> (what it earned, what a contract debt took, the first receipt that lists it).
    offsets: dict[str, tuple[int, int, str]] = {}
    lines = index.get("receipts")
    if not isinstance(lines, list):
        listed = "absent" if "receipts" not in index else repr(lines)
        verdict.problems.append(f"the index's receipts are {listed}, not a list: no receipt it names is verified")
        return verdict
    for entry in lines:
        key = str(entry.get("key"))
        receipt = receipts.get(key)
        if receipt is None:
            verdict.problems.append(f"{key}: listed in the index, not published")
            continue
        verdict.receipts += 1
        verdict.problems += check_receipt(receipt, entry)
        for oid, (gross, taken) in sorted(contract_offsets(receipt).items()):
            first = offsets.setdefault(oid, (gross, taken, key))
            if first[:2] != (gross, taken):
                verdict.problems.append(f"{key}: obligation {oid} earned {gross} rao and {taken} were taken by a "
                                        f"contract debt; {first[2]} says {first[0]} and {first[1]}. What a debt "
                                        "takes never moves once published")
        batches = receipt_batches(receipt)
        verdict.paid_batches += sum(1 for b in batches if b.get("state") in PAID)
        verdict.announced_batches += sum(1 for b in batches if b.get("state") == BATCH_ANNOUNCED)
        if blocks is None:
            continue
        for what, extrinsic_hash, block in _extrinsics(receipt):
            if block not in cache:
                cache[block] = await blocks(block)
            if cache[block] is None:
                verdict.unread.append(f"{key} {what}: block {block} could not be read")
            elif extrinsic_hash in cache[block]:
                verdict.extrinsics_found += 1
            else:
                verdict.problems.append(f"{key} {what}: extrinsic {extrinsic_hash} is not in block {block}")
    return verdict


def fetch_json(url: str, *, timeout: float = FETCH_TIMEOUT_SECONDS):
    request = urllib.request.Request(url, headers={"Accept": "application/json",
                                                   "User-Agent": "reliquary-verify-receipts"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - a public https address
        return json.loads(response.read())


def public_url(base_url: str, key: str) -> str:
    """The public address of a bucket key under the receipts' prefix: ``base_url`` serves the bucket's
    root (``…/reliquary/public/payouts/index.json``) or the prefix itself (``…/index.json``)."""
    base = base_url.rstrip("/")
    if base.endswith(PUBLIC_PREFIX.rstrip("/")):
        return f"{base}/{key[len(PUBLIC_PREFIX):]}"
    return f"{base}/{key}"


def read_public(base_url: str, *, fetch=fetch_json) -> tuple[dict, dict[str, dict]]:
    """The public index and every receipt it lists, by key. An index whose receipts are not a list lists none
    (the announcement watch says so)."""
    index = fetch(public_url(base_url, INDEX_KEY))
    receipts = {}
    lines = index.get("receipts")
    for entry in lines if isinstance(lines, list) else []:
        key = str(entry.get("key") or "")
        if key.startswith(PUBLIC_PREFIX) and ".." not in key:
            receipts[key] = fetch(public_url(base_url, key))
    return index, receipts


def chain_blocks(subtensor) -> BlockReader:
    """The extrinsic hashes of a block, read from ``subtensor``'s node (an archive node for old blocks),
    the way the payer finds its own extrinsics (``PayoutChain.find_extrinsic``)."""
    from reliquary.ledger.payout_chain import _hex

    async def read(number: int) -> set[str] | None:
        try:
            block = await subtensor.substrate.get_block(block_number=int(number))
        except Exception:
            return None
        if not block:
            return None
        return {_hex(got) for extrinsic in block.get("extrinsics") or []
                if (got := getattr(extrinsic, "extrinsic_hash", None)) is not None}

    return read


__all__ = ["Verdict", "check_receipt", "chain_blocks", "public_url", "read_public", "verify"]
