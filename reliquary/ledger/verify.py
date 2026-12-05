"""Anyone can check the collector's payouts: the public receipts against themselves, and against the chain.

The payer publishes each executed pass's receipt as public JSON, with an index
(``reliquary.ledger.receipts``). This module reads them back with no credential, from the public
address of that prefix, and checks:

- each index line against its receipt: the same paid total, transfer count, paid extrinsic hashes and
  announcements;
- each receipt against itself: its totals are the sum of the transfers of the batches it shows paid,
  each transfer names a coldkey and a positive amount, and an announced batch names its call hash,
  its block and the block it becomes executable from (the announcement block plus the proxy's delay);
- each contract offset it lists (``contract_offsets``) takes more than zero and at most what the
  obligation earned, and a transfer that names offset obligations pays at least their nets (what they
  earned less what was taken), exactly when it names no other. A transfer does not list each
  obligation's amount, so the net of one paid with obligations that took no offset is bounded, not
  matched;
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
    problems += _offset_problems(name, receipt, batches)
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


def _offset_problems(name: str, receipt: Mapping, batches) -> list[str]:
    """What is wrong with a receipt's contract offsets, and with the transfers that pay offset obligations."""
    problems: list[str] = []
    nets: dict[str, int] = {}
    for row in receipt.get("contract_offsets") or []:
        oid, gross, offset = str(row.get("obligation_id")), _rao(row.get("gross_rao")), _rao(row.get("offset_rao"))
        if gross is None:
            problems.append(f"{name}: the offset on obligation {oid} gives no gross in rao "
                            f"({row.get('gross_rao')!r})")
        elif offset is None or offset <= 0:
            problems.append(f"{name}: the offset on obligation {oid} is not above zero ({row.get('offset_rao')!r})")
        elif offset > gross:
            problems.append(f"{name}: the offset on obligation {oid} ({offset} rao) is above what it earned "
                            f"({gross} rao)")
        else:
            nets[oid] = gross - offset
    for batch in batches:
        if (batch.get("kind") or KIND_TRANSFERS) != KIND_TRANSFERS:
            continue
        for transfer in batch.get("transfers") or []:
            ids = [str(oid) for oid in transfer.get("obligation_ids") or []]
            offset_ids = [oid for oid in ids if oid in nets]
            amount = _rao(transfer.get("amount_rao"))
            if not offset_ids or amount is None:
                continue
            label = f"{name} batch {batch.get('batch_id')}: a transfer of {amount} rao"
            if any(nets[oid] == 0 for oid in offset_ids):
                problems.append(f"{label} pays an obligation its offset took whole")
            owed, others = sum(nets[oid] for oid in offset_ids), len(ids) - len(offset_ids)
            # Each other obligation is at least one rao.
            if amount < owed + others or (not others and amount != owed):
                problems.append(f"{label} pays offset obligations not at what it earned less what was taken "
                                f"({owed} rao{f' and {others} other obligation(s)' if others else ''})")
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
    """Every receipt the index lists, alone, against its line, and (``blocks``) against the chain."""
    verdict = Verdict()
    cache: dict[int, set[str] | None] = {}
    for entry in index.get("receipts") or []:
        key = str(entry.get("key"))
        receipt = receipts.get(key)
        if receipt is None:
            verdict.problems.append(f"{key}: listed in the index, not published")
            continue
        verdict.receipts += 1
        verdict.problems += check_receipt(receipt, entry)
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
    """The public index and every receipt it lists, by key."""
    index = fetch(public_url(base_url, INDEX_KEY))
    receipts = {}
    for entry in index.get("receipts") or []:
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
