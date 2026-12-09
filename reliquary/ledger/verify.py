"""Anyone can check the collector's payouts: the public receipts against themselves, and against the chain.

The payer publishes each executed pass's receipt as public JSON, with an index
(``reliquary.ledger.receipts``). This module reads them back with no credential, from the public
address of that prefix, and checks:

- the index's form, as the publisher and the pass read it (``receipts.index_problem``): its schema, its
  lines, each an object naming one receipt under the prefix, once. A line that is not an object names no
  receipt: it is a problem, never passed over;
- each index line against its receipt: the same paid total, transfer count, paid extrinsic hashes and
  announcements;
- each receipt against itself: its totals are the sum of the transfers of the batches it shows paid,
  each transfer names a coldkey and a positive amount, and an announced batch names its call hash,
  its block and the block it becomes executable from (the announcement block plus the proxy's delay);
- the contract offsets each receipt lists (``contract_offsets``): each names one obligation once, with
  its order and hotkey, what it earned and what a contract debt took from it (a whole number from 1 to
  what it earned); one taken whole is in no transfer; and an obligation two receipts list shows the same
  in both: what a debt takes never moves once published;
- each inclusion a receipt claims names its extrinsic's hash and a block from 1: a paid batch's, the
  announcement a batch shows announced at its stage ``announce`` (in the block its announcement names,
  ``announced_block``), the removal a batch shows withdrawn or suspended at its stage ``withdraw``, and each
  entry of an announcement's ``extrinsics`` said to have landed. An entry that did not land may name no
  block; one that does not read is a problem, and is not looked for;
- with a chain reader: every paid batch's extrinsic, every announcement's, every removal a batch shown
  removed holds, and every other extrinsic an announcement's ``extrinsics`` say landed, whatever the batch's
  state, is in the block the receipt names. A receipt holds an
  announcement's extrinsic in one of two forms: the batch's own, in the receipt of the pass that announced
  it (stage ``announce``), and its announcement's ``extrinsics`` in the receipts after. Both are read, and
  each extrinsic is counted once. A receipt whose extrinsic is not where it says is not what the chain did.
  A block that cannot be read leaves the verification incomplete (``unread``), apart from what contradicts
  the receipts (``problems``).

It reads only. ``reliquary ledger verify-receipts`` is the command.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field

from reliquary.ledger.payout import (
    BATCH_ANNOUNCED,
    BATCH_FINALIZED,
    BATCH_SUSPENDED,
    BATCH_WITHDRAWN,
    KIND_BURN,
    KIND_BURN_TRANSFER,
    KIND_TRANSFERS,
    MODE_EXECUTE,
    PAID,
    STAGE_ANNOUNCE,
    STAGE_EXECUTE,
    STAGE_WITHDRAW,
    burned_rao,
)
from reliquary.ledger.payout_chain import hash_hex
from reliquary.ledger.receipts import (
    INDEX_KEY,
    PUBLIC_PREFIX,
    RECEIPT_KINDS,
    announced_batches,
    index_announcements,
    index_problem,
    paid_hashes,
    receipt_batches,
    sound_index,
)

FETCH_TIMEOUT_SECONDS = 30.0
# Where an extrinsic a receipt names is looked for: its block. ``None``: the block could not be read.
BlockReader = Callable[[int], Awaitable[set[str] | None]]
# The outcome of an extrinsic a receipt says was included in a block.
LANDED = "landed"
# What an extrinsic of an announcement's history is, by its stage.
STAGE_NAMES = {STAGE_ANNOUNCE: "announcement", STAGE_EXECUTE: "execution", STAGE_WITHDRAW: "removal"}
# The states of a batch whose own extrinsic, at stage ``withdraw``, is the removal of its announcement, landed.
REMOVED = (BATCH_WITHDRAWN, BATCH_SUSPENDED)


class NotAnObject(ValueError):
    """The index at its address, or one of its lines, is not an object: the receipts are not read as it lists
    them. ``document``: the index."""

    def __init__(self, url: str, document, line: int | None = None):
        what = (f"the index at {url}" if line is None
                else f"line {line} of the index at {url}")
        found = document if line is None else document["receipts"][line]
        super().__init__(f"{what} is not an object ({type(found).__name__}): "
                         + ("it lists no receipt" if line is None else "the receipts are not read as it lists them"))
        self.document, self.line = document, line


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
        """Nothing read contradicts the receipts."""
        return not self.problems

    @property
    def complete(self) -> bool:
        """Every block the receipts name was read."""
        return not self.unread

    def to_dict(self) -> dict:
        return {"ok": self.ok, "complete": self.complete, "receipts": self.receipts, "paid_batches": self.paid_batches,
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


def _block(value) -> int | None:
    """A block a receipt names: a whole number from 1, or None."""
    return value if _rao(value) is not None and value >= 1 else None


def _history_problems(announcement: Mapping) -> list[str]:
    """What does not read in an announcement's extrinsics: a list of objects, each with its stage, and its hash
    and its block when it names them. One said to have landed names both; one that did not land may name no
    block."""
    history = announcement.get("extrinsics")
    if history is None:
        return []
    if not isinstance(history, list):
        return [f"its announcement's extrinsics are not a list: {history!r}"]
    return [problem for problem in (_entry_problem(position, extrinsic) for position, extrinsic in enumerate(history))
            if problem is not None]


def _entry_problem(position: int, extrinsic) -> str | None:
    """What does not read in one entry of an announcement's extrinsics; None when it reads. Only an entry that
    reads is looked for in a block."""
    if not isinstance(extrinsic, Mapping):
        return f"its announcement's extrinsic {position} is not an object: {extrinsic!r}"
    digest, block = extrinsic.get("extrinsic_hash"), extrinsic.get("block_number")
    if not isinstance(extrinsic.get("stage"), str) or digest is not None and not (isinstance(digest, str) and digest) \
            or block is not None and (_rao(block) is None or block < 1):
        return f"its announcement's extrinsic {position} does not read: {extrinsic!r}"
    if extrinsic.get("outcome") == LANDED and (digest is None or block is None):
        return (f"its announcement's extrinsic {position} is said to have landed without its hash and its block: "
                f"{extrinsic!r}")
    return None


def _burn_credit(batch: Mapping) -> tuple[str, int, str, int] | None:
    credit = batch.get("burn_credit")
    if not isinstance(credit, Mapping) or batch.get("kind") != KIND_BURN or batch.get("state") != BATCH_FINALIZED:
        return None
    digest, block = hash_hex(credit.get("transfer_hash")), _block(credit.get("transfer_block"))
    account, amount = credit.get("account"), _rao(credit.get("credited_rao"))
    burn_hash, burn_block = hash_hex(batch.get("extrinsic_hash")), _block(batch.get("block_number"))
    nonce, burned = _rao(batch.get("nonce")), burned_rao(batch)
    if (digest is None or block is None or burn_hash is None or burn_hash == digest or burn_block is None
            or burn_block <= block or not isinstance(account, str) or not account or not amount or amount < 1
            or nonce is None or nonce < 0 or burned <= 0 or _rao(batch.get("burn_rao")) != burned
            or abs(burned - amount) > 1):
        return None
    return digest, block, account, amount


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
        kind = batch.get("kind") or KIND_TRANSFERS
        if "burn_credit" in batch and _burn_credit(batch) is None:
            problems.append(f"{label}: its linked burn and transfer do not reconcile")
        if kind not in (KIND_TRANSFERS, KIND_BURN_TRANSFER):
            continue
        if kind == KIND_BURN_TRANSFER and (len(batch.get("transfers") or []) != 1 or any(
                isinstance(t, Mapping) and t.get("obligation_ids") for t in batch.get("transfers") or [])):
            problems.append(f"{label}: a move to the burn account is one transfer that names no obligation, not "
                            f"{batch.get('transfers')!r}")
        for transfer in batch.get("transfers") or []:
            amount = _rao(transfer.get("amount_rao"))
            if not isinstance(transfer.get("coldkey"), str) or not transfer.get("coldkey") or not amount \
                    or amount <= 0:
                problems.append(f"{label}: a transfer without a coldkey or a positive amount: {transfer!r}")
        digest = batch.get("extrinsic_hash")
        if batch.get("state") in PAID and not (isinstance(digest, str) and digest):
            problems.append(f"{label}: shown paid with no extrinsic hash")
        if batch.get("state") in PAID and _block(batch.get("block_number")) is None:
            problems.append(f"{label}: shown paid with no block it landed in ({batch.get('block_number')!r})")
        if batch.get("state") in REMOVED and batch.get("stage") == STAGE_WITHDRAW:
            # The batch's own extrinsic is the removal of its announcement, landed.
            if not (isinstance(digest, str) and digest):
                problems.append(f"{label}: shown removed with no extrinsic hash")
            if _block(batch.get("block_number")) is None:
                problems.append(f"{label}: shown removed with no block its removal landed in "
                                f"({batch.get('block_number')!r})")
        announcement = batch.get("announcement")
        if announcement is not None and not isinstance(announcement, Mapping):
            problems.append(f"{label}: an announcement that is not an object: {announcement!r}")
            announcement = None
        if batch.get("state") == BATCH_ANNOUNCED and batch.get("stage") == STAGE_ANNOUNCE:
            # The batch's own extrinsic is its announcement: it landed in the block its announcement names.
            landed_in = _block((announcement or {}).get("announced_block"))
            if not (isinstance(digest, str) and digest):
                problems.append(f"{label}: shown announced with no extrinsic hash")
            if landed_in is None:
                problems.append(f"{label}: shown announced with no block its announcement landed in")
            elif batch.get("block_number") is not None and batch.get("block_number") != landed_in:
                problems.append(f"{label}: its announcement landed in block {landed_in}, and the batch names block "
                                f"{batch.get('block_number')!r}")
        if announcement:
            problems += [f"{label}: {problem}" for problem in _history_problems(announcement)]
            call_hash, block = announcement.get("call_hash"), _rao(announcement.get("announced_block"))
            delay, executable = _rao(announcement.get("delay")), _rao(announcement.get("executable_from_block"))
            if not isinstance(call_hash, str) or not call_hash.startswith("0x"):
                problems.append(f"{label}: an announcement without its call hash")
            if block is not None and delay is not None and executable != block + delay:
                problems.append(f"{label}: executable from {executable}, not announcement {block} + delay {delay}")
            # A batch settled on an execution read on the chain names the announcements of its call that execution
            # consumed (an older copy's included): its payment is judged by them, not by the journal's own.
            consumed = announcement.get("consumed_blocks")
            if consumed is not None:
                blocks = consumed if isinstance(consumed, list) and consumed and all(
                    _rao(b) is not None and b >= 1 for b in consumed) else None
                paid_at = _rao(batch.get("block_number"))
                if blocks is None:
                    problems.append(f"{label}: the blocks of the announcements its execution consumed read "
                                    f"{consumed!r}, not a list of one block or more")
                elif batch.get("state") not in PAID:
                    problems.append(f"{label}: it names the announcements an execution consumed, and is not shown "
                                    "paid")
                elif delay is None or paid_at is None or paid_at < max(blocks) + delay:
                    problems.append(f"{label}: paid at block {batch.get('block_number')}, before the delay of the "
                                    f"announcement(s) it consumed had passed (block(s) "
                                    f"{', '.join(map(str, sorted(blocks)))}, delay {delay})")
            elif batch.get("state") in PAID and (block is None or _rao(batch.get("block_number")) is None
                                                 or executable is None or batch["block_number"] < executable):
                problems.append(f"{label}: paid at block {batch.get('block_number')}, before its announcement's "
                                f"delay had passed (executable from {executable})")
    # What moved to the burn account is not paid to a miner: it is totalled apart, when the receipt has any.
    moved = [b for b in batches if b.get("state") in PAID and b.get("kind") == KIND_BURN_TRANSFER]
    said = receipt.get("moved_to_burn")
    if moved or said is not None:
        moved_rao = sum(int(t.get("amount_rao") or 0) for b in moved for t in b.get("transfers") or [])
        if not isinstance(said, Mapping) or _rao(said.get("rao")) != moved_rao \
                or _rao(said.get("batches")) != len(moved):
            problems.append(f"{name}: its total moved to the burn account says {said!r}; its batches add up to "
                            f"{moved_rao} rao in {len(moved)}")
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
    """(what, extrinsic hash, block) of every extrinsic a receipt says landed, each once: paid batches; the
    removal a batch shown removed holds at stage ``withdraw`` (``REMOVED``); announcements in either form a
    receipt holds one (the batch's own extrinsic, for a batch its pass announced, stage ``announce``, in the
    block its announcement names; and its announcement's extrinsics); and every other extrinsic of those said
    to have landed, whatever the batch's state. What does not read is said by ``check_receipt``, and not looked
    for."""
    found: dict[tuple[str, int], str] = {}

    def add(what: str, digest, block) -> None:
        if isinstance(digest, str) and digest and _block(block) is not None:
            found.setdefault((digest.lower(), block), what)

    for batch in receipt_batches(receipt):
        label, state = f"batch {batch.get('batch_id')}", batch.get("state")
        announcement = batch.get("announcement")
        announcement = announcement if isinstance(announcement, Mapping) else {}
        if state in PAID:
            add(f"{label} payment", batch.get("extrinsic_hash"), batch.get("block_number"))
            if (credit := _burn_credit(batch)) is not None:
                add(f"{label} burn credit", *credit[:2])
        elif state == BATCH_ANNOUNCED and batch.get("stage") == STAGE_ANNOUNCE:
            add(f"{label} announcement", batch.get("extrinsic_hash"), announcement.get("announced_block"))
        elif state in REMOVED and batch.get("stage") == STAGE_WITHDRAW:
            add(f"{label} removal", batch.get("extrinsic_hash"), batch.get("block_number"))
        history = announcement.get("extrinsics")
        if not isinstance(history, list):
            continue
        for position, extrinsic in enumerate(history):
            if _entry_problem(position, extrinsic) is None and (extrinsic.get("stage") == STAGE_ANNOUNCE
                                                                or extrinsic.get("outcome") == LANDED):
                stage = extrinsic.get("stage")
                add(f"{label} {STAGE_NAMES.get(stage, stage)}", extrinsic.get("extrinsic_hash"),
                    extrinsic.get("block_number"))
    return [(what, digest, block) for (digest, block), what in found.items()]


async def verify(index: Mapping, receipts: Mapping[str, Mapping], *, blocks: BlockReader | None = None,
                 burn_check: Callable[[Mapping, Mapping], Awaitable[str | None]] | None = None) -> Verdict:
    """Every receipt the index lists, alone, against its line, and (``blocks``) against the chain. An index that
    is not an object, or whose receipts are not a list (absent, null, anything else), lists none to verify:
    that is a problem. One that does not read as the index of published receipts (``receipts.index_problem``)
    is a problem, and the receipts its lines name are verified all the same; a line that is not an object
    names none, and is a problem of its own. ``extrinsics_found`` counts each extrinsic once, however many
    receipts name it."""
    verdict = Verdict()
    cache: dict[int, set[str] | None] = {}
    # Obligation id -> (what it earned, what a contract debt took, the first receipt that lists it).
    offsets: dict[str, tuple[int, int, str]] = {}
    moves: dict[tuple[str, int], set[tuple[str, int]]] = {}
    linked: dict[tuple[str, int], tuple[str, int]] = {}
    burned: dict[tuple[str, int], tuple[str, int]] = {}
    credits: list[tuple[str, tuple[str, int, str, int]]] = []
    found: set[tuple[str, int]] = set()
    if not isinstance(index, Mapping):
        verdict.problems.append(f"the index is not an object ({type(index).__name__}): no receipt it names is "
                                "verified")
        return verdict
    lines = index.get("receipts")
    if not isinstance(lines, list):
        listed = "absent" if "receipts" not in index else repr(lines)
        verdict.problems.append(f"the index's receipts are {listed}, not a list: no receipt it names is verified")
        return verdict
    problem = index_problem(index)
    if problem is not None:
        verdict.problems.append(f"the index does not read as the index of published receipts: {problem}")
    for position, entry in enumerate(lines):
        if not isinstance(entry, Mapping):
            verdict.problems.append(f"index line {position} is not an object ({entry!r}): it names no receipt, "
                                    "and nothing is verified for it")
            continue
        key = str(entry.get("key"))
        receipt = receipts.get(key)
        if receipt is None:
            verdict.problems.append(f"{key}: listed in the index, not published")
            continue
        if not isinstance(receipt, Mapping):
            verdict.problems.append(f"{key}: the published receipt is not an object ({type(receipt).__name__})")
            continue
        verdict.receipts += 1
        try:
            verdict.problems += check_receipt(receipt, entry)
            batches = receipt_batches(receipt)
            extrinsics = _extrinsics(receipt)
        except (AttributeError, TypeError, ValueError) as exc:
            verdict.problems.append(f"{key}: does not read as a receipt ({type(exc).__name__}: {exc})")
            continue
        for oid, (gross, taken) in sorted(contract_offsets(receipt).items()):
            first = offsets.setdefault(oid, (gross, taken, key))
            if first[:2] != (gross, taken):
                verdict.problems.append(f"{key}: obligation {oid} earned {gross} rao and {taken} were taken by a "
                                        f"contract debt; {first[2]} says {first[0]} and {first[1]}. What a debt "
                                        "takes never moves once published")
        verdict.paid_batches += sum(1 for b in batches if b.get("state") in PAID)
        verdict.announced_batches += sum(1 for b in batches if b.get("state") == BATCH_ANNOUNCED)
        for batch in batches:
            if batch.get("kind") == KIND_BURN_TRANSFER and batch.get("state") == BATCH_FINALIZED:
                digest, block = hash_hex(batch.get("extrinsic_hash")), _block(batch.get("block_number"))
                transfers = batch.get("transfers") or []
                if digest is not None and block is not None and len(transfers) == 1:
                    transfer = transfers[0]
                    coldkey, amount = transfer.get("coldkey"), _rao(transfer.get("amount_rao"))
                    if isinstance(coldkey, str) and amount is not None:
                        moves.setdefault((digest, block), set()).add((coldkey, amount))
            if (credit := _burn_credit(batch)) is not None:
                burn = (hash_hex(batch["extrinsic_hash"]), batch["block_number"])
                first = linked.setdefault(credit[:2], burn)
                if first != burn:
                    verdict.problems.append(f"{key}: more than one burn claims the same transfer credit")
                if burned.setdefault(burn, credit[:2]) != credit[:2]:
                    verdict.problems.append(f"{key}: one burn is linked to more than one transfer credit")
                credits.append((key, credit))
                if burn_check is not None:
                    try:
                        mismatch = await burn_check(receipt, batch)
                    except (KeyError, TypeError, ValueError):
                        verdict.problems.append(f"{key}: the linked burn account or subnet data is malformed")
                    except Exception as exc:  # noqa: BLE001 - a read error leaves the verification incomplete
                        verdict.unread.append(f"{key}: the linked burn could not be read ({type(exc).__name__})")
                    else:
                        if mismatch is not None:
                            verdict.problems.append(f"{key}: {mismatch}")
        if blocks is None:
            continue
        for what, extrinsic_hash, block in extrinsics:
            if block not in cache:
                cache[block] = await blocks(block)
            if cache[block] is None:
                verdict.unread.append(f"{key} {what}: block {block} could not be read")
            elif extrinsic_hash in cache[block]:
                found.add((extrinsic_hash, block))
            else:
                verdict.problems.append(f"{key} {what}: extrinsic {extrinsic_hash} is not in block {block}")
    for key, (digest, block, account, amount) in credits:
        sources = moves.get((digest, block), set())
        if len(sources) != 1 or not any(coldkey == account and abs(moved - amount) <= 1
                                       for coldkey, moved in sources):
            verdict.problems.append(f"{key}: its burn credit has no matching published surplus transfer")
    verdict.extrinsics_found = len(found)
    return verdict


def fetch_bytes(url: str, *, timeout: float = FETCH_TIMEOUT_SECONDS) -> bytes:
    request = urllib.request.Request(url, headers={"Accept": "application/json",
                                                   "User-Agent": "reliquary-verify-receipts"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - a public https address
        return response.read()


def fetch_json(url: str, *, timeout: float = FETCH_TIMEOUT_SECONDS):
    return json.loads(fetch_bytes(url, timeout=timeout))


def fetch_index(url: str, *, timeout: float = FETCH_TIMEOUT_SECONDS) -> dict:
    """The index at ``url``, read as the publisher and the pass read it (``receipts.sound_index``): bytes that
    are not JSON, JSON that is not read here, or a document that does not read as the index of published
    receipts (its schema, its lines, each an object naming one receipt once) raise ``receipts.NotAnIndex``."""
    return sound_index(fetch_bytes(url, timeout=timeout))


def public_url(base_url: str, key: str) -> str:
    """The public address of a bucket key under the receipts' prefix: ``base_url`` serves the bucket's
    root (``…/reliquary/public/payouts/index.json``) or the prefix itself (``…/index.json``)."""
    base = base_url.rstrip("/")
    if base.endswith(PUBLIC_PREFIX.rstrip("/")):
        return f"{base}/{key[len(PUBLIC_PREFIX):]}"
    return f"{base}/{key}"


def read_public(base_url: str, *, fetch=fetch_json, index_with=None) -> tuple[dict, dict[str, dict]]:
    """The public index and every receipt it lists, by key, each read once. ``index_with``: how the index is
    read (``fetch_index``, for ``verify-receipts``: ``receipts.NotAnIndex`` when it does not read as one);
    ``fetch`` otherwise, as the watch reads it, and then ``NotAnObject`` when the index, or one of its lines,
    is not an object: nothing is read as it lists. An index whose receipts are not a list lists none; a line
    whose key is not under the prefix names none."""
    url = public_url(base_url, INDEX_KEY)
    index = (index_with or fetch)(url)
    if not isinstance(index, Mapping):
        raise NotAnObject(url, index)
    receipts = {}
    lines = index.get("receipts")
    for position, entry in enumerate(lines if isinstance(lines, list) else []):
        if not isinstance(entry, Mapping):
            raise NotAnObject(url, index, position)
    for entry in lines if isinstance(lines, list) else []:
        key = entry.get("key")
        if isinstance(key, str) and key.startswith(PUBLIC_PREFIX) and ".." not in key and key not in receipts:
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


__all__ = ["NotAnObject", "Verdict", "check_receipt", "chain_blocks", "fetch_bytes", "fetch_index", "fetch_json",
           "public_url", "read_public", "verify"]
