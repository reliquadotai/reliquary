"""Publishing receipts: each executed pass's receipt as public JSON in the bucket.

A receipt is written once, under
``reliquary/public/payouts/<kind>/<pass day>/<file name>``, and never
changed: the same key with other content is refused. ``index.json`` beside
them lists every published receipt, newest first, for a page to read without
listing the bucket. It is written with a compare-and-swap, so two
publishers cannot erase each other's entries.

Only receipts of executed passes that list a batch are published: a dry run
pays nothing, and an execution stopped before sending anything (at the
owner's confirmation, say) has nothing on chain to show. ``publish`` is a dry
run by default too: it says what it would write, and writes only with
``execute=True``. The bucket's public access (a public domain on that prefix)
is configured outside this code.

The index also lists every paid batch's extrinsic hash: a payer journal that
does not hold one of them is not the journal that paid it
(``published_batches``, read before a journal is initialised or re-aligned,
and before every pass: a pass stops while an executed receipt that paid is not
listed).

And it lists every announcement a receipt shows on the chain, by its call's
hash and the block it landed in, with its proof (``listed_block``): a
finalized block the publisher read once the receipt and this line were both
in the bucket. A pass executes an announced batch only when the index shows
its announcement with a proof less than ``PUBLICATION_GRACE_BLOCKS`` after it
landed (``published_announcements``, read before every pass): what the batch
pays could then be read by anyone for nearly all the time it stood. A line is
first written with no proof; the proof is written by a second
compare-and-swap, after the receipt and the line were read back
(``publish``). With no proof, or a late one, the announcement is never
executed. A proof once recorded is never replaced.

So a receipt is never published late for an announcement that still stands
(``publish``). A receipt shows the transfers of every announced batch it
lists, and of every announcement its pass found standing: whoever reads them
can compose the call and execute it once it is past its delay. Before it
writes a receipt that shows any announced call, the publisher reads the chain
at its finalized head, for that receipt, then. While the payer holds, for the
collector, an announcement of one of those calls that no index line lists and
that landed ``PUBLICATION_GRACE_BLOCKS`` blocks ago or more, the receipt is
held, as it is when the chain cannot be read: its transfers stay on this
machine until that announcement has left the chain. ``listed_block`` is the
publisher's own word. The independent check is the announcement watch, which
alerts on an announcement no published receipt names once the same blocks
have passed.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path

from reliquary.ledger.payout import MODE_EXECUTE, PAID, PAYOUT_RECEIPT_SCHEMA, PUBLICATION_GRACE_BLOCKS
from reliquary.ledger.surplus import SURPLUS_RECEIPT_SCHEMA

PUBLIC_PREFIX = "reliquary/public/payouts/"
INDEX_KEY = f"{PUBLIC_PREFIX}index.json"
INDEX_SCHEMA = "reliquary/payout-receipt-index/v1"
# A receipt's schema, and the folder its kind is published under.
RECEIPT_KINDS = {PAYOUT_RECEIPT_SCHEMA: "transfers", SURPLUS_RECEIPT_SCHEMA: "burns"}
INDEX_ATTEMPTS = 5

_ABSENT = {"NoSuchKey", "404", "NotFound"}
_CONFLICT = {"PreconditionFailed", "412", "ConditionalRequestConflict"}


class ReceiptError(RuntimeError):
    """A receipt cannot be published as it is."""


def receipt_key(receipt: Mapping, name: str) -> str:
    kind = RECEIPT_KINDS.get(receipt.get("schema"))
    if kind is None:
        raise ReceiptError(f"not a receipt this publisher knows: {receipt.get('schema')!r}")
    day = str(receipt["pass_day"])
    if not (len(day) == 10 and day[4] == "-" and day[7] == "-" and day.replace("-", "").isdigit()):
        raise ReceiptError(f"a receipt's pass day is not a date: {day!r}")
    if "/" in name or ".." in name or not name.endswith(".json"):
        raise ReceiptError(f"not a receipt file name: {name!r}")
    return f"{PUBLIC_PREFIX}{kind}/{day}/{name}"


def receipt_batches(receipt: Mapping) -> list[Mapping]:
    """Every batch a receipt lists, each once."""
    listed: dict[str, Mapping] = {}
    for name in ("unreported", "recovered", "batches"):
        for batch in receipt.get(name) or []:
            listed.setdefault(str(batch.get("batch_id")), batch)
    return list(listed.values())


def paid_hashes(receipt: Mapping) -> list[str]:
    """The extrinsic hashes of the batches a receipt shows paid."""
    return sorted(str(b["extrinsic_hash"]).lower() for b in receipt_batches(receipt)
                  if b.get("state") in PAID and b.get("extrinsic_hash"))


def announced_batches(receipt: Mapping) -> list[dict]:
    """The announcements a receipt shows on the chain, each once: the hash of
    the call of every batch it lists with the block its announcement landed
    in."""
    found: set[tuple[str, int]] = set()
    for batch in receipt_batches(receipt):
        announcement = batch.get("announcement") or {}
        call_hash, block = announcement.get("call_hash"), announcement.get("announced_block")
        if isinstance(call_hash, str) and call_hash and type(block) is int:
            found.add((call_hash.lower(), block))
    return [{"call_hash": call_hash, "announced_block": block} for call_hash, block in sorted(found)]


def shown_calls(receipt: Mapping) -> set[str]:
    """The hash of every announced call whose transfers a receipt shows: the
    batches it lists, and the announcements its pass found standing
    (``announced``). Whoever reads the receipt can compose those calls."""
    found: set[str] = set()
    for batch in (*receipt_batches(receipt), *(receipt.get("announced") or [])):
        call_hash = (batch.get("announcement") or {}).get("call_hash") if isinstance(batch, Mapping) else None
        if isinstance(call_hash, str) and call_hash:
            found.add(call_hash.lower())
    return found


def index_entry(receipt: Mapping, key: str, *, listed_block: int | None = None) -> dict:
    """A receipt's line in the index: what it paid and burned (every receipt
    totals both kinds of batch it lists), the hashes of its batches that
    landed, and the announcements it shows on the chain. ``listed_block``:
    each announcement's proof, a finalized block read once the receipt and
    this line were in the bucket (``publish`` writes the line without, then
    the proof); None: no proof."""
    paid, burned = receipt.get("paid") or {}, receipt.get("burned") or {}
    return {"key": key, "schema": receipt.get("schema"), "kind": RECEIPT_KINDS.get(receipt.get("schema")),
            "pass_day": receipt.get("pass_day"), "as_of": receipt.get("as_of"), "rao": paid.get("rao"),
            "transfers": paid.get("transfers"), "burned_rao": burned.get("rao"), "stopped": receipt.get("stopped"),
            "paid_batches": paid_hashes(receipt),
            "announced_batches": [{**announced, "listed_block": listed_block}
                                  for announced in announced_batches(receipt)]}


def local_paid_hashes(directory: str | Path) -> set[str]:
    """The paid batches' hashes in the executed receipts of a directory."""
    found: set[str] = set()
    folder = Path(directory)
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        try:
            receipt = json.loads(path.read_bytes())
        except ValueError:
            continue
        if isinstance(receipt, Mapping) and receipt.get("schema") in RECEIPT_KINDS \
                and receipt.get("mode") == MODE_EXECUTE:
            found.update(paid_hashes(receipt))
    return found


def index_problem(index: object) -> str | None:
    """Why a document does not read as the index of published receipts; None: it does. An index is an
    object with this publisher's schema and a list of lines, each an object that names its receipt once,
    under the public prefix, with what a publication reads of it in the form ``merge_index`` and the
    readers here take: a key with no ``..`` in it; a time that is a finite number ``merge_index`` can sort
    by (JSON as Python reads it also holds NaN, the infinities, and whole numbers no float holds); what it
    paid (``rao``, ``transfers``) as whole numbers, zero or more, never a boolean; batches that are lists,
    the paid ones each the hash of an extrinsic, a string that is not empty; and the announcements it lists
    as a pass writes them (``announcements_problem``, the rule the watch and ``listed_in_time`` read by:
    each one well formed and listed once, never with a proof read before the block it landed in, and a list
    whenever the line has them, never null). Otherwise what a line leaves out, or holds as null, counts for
    nothing. One with no schema must list nothing: what ``read_index`` returns when the bucket holds no index
    yet."""
    if not isinstance(index, Mapping):
        return f"it is not a JSON object ({type(index).__name__})"
    lines = index.get("receipts")
    if not isinstance(lines, list):
        return f"its receipts are not a list ({type(lines).__name__})"
    if index.get("schema") != INDEX_SCHEMA and ("schema" in index or lines):
        return f"its schema is {index.get('schema')!r}, not {INDEX_SCHEMA!r}"
    seen: set[str] = set()
    for number, line in enumerate(lines):
        key = line.get("key") if isinstance(line, Mapping) else None
        if not isinstance(key, str) or not key.startswith(PUBLIC_PREFIX) or key == INDEX_KEY:
            return f"its line {number} names no receipt under {PUBLIC_PREFIX} ({key!r})"
        if ".." in key:
            return f"the key of its line {number} holds '..' ({key!r})"
        if key in seen:
            return f"it lists {key} twice"
        seen.add(key)
        as_of = line.get("as_of")
        if as_of is not None:
            if isinstance(as_of, bool) or not isinstance(as_of, (int, float)):
                return f"the time of {key} is not a number ({as_of!r})"
            try:
                finite = math.isfinite(float(as_of))
            except OverflowError:
                return f"the time of {key} is a whole number too large to be a time"
            if not finite:
                return f"the time of {key} is not a finite number ({as_of!r})"
        for name in ("rao", "transfers"):
            amount = line.get(name)
            if amount is not None and (type(amount) is not int or amount < 0):
                return f"the {name} of {key} is not a whole number, zero or more ({amount!r})"
        for name in ("paid_batches", "announced_batches"):
            if line.get(name) is not None and not isinstance(line[name], list):
                return f"the {name} of {key} are not a list ({type(line[name]).__name__})"
        for paid in line.get("paid_batches") or []:
            if not isinstance(paid, str) or not paid.strip():
                return f"the paid_batches of {key} hold what is not the hash of an extrinsic ({paid!r})"
        announcements = announcements_problem(line)
        if announcements is not None:
            return f"{key} {announcements}"
    return None


class NotAnIndex(ReceiptError):
    """The bucket's index does not read as the index of published receipts. ``problem``: why, as
    ``index_problem`` says it."""

    def __init__(self, problem: str):
        super().__init__(f"{INDEX_KEY} does not read as the index of published receipts: {problem}")
        self.problem = problem


def sound_index(body: bytes) -> dict:
    """What the bytes of the bucket's index hold, when they read as the index of published receipts
    (``index_problem``); ``NotAnIndex`` when they are not JSON, are JSON Python does not read, or do not.
    Every read of the index goes through here, a publication's own included: what does not read as the
    index proves nothing, no batch paid, no transfer made, no announcement listed, and nothing is merged
    into it."""
    try:
        index = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        problem = "it is not JSON"
    except (ValueError, RecursionError):
        problem = "it is JSON that is not read here: a whole number too long, or values nested too deep"
    else:
        problem = index_problem(index)
    if problem is not None:
        raise NotAnIndex(problem)
    return index


async def read_index(*, bucket: str | None = None, **client_kwargs) -> dict:
    """The bucket's index of published receipts (no receipt when there is no
    index yet). Read-only. ``NotAnIndex`` when the object there does not read
    as the index (``sound_index``): its readers below, and their callers,
    take nothing from it."""
    from botocore.exceptions import ClientError

    from reliquary.infrastructure import storage

    bucket = bucket or client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")
    async with storage.get_s3_client(**client_kwargs) as client:
        try:
            response = await client.get_object(Bucket=bucket, Key=INDEX_KEY)
            body = await response["Body"].read()
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code", "") not in _ABSENT:
                raise
            return {"receipts": []}
    return sound_index(body)


async def published_batches(*, bucket: str | None = None, **client_kwargs) -> set[str]:
    """Every paid batch's extrinsic hash the bucket's index lists (none when
    there is no index yet). Read-only."""
    index = await read_index(bucket=bucket, **client_kwargs)
    return {str(h).lower() for entry in index.get("receipts", []) for h in entry.get("paid_batches") or []}


def index_announcements(index: Mapping) -> set[tuple[str, int]]:
    """Every announcement an index lists: (call hash, the block it landed in)."""
    found: set[tuple[str, int]] = set()
    for entry in index.get("receipts", []):
        for listed in entry.get("announced_batches") or []:
            if isinstance(listed, Mapping) and isinstance(listed.get("call_hash"), str) \
                    and type(listed.get("announced_block")) is int:
                found.add((listed["call_hash"].lower(), listed["announced_block"]))
    return found


def proven(listed: Mapping) -> bool:
    """Whether an index line's announcement holds a proof: a finalized block,
    not before the announcement's own, read once its receipt and its line
    were in the bucket. In time or late, it is never replaced."""
    block, at = listed.get("announced_block"), listed.get("listed_block")
    return type(block) is int and type(at) is int and at >= block


def unproven(index: Mapping, key: str) -> list[dict]:
    """The announcements the line ``key`` of an index lists with no proof."""
    return [dict(listed) for entry in index.get("receipts", []) if entry.get("key") == key
            for listed in entry.get("announced_batches") or []
            if isinstance(listed, Mapping) and isinstance(listed.get("call_hash"), str)
            and type(listed.get("announced_block")) is int and not proven(listed)]


def prove_index(index: Mapping, heads: Mapping[tuple[str, str, int], int]) -> tuple[dict, list[dict]]:
    """``index`` with the finalized block ``heads`` gives for an announcement
    (its line's key, its call's hash, its block) written as that
    announcement's proof, where the line lists it with none; and what was
    written, as ``{"key", "call_hash", "announced_block", "listed_block"}``.
    A proof already there is kept, whoever recorded it and whatever the block
    read now. An announcement ``heads`` does not name is left as it is, also
    in a line of which it names another: a head proves only what was read
    back before it was read. A block before the announcement's own (a node
    behind) proves nothing and is not written."""
    rows, written = [], []
    for entry in index.get("receipts", []):
        key, announced, proved = entry.get("key"), [], False
        for listed in entry.get("announced_batches") or []:
            if isinstance(key, str) and isinstance(listed, Mapping) and isinstance(listed.get("call_hash"), str) \
                    and type(listed.get("announced_block")) is int and not proven(listed):
                head = heads.get((key, listed["call_hash"], listed["announced_block"]))
                if head is not None and int(head) >= listed["announced_block"]:
                    listed = {**listed, "listed_block": int(head)}
                    written.append({"key": key, **listed})
                    proved = True
            announced.append(listed)
        rows.append({**entry, "announced_batches": announced} if proved else entry)
    return {**index, "receipts": rows}, written


# The hash of a call, as an announcement names it: 0x and 64 hexadecimal digits.
CALL_HASH = re.compile(r"0x[0-9a-fA-F]{64}")


def announcements_problem(line: object) -> str | None:
    """What is wrong with the announcements an index line lists, as a pass
    never writes them; None: nothing. A line written before the index listed
    announcements has none (no ``announced_batches``): nothing is wrong with
    it. Otherwise they are a list (``index_entry`` writes one, empty or not:
    null is wrong too) of objects, each naming a call hash (``CALL_HASH``)
    and the block it landed in (a whole number from 1), with no proof or a
    proof (``listed_block``) read at that block or after it; and each
    announcement (its call, whatever the case of its hash, and its block)
    once. Nothing here raises."""
    if not isinstance(line, Mapping):
        return f"is {line!r}, not an object"
    if "announced_batches" not in line:
        return None
    announced = line["announced_batches"]
    if not isinstance(announced, list):
        return f"lists the announcements {announced!r}, not a list"
    seen: set[tuple[str, int]] = set()
    for listed in announced:
        call_hash, block, at = ((listed.get("call_hash"), listed.get("announced_block"), listed.get("listed_block"))
                                if isinstance(listed, Mapping) else (None, None, None))
        if not isinstance(call_hash, str) or not CALL_HASH.fullmatch(call_hash) or type(block) is not int \
                or block < 1 or not (at is None or type(at) is int):
            return f"lists the announcement {listed!r}, not a call hash and the block it landed in"
        announcement = (call_hash.lower(), block)
        if at is not None and at < block:
            return (f"lists the announcement {announcement[0]} at block {block} with a proof read at block {at}, "
                    "before it landed")
        if announcement in seen:
            return f"lists the announcement {announcement[0]} at block {block} more than once"
        seen.add(announcement)
    return None


def listed_in_time(index: object, *, grace: int = PUBLICATION_GRACE_BLOCKS) -> set[tuple[str, int]]:
    """The announcements an index shows listed while they were young: (call
    hash, block) of each one that some line lists with a proof
    (``listed_block``) less than ``grace`` blocks after the announcement's
    own. A line with no proof shows nothing. Nor does a line that does not
    name its receipt (a key, a text) once in the index, or whose
    announcements a pass would never write (``announcements_problem``: one
    malformed, listed twice, or proved before its block), for any of them:
    of two copies with their own proofs none is chosen. Another line's proof
    of the same announcement still counts. An index that does not list its
    lines in a list shows nothing. Nothing here raises."""
    lines = index.get("receipts") if isinstance(index, Mapping) else None
    if not isinstance(lines, list):
        return set()
    keys = Counter(line["key"] for line in lines if isinstance(line, Mapping) and isinstance(line.get("key"), str))
    found: set[tuple[str, int]] = set()
    for entry in lines:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("key"), str) or not entry["key"] \
                or keys[entry["key"]] > 1 or announcements_problem(entry) is not None:
            continue
        for listed in entry.get("announced_batches") or []:
            # Well formed, and proved at its block or after it, if at all (``announcements_problem``).
            at = listed.get("listed_block")
            if at is not None and at - listed["announced_block"] < grace:
                found.add((listed["call_hash"].lower(), listed["announced_block"]))
    return found


async def published_announcements(*, bucket: str | None = None, **client_kwargs) -> set[tuple[str, int]]:
    """Every announcement the bucket's index shows listed in time
    (``listed_in_time``), as (call hash, block): the ones a pass executes.
    None when there is no index yet. Read-only."""
    return listed_in_time(await read_index(bucket=bucket, **client_kwargs))


# What ``publish`` asks of the chain before it writes a receipt that shows an announced call: given the
# receipt, (the finalized head, the announcements its payer holds there as ``{"real", "call_hash", "height"}``).
StandingView = Callable[[Mapping], Awaitable[tuple[int, Sequence[Mapping]]]]


def late_announcements(receipt: Mapping, listed: Collection[tuple[str, int]], head: int,
                       standing: Sequence[Mapping], *, grace: int = PUBLICATION_GRACE_BLOCKS) -> list[str]:
    """Why a receipt is not published now: each announcement the payer holds for the receipt's collector at
    finalized block ``head`` (``standing``) of a call whose transfers the receipt shows, that no index line
    lists (``listed``: call hash and block) and that landed ``grace`` blocks ago or more, or in a block
    that cannot be read. What stands on the chain decides, in whatever block the receipt says the call was
    announced: its transfers execute every announcement of that call. One the index lists already had its
    transfers published; a younger one is listed in time by this receipt, or by its own."""
    collector, shown = str(receipt.get("collector_coldkey")), shown_calls(receipt)
    late: list[tuple[int, str, str]] = []
    for entry in standing:
        call_hash, height = str(entry.get("call_hash")).lower(), entry.get("height")
        if str(entry.get("real")) != collector or call_hash not in shown:
            continue
        if type(height) is not int:
            late.append((-1, call_hash, f"announcement {call_hash} stands at finalized block {head} in a block "
                                        "that could not be read"))
        elif (call_hash, height) not in listed and int(head) - height >= grace:
            late.append((height, call_hash, f"announcement {call_hash} (block {height}) still stands at finalized "
                                            f"block {head}, {int(head) - height} blocks after it landed, and no "
                                            "published receipt lists it"))
    return [why for _, _, why in sorted(late)]


async def published_transfers(*, bucket: str | None = None, **client_kwargs) -> int:
    """How many transfers the receipts in the bucket's index paid, in all (0
    when there is no index yet): above 0, the collector has paid a rail."""
    index = await read_index(bucket=bucket, **client_kwargs)
    return sum(int(entry.get("transfers") or 0) for entry in index.get("receipts", []))


def merge_index(index: Mapping | None, entries: Iterable[Mapping]) -> dict:
    """``index`` with ``entries`` added (one per key), newest pass first."""
    by_key = {e["key"]: dict(e) for e in (index or {}).get("receipts", [])}
    for entry in entries:
        by_key.setdefault(entry["key"], dict(entry))
    rows = sorted(by_key.values(), key=lambda e: (str(e.get("pass_day")), float(e.get("as_of") or 0.0), e["key"]),
                  reverse=True)
    return {"schema": INDEX_SCHEMA, "receipts": rows}


async def publish(paths: Iterable[str | Path], *, execute: bool = False, bucket: str | None = None,
                  view: StandingView | None = None, kinds: Collection[str] | None = None,
                  **client_kwargs) -> list[dict]:
    """Each receipt file and what was done with it: ``would_write`` (a dry
    run), ``written``, ``already_published`` (the same bytes are there),
    ``held`` (see below), ``not_executed`` (a dry-run receipt, never
    published), ``no_batch`` (an execution that sent and settled nothing),
    ``left`` (a receipt of a kind this call does not publish) or
    ``skipped`` (not a receipt). Another receipt under the same key raises
    ``ReceiptError``.

    ``kinds``: the kinds of receipt this call publishes, each named by the
    folder it is published under (``RECEIPT_KINDS``); None: every kind. A
    receipt of another kind is ``left``: nothing is asked of the bucket for
    it. A publisher whose credentials hold one folder publishes that
    folder's receipts, and leaves the others to the credentials of theirs.

    ``view``: the chain (``StandingView``), read again for each receipt that
    shows an announced call, just before it is written: one read is never
    used for two receipts. The receipt is ``held``, not written and not
    indexed, while the payer holds an announcement of one of those calls
    that no index line lists, ``PUBLICATION_GRACE_BLOCKS`` blocks or more
    after it landed (``late_announcements``), and whenever the chain is not
    read (no ``view``, or it fails) or is read at a finalized head below one
    this call already read (one call reads one chain, and its finalized head
    does not go back): published then, its transfers would let anyone execute
    a batch nobody could read while it stood. It is published by a later
    call, once that announcement has left the chain or the chain is read
    again. A receipt whose bytes are already in the bucket is never held: it
    is public.

    The proof of an announcement's line (``listed_block``) is read after the
    fact. Lines are written with none; the index is read back, and every
    receipt this call wrote; only then is the finalized head read, once for
    them all, and written as the proof of this call's lines that hold none,
    by a second compare-and-swap that keeps every proof already recorded.
    When that write is tried again on an index another publisher changed,
    the same head is written only for the announcements read back before it
    was read. A head read for a proof that is below one this call already
    read proves nothing. A result says
    what became of it (``proof``): ``in_time``, ``late`` (the head read was
    ``PUBLICATION_GRACE_BLOCKS`` blocks or more after the announcement: the
    receipt is public, and a pass removes the announcement) or ``missing``
    (the chain was not read, its head went back during this call or is
    before the announcement, or the receipt or its line was not read back:
    a later call records it, in time or not)."""
    from botocore.exceptions import ClientError

    from reliquary.infrastructure import storage

    bucket = bucket or client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")
    results: list[dict] = []
    planned: list[tuple[Path, bytes, Mapping, str]] = []
    for path in sorted(Path(p) for p in paths):
        raw = path.read_bytes()
        try:
            receipt = json.loads(raw)
        except ValueError:
            results.append({"path": str(path), "action": "skipped", "detail": "not JSON"})
            continue
        if not isinstance(receipt, Mapping) or receipt.get("schema") not in RECEIPT_KINDS:
            results.append({"path": str(path), "action": "skipped", "detail": "not a receipt"})
            continue
        kind = RECEIPT_KINDS[receipt["schema"]]
        if kinds is not None and kind not in kinds:
            results.append({"path": str(path), "action": "left", "kind": kind})
            continue
        if receipt.get("mode") != MODE_EXECUTE:
            results.append({"path": str(path), "action": "not_executed"})
            continue
        if not any(b.get("state") not in ("pending", "unreadable") for b in receipt_batches(receipt)):
            results.append({"path": str(path), "action": "no_batch"})
            continue
        planned.append((path, raw, receipt, receipt_key(receipt, path.name)))
    if not execute:
        results += [{"path": str(path), "key": key, "bytes": len(raw), "action": "would_write"}
                    for path, raw, _, key in planned]
        return results
    if not planned:
        return results
    written: list[dict] = []
    # This call's receipts that are in the bucket, by key: (the receipt, its bytes if this call wrote them, its
    # result).
    public: dict[str, tuple[Mapping, bytes | None, dict]] = {}
    # Every finalized head this call read, in the order it read them.
    observed: list[int] = []

    async def seen(receipt: Mapping) -> tuple[int | None, Sequence[Mapping], str | None]:
        """(the finalized head, the announcements the receipt's payer holds there, None), read now; or
        (the head if one was read, (), why the read counts for nothing): the chain was not read, or it was
        read at a head below the highest this call already read. A node behind the one read before, or a
        head that is not the chain's, says nothing of what stands now."""
        if view is None:
            return None, (), "the chain was not read"
        try:
            head, standing = await view(receipt)
            head, standing = int(head), list(standing)
        except Exception as exc:  # noqa: BLE001 - what cannot be read is not published, and said
            return None, (), f"the chain could not be read: {exc}"
        highest = max(observed, default=head)
        observed.append(head)
        if head < highest:
            return head, (), (f"finalized block {head} was read after finalized block {highest} in the same call: "
                              "the head read went back")
        return head, standing, None

    async def read_current(client) -> tuple[dict | None, str | None]:
        """(the index now in the bucket, its ETag), or (None, None) when there is none yet. ``NotAnIndex``
        when what is there does not read as the index: no line is merged into it and no proof is taken
        from it, at whichever point of the call it was read."""
        try:
            response = await client.get_object(Bucket=bucket, Key=INDEX_KEY)
            body, etag = await response["Body"].read(), response.get("ETag")
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code", "") not in _ABSENT:
                raise
            return None, None
        return sound_index(body), etag

    async with storage.get_s3_client(**client_kwargs) as client:
        listed = index_announcements((await read_current(client))[0] or {})
        for path, raw, receipt, key in planned:
            try:
                response = await client.get_object(Bucket=bucket, Key=key)
                existing = await response["Body"].read()
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code", "") not in _ABSENT:
                    raise
                existing = None
            if existing is not None and existing != raw:
                raise ReceiptError(f"{key} already holds another receipt")
            if existing is None:
                late: list[str] = []
                if shown_calls(receipt):
                    # Read now, for this receipt: what still stands, and how old it is, a moment before its
                    # transfers are public.
                    head, standing, unread = await seen(receipt)
                    late = [unread] if unread else late_announcements(receipt, listed, head, standing)
                if late:
                    results.append({"path": str(path), "key": key, "bytes": len(raw), "action": "held",
                                    "detail": "; ".join(late) + ": a receipt that shows an announced call's "
                                              f"transfers is published within {PUBLICATION_GRACE_BLOCKS} blocks "
                                              "of its announcement, or once it has left the chain"})
                    continue
                await client.put_object(Bucket=bucket, Key=key, Body=raw, ContentType="application/json",
                                        IfNoneMatch="*")
            result = {"path": str(path), "key": key, "bytes": len(raw),
                      "action": "written" if existing is None else "already_published"}
            results.append(result)
            public[key] = (receipt, raw if existing is None else None, result)
            written.append(index_entry(receipt, key))
            listed |= {(a["call_hash"], a["announced_block"]) for a in announced_batches(receipt)}
        if not written:
            return results
        # The lines, with no proof: a line already there is kept as it is, with the proofs it holds.
        for _ in range(INDEX_ATTEMPTS):
            current, etag = await read_current(client)
            body = json.dumps(merge_index(current, written), indent=1, sort_keys=True).encode()
            condition = {"IfNoneMatch": "*"} if etag is None else {"IfMatch": etag}
            try:
                await client.put_object(Bucket=bucket, Key=INDEX_KEY, Body=body, ContentType="application/json",
                                        **condition)
                break
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code", "") not in _CONFLICT:
                    raise
        else:
            raise ReceiptError(f"{INDEX_KEY} kept changing under the publisher; run it again")
        # The proofs. What makes an announcement executable is a head read after its receipt and its line
        # were both read back from the bucket: never the head read before the receipt was written.
        current, etag = await read_current(client)
        waiting = {key: unproven(current or {}, key) for key in public}
        waiting = {key: lines for key, lines in waiting.items() if lines}
        for key, (receipt, _, result) in public.items():
            if announced_batches(receipt) and not any(entry.get("key") == key
                                                      for entry in (current or {}).get("receipts", [])):
                result.update({"proof": "missing", "detail": "the receipt's line was not read back from the index: "
                                                             "its announcements hold no proof"})
        # What each head proves: the announcements read back before it was read, and no other.
        heads: dict[tuple[str, str, int], int] = {}
        head_of: dict[str, int] = {}
        read: dict[tuple, tuple[int | None, str | None]] = {}
        read_back: list[str] = []
        for key in sorted(waiting):
            receipt, raw, result = public[key]
            if raw is not None:
                try:
                    response = await client.get_object(Bucket=bucket, Key=key)
                    back = await response["Body"].read()
                except ClientError as exc:
                    if exc.response.get("Error", {}).get("Code", "") not in _ABSENT:
                        raise
                    back = None
                if back != raw:
                    result.update({"proof": "missing", "detail": "the receipt was not read back from the bucket: "
                                                                 "its announcements are listed with no proof"})
                    continue
            read_back.append(key)
        # The head is read only now, once per payer and collector: after every receipt it proves was read
        # back, never between two of them.
        for key in read_back:
            receipt, _, result = public[key]
            who = (receipt.get("payer"), receipt.get("collector_coldkey"))
            if who not in read:
                head, _, unread = await seen(receipt)
                read[who] = (head, unread)
            head, unread = read[who]
            if unread:
                result.update({"proof": "missing", "detail": f"{unread}: its announcements are listed with no "
                                                             "proof"})
            else:
                head_of[key] = head
                heads.update({(key, line["call_hash"], line["announced_block"]): head for line in waiting[key]})
        proved: list[dict] = []
        for _ in range(INDEX_ATTEMPTS):
            updated, proved = prove_index(current or {}, heads)
            if not proved:
                break
            try:
                await client.put_object(Bucket=bucket, Key=INDEX_KEY, ContentType="application/json",
                                        Body=json.dumps(updated, indent=1, sort_keys=True).encode(), IfMatch=etag)
                break
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code", "") not in _CONFLICT:
                    raise
            # Another publisher wrote meanwhile: its lines and its proofs are kept. The head already read is
            # written only for what was read back before it, and only where no proof stands now.
            current, etag = await read_current(client)
        else:
            raise ReceiptError(f"{INDEX_KEY} kept changing under the publisher; run it again")
        left = {(key, line["call_hash"], line["announced_block"]) for key in head_of for line in unproven(updated, key)}
        for key, head in head_of.items():
            result = public[key][2]
            mine = [line for line in proved if line["key"] == key]
            late = [line for line in mine if head - line["announced_block"] >= PUBLICATION_GRACE_BLOCKS]
            behind = [line for line in waiting[key] if (key, line["call_hash"], line["announced_block"]) in left]
            if late:
                result.update({"proof": "late", "listed_block": head,
                               "detail": "; ".join(f"announcement {line['call_hash']} (block "
                                                   f"{line['announced_block']}) was listed at finalized block "
                                                   f"{head}, {head - line['announced_block']} blocks after it "
                                                   "landed" for line in late)
                                         + f": not within {PUBLICATION_GRACE_BLOCKS} blocks. It is never "
                                           "executed: a pass removes it"})
            elif behind:
                result.update({"proof": "missing",
                               "detail": "; ".join(f"finalized block {head} is before announcement "
                                                   f"{line['call_hash']} (block {line['announced_block']})"
                                                   for line in behind)
                                         + ": its announcements are listed with no proof"})
            elif mine:
                result.update({"proof": "in_time", "listed_block": head})
    return results


__all__ = ["INDEX_KEY", "NotAnIndex", "PUBLIC_PREFIX", "RECEIPT_KINDS", "ReceiptError", "StandingView",
           "announced_batches", "announcements_problem",
           "index_announcements", "index_entry", "index_problem", "late_announcements", "listed_in_time",
           "local_paid_hashes", "merge_index", "paid_hashes", "prove_index", "proven", "publish",
           "published_announcements", "published_batches", "published_transfers", "read_index", "receipt_batches",
           "receipt_key", "shown_calls", "sound_index", "unproven"]
