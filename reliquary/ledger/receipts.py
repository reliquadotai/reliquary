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
hash and the block it landed in, with the finalized block the publisher wrote
that line at (``listed_block``). A pass executes an announced batch only when
the index shows its announcement listed less than ``PUBLICATION_GRACE_BLOCKS``
after it landed (``published_announcements``, read before every pass): what
the batch pays could then be read by anyone for nearly all the time it stood.

So a receipt is never published late for an announcement that still stands
(``publish``). A receipt shows the transfers of every announced batch it
lists, and of every announcement its pass found standing: whoever reads them
can compose the call and execute it once it is past its delay. Before it
writes a receipt that shows any announced call, the publisher reads the chain
at its finalized head. While the payer holds, for the collector, an
announcement of one of those calls that no index line lists and that landed
``PUBLICATION_GRACE_BLOCKS`` blocks ago or more, the receipt is held, as it is
when the chain cannot be read: its transfers stay on this machine until that
announcement has left the chain. ``listed_block`` is the publisher's own
word. The independent check is the announcement watch, which alerts on an
announcement no published receipt names once the same blocks have passed.
"""

from __future__ import annotations

import json
import os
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
    if "/" in name or not name.endswith(".json"):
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
    the finalized block the publisher read before it wrote this line, kept
    beside each announcement; None when it read none."""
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


async def read_index(*, bucket: str | None = None, **client_kwargs) -> dict:
    """The bucket's index of published receipts (no receipt when there is no
    index yet). Read-only."""
    from botocore.exceptions import ClientError

    from reliquary.infrastructure import storage

    bucket = bucket or client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")
    async with storage.get_s3_client(**client_kwargs) as client:
        try:
            response = await client.get_object(Bucket=bucket, Key=INDEX_KEY)
            return json.loads(await response["Body"].read())
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code", "") not in _ABSENT:
                raise
            return {"receipts": []}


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


def listed_in_time(index: Mapping, *, grace: int = PUBLICATION_GRACE_BLOCKS) -> set[tuple[str, int]]:
    """The announcements an index shows listed while they were young: (call
    hash, block) of each one that some line lists with a ``listed_block``
    less than ``grace`` blocks after the announcement's own. A line with no
    ``listed_block``, or one before the announcement's block, shows nothing."""
    found: set[tuple[str, int]] = set()
    for entry in index.get("receipts", []):
        for listed in entry.get("announced_batches") or []:
            if isinstance(listed, Mapping) and isinstance(listed.get("call_hash"), str) \
                    and type(listed.get("announced_block")) is int and type(listed.get("listed_block")) is int \
                    and 0 <= listed["listed_block"] - listed["announced_block"] < grace:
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
                  view: StandingView | None = None, **client_kwargs) -> list[dict]:
    """Each receipt file and what was done with it: ``would_write`` (a dry
    run), ``written``, ``already_published`` (the same bytes are there),
    ``held`` (see below), ``not_executed`` (a dry-run receipt, never
    published), ``no_batch`` (an execution that sent and settled nothing) or
    ``skipped`` (not a receipt). Another receipt under the same key raises
    ``ReceiptError``.

    ``view``: the chain, read before a receipt that shows an announced call
    is written (``StandingView``). The receipt is ``held``, not written and
    not indexed, while the payer holds an announcement of one of those calls
    that no index line lists, ``PUBLICATION_GRACE_BLOCKS`` blocks or more
    after it landed (``late_announcements``), and whenever the chain is not
    read (no ``view``, or it fails): published then, its transfers would let
    anyone execute a batch nobody could read while it stood. It is published
    by a later call, once that announcement has left the chain. A receipt
    whose bytes are already in the bucket is never held: it is public."""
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
    views: dict = {}

    async def seen(receipt: Mapping) -> tuple[int | None, Sequence[Mapping], str | None]:
        """(the finalized head, the announcements the receipt's payer holds there, None), read once per
        payer; or (None, (), why it was not read)."""
        who = (receipt.get("payer"), receipt.get("collector_coldkey"))
        if who not in views:
            if view is None:
                views[who] = (None, (), "the chain was not read")
            else:
                try:
                    head, standing = await view(receipt)
                    views[who] = (int(head), list(standing), None)
                except Exception as exc:  # noqa: BLE001 - what cannot be read is not published, and said
                    views[who] = (None, (), f"the chain could not be read: {exc}")
        return views[who]

    async with storage.get_s3_client(**client_kwargs) as client:
        try:
            response = await client.get_object(Bucket=bucket, Key=INDEX_KEY)
            listed = index_announcements(json.loads(await response["Body"].read()))
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code", "") not in _ABSENT:
                raise
            listed = set()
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
            # The chain is read before a receipt that shows an announced call is written, and before a line
            # that lists an announcement for the first time: it says what still stands, and how old it is.
            named = {(a["call_hash"], a["announced_block"]) for a in announced_batches(receipt)}
            read = bool(shown_calls(receipt)) and (existing is None or not named <= listed)
            head, standing, unread = await seen(receipt) if read else (None, (), None)
            if existing is None:
                late = [unread] if unread else late_announcements(receipt, listed, head, standing) if read else []
                if late:
                    results.append({"path": str(path), "key": key, "bytes": len(raw), "action": "held",
                                    "detail": "; ".join(late) + ": a receipt that shows an announced call's "
                                              f"transfers is published within {PUBLICATION_GRACE_BLOCKS} blocks "
                                              "of its announcement, or once it has left the chain"})
                    continue
                await client.put_object(Bucket=bucket, Key=key, Body=raw, ContentType="application/json",
                                        IfNoneMatch="*")
                action = "written"
            else:
                action = "already_published"
            results.append({"path": str(path), "key": key, "bytes": len(raw), "action": action})
            written.append(index_entry(receipt, key, listed_block=head))
            listed |= named
        if not written:
            return results
        for _ in range(INDEX_ATTEMPTS):
            try:
                response = await client.get_object(Bucket=bucket, Key=INDEX_KEY)
                current, etag = json.loads(await response["Body"].read()), response.get("ETag")
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code", "") not in _ABSENT:
                    raise
                current, etag = None, None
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
    return results


__all__ = ["INDEX_KEY", "PUBLIC_PREFIX", "RECEIPT_KINDS", "ReceiptError", "StandingView", "announced_batches",
           "index_announcements", "index_entry", "late_announcements", "listed_in_time", "local_paid_hashes",
           "merge_index", "paid_hashes", "publish", "published_announcements", "published_batches",
           "published_transfers", "read_index", "receipt_batches", "receipt_key", "shown_calls"]
