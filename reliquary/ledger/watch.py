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
- an announcement still standing ``late_blocks`` after its delay: the pass did not execute it;
- more alpha open at once than ``max_open_rao``, when given;
- any proxy of the collector's coldkey but the payer's one ``Transfer`` proxy with its delay:
  another proxy, or a shorter delay, could move stake without an announcement this watch sees;
- the receipts themselves, read alone (``reliquary.ledger.verify``).

A read that fails is an alert too: a watch that cannot see says so, and never passes for a quiet
day. It vetoes nothing: stopping an announcement is the collector's coldkey's
``Proxy.reject_announcement``, or removing the payer's proxy, both signed by a person.

``python -m reliquary.ledger.watch --help``. Exit 0: nothing wrong; 1: something is wrong; 2: the
watch could not read the chain or the receipts.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field

from reliquary.ledger.payout import BATCH_ANNOUNCED, PAID, PAYER_DELAY_BLOCKS, PAYER_PROXY_TYPE
from reliquary.ledger.receipts import receipt_batches
from reliquary.ledger.verify import fetch_json, read_public, verify

# A pass publishes its receipt minutes after its announcement lands; two hours leave it room and
# still leave about 6,600 blocks (22 hours) of the delay to say no.
GRACE_BLOCKS = 600
# The day's passes run at 12:10 and 14:10 UTC: six hours past its delay, an announcement still
# standing was not executed by them.
LATE_BLOCKS = 1_800
CHAIN_TIMEOUT_SECONDS = 300.0
RAO_PER_ALPHA = 10**9
EXIT_OK, EXIT_ALERT, EXIT_UNREAD = 0, 1, 2

# The hash of a batch's call, composed from its transfers: ``(coldkey, alpha-rao)`` each.
Composer = Callable[[Sequence[tuple[str, int]]], Awaitable[str]]


@dataclass
class Watch:
    head: int | None = None
    announcements: int = 0
    open_rao: int = 0
    alerts: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    unread: list[str] = field(default_factory=list)

    @property
    def code(self) -> int:
        return EXIT_UNREAD if self.unread else EXIT_ALERT if self.alerts else EXIT_OK

    def to_dict(self) -> dict:
        return {"ok": self.code == EXIT_OK, "code": self.code, "head": self.head,
                "announcements": self.announcements, "open_alpha": self.open_rao / RAO_PER_ALPHA,
                "alerts": list(self.alerts), "unread": list(self.unread), "notes": list(self.notes)}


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


def check_proxies(proxies: Sequence[Mapping], *, payer: str, min_delay: int) -> tuple[list[str], list[str]]:
    """(alerts, notes) on the collector's proxies: the payer's one ``Transfer`` proxy with at least
    ``min_delay``, and nothing else."""
    alerts, notes = [], []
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


async def check(*, head: int, announcements: Sequence[Mapping], proxies: Sequence[Mapping],
                receipts: Mapping[str, Mapping], payer: str, collector_coldkey: str, compose: Composer,
                min_delay: int = PAYER_DELAY_BLOCKS, grace_blocks: int = GRACE_BLOCKS,
                late_blocks: int = LATE_BLOCKS, max_open_rao: int | None = None) -> Watch:
    """What is wrong at finalized block ``head`` between the payer's ``announcements`` (``{"real",
    "call_hash", "height"}``), the collector's ``proxies`` and the published ``receipts``."""
    watch = Watch(head=head, announcements=len(announcements))
    watch.alerts, watch.notes = check_proxies(proxies, payer=payer, min_delay=min_delay)
    published = published_announcements(receipts)
    for announcement in announcements:
        call_hash = str(announcement.get("call_hash") or "").lower()
        height = int(announcement.get("height") or 0)
        age, name = head - height, f"announcement {call_hash} (block {announcement.get('height')})"
        if announcement.get("real") != collector_coldkey:
            watch.alerts.append(f"{name} is for {announcement.get('real')}, not the collector's coldkey")
            continue
        batches = published.get(call_hash) or []
        if not batches:
            if age < grace_blocks:
                watch.notes.append(f"{name} is {age} blocks old and not published yet")
            else:
                watch.alerts.append(
                    f"{name} is in no published receipt, {age} blocks after it was made. It can be executed from "
                    f"block {height + min_delay}: until then the collector's coldkey can reject it "
                    "(Proxy.reject_announcement) or remove the payer's proxy")
            continue
        same_block = [b for b in batches if (b.get("announcement") or {}).get("announced_block") == height]
        batch = (same_block or batches)[-1]
        label = f"{name}, batch {batch.get('batch_id')} of {batch['_receipt']}"
        if not same_block and age >= grace_blocks:
            blocks = sorted({(b.get("announcement") or {}).get("announced_block") for b in batches}, key=str)
            watch.alerts.append(f"{label}: the receipts publish this call as announced at block(s) {blocks}, "
                                f"not at {height}: an announcement of it no receipt names")
        transfers = _transfers(batch)
        if transfers is None:
            watch.alerts.append(f"{label}: its published transfers are not readable, so what it pays is unknown")
            continue
        try:
            composed = str(await compose(transfers)).lower()
        except Exception as exc:  # noqa: BLE001 - the node's metadata or its connection
            watch.unread.append(f"{label}: its call could not be composed from its transfers: {exc}")
            continue
        if composed != call_hash:
            watch.alerts.append(
                f"{label}: its published transfers compose to {composed}, not to the announced hash: what would be "
                "executed is not what was published. Reject it from the collector's coldkey before block "
                f"{height + min_delay}")
            continue
        watch.open_rao += sum(amount for _, amount in transfers)
        delay = (batch.get("announcement") or {}).get("delay")
        delay = delay if isinstance(delay, int) and not isinstance(delay, bool) else min_delay
        if batch.get("state") in PAID:
            watch.notes.append(f"{label}: shown paid, and its announcement still stands")
        elif head >= height + delay + late_blocks:
            watch.alerts.append(f"{label}: executable since block {height + delay} and still not executed: "
                                "the payer's passes are not running, and any account may execute it")
        elif batch.get("state") != BATCH_ANNOUNCED:
            watch.notes.append(f"{label}: published as {batch.get('state')!r}")
    if max_open_rao is not None and watch.open_rao > max_open_rao:
        watch.alerts.append(f"{_alpha(watch.open_rao)} announced and open at once, above the "
                            f"{_alpha(max_open_rao)} this watch allows")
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


async def watch(*, base_url: str, chain, compose: Composer, payer: str, collector_coldkey: str,
                fetch=fetch_json, min_delay: int = PAYER_DELAY_BLOCKS, grace_blocks: int = GRACE_BLOCKS,
                late_blocks: int = LATE_BLOCKS, max_open_rao: int | None = None,
                timeout: float = CHAIN_TIMEOUT_SECONDS) -> Watch:
    """One look: the receipts at ``base_url``, the chain through ``chain`` (``finalized_block``,
    ``payer_announcements``, ``collector_proxies``, as ``SubtensorPayoutChain`` reads them)."""
    unread: list[str] = []
    index, receipts = None, None
    try:
        index, receipts = read_public(base_url, fetch=fetch)
    except Exception as exc:  # noqa: BLE001 - any failure to read is reported, never silent
        unread.append(f"the published receipts could not be read at {base_url}: {type(exc).__name__}: {exc}")

    async def read_chain():
        head = await chain.finalized_block()
        return head, await chain.payer_announcements(head), await chain.collector_proxies(head)

    try:
        head, announcements, proxies = await asyncio.wait_for(read_chain(), timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        result = Watch(unread=[*unread, f"the chain could not be read: {type(exc).__name__}: {exc}"])
        return result
    if receipts is None:
        result = Watch(head=head, announcements=len(announcements), unread=unread)
        result.alerts, result.notes = check_proxies(proxies, payer=payer, min_delay=min_delay)
        result.notes += [f"announcement {a.get('call_hash')} (block {a.get('height')}) stands, unchecked"
                         for a in announcements]
        return result
    result = await check(head=head, announcements=announcements, proxies=proxies, receipts=receipts, payer=payer,
                         collector_coldkey=collector_coldkey, compose=compose, min_delay=min_delay,
                         grace_blocks=grace_blocks, late_blocks=late_blocks, max_open_rao=max_open_rao)
    result.unread = unread + result.unread
    verdict = await verify(index, receipts)
    result.alerts += [f"receipts: {problem}" for problem in verdict.problems]
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m reliquary.ledger.watch", description=__doc__.split("\n\n")[0])
    parser.add_argument("--payer", required=True, help="the payer's address (SS58)")
    parser.add_argument("--collector-coldkey", required=True, help="the collector's coldkey (SS58)")
    parser.add_argument("--collector-hotkey", required=True, help="the collector's hotkey (SS58)")
    parser.add_argument("--base-url", required=True, help="the public address of the receipts")
    parser.add_argument("--network", default="finney", help="the node to read (default: finney)")
    parser.add_argument("--netuid", type=int, default=81)
    parser.add_argument("--min-delay", type=int, default=PAYER_DELAY_BLOCKS)
    parser.add_argument("--grace-blocks", type=int, default=GRACE_BLOCKS)
    parser.add_argument("--late-blocks", type=int, default=LATE_BLOCKS)
    parser.add_argument("--max-open", type=float, default=None, help="alpha open at once above which to alert")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    return parser


async def _run(args) -> Watch:
    import bittensor as bt

    from reliquary.ledger.payout_chain import SubtensorPayoutChain

    subtensor = bt.AsyncSubtensor(network=args.network)
    try:
        await asyncio.wait_for(subtensor.initialize(), timeout=CHAIN_TIMEOUT_SECONDS)
    except Exception as exc:  # noqa: BLE001
        return Watch(unread=[f"the node {args.network} could not be reached: {type(exc).__name__}: {exc}"])
    try:
        chain = SubtensorPayoutChain(subtensor, netuid=args.netuid, collector_coldkey=args.collector_coldkey,
                                     collector_hotkey=args.collector_hotkey, payer=args.payer)
        return await watch(
            base_url=args.base_url, chain=chain, payer=args.payer, collector_coldkey=args.collector_coldkey,
            compose=batch_composer(subtensor, netuid=args.netuid, collector_hotkey=args.collector_hotkey),
            min_delay=args.min_delay, grace_blocks=args.grace_blocks, late_blocks=args.late_blocks,
            max_open_rao=None if args.max_open is None else round(args.max_open * RAO_PER_ALPHA))
    finally:
        with contextlib.suppress(Exception):
            await subtensor.close()


def render(result: Watch) -> str:
    lines = [f"head {result.head}: {result.announcements} announcement(s) standing, "
             f"{_alpha(result.open_rao)} open and published"]
    lines += [f"  CANNOT READ: {line}" for line in result.unread]
    lines += [f"  ALERT: {line}" for line in result.alerts]
    lines += [f"  note: {line}" for line in result.notes]
    lines.append({EXIT_OK: "OK", EXIT_ALERT: "ALERT", EXIT_UNREAD: "CANNOT READ"}[result.code])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, *, run=_run) -> int:
    from reliquary.constants import is_ss58_account

    args = _parser().parse_args(argv)
    for name in ("payer", "collector_coldkey", "collector_hotkey"):
        if not is_ss58_account(getattr(args, name)):
            print(f"--{name.replace('_', '-')} is not an SS58 address", file=sys.stderr)
            return 64
    if len({args.payer, args.collector_coldkey, args.collector_hotkey}) != 3:
        print("--payer, --collector-coldkey and --collector-hotkey are three different accounts", file=sys.stderr)
        return 64
    result = asyncio.run(run(args))
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True) if args.json else render(result), flush=True)
    return result.code


if __name__ == "__main__":
    sys.exit(main())
