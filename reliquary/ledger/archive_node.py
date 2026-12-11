"""The archive node the payout commands and the announcement watch read, and the second one they turn to.

They read the chain days back, on the public archive node. On 2026-12-10 that node fell hours behind the chain: a pass
saw none of what was due, and the watch could not read its plan. ``ARCHIVE_BACKUP_VARIABLE`` may name a second archive
node, a provider's. A command then opens it when the first does not answer or is late (``opened``), and the watch
recomputes its plan there when the first does not give it (``watch._run``). Unset, nothing changes.

The second node is read, and nothing is sent through it: a payer's transactions go to Finney
(``SubtensorPayoutChain.submit``). Its address may hold the provider's key. It is read from the environment, never an
argument, and neither is ever said (``masked``, ``mask_errors``). Its requests are paced, whichever reader asks them
(``pace``, ``backup_rate``): the provider refuses what comes past its plan's rate, and the SDK reads a storage item it
was refused as an empty one.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from collections.abc import Callable, Mapping

# The SDK's name for the public archive node, the only one a second node stands in for.
ARCHIVE = "archive"
ARCHIVE_BACKUP_VARIABLE = "PAYOUT_ARCHIVE_BACKUP"
BACKUP_RATE_VARIABLE = "PAYOUT_ARCHIVE_BACKUP_RATE"
# What an opened second node is called wherever the SDK would say its address.
BACKUP_NAME = "the second archive node"
# The most requests a second on the second node, unless ``BACKUP_RATE_VARIABLE`` says another number. The provider's
# free plan takes 40 (2026-12-11), from the payout host and the watch together. Its public address, with no key, takes
# about 5 from each host.
BACKUP_REQUESTS_PER_SECOND = 18.0
# How old the last final block of the first node may be. Blocks are final in under a minute.
ARCHIVE_LATE_SECONDS = 300.0
OPEN_TIMEOUT_SECONDS = 120.0
# To open a node and read the age of its last final block, when there are two to choose from: a few seconds on a sound
# one. The scan has six minutes in all.
CHOICE_TIMEOUT_SECONDS = 30.0


class ArchiveUnavailable(RuntimeError):
    """Neither archive node could be opened and read."""


def backup_address() -> str | None:
    """The second archive node's address, its key in it; None when none is named."""
    return os.environ.get(ARCHIVE_BACKUP_VARIABLE, "").strip() or None


def backup_rate() -> float:
    """The most requests a second on the second node. Raises when ``BACKUP_RATE_VARIABLE`` is not one, without saying
    what it holds: it may be the address, set in the wrong place."""
    said = os.environ.get(BACKUP_RATE_VARIABLE, "").strip()
    if not said:
        return BACKUP_REQUESTS_PER_SECOND
    try:
        rate = float(said)
    except ValueError:
        rate = math.nan
    if not 0 < rate < math.inf:
        raise ValueError(f"{BACKUP_RATE_VARIABLE} is not a number of requests a second above 0") from None
    return rate


def backup_keys() -> list[str]:
    """What may be the key in that address: each long enough part of its path and of its query, where the providers
    put theirs (``/ws?apikey=<key>``, ``/<key>``)."""
    parts = re.split(r"[/?&=#]", (backup_address() or "").split("://", 1)[-1])[1:]
    return [part for part in parts if len(part) >= 8]


def masked(text: str) -> str:
    """``text`` without the second node's address, and without its key alone."""
    address = backup_address()
    if address is not None:
        text = text.replace(address, f"<{BACKUP_NAME}>")
    for key in backup_keys():
        text = text.replace(key, "<key>")
    return text


def pace(subtensor, per_second: float) -> None:
    """Send at most ``per_second`` requests a second on this node's connection, in the order they are asked, whatever
    in this process asks them: the first at once, each next one its share of a second later. Only what the SDK sends
    again by itself after a cut is not counted: the few requests then without an answer."""
    connection = subtensor.substrate.ws
    send, send_batch = connection.send, connection.send_batch
    free_at = 0.0

    async def wait(requests: int) -> None:
        nonlocal free_at
        now = asyncio.get_running_loop().time()
        start = max(free_at, now)
        free_at = start + requests / per_second
        await asyncio.sleep(start - now)

    async def paced(payload):
        await wait(1)
        return await send(payload)

    async def paced_batch(payloads):
        await wait(len(payloads))
        return await send_batch(payloads)

    connection.send, connection.send_batch = paced, paced_batch


def mask_errors(subtensor) -> None:
    """Take the address and the key out of the errors this node answers, where they come in: what quotes one later (the
    SDK's log, the journal, a receipt) never had them."""
    connection = subtensor.substrate.ws
    retrieve = connection.retrieve

    async def retrieved(item_id):
        answer = await retrieve(item_id)
        if isinstance(answer, Mapping) and "error" in answer:
            return {**answer, "error": json.loads(masked(json.dumps(answer["error"])))}
        return answer

    connection.retrieve = retrieved


def backup_node():
    """The second archive node, not opened yet, its requests paced and its errors masked. The SDK logs and prints a node
    by its ``chain_endpoint``, which its connection no longer reads: that says ``BACKUP_NAME``. It says the whole address
    at DEBUG when it makes the node, and the two libraries that open the connection do then: all three log from INFO
    up."""
    import bittensor as bt

    rate = backup_rate()
    for library in ("bittensor", "async_substrate_interface", "websockets"):
        logger = logging.getLogger(library)
        logger.setLevel(max(logger.getEffectiveLevel(), logging.INFO))
    subtensor = bt.AsyncSubtensor(network=backup_address())
    subtensor.chain_endpoint = BACKUP_NAME
    pace(subtensor, rate)
    mask_errors(subtensor)
    return subtensor


def is_backup(subtensor) -> bool:
    """Whether this node is the second one, as ``backup_node`` gives it."""
    return getattr(subtensor, "chain_endpoint", None) == BACKUP_NAME


async def opened(network: str, say: Callable[[str], None]):
    """The node a command reads, opened: ``network``'s. For the archive node, when a second one is named: the second,
    if the first does not answer or its last final block is over ``ARCHIVE_LATE_SECONDS`` old, unless the second's is no
    newer or cannot be read. ``say`` is told of any choice made. Raises what the opening raised, or
    ``ArchiveUnavailable`` when neither of the two answers."""
    import bittensor as bt
    from reliquary.infrastructure.chain import close_subtensor

    if network != ARCHIVE or backup_address() is None:
        subtensor = bt.AsyncSubtensor(network=network)
        await asyncio.wait_for(subtensor.initialize(), timeout=OPEN_TIMEOUT_SECONDS)
        return subtensor
    first, first_age, said = await _answering(lambda: bt.AsyncSubtensor(network=network))
    if first_age <= ARCHIVE_LATE_SECONDS:
        return first
    second, second_age, second_said = await _answering(backup_node)
    if first is None and second is None:
        raise ArchiveUnavailable(f"neither archive node can be read: the first {said}; the second {second_said}")
    if second is None or second_age >= first_age:
        await close_subtensor(second)
        say(f"the archive node {said}, and is read all the same: the second {second_said}")
        return first
    await close_subtensor(first)
    say(f"the archive node {said}: the second one is read, which {second_said}")
    return second


async def _answering(node: Callable):
    """(``node()`` opened, the age in seconds of its last final block, both as ``opened`` says them); when it cannot be
    opened or read, (None, infinity, why)."""
    from reliquary.infrastructure.chain import close_subtensor

    subtensor = None
    try:
        subtensor = node()
        age = await asyncio.wait_for(_age(subtensor), timeout=CHOICE_TIMEOUT_SECONDS)
    except Exception as exc:  # noqa: BLE001 - whatever it is, this node is not one to read
        await close_subtensor(subtensor)
        return None, math.inf, f"could not be read ({type(exc).__name__}: {masked(str(exc)) or 'no message'})"
    return subtensor, age, f"has a last final block {age / 60:.0f} min old"


async def _age(subtensor) -> float:
    """How old this node's last final block is, in seconds."""
    from reliquary.ledger.payout_chain import SubtensorPayoutChain

    await subtensor.initialize()
    chain = SubtensorPayoutChain(subtensor, netuid=0, collector_coldkey="", collector_hotkey="")
    return time.time() - await chain.block_time(await chain.finalized_block())
