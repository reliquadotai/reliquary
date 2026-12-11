"""Bittensor chain interactions for Reliquary."""

import asyncio
import hashlib
import logging
import os

logger = logging.getLogger(__name__)

NETUID = int(os.getenv("NETUID", "81"))
NETWORK = os.getenv("BT_NETWORK", "finney")

# Timeouts for chain calls. Without these a wedged substrate WebSocket
# (TCP keepalive failed, NAT timeout, server-side drop) silently hangs
# the await forever — no exception, no log. We surface as TimeoutError so
# the caller can decide to reconnect.
CHAIN_READ_TIMEOUT = 30.0
# bittensor's set_weights retries up to 5x across consecutive blocks
# (~60s of retries), so allow a longer budget before declaring it hung.
CHAIN_WRITE_TIMEOUT = 180.0


async def get_subtensor():
    """Create async subtensor."""
    import bittensor as bt

    subtensor = bt.AsyncSubtensor(network=NETWORK)
    await asyncio.wait_for(subtensor.initialize(), timeout=120.0)
    return subtensor


async def close_subtensor(subtensor) -> None:
    """Best-effort close of an ``AsyncSubtensor``.

    Long-lived subtensors on the public Finney endpoint accumulate WebSocket
    state and eventually wedge — every RPC call into them hangs past our
    timeouts. The recovery path is to throw the connection away and open a
    fresh one. This helper makes sure the old WebSocket + its background
    recv task get released, otherwise they linger in the event loop and
    have been observed to degrade subsequently-opened replacements too.

    Errors are swallowed: the common case is closing a connection that's
    already broken, and we don't want close failures to prevent the caller
    from opening the replacement.
    """
    if subtensor is None:
        return
    try:
        await asyncio.wait_for(subtensor.close(), timeout=5.0)
    except Exception as e:
        logger.warning("close_subtensor swallowed error: %s", e)


async def read_block(substrate, block_hash: str | None) -> dict | None:
    """The block of this hash, or None when the node does not have it: its ``header``, with its ``hash``, and its
    ``extrinsics``, decoded with the types of the block's own runtime.

    The SDK's ``get_block`` may decode them with other types. The process shares the SDK's decoding classes (cyscale
    0.5.0): each belongs to the runtime it was last looked up for, and a struct looks its fields' classes up only
    once. So after a block of another runtime, or another connection, a block's calls can be read as what they are
    not, which raises at best. Here every class is given the block's types, then the block is decoded, and nothing is
    awaited in between."""
    from async_substrate_interface.errors import BlockNotFound
    from scalecodec.base import ScaleBytes

    if not block_hash:
        return None
    try:
        runtime = await substrate.init_runtime(block_hash=block_hash)
    except BlockNotFound:
        return None
    answer = await substrate.rpc_request("chain_getBlock", [block_hash])
    block = (answer.get("result") or {}).get("block")
    if not block:
        return None
    types, extrinsics = runtime.runtime_config, []
    for decoder in types.type_registry["types"].values():
        if decoder is not None and decoder.runtime_config is not types:
            decoder.runtime_config = types
    for encoded in block["extrinsics"]:
        extrinsic = types.create_scale_object("Extrinsic", ScaleBytes(encoded), metadata=runtime.metadata)
        extrinsic.decode(check_remaining=True)
        extrinsics.append(extrinsic)
    return {"header": {**block["header"], "hash": block_hash}, "extrinsics": extrinsics}


async def _subnet_emission(subtensor, netuid: int):
    """Read gross alpha and its independent miner and owner shares at one finalized head."""
    from async_substrate_interface.errors import StorageFunctionNotFound

    head = await asyncio.wait_for(subtensor.substrate.get_chain_finalised_head(), timeout=CHAIN_READ_TIMEOUT)
    info = await asyncio.wait_for(subtensor.subnet(netuid, block_hash=head), timeout=CHAIN_READ_TIMEOUT)
    try:
        stored = await asyncio.wait_for(
            subtensor.query_subtensor("SubnetEmissionWeights", params=[netuid], block_hash=head),
            timeout=CHAIN_READ_TIMEOUT,
        )
    except StorageFunctionNotFound:
        # Historical runtimes had only a global u16 owner cut and halved the remainder.
        stored = await asyncio.wait_for(
            subtensor.query_subtensor("SubnetOwnerCut", block_hash=head), timeout=CHAIN_READ_TIMEOUT,
        )
        cut = getattr(stored, "value", stored)
        if type(cut) is not int or not 0 <= cut <= 65535:
            raise ValueError("invalid legacy subnet owner cut")
        denominator = 2 * 65535
        owner, miner = 2 * cut, 65535 - cut
    else:
        # Burn, recycle, owner, validator, miner are absolute u64 parts. Gamma
        # lives in a separate map, so this vector need not sum to u64::MAX.
        parts = getattr(stored, "value", stored)
        denominator = (1 << 64) - 1
        if (not isinstance(parts, (list, tuple)) or len(parts) != 5
                or any(type(x) is not int or x < 0 for x in parts)
                or not 0 < sum(parts) <= denominator):
            raise ValueError("invalid subnet emission weights")
        owner, miner = parts[2], parts[4]
    gross_rao = info.alpha_out_emission.rao
    return info, {"alpha_out_per_block": gross_rao / 10**9, "owner_cut": owner / denominator,
                  "miner_alpha_per_block": (gross_rao * miner) / (denominator * 10**9), "netuid": int(netuid)}


async def miner_alpha_per_block(subtensor, netuid: int = NETUID) -> dict:
    """The miner slot's gross alpha emission per block, for pricing estimates."""
    _, emission = await _subnet_emission(subtensor, netuid)
    return emission


async def subnet_pool(subtensor, netuid: int = NETUID) -> dict:
    """Miner emission and the subnet's TAO/alpha reserve ratio at the same block."""
    info, emission = await _subnet_emission(subtensor, netuid)
    tao_in, alpha_in = float(info.tao_in), float(info.alpha_in)
    return {**emission, "tao_in": tao_in, "alpha_in": alpha_in,
            "alpha_price_tao": tao_in / alpha_in if alpha_in > 0 else None}


async def get_metagraph(subtensor, netuid: int = NETUID):
    """Get subnet metagraph."""
    return await asyncio.wait_for(subtensor.metagraph(netuid), timeout=CHAIN_READ_TIMEOUT)


async def get_neurons_lite(subtensor, netuid: int = NETUID):
    """Fetch the minimal per-neuron chain records for a subnet.

    Registration admission only needs each neuron's hotkey and coldkey.  The
    full metagraph additionally fetches mechanism and emission metadata, which
    can make an otherwise healthy registration refresh exceed its RPC budget.
    """
    return await asyncio.wait_for(
        subtensor.neurons_lite(netuid), timeout=CHAIN_READ_TIMEOUT,
    )


async def get_block_hash(subtensor, block_number: int) -> str:
    """Get block hash for a given block number."""
    return await asyncio.wait_for(
        subtensor.get_block_hash(block_number), timeout=CHAIN_READ_TIMEOUT,
    )


async def get_current_block(subtensor) -> int:
    """Get current block number."""
    return await asyncio.wait_for(subtensor.get_current_block(), timeout=CHAIN_READ_TIMEOUT)


async def blocks_until_next_epoch(
    subtensor,
    netuid: int,
    *,
    block: int | None = None,
) -> int | None:
    """Blocks remaining in the current epoch for ``netuid``.

    All validators of the same netuid see the same boundary because the
    underlying SDK formula is purely a function of (netuid, current_block,
    tempo). Passing ``block`` pins the calculation to the same chain snapshot
    used to derive the epoch identifier, avoiding a boundary race between two
    independent head reads.
    """
    kwargs = {"block": block} if block is not None else {}
    return await asyncio.wait_for(
        subtensor.blocks_until_next_epoch(netuid, **kwargs),
        timeout=CHAIN_READ_TIMEOUT,
    )


async def set_weights(
    subtensor,
    wallet,
    netuid: int,
    uids: list[int],
    weights: list[float],
) -> bool:
    """Submit weights on-chain.

    Returns True only when the chain reports success. A rejected extrinsic
    (no validator permit, rate limit, bad weights, etc.) does NOT raise — it
    comes back as ``ExtrinsicResponse(success=False, message=...)`` — so we
    inspect the response explicitly instead of trusting "no exception ==
    success".

    bittensor's own ``set_weights`` already retries transient failures up to
    ``max_attempts=5`` times across consecutive blocks, so external retry
    wrapping here would be redundant. Wrapped in a write-timeout so a
    wedged WebSocket can't hang the validator loop indefinitely; the
    caller is expected to reconnect on TimeoutError.
    """
    try:
        response = await asyncio.wait_for(
            subtensor.set_weights(
                wallet=wallet,
                netuid=netuid,
                uids=uids,
                weights=weights,
            ),
            timeout=CHAIN_WRITE_TIMEOUT,
        )
    except asyncio.TimeoutError:
        logger.error(
            "set_weights timed out after %.0fs — substrate WebSocket likely stalled",
            CHAIN_WRITE_TIMEOUT,
        )
        raise
    except Exception as e:
        logger.error("set_weights raised: %s", e, exc_info=True)
        return False

    success = bool(getattr(response, "success", False))
    if success:
        logger.info("set_weights OK — %d uids committed", len(uids))
        return True
    msg = getattr(response, "message", None) or "<no message>"
    err = getattr(response, "error", None)
    logger.error(
        "set_weights rejected by chain: %s (error=%r)", msg, err,
    )
    return False


def compute_window_randomness(
    block_hash: str | None,
    drand_randomness: str | None = None,
    drand_round: int | None = None,
) -> str:
    """Combine drand randomness (+ optional block hash) into a window seed.

    Including the round number prevents a miner from choosing a round
    whose randomness is favorable.

    As of v2.3 ``block_hash`` may be None — the drand-only path. Drand
    quicknet provides threshold-BLS unpredictability that doesn't require
    a chain-anchored mix to be secure. Dropping the block_hash decouples
    window randomness from substrate availability, so a flaky WebSocket
    no longer stalls window OPEN.
    """
    if drand_randomness:
        material = b""
        if block_hash is not None:
            material += bytes.fromhex(block_hash.replace("0x", ""))
        material += bytes.fromhex(drand_randomness)
        if drand_round is not None:
            material += drand_round.to_bytes(8, "big")
        return hashlib.sha256(material).hexdigest()
    if block_hash is None:
        raise ValueError(
            "compute_window_randomness requires either block_hash or drand_randomness"
        )
    return block_hash.replace("0x", "")


def compute_current_drand_round(
    timestamp_seconds: float, genesis_time: int, period: int,
) -> int:
    """Drand round currently in progress at the given UNIX timestamp.

    Validator calls this at submit-receipt time with `time.time()` to
    decide whether the round attached by the miner equals the round
    publishing at receipt — the v2.3 zero-tolerance check.
    """
    if timestamp_seconds < genesis_time:
        return 1
    return 1 + int((timestamp_seconds - genesis_time) // period)


def seconds_until_next_drand_boundary(
    timestamp_seconds: float, genesis_time: int, period: int,
) -> float:
    """Seconds remaining until the next drand round publishes.

    Returns 0.0 if ``timestamp_seconds`` is exactly at a round boundary.
    Otherwise returns ``period - (timestamp_seconds - genesis_time) % period``.
    Used by the validator to align window OPEN to a drand round boundary,
    so the randomness round about to publish is not pre-fetchable by
    miners (which is what enables the v30 pre-spam exploit).
    """
    if timestamp_seconds < genesis_time:
        return float(genesis_time - timestamp_seconds)
    elapsed = timestamp_seconds - genesis_time
    rem = elapsed % period
    if rem == 0:
        return 0.0
    return period - rem
