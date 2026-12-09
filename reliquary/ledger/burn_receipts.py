"""Publish the finalized burn of a credited surplus move without the burner's key or journal."""

from __future__ import annotations

import json
import os
from pathlib import Path

from reliquary.ledger.obligations import utc_day
from reliquary.ledger.payout import (
    BATCH_FINALIZED,
    KIND_BURN,
    MODE_EXECUTE,
    PAYOUT_RECEIPT_SCHEMA,
    close_receipt,
)
from reliquary.ledger.payout_chain import SubtensorPayoutChain, hash_hex
from reliquary.ledger.receipts import publish, published_batches
from reliquary.signer.payout_burn import BURNED, BurnConfig, SubtensorBurnChain, read_burn, read_credit


async def check_burn_link(subtensor, receipt, batch) -> str | None:
    """Independently check the credited amount, direct burn, signer and nonce against the chain."""
    credit = batch["burn_credit"]
    config = BurnConfig(netuid=int(receipt["netuid"]), collector_coldkey=receipt["collector_coldkey"],
                        collector_hotkey=receipt["collector_hotkey"], account=credit["account"],
                        payer=receipt["payer"], network="", key_file="", state_dir="")
    payout = SubtensorPayoutChain(subtensor, netuid=config.netuid, collector_coldkey=config.collector_coldkey,
                                  collector_hotkey=config.collector_hotkey, payer=config.payer)
    burner = SubtensorBurnChain(subtensor, None, config)
    found = await burner.extrinsic_at(credit["transfer_block"], credit["transfer_hash"])
    amount, _ = read_credit(found, config)
    if amount != credit["credited_rao"]:
        return "the chain does not show the credited amount of the linked transfer"
    block, digest = batch["block_number"], batch["extrinsic_hash"]
    origin = await payout.extrinsic_origin(digest, block)
    if origin is None or (origin["signer"], origin["call"], origin["nonce"]) != (
            config.account, "SubtensorModule.burn_alpha", batch["nonce"]):
        return "the linked burn's signer, call or nonce differs on the chain"
    found = await burner.extrinsic_at(block, digest)
    if found is None or read_burn(found, config, batch["burn_rao"])[0] != BURNED:
        return "the chain does not show the amount burned by the linked extrinsic"
    return None


async def observe_burn(move: dict, *, through: int, payout, burner, config: BurnConfig) -> dict | None:
    """Find the only burn-account signature between a credit and the next credit or finalized head."""
    digest = hash_hex(move.get("extrinsic_hash"))
    start = move["block_number"]
    if digest is None or start >= through:
        return None
    account = config.account
    before = await payout.account_nonce(account, start)
    if await payout.account_nonce(account, through) != before + 1:
        return None
    low, high = start, through
    while high - low > 1:
        block = (low + high) // 2
        if await payout.account_nonce(account, block) > before:
            high = block
        else:
            low = block

    credit, _ = read_credit(await burner.extrinsic_at(start, digest), config)
    if credit is None or abs(credit - int(move["burn_rao"])) > 1:
        return None
    if (await payout.account_stake_rao(account, start - 1) > config.residue_rao
            or await payout.account_stake_rao(account, high) > config.residue_rao):
        return None

    block = await payout.block_read(high)
    indices = {event["index"] for event in block["events"]
               if event.get("module") == "SubtensorModule" and event.get("event") == "AlphaBurned"
               and event.get("index") is not None}
    matches = []
    for index in sorted(indices):
        burn_hash = block["extrinsics"][index]["extrinsic_hash"]
        origin = await payout.extrinsic_origin(burn_hash, high)
        if origin is None or (origin["signer"], origin["call"], origin["nonce"]) != (
                account, "SubtensorModule.burn_alpha", before):
            continue
        found = await burner.extrinsic_at(high, burn_hash)
        if found is None:
            continue
        state, amount, why = read_burn(found, config, credit)
        if state != BURNED and amount is not None and 0 < amount and abs(amount - credit) <= 1:
            state, amount, why = read_burn(found, config, amount)
        if state == BURNED:
            matches.append({
                "batch_id": f"burn-credit-{digest[2:]}", "kind": KIND_BURN, "state": BATCH_FINALIZED,
                "extrinsic_hash": burn_hash, "block_number": high, "block_hash": block["hash"], "nonce": before,
                "burn_rao": amount, "transfers": [], "detail": why,
                "events": [{"module": "SubtensorModule", "event": "AlphaBurned",
                            "attributes": [account, config.collector_hotkey, amount, config.netuid]}],
                "burn_credit": {"transfer_hash": digest, "transfer_block": start, "credited_rao": credit,
                                "account": account},
            })
    if len(matches) != 1:
        return None
    at = await payout.block_time(high)
    return close_receipt({
        "schema": PAYOUT_RECEIPT_SCHEMA, "mode": MODE_EXECUTE, "pass_day": utc_day(at).isoformat(),
        "as_of": at, "netuid": config.netuid, "collector_coldkey": config.collector_coldkey,
        "collector_hotkey": config.collector_hotkey, "payer": config.payer, "stopped": None,
        "unreported": [], "recovered": [], "batches": matches,
    })


async def publish_burn_receipts(moves: list[dict], directory: Path, subtensor, config: BurnConfig, *,
                                bucket: str | None, credentials: dict) -> None:
    """Publish with the existing payout publisher. Keep a deterministic local outbox for retries."""
    payout = SubtensorPayoutChain(subtensor, netuid=config.netuid, collector_coldkey=config.collector_coldkey,
                                  collector_hotkey=config.collector_hotkey, payer=config.payer)
    burner = SubtensorBurnChain(subtensor, None, config)
    directory = directory / "burn-settlements"
    listed = await published_batches(bucket=bucket, **credentials)
    head = await payout.finalized_block()
    moves = sorted((move for move in moves if type(move.get("block_number")) is int),
                   key=lambda move: move["block_number"])
    for i, move in enumerate(moves):
        digest = hash_hex(move.get("extrinsic_hash"))
        if move["state"] != BATCH_FINALIZED or digest not in listed:
            continue
        path = directory / f"burn-credit-{digest[2:]}.json"
        if path.exists():
            continue
        through = min(head, moves[i + 1]["block_number"] - 1) if i + 1 < len(moves) else head
        receipt = await observe_burn(move, through=through, payout=payout, burner=burner, config=config)
        if receipt is not None:
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as output:
                json.dump(receipt, output, indent=1, sort_keys=True)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            temporary.replace(path)
    await publish(directory.glob("*.json"), execute=True, bucket=bucket, **credentials)
