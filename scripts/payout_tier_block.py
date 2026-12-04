"""Print the activation block for the next payout tier, read-only.

A tier takes effect at the first epoch whose id (the block of its boundary) is at or after its
activation block (``reliquary.constants.payout_fraction``). Every validator with a permit must hold
the release first, so the block is at least two tempos after the finalized head when the release
merges (docs/runbooks/collector-payouts.md, section 3). Run this right before the merge:

    python scripts/payout_tier_block.py --network finney --netuid 81

It reads the finalized head, the subnet's tempo and its next epoch boundary, and prints the block
and the epoch the tier would take effect at. It signs and sends nothing.
"""

from __future__ import annotations

import argparse
import asyncio

BLOCK_SECONDS = 12


def activation_block(head: int, tempo: int, *, tempos: int = 2, margin_blocks: int = 150) -> int:
    """The earliest block a tier may name: ``tempos`` full epochs (tempo + 1 blocks each) and a
    margin for the merge and the image build after ``head``."""
    if head < 0 or tempo <= 0 or tempos < 2 or margin_blocks < 0:
        raise ValueError("a finalized head >= 0, a tempo > 0, at least two tempos and a margin >= 0")
    return head + tempos * (tempo + 1) + margin_blocks


def first_epoch_at_or_after(block: int, next_boundary: int, tempo: int) -> int:
    """The id of the first epoch boundary at or after ``block``, boundaries every tempo + 1 blocks
    from ``next_boundary``."""
    if block <= next_boundary:
        return next_boundary
    period = tempo + 1
    return next_boundary + -(-(block - next_boundary) // period) * period


async def _read(network: str, netuid: int) -> tuple[int, int, int]:
    import bittensor as bt

    subtensor = bt.AsyncSubtensor(network=network)
    await subtensor.initialize()
    try:
        head_hash = await subtensor.substrate.get_chain_finalised_head()
        head = int(await subtensor.substrate.get_block_number(head_hash))
        tempo = int(await subtensor.tempo(netuid, block_hash=head_hash))
        until = int(await subtensor.blocks_until_next_epoch(netuid, block_hash=head_hash))
        return head, tempo, head + until
    finally:
        await subtensor.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--network", default="finney")
    parser.add_argument("--netuid", type=int, default=81)
    parser.add_argument("--tempos", type=int, default=2, help="full tempos after the head, at least 2")
    parser.add_argument("--margin-blocks", type=int, default=150, help="blocks for the merge and the build")
    args = parser.parse_args()
    head, tempo, boundary = asyncio.run(_read(args.network, args.netuid))
    block = activation_block(head, tempo, tempos=args.tempos, margin_blocks=args.margin_blocks)
    epoch = first_epoch_at_or_after(block, boundary, tempo)
    print(f"finalized head {head}, tempo {tempo}, next epoch boundary {boundary}")
    print(f"activation block {block} (about {(block - head) * BLOCK_SECONDS / 3600:.1f} h from the head); "
          f"first epoch routed: {epoch} (about {(epoch - head) * BLOCK_SECONDS / 3600:.1f} h)")


if __name__ == "__main__":
    main()
