"""A read cancelled by a sibling's timeout is a failed read; the caller's own cancellation is not."""

import asyncio

import pytest

from reliquary.ledger.payout_chain import ChainReadError, SubtensorPayoutChain


def _chain():
    return SubtensorPayoutChain(None, netuid=81, collector_coldkey="c", collector_hotkey="h")


def test_a_shared_read_cancelled_by_another_reader_is_a_read_error():
    async def run():
        shared = asyncio.get_running_loop().create_future()

        async def read():
            return await shared

        reader = asyncio.create_task(_chain()._read(read()))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        shared.cancel()
        with pytest.raises(ChainReadError):
            await reader

    asyncio.run(run())


def test_the_callers_own_cancellation_still_cancels():
    async def run():
        reader = asyncio.create_task(_chain()._read(asyncio.sleep(60)))
        await asyncio.sleep(0.01)
        reader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader

    asyncio.run(run())
