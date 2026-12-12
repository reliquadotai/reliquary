"""Smoke tests for reliquary.infrastructure.chain async wrappers."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.mark.asyncio
async def test_blocks_until_next_epoch_wraps_subtensor():
    """Wrapper delegates to subtensor.blocks_until_next_epoch under wait_for."""
    from reliquary.infrastructure import chain

    fake_sub = MagicMock()
    fake_sub.blocks_until_next_epoch = AsyncMock(return_value=42)

    result = await chain.blocks_until_next_epoch(fake_sub, netuid=81)
    assert result == 42
    fake_sub.blocks_until_next_epoch.assert_called_once_with(81)


@pytest.mark.asyncio
async def test_blocks_until_next_epoch_pins_explicit_block():
    """An explicit block keeps the SDK calculation on one chain snapshot."""
    from reliquary.infrastructure import chain

    fake_sub = MagicMock()
    fake_sub.blocks_until_next_epoch = AsyncMock(return_value=17)

    result = await chain.blocks_until_next_epoch(
        fake_sub, netuid=81, block=1_234_567,
    )
    assert result == 17
    fake_sub.blocks_until_next_epoch.assert_called_once_with(
        81, block=1_234_567,
    )


@pytest.mark.asyncio
async def test_blocks_until_next_epoch_timeout():
    """A hanging subtensor call surfaces as TimeoutError, not silent hang."""
    from reliquary.infrastructure import chain

    fake_sub = MagicMock()

    async def _hang(*_a, **_kw):
        await asyncio.sleep(3600)  # cancelled by wait_for in milliseconds
    fake_sub.blocks_until_next_epoch = _hang

    # Patch the timeout constant down to a tenth of a second for the test.
    original = chain.CHAIN_READ_TIMEOUT
    chain.CHAIN_READ_TIMEOUT = 0.1
    try:
        with pytest.raises(asyncio.TimeoutError):
            await chain.blocks_until_next_epoch(fake_sub, netuid=81)
    finally:
        chain.CHAIN_READ_TIMEOUT = original


class _TwoRuntimes:
    """A node whose blocks 0xaa and 0xbb run under two runtimes, as the SDK loads them, with the codec's own classes.
    Each block holds one extrinsic, whose call has the argument 7, in one byte under one runtime and in four under the
    other. ``SharedCall`` stands for the codec's ``Call``: one class for the whole process, which reads its argument
    with the types it was last given."""

    def __init__(self):
        from scalecodec.types import ScaleType

        self.call = type("SharedCall", (ScaleType,), {"process": lambda self: self.process_type("Argument").value})
        self.blocks = {"0xaa": (self._runtime("u8"), "0x07"), "0xbb": (self._runtime("u32"), "0x07000000")}

    @staticmethod
    def _runtime(argument):
        from scalecodec.base import RuntimeConfigurationObject
        from scalecodec.type_registry import load_type_registry_preset

        types = RuntimeConfigurationObject(ss58_format=42)
        types.clear_type_registry()
        types.update_type_registry(load_type_registry_preset(name="core"))
        types.update_type_registry_types({
            "Argument": argument, "Extrinsic": {"type": "struct", "type_mapping": [["call", "SharedCall"]]}})
        return SimpleNamespace(runtime_config=types, metadata=SimpleNamespace())

    async def init_runtime(self, block_hash):
        from async_substrate_interface.errors import BlockNotFound

        if block_hash not in self.blocks:
            raise BlockNotFound(block_hash)
        return self.blocks[block_hash][0]

    async def rpc_request(self, method, params):
        assert method == "chain_getBlock"
        await asyncio.sleep(0)                       # the other reads under way take their turn here
        return {"result": {"block": {"header": {"number": "0x1"}, "extrinsics": [self.blocks[params[0]][1]]}}}


@pytest.mark.asyncio
async def test_each_block_is_decoded_with_its_own_runtimes_types_whatever_was_read_before():
    from reliquary.infrastructure import chain

    node, order = _TwoRuntimes(), ["0xaa", "0xbb", "0xaa", "0xaa", "0xbb"]
    one_by_one = [await chain.read_block(node, block_hash) for block_hash in order]
    at_once = await asyncio.gather(*(chain.read_block(node, block_hash) for block_hash in order))
    for read in (one_by_one, at_once):
        assert [(block["header"], [extrinsic.value for extrinsic in block["extrinsics"]]) for block in read] == [
            ({"number": "0x1", "hash": block_hash}, [{"call": 7}]) for block_hash in order]


@pytest.mark.asyncio
async def test_a_block_the_node_does_not_have_is_none():
    from reliquary.infrastructure import chain

    node = _TwoRuntimes()
    assert await chain.read_block(node, "0xcc") is None
    # With no hash, a node answers for its best block: it is not asked.
    assert await chain.read_block(None, None) is None
    node.rpc_request = AsyncMock(return_value={"result": None})
    assert await chain.read_block(node, "0xaa") is None
