"""Warm recovery must retain the cold recovery result and failure boundaries."""
import asyncio
import gzip
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize("fields,limit", [(None, 4), (("window_start",), 1)])
async def test_archive_downloads_overlap_but_remain_bounded_and_ordered(monkeypatch, fields, limit):
    from reliquary.infrastructure import storage

    active = peak = 0

    async def get_object(*, Bucket, Key):
        nonlocal active, peak
        window = int(Key.split("window-")[1].split(".")[0])
        active += 1
        peak = max(peak, active)

        async def read():
            nonlocal active
            await asyncio.sleep(.005 * (4 - window % 4))
            active -= 1
            return gzip.compress(json.dumps({"window_start": window}).encode())

        return {"Body": SimpleNamespace(read=read, close=lambda: None)}

    context = AsyncMock()
    context.__aenter__.return_value.get_object = get_object
    monkeypatch.setattr(storage, "get_s3_client", lambda **kw: context)
    result = await storage.list_recent_datasets(9, 8, strict=True, fields=fields)
    assert [row["window_start"] for row in result] == list(range(1, 9))
    assert peak == limit and active == 0


@pytest.mark.asyncio
async def test_archive_failure_cancels_other_downloads_before_client_close(monkeypatch):
    from reliquary.infrastructure import storage

    active = 0

    async def get_object(*, Bucket, Key):
        nonlocal active
        active += 1
        try:
            if "window-1." in Key:
                await asyncio.sleep(.01)
                raise ValueError("broken archive")
            await asyncio.Event().wait()
        finally:
            active -= 1

    context = AsyncMock()
    context.__aenter__.return_value.get_object = get_object

    async def closed(*args):
        assert active == 0

    context.__aexit__.side_effect = closed
    monkeypatch.setattr(storage, "get_s3_client", lambda **kw: context)
    with pytest.raises(ValueError, match="broken archive"):
        await asyncio.wait_for(storage.list_recent_datasets(5, 4, strict=True), 1)
