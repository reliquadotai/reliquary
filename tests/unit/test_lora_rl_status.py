"""The managed loop's status documents: the per-order loop status and the runner's own."""
from __future__ import annotations

import asyncio
import json

from reliquary.lora_rl.status import (
    LOOP_SCHEMA, RUNNER_STATUS_KEY, LoopStatus, loop_key_path, read_loop_status, read_runner_status,
)


def _status():
    return LoopStatus(task_id="order-tinker-t1", state="running", step=12, last_checkpoint_at=1765800000.0,
                      restarts=[1765790000.0, 1765795000.0], failures=[1765795000.0],
                      outages=[(1765791000.0, 1765791600.0)], replayed_tokens=4096, reason=None,
                      written_at=1765800100.0)


def _getter(objects):
    async def get(key):
        return objects.get(key)
    return get


def test_round_trip():
    s = _status()
    document = s.to_document()
    assert document["schema"] == LOOP_SCHEMA
    assert LoopStatus.from_document(json.loads(json.dumps(document))) == s


def test_loop_key_path():
    assert loop_key_path("order-tinker-t1") == "rl/order-tinker-t1/loop.json"


def test_readers_on_missing_keys():
    get = _getter({})
    assert asyncio.run(read_runner_status(get)) is None
    assert asyncio.run(read_loop_status(get, "order-tinker-t1")) is None


def test_readers_on_written_keys():
    runner = {"grader_socket": True, "running": 1, "limit": 4, "written_at": 1765800000.0}
    s = _status()
    get = _getter({RUNNER_STATUS_KEY: json.dumps(runner).encode(),
                   loop_key_path(s.task_id): json.dumps(s.to_document()).encode()})
    assert asyncio.run(read_runner_status(get)) == runner
    assert asyncio.run(read_loop_status(get, s.task_id)) == s
