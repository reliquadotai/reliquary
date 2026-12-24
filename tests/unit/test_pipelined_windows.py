"""Pipelined window collection (v2) — orchestration units.

The loop itself is integration-scale; these tests pin the load-bearing
pieces: the flag default, routing/state ownership of the parameterized GPU
half (a stashed window's half must not touch the collecting window's
routing or FSM state), the serial-beat publication forecast, and the
tombstone helper's explicit-batchers + per-window dedup semantics.
"""
import asyncio


def test_flag_defaults_off():
    from reliquary.constants import PIPELINED_WINDOWS
    assert PIPELINED_WINDOWS is False


def _run(coro):
    return asyncio.run(coro)
