"""A restart resumes the price walk from the archives instead of starting over."""

from __future__ import annotations

import json


from reliquary.validator.emission_price import PRODUCTION_PRICE_PARAMS, restore_walk

PARAMS = PRODUCTION_PRICE_PARAMS

# (window_status, window readiness offset, per-environment readiness offsets).
# Mixes fast fills, a timed-out window, a starved environment, an environment
# missing from one window, and a slow fill that holds.
SCRIPT = [
    ("completed", 20, {"math": 20, "code": 15}),
    ("completed", 25, {"math": 25, "code": 10}),
    ("timed_out", 30, {"math": 30, "code": 12}),
    ("completed", None, {"math": None, "code": 14}),
    ("completed", 22, {"math": 22}),
    ("completed", 18, {"math": 18, "code": 11}),
    ("completed", 200, {"math": 200, "code": 190}),
    ("completed", 21, {"math": 21, "code": 9}),
]


def _signal(index, ready, ready_by_environment):
    open_round = 1000 + index * 336
    return {
        "window_open_round": open_round,
        "window_close_round": open_round + 244,
        "collect_ready_round": None if ready is None else open_round + ready,
        "collect_ready_round_by_environment": {
            environment: None if offset is None else open_round + offset
            for environment, offset in ready_by_environment.items()
        },
    }


def _walk(service, script, start_index=0):
    """Run the live walk and return the archives it would have written."""
    records = []
    for offset, (status, ready, by_environment) in enumerate(script):
        index = start_index + offset
        signal = _signal(index, ready, by_environment)
        shadow = service._advance_price_shadow(signal, window_status=status)
        record = {"window_start": index, "window_status": status, **signal}
        if shadow:
            record["emission_price_shadow"] = shadow
        records.append(json.loads(json.dumps(record)))
    return records


def test_archives_without_a_price_start_a_fresh_walk():
    walk = restore_walk([{"window_start": 1, "window_status": "completed"}], PARAMS)

    assert walk.state is None
    assert walk.states_by_environment == {}
    assert list(walk.history) == []
    assert walk.latest_shadow is None


class _Server:
    _price_view = None
