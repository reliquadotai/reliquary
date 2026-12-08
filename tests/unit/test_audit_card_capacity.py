"""A card's audit capacity is its speed at full load, measured once at start, not the throughput its leases happen to
give: under light load small leases and the round trips make a card look 2-3x slower than it is (2026-12-08: a 27B
card measured 3,525 tok/s while idle ~80 % of the time; ~7,500 at full load on the same build)."""
from __future__ import annotations

import pytest

from reliquary.validator.corpus_audit_executor import calibrate_capacity
from reliquary.validator.eval_control import PairedAuditDispatcher
from tests.unit.test_audit_executor_sizing import MODEL_A, MODEL_B, _Clock, _dispatcher


def test_capacity_is_the_completion_tokens_per_second_of_the_second_full_batch():
    calls, clock = [], _Clock()

    def score(rows, batch_tokens):
        calls.append(sum(len(t) - p for t, p, *_ in rows))
        clock.now += 30.0 if len(calls) == 1 else 8.0        # the first run compiles
        return None

    got = calibrate_capacity(score, vocab=1000, batch_tokens=65536, clock=clock)
    assert len(calls) == 2
    assert got == pytest.approx(calls[1] / 8.0)
    assert calls[1] >= 0.5 * 65536                               # a full batch of completions


def test_the_control_sizes_on_the_capacity_its_cards_announce():
    clock = _Clock()
    d = _dispatcher(clock)
    d.live_executors = lambda model: [{"executor_id": "x"}, {"executor_id": "y"}] if model == MODEL_A else []
    d.heartbeat("x", None, {"loaded": True, "capacity_tokens_per_second": 7400})
    d.heartbeat("y", None, {"loaded": True, "capacity_tokens_per_second": 7800})
    assert d.audit_speed(MODEL_A) == pytest.approx(7600)        # the median of its live cards
    assert d.audit_pace(MODEL_A)[0] == pytest.approx(2 * 7600)
    # No live card announcing a capacity (an older executor): the measure, last measure or prior, as before.
    assert d.audit_speed(MODEL_B) is None


@pytest.mark.parametrize("value", [0, -5, "fast", True, None])
def test_a_capacity_that_does_not_read_is_ignored(value):
    clock = _Clock()
    d = _dispatcher(clock)
    d.live_executors = lambda model: [{"executor_id": "x"}]
    d.heartbeat("x", None, {"loaded": True, "capacity_tokens_per_second": value})
    assert d.audit_speed(MODEL_A) is None          # unmeasured, and "org/a" gives no size for a prior
