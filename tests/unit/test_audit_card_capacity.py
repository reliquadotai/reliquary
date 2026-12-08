"""A card's audit capacity is its speed at full load, measured once at start, not the throughput its leases happen to
give: under light load small leases and the round trips make a card look 2-3x slower than it is (2026-12-08: a 27B
card measured 3,525 tok/s while idle ~80 % of the time; ~7,500 at full load on the same build)."""
from __future__ import annotations

import pytest

from reliquary.validator.corpus_audit_executor import calibrate_capacity
from reliquary.validator.eval_control import PairedAuditDispatcher
from tests.unit.test_audit_executor_sizing import MODEL_A, MODEL_B, _Clock, _dispatcher


def test_capacity_is_timed_on_a_short_pass_after_a_two_row_warm_up():
    from reliquary.validator.corpus_audit_executor import CAPACITY_BATCH_TOKENS, CAPACITY_ROW_TOKENS

    calls, clock = [], _Clock()

    def score(rows, batch_tokens):
        calls.append(len(rows))
        clock.now += 5.0 if len(calls) == 1 else 2.0          # the warm-up compiles
        return None

    got = calibrate_capacity(score, vocab=1000, batch_tokens=65536, clock=clock)
    rows = CAPACITY_BATCH_TOKENS // CAPACITY_ROW_TOKENS
    assert calls == [2, rows]                                   # a few seconds, not two full batches
    assert got == pytest.approx(rows * (CAPACITY_ROW_TOKENS - 256) / 2.0)
    # A card whose batches are smaller than the timed pass times one batch.
    calls.clear()
    calibrate_capacity(score, vocab=1000, batch_tokens=8192, clock=clock)
    assert calls == [2, 8192 // CAPACITY_ROW_TOKENS]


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
