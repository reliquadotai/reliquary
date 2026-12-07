"""reliquary.corpus.audit_capacity: a task's audit cards from what its miners produce (and its target), and a
model's cards as the sum of its tasks'."""
from __future__ import annotations

import pytest

from reliquary.corpus.audit_capacity import (
    MIN_PRODUCED_TOKENS, V_FLOOR, TaskRates, model_cards, task_cards,
)


def test_rates_over_the_window():
    rates = TaskRates(window_seconds=3600)
    rates.observe(0, validated_tokens=0, produced_tokens=0)
    rates.observe(600, validated_tokens=60_000, produced_tokens=100_000)
    assert rates.validated_per_minute() == pytest.approx(6_000)
    assert rates.produced_per_second() == pytest.approx(100_000 / 600)
    assert rates.validation_rate() == pytest.approx(0.6)


def test_old_samples_leave_the_window():
    rates = TaskRates(window_seconds=3600)
    rates.observe(0, validated_tokens=0, produced_tokens=0)
    rates.observe(3000, validated_tokens=1_000_000, produced_tokens=1_000_000)
    rates.observe(7000, validated_tokens=1_100_000, produced_tokens=1_400_000)
    # The window starts at the newest sample older than 3600 s before 7000: the one at 3000.
    assert rates.validation_rate() == pytest.approx(100_000 / 400_000)
    assert rates.validated_per_minute() == pytest.approx(100_000 / 4000 * 60)


def test_no_rate_before_enough_was_produced():
    rates = TaskRates()
    assert rates.validation_rate() is None and rates.validated_per_minute() is None
    rates.observe(0, validated_tokens=0, produced_tokens=0)
    rates.observe(60, validated_tokens=10, produced_tokens=MIN_PRODUCED_TOKENS - 1)
    assert rates.validation_rate() is None


def test_unknown_validated_tokens_are_skipped():
    rates = TaskRates()
    rates.observe(0, validated_tokens=None, produced_tokens=0)
    rates.observe(600, validated_tokens=None, produced_tokens=200_000)
    assert rates.validation_rate() is None
    assert rates.produced_per_second() == pytest.approx(200_000 / 600)


def test_a_task_without_target_wants_what_its_supply_needs_up_to_its_cap():
    # 2,000 tok/s produced, 40 % audited, one card audits 400 tok/s: 2 cards.
    assert task_cards(card_tps=400, q=0.4, supply_tps=2000, v=None, target_per_minute=None, cap=3) == pytest.approx(2.0)
    assert task_cards(card_tps=400, q=0.4, supply_tps=2000, v=None, target_per_minute=None, cap=1) == pytest.approx(1.0)


def test_a_target_lowers_the_need_to_what_it_takes_and_counts_the_validation_rate():
    # 30,000 validated tok/min at v = 0.5: 1,000 tok/s produced, q 0.4 → 400 tok/s audited → 1 card of 400.
    assert task_cards(card_tps=400, q=0.4, supply_tps=2000, v=0.5, target_per_minute=30_000, cap=3) == pytest.approx(1.0)
    # The target cannot ask more than the miners supply.
    assert task_cards(card_tps=400, q=0.4, supply_tps=500, v=0.5, target_per_minute=30_000, cap=3) == pytest.approx(0.5)
    # A tiny validation rate is floored.
    need = task_cards(card_tps=400, q=1.0, supply_tps=1e9, v=0.0, target_per_minute=600, cap=10)
    assert need == pytest.approx(10 / V_FLOOR / 400)


def test_a_target_without_measured_supply_still_sizes():
    assert task_cards(card_tps=400, q=1.0, supply_tps=None, v=None, target_per_minute=24_000, cap=3) == pytest.approx(1.0)


@pytest.mark.parametrize("kw", [
    dict(card_tps=None, q=0.4, supply_tps=2000, v=None, target_per_minute=None, cap=3),
    dict(card_tps=0, q=0.4, supply_tps=2000, v=None, target_per_minute=None, cap=3),
    dict(card_tps=400, q=0.4, supply_tps=None, v=None, target_per_minute=None, cap=3),
])
def test_unknown_need(kw):
    assert task_cards(**kw) is None


def test_model_cards_sum_the_tasks_and_round_once():
    assert model_cards([0.6, 0.6, 0.6], max_executors=3) == 2
    assert model_cards([1.0, 1.0], max_executors=3) == 2
    assert model_cards([2.0, 1.0, 1.0], max_executors=3) == 3
    assert model_cards([0.0, 0.01], max_executors=3) == 1
    assert model_cards([None, 1.5], max_executors=3) == 2
    assert model_cards([None, None], max_executors=3) is None
    assert model_cards([], max_executors=3) is None
