"""Work units of the per-base market (LoRA market phase 1)."""
from __future__ import annotations

import pytest

from reliquary.base_market.work import band_factor, expected_units, input_to_compute, job_units, sequence_units
from reliquary.models.spec import MarketFactors

Q4 = MarketFactors((8192, 32768, 65536), (1.00, 2.05, 3.06, 5.45), 0.076)


def test_band_edges_are_inclusive():
    assert band_factor(Q4, 8192) == 1.00
    assert band_factor(Q4, 8193) == 2.05
    assert band_factor(Q4, 65536) == 3.06
    assert band_factor(Q4, 65537) == 5.45


def test_sequence_band_is_read_on_final_length():
    assert sequence_units(Q4, 8000, 500) == 500 * 2.05


def test_input_counted_once_per_job():
    assert job_units(Q4, 1000, [500] * 8, 1000) == pytest.approx([500 + 76.0] + [500.0] * 7)


def test_handoff_example_first_turn():
    assert sum(job_units(Q4, 50_000, [1000], 50_000)) == pytest.approx(1000 * 3.06 + 50_000 * 0.076)


def test_first_turn_counts_whole_prompt():
    assert input_to_compute(50_000, turn=0, prev_miner=None, miner="a", prev_context_len=0) == 50_000


def test_later_turn_same_miner_counts_new_tokens():
    assert input_to_compute(53_000, turn=1, prev_miner="a", miner="a", prev_context_len=51_000) == 2000


def test_later_turn_other_miner_counts_all():
    assert input_to_compute(53_000, turn=1, prev_miner="a", miner="b", prev_context_len=51_000) == 53_000


def test_expected_units_is_the_worst_case():
    assert expected_units(Q4, 1000, 500, 8, 1000) == pytest.approx(8 * 500 * 1.00 + 76.0)
