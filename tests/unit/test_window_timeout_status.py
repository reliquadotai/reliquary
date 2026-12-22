"""A timeout describes the market; a crash describes us."""

from __future__ import annotations


from reliquary.validator.emission_price import (
    outcome_from_archive,
    outcomes_by_environment_from_archive,
)

ENV_ORDER = ["openmathinstruct", "opencodeinstruct"]


def _record(status: str) -> dict:
    return {
        "window_status": status,
        "window_open_round": 0,
        "window_close_round": 1000,
        "collect_ready_round": None,
        "collect_ready_round_by_environment": {"math": None, "code": 400},
        "training_rounds": 0.0,
        "validation_rounds": 500.0,
    }


def test_an_aborted_window_carries_no_price_signal():
    assert outcome_from_archive(_record("aborted")) is None
    assert outcomes_by_environment_from_archive(_record("aborted")) is None


def test_a_timed_out_window_carries_its_signal():
    outcomes = outcomes_by_environment_from_archive(_record("timed_out"))

    assert outcomes is not None
    assert outcomes["math"].filled is False
    assert outcomes["code"].filled is True


def test_a_timed_out_window_yields_no_ratio_for_anyone():
    """No training ran, so the denominator is undefined. Shortage is carried
    by `filled`, and inventing a denominator would inflate the ratio exactly
    on the worst windows."""
    outcomes = outcomes_by_environment_from_archive(_record("timed_out"))

    assert outcomes["math"].ratio is None
    assert outcomes["code"].ratio is None


def test_a_completed_window_does_yield_a_ratio():
    outcomes = outcomes_by_environment_from_archive(_record("completed"))

    assert outcomes["code"].ratio is not None


def test_a_completed_window_still_carries_its_signal():
    assert outcomes_by_environment_from_archive(_record("completed")) is not None


