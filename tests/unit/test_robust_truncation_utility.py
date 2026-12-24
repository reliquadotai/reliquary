"""Exact robust valuation of uncertain rollout outcomes."""


import pytest

from reliquary.validator.difficulty_auction import difficulty_score, fractional_reward_lattice, gated_difficulty_utility, robust_uncertain_reward_utility  # noqa: E402


def test_gated_utility_matches_validator_sigma_boundary():
    assert gated_difficulty_utility([0.5] * 8, sigma_min=0.0) == 0.0

    below = [1.0, 1.0] + [0.0] * 6
    sigma = difficulty_score(below).reward_std
    assert gated_difficulty_utility(below, sigma_min=sigma + 1e-12) == 0.0
    assert (
        gated_difficulty_utility(
            below,
            sigma_min=sigma,
        )
        == difficulty_score(below).value
    )


def test_fractional_reward_lattice_is_exact_and_not_binary_only():
    assert fractional_reward_lattice(1) == (0.0, 1.0)
    assert fractional_reward_lattice(4) == (0.0, 0.25, 0.5, 0.75, 1.0)


def test_v4_missing_box_cannot_manufacture_a_non_degenerate_group():
    rewards = [1.0] * 15 + [0.0]

    assert gated_difficulty_utility(rewards, sigma_min=0.24) > 0.0
    assert robust_uncertain_reward_utility(
        rewards,
        sigma_min=0.24,
        uncertain_indices=(15,),
        attainable_rewards=(0.0, 1.0),
    ) == 0.0


def test_v4_genuine_frontier_group_survives_one_off_format_outcome():
    rewards = [1.0] * 4 + [0.0] * 12

    assert robust_uncertain_reward_utility(
        rewards,
        sigma_min=0.24,
        uncertain_indices=(15,),
        attainable_rewards=(0.0, 1.0),
    ) > 0.0


@pytest.mark.parametrize("total_tests", (0, -1, 1.5, True))
def test_fractional_lattice_rejects_invalid_denominators(total_tests):
    with pytest.raises(ValueError):
        fractional_reward_lattice(total_tests)


@pytest.mark.parametrize("sigma_min", (-0.1, float("inf"), float("nan")))
def test_gated_utility_rejects_invalid_sigma_thresholds(sigma_min):
    with pytest.raises(ValueError):
        gated_difficulty_utility([0.0, 1.0], sigma_min=sigma_min)
