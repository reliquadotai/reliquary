from dataclasses import dataclass

import pytest

from reliquary.validator.difficulty_auction import difficulty_score  # noqa: E402


@dataclass
class FakeRollout:
    reward: float


def test_binary_curve_peaks_at_two_of_eight():
    scores = {
        k: difficulty_score([1.0] * k + [0.0] * (8 - k)).value
        for k in range(9)
    }

    assert max(scores, key=scores.get) == 2
    assert scores[2] > scores[6]
    assert scores[0] == scores[8] == 0.0


@pytest.mark.parametrize(
    "rewards",
    ([float("nan"), 0.0], [-0.1, 1.0], [0.0, 1.1]),
)
def test_invalid_reward_domain_is_not_silently_ranked(rewards):
    with pytest.raises(ValueError):
        difficulty_score(rewards)
