from collections import Counter

import pytest

from reliquary.tinker_market import registry_rl
from reliquary.tinker_market.registry_rl import MixSchedule, parse_mix


def test_a_mix_is_normalized_and_refuses_bad_entries():
    assert parse_mix("a:3, b:1") == {"a": 0.75, "b": 0.25}
    assert parse_mix("a") == {"a": 1.0}
    for bad in ("", "a:0", "a:1,a:2", ":1", "a:-1"):
        with pytest.raises(ValueError):
            parse_mix(bad)


def test_each_env_walks_all_its_problems_in_a_seeded_order():
    schedule = MixSchedule({"a": 12, "b": 7}, {"a": 0.5, "b": 0.5}, seed=3)
    for name, n in (("a", 12), ("b", 7)):
        walk = [schedule.env_order(name, p) for p in range(n)]
        assert sorted(walk) == list(range(n)), "a permutation: every problem once per pass"
    assert MixSchedule({"a": 12, "b": 7}, {"a": 0.5, "b": 0.5}, seed=4).env_order("a", 0) != \
        schedule.env_order("a", 0) or schedule.env_order("a", 1) != \
        MixSchedule({"a": 12, "b": 7}, {"a": 0.5, "b": 0.5}, seed=4).env_order("a", 1)


def test_a_batch_is_deterministic_and_follows_the_weights():
    schedule = MixSchedule({"math": 1000, "code": 1000}, {"math": 0.8, "code": 0.2})
    assert schedule.batch(5, 32) == MixSchedule({"math": 1000, "code": 1000}, {"math": 0.8, "code": 0.2}).batch(5, 32)
    counts = Counter(name for i in range(50) for name, _ in schedule.batch(i, 32))
    assert 0.75 < counts["math"] / 1600 < 0.85


def test_only_single_turn_environments_are_served(monkeypatch):
    class SingleTurn:
        def __len__(self):
            return 3

        def get_problem(self, i):
            return {"prompt": "p", "ground_truth": 1}

        def compute_reward(self, problem, completion):
            return 1.0

    class Episode:
        pass

    import reliquary.environment as environment

    monkeypatch.setattr(environment, "load_environment", lambda name: SingleTurn() if name == "st" else Episode())
    assert list(registry_rl.load_single_turn(["st"])) == ["st"]
    with pytest.raises(ValueError, match="single-turn"):
        registry_rl.load_single_turn(["ep"])
