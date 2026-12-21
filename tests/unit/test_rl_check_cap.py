"""The episode intake's in-flight check cap follows the groups a hotkey can submit (yield quota)."""
from types import SimpleNamespace

import pytest

attest = pytest.importorskip("reliquary_sandbox.attest")

from reliquary.validator import episode_intake  # noqa: E402
from reliquary.validator.episode_intake import EpisodeGroupIntake  # noqa: E402
from tests.unit.test_episode_intake import NOW  # noqa: E402


def intake(checks_allowed=None, **kwargs):
    sessions = SimpleNamespace(policy=SimpleNamespace(claim_ttl_s=10**6))
    return EpisodeGroupIntake(checkers={}, precommits=lambda sha: None, directory=lambda now: None,
                              token_verifier=None, sessions=sessions, seen=frozenset,
                              checks_allowed=checks_allowed, **kwargs)


def groups(n):
    """A hook: every hotkey can submit ``n`` groups."""
    return lambda hotkey, received: frozenset(f"p{k}" for k in range(n))


def per_hotkey(counts):
    return lambda hotkey, received: frozenset(f"{hotkey}-p{k}" for k in range(counts.get(hotkey, 0)))


def submittable(i, hotkey):
    return None if i._checks_allowed is None else len(i._checks_allowed(hotkey, NOW))


def started(i, hotkey, operator, n):
    sub = submittable(i, hotkey)
    return sum(i._rate_refusal(hotkey, i._owner(hotkey, operator), operator=operator, submittable=sub) is None
               for _ in range(n))


def checked_in_a_minute(i, hotkey, n):
    """Checks started (each ended at once, so only the per-minute budget can refuse) out of ``n``."""
    count = 0
    for _ in range(n):
        if i._rate_refusal(hotkey, i._owner(hotkey, None), submittable=submittable(i, hotkey)) is None:
            i._check_ended(i._owner(hotkey, None))
            count += 1
    return count


def test_one_operators_hotkeys_together_leave_a_slot_to_the_others():
    i = intake(groups(2))
    assert started(i, "5A", "cold", 5) + started(i, "5B", "cold", 5) == i._max_running - 1
    assert i._rate_refusal("5B", "5B", operator="cold", submittable=2) == ("episode_checks_in_flight",
                                                             {"operator_in_flight": 2, "max": 2})
    assert started(i, "5C", "warm", 1) == 1


def test_an_operators_slot_comes_back_when_any_of_its_checks_ends():
    i = intake(groups(2))
    assert started(i, "5A", "cold", 1) + started(i, "5B", "cold", 1) == 2
    i._check_ended("5A")
    assert i._op_in_flight == {"cold": 1} and i._op_of == {"5B": ["cold"]}
    assert started(i, "5C", "cold", 2) == 1
    i._check_ended("5B")
    i._check_ended("5C")
    assert i._op_in_flight == {} and i._op_of == {} and i._in_flight == {}


def test_without_the_hook_the_cap_is_the_per_operator_one():
    i = intake()
    assert i._owner("5A", "cold") == "cold"
    assert started(i, "5A", "cold", 1) + started(i, "5B", "cold", 5) == 2
    assert i._op_in_flight == {} and i._op_of == {}               # the operator count is the hook's only


def test_a_hotkey_checks_as_many_groups_at_once_as_it_can_submit():
    i = intake(per_hotkey({"5Big": 3}), max_checks_running=5)
    assert i._owner("5Big", "cold") == "5Big"                   # keyed by hotkey: the operator is not read
    assert started(i, "5Big", "cold", 10) == 3
    assert i._rate_refusal("5Big", "5Big", submittable=3)[0] == "episode_checks_in_flight"
    assert started(i, "5Junk", "cold", 5) == 0                  # nothing to submit: no check slot


def test_ten_hotkeys_get_the_check_slots_one_hotkey_with_their_groups_gets():
    one = intake(groups(10), max_checks_running=20)
    ten = intake(groups(1), max_checks_running=20)
    alone = started(one, "5One", None, 20)
    split = sum(started(ten, f"5S{n}", None, 2) for n in range(10))
    assert alone == split == 10


def test_one_check_slot_is_always_left_to_the_others():
    i = intake(groups(5))
    assert started(i, "5Big", None, 10) == i._max_running - 1 == episode_intake.MAX_CHECKS_RUNNING - 1
    assert i._rate_refusal("5Big", "5Big", submittable=5) == ("episode_checks_in_flight", {"in_flight": 2, "max": 2})
    assert started(i, "5Other", None, 1) == 1


def test_a_finished_check_frees_its_slot():
    i = intake(groups(1))
    assert started(i, "5A", None, 2) == 1
    i._check_ended("5A")
    assert started(i, "5A", None, 1) == 1


def test_the_per_minute_budget_scales_with_the_hotkeys_allocation():
    scale = {"5Big": 3.0}
    i = intake(groups(5), max_checks_per_minute=2, checks_scale=lambda hotkey: scale.get(hotkey, 1.0))
    assert checked_in_a_minute(i, "5Big", 20) == 6
    assert i._rate_refusal("5Big", "5Big", submittable=5) == ("episode_rate", {"per_minute": 6, "max": 6})
    assert checked_in_a_minute(i, "5Small", 20) == 2               # scale 1: the intake's own budget
    # The budget holds no slot: a big budget still holds at most max_running - 1 checks at once.
    j = intake(groups(5), checks_scale=lambda hotkey: 100.0)
    assert started(j, "5Big", None, 10) == j._max_running - 1


def test_without_a_scale_the_budget_is_the_same_for_every_hotkey():
    i = intake(groups(5), max_checks_per_minute=2)
    assert checked_in_a_minute(i, "5Big", 20) == 2


def test_an_intake_needs_two_check_slots_at_least():
    with pytest.raises(ValueError, match="max_checks_running"):
        intake(groups(1), max_checks_running=1)
