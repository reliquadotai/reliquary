"""A validator that cannot find itself in the registry does not run."""

from __future__ import annotations


from reliquary.environment.abi import canonical_sha256
from reliquary.shared.task_registry import MECHANISM_RL_DISCOVERED_PRICE, TaskEntry

CONTRACT = {"model_id": "demo", "environments": {"math": {}, "code": {}}}
DIGEST = canonical_sha256(CONTRACT)
PARAMS = {
    "start": 1.0, "decay": 0.99, "rounds_per_step": 1000,
    "deadband": 0.80, "snap": 1.20, "floor": 0.05, "cap": 0.6,
    "median_rounds": 4800, "last_good_fills": 50,
}


def _entry(**overrides) -> TaskEntry:
    base = dict(
        task_id="default",
        profile_id="demo-profile",
        profile_sha256=DIGEST,
        mechanism=MECHANISM_RL_DISCOVERED_PRICE,
        params=dict(PARAMS),
        status="active",
        retired_at=None,
    )
    return TaskEntry(**{**base, **overrides})


# --- One legacy-fallback predicate, called by both the startup path and the
# weight submitter. Written twice they drifted; the drift is how a retired
# task kept being paid. ---

def test_the_legacy_fallback_is_armed_only_by_a_wholly_absent_registry():
    from reliquary.validator.task_config import legacy_registry_fallback

    assert legacy_registry_fallback({}, ["default"]) is True


def test_a_registry_that_exists_never_arms_the_legacy_fallback():
    from reliquary.validator.task_config import legacy_registry_fallback

    assert legacy_registry_fallback({"other": _entry(task_id="other")}, ["default"]) is False


def test_anything_but_the_legacy_task_alone_does_not_arm_the_fallback():
    from reliquary.validator.task_config import legacy_registry_fallback

    assert legacy_registry_fallback({}, ["logic-probe"]) is False
    assert legacy_registry_fallback({}, ["default", "logic-probe"]) is False
    assert legacy_registry_fallback({}, []) is False
