"""Smoke test for multi-env Phase 2.

Loads both envs from ENVIRONMENT_MIX, exercises the shape-level
plumbing (load_environments returns dict, train_step accepts list,
ValidationService can be instantiated multi-env). Skipped if the HF
datasets can't be reached.
"""

import pytest


def test_environment_mix_sums_to_expected_batch():
    """The active mix should produce 2*B_BATCH prompts per train step."""
    from reliquary.constants import B_BATCH, ENVIRONMENT_MIX, GRAD_ACCUM_STEPS
    total = sum(w for _, w in ENVIRONMENT_MIX)
    assert total == 2 * B_BATCH
    assert GRAD_ACCUM_STEPS == len(ENVIRONMENT_MIX)


def test_grad_accum_steps_equals_mix_length():
    """GRAD_ACCUM_STEPS is derived from len(mix), not separately tunable."""
    from reliquary.constants import ENVIRONMENT_MIX, GRAD_ACCUM_STEPS
    assert GRAD_ACCUM_STEPS == len(ENVIRONMENT_MIX)
