"""Adaptive, GPU-aware auction collection between 60 and 100 seconds.

The old dominance rule sealed as soon as 64 short candidates filled productive
admission. Production archives showed that this systematically excluded later,
larger answers. The replacement keeps 100 seconds as a hard ceiling, expands
productive admission to 96, and permits an earlier close only after the primary
64-candidate population exists, the previous GPU half has finished, all upload
and grading work has drained, and arrivals have been quiet for a drand round.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest


def test_candidate_and_gpu_proof_limits_are_decoupled():
    from reliquary.constants import (
        B_BATCH,
        MAX_GRADING_STARTS_PER_WINDOW,
        MAX_PROOF_GRADING_ATTEMPTS_PER_WINDOW,
        MAX_RANKED_PROOF_ATTEMPTS_PER_WINDOW,
        PRIMARY_PROOF_GRADING_ATTEMPTS_PER_WINDOW,
        PROTOCOL_VERSION,
    )

    assert PRIMARY_PROOF_GRADING_ATTEMPTS_PER_WINDOW == 64
    assert MAX_PROOF_GRADING_ATTEMPTS_PER_WINDOW == 96
    assert MAX_PROOF_GRADING_ATTEMPTS_PER_WINDOW - 64 == 32
    assert MAX_RANKED_PROOF_ATTEMPTS_PER_WINDOW == (
        2 * B_BATCH if PROTOCOL_VERSION >= 3 else 64
    )
    assert MAX_GRADING_STARTS_PER_WINDOW == 256

    # The live v5 profile remains at the reviewed 32 ranked GPU attempts.
    code = (
        "from reliquary.constants import "
        "MAX_RANKED_PROOF_ATTEMPTS_PER_WINDOW as n; print(n)"
    )
    env = {
        **os.environ,
        "RELIQUARY_PROTOCOL_PROFILE": "qwen3-4b-base-dapo-reasoning-v5",
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.stdout.strip() == "32"


def test_productive_capacity_can_be_set_to_128_without_code_change():
    code = (
        "from reliquary.constants import "
        "MAX_PROOF_GRADING_ATTEMPTS_PER_WINDOW as n; print(n)"
    )
    env = {
        **os.environ,
        "RELIQUARY_MAX_PROOF_GRADING_ATTEMPTS_PER_WINDOW": "128",
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.stdout.strip() == "128"


def test_productive_capacity_rejects_values_outside_the_safe_range():
    code = "import reliquary.constants"
    for value in ("63", "129"):
        env = {
            **os.environ,
            "RELIQUARY_MAX_PROOF_GRADING_ATTEMPTS_PER_WINDOW": value,
        }
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
        )
        assert result.returncode != 0
        assert "must be between 64 and 128" in result.stderr


def test_empty_mode_falls_back_to_shadow_and_invalid_mode_fails(monkeypatch):
    import importlib
    import reliquary.constants as constants

    try:
        monkeypatch.setenv("RELIQUARY_AUCTION_EARLY_CLOSE_MODE", "")
        reloaded = importlib.reload(constants)
        assert reloaded.AUCTION_EARLY_CLOSE_MODE == "shadow"

        monkeypatch.setenv(
            "RELIQUARY_AUCTION_EARLY_CLOSE_MODE", "sometimes"
        )
        with pytest.raises(ValueError, match="EARLY_CLOSE_MODE"):
            importlib.reload(constants)
    finally:
        monkeypatch.delenv(
            "RELIQUARY_AUCTION_EARLY_CLOSE_MODE", raising=False
        )
        importlib.reload(constants)
