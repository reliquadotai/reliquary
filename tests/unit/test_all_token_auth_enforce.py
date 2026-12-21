"""All-token authenticity telemetry for full-support rollouts.

Covers the detector semantics without treating a legal low-probability draw as
proof of tampering.
"""

import os
import subprocess
import sys

import pytest

from reliquary.validator.verifier import ProofResult  # noqa: E402


def _proof(chosen, argmax):
    return ProofResult(
        all_passed=True, passed=1, checked=1,
        has_sparse_outputs=True,
        completion_chosen_probs=chosen,
        completion_argmax_probs=argmax,
    )


@pytest.mark.parametrize("profile,fill,enforce", [
    ("qwen3-4b-base-dapo-reasoning-v5", "0", False),
    ("qwen3-4b-base-dapo-fill-closed-v6", "1", False),
    ("qwen3-4b-reliquary-verifiable-v6-dev1", "0", True),
])
def test_all_token_auth_policy_preserves_the_sampler_boundary(profile, fill, enforce):
    env = dict(os.environ)
    env["RELIQUARY_PROTOCOL_PROFILE"] = profile
    env["RELIQUARY_EXPERIMENTAL_FILL_CLOSED_ENABLED"] = fill
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from reliquary.constants import ALL_TOKEN_AUTH_ENFORCE, "
            "TOKEN_AUTH_ENFORCE, FORCED_SEED_ENFORCE, FORCED_SEED_CDF_ENFORCE; "
            f"assert ALL_TOKEN_AUTH_ENFORCE is {enforce}; "
            "assert TOKEN_AUTH_ENFORCE and FORCED_SEED_ENFORCE; "
            "assert not FORCED_SEED_CDF_ENFORCE",
        ],
        check=True,
        env=env,
    )
