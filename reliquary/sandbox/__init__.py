"""Catalyst's side of signed-episode sandboxes (reliquary-sandbox).

Everything under `reliquary.sandbox` imports `reliquary_sandbox` (attest, observation,
episode client), which comes from the optional extras `reliquary[sandbox]` (validator)
and `reliquary[sandbox-miner]` (miner, with the verifiers bridge). Replay jobs never
import it. reliquary-sandbox is public (github.com/reliquadotai/reliquary-sandbox-client: the client half of
the sandbox, the gateway service being private), installed at exactly `SANDBOX_COMMIT`.
"""

from __future__ import annotations

from collections.abc import Mapping

SANDBOX_DISTRIBUTION = "reliquary-sandbox"
# The reliquary-sandbox commit this build verifies and drives. A job's contract pins
# its own (`episode.sandbox.sandbox_commit`); both must agree.
SANDBOX_COMMIT = "492a0b3a7899ac76cd9d52a65fe17ff941c6e8ad"  # 60488cf + the qwen4 family reads images

# The gateway (reliquary-sandbox-gateway, private) the tests run as a local gateway: it depends on the client at
# SANDBOX_COMMIT. Never a dependency of a miner or a validator.
SANDBOX_GATEWAY_COMMIT = "21a767b0f2d9699590e2bdf7cb95cfae36546218"  # refuses control tools, at the client above
# Earlier releases this one serves identically: the same option digests, bridged env
# identities and task fingerprints for every task without a network or sidecars (d680d5e
# changes only the harness/ distribution of 7743b57; 68e819a adds only the customer entry and
# the approval of its images, ab63f37 its Harbor tasks, d2cef97 a task's optional grading image,
# Harbor's verifier modes and network plan, and the local gateway's budgets; d2cef97's successor a Harbor
# task's optional health check, and its successor a health check of zero retries, the egress profile
# packages-guarded and Hugging Face on packages). A job pinning one
# keeps running across the release, and an install still at one is accepted (ad84192: same digests; ff8d1af: its harness digests are
# `agentic_swe.PREVIOUS_HARNESS_DIGESTS`; 2f5dd21: same digests, its env spec still offering control tools; 745eae3: same
# sandbox modules, without the harness's qwen4 family; 60488cf: same sandbox modules, its qwen4 family text only, whose
# digest `agentic.renderers.PREVIOUS_MODULE_FAMILY_DIGESTS` still serves). ea5654fe is the last
# commit before the client split: the client's modules at SANDBOX_COMMIT are its modules, plus the gateway
# runtime's Cathedral fix and the owner lookup of a package two distributions share.
COMPATIBLE_SANDBOX_COMMITS = frozenset({
    SANDBOX_COMMIT,
    "60488cfbb056e14e637395f44cda9adc0c78778d",
    "745eae37154cbec3d71fa5586e2f078f2c4fb398",
    "2f5dd21c081d714affcdc90e5e907c4e0e632ddf",
    "ad8419263d3e86c35405000b3e45bb84d5b54c8e",
    "ff8d1aff6b46eeef98d6ec8b9c30be927abf8407",
    "6b0c7d2f72ac86d675f27397b154c61b56ea58fe",
    "1fa9e9ab79e88e655d837566bd74a5a8a5dc9ec4",
    "4ed09e976f960966c8526faaa0017fed46bfcc1f",
    "370802b873298dea38a2a192a57b36f3b3eab7d8",
    "ea5654fe57a8a02294454102d5ca60ac7d1ae986",
    "b973efd757b88f4313b8be83e1de8d8b276641e4",
    "d2cef979fcc991d5978d94230003dfef926cae0c",
    "ab63f37b674de973458c698320f28063544e795b",
    "68e819a6caba5c3246d9db8a79aacfc8ab8dad52",
    "d680d5e6f694c650f74b9dea4bc62930aad45da0",
    "7743b57410bd10c8d30217388b28c2c589f39e31",
    "f8c208bd35848a13cf5b9e44b64309d835d1d81e",
})


class SandboxUnavailable(RuntimeError):
    """reliquary-sandbox is not installed in this environment."""


def _import_sandbox() -> None:
    import reliquary_sandbox.attest
    import reliquary_sandbox.observation  # noqa: F401


def require_sandbox() -> None:
    try:
        _import_sandbox()
    except ImportError as exc:
        raise SandboxUnavailable(
            "signed-sandbox jobs need reliquary-sandbox: install reliquary[sandbox] "
            "(validator) or reliquary[sandbox-miner] (miner)"
        ) from exc


def _installed_commit() -> str | None:
    from reliquary.environment.agentic_swe import _dist_commit

    return _dist_commit(SANDBOX_DISTRIBUTION)


def sandbox_commit_refusal(pinned: str) -> str | None:
    """Why this process cannot serve a job pinning reliquary-sandbox at `pinned`, or None."""
    if pinned not in COMPATIBLE_SANDBOX_COMMITS:
        return (f"the job pins reliquary-sandbox {pinned}, this build supports "
                f"{SANDBOX_COMMIT}")
    installed = _installed_commit()
    if installed not in COMPATIBLE_SANDBOX_COMMITS:
        return f"reliquary-sandbox is installed at {installed}, this build needs {SANDBOX_COMMIT}"
    return None


def transcript_cap_refusal(caps) -> str | None:
    """Why a machine advertising these capacity-report `caps` cannot be placed, or None.

    The machine stops a transcript at its `max_transcript_bytes` (compact UTF-8 JSON,
    final record included); the submission body carries it under Catalyst's own
    `MAX_TRANSCRIPT_BYTES`, measured the same way. A machine whose cap is larger
    would sign honest episodes no miner can submit, so the fleet refuses it."""
    from reliquary.protocol.corpus_submission import MAX_TRANSCRIPT_BYTES

    value = caps.get("max_transcript_bytes") if isinstance(caps, Mapping) else None
    if type(value) is not int or value <= 0:
        return "the capacity report carries no max_transcript_bytes"
    if value > MAX_TRANSCRIPT_BYTES:
        return (f"the machine's max_transcript_bytes {value} is over the submission "
                f"cap {MAX_TRANSCRIPT_BYTES}")
    return None


__all__ = ["COMPATIBLE_SANDBOX_COMMITS", "SANDBOX_COMMIT", "SANDBOX_DISTRIBUTION", "SandboxUnavailable",
           "require_sandbox", "sandbox_commit_refusal", "transcript_cap_refusal"]
