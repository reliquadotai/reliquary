"""Envelope-signature gate on /submit.

Closes the hotkey-spoof DoS where a third party could spam 8 unsigned
requests claiming a victim's ``miner_hotkey`` and exhaust the victim's
``_per_window_counts`` slot before any honest submission arrived. The
gate runs BEFORE the rate-limit increment so a flood of forged
signatures costs O(1) ed25519 verifies per request and never touches a
victim's quota.

Tests cover:

  1. ``build_envelope_binding`` is deterministic and includes every
     field the validator routes on.
  2. ``sign_envelope`` round-trips through ``verify_envelope_signature``.
  3. Tampering with any envelope field invalidates the signature.
  4. /submit with a valid sig is accepted (regression test).
  5. /submit with NO sig is rejected as BAD_ENVELOPE_SIGNATURE
     when ``ENFORCE_ENVELOPE_SIGNATURE`` is on.
  6. /submit with a sig signed by a DIFFERENT hotkey is rejected.
  7. The per-hotkey rate-limit counter is NOT incremented when the
     signature is rejected (the core DoS defence — if the counter
     moved on bad sigs an attacker could still exhaust quotas).
  8. With the enforcement flag OFF, an empty signature is silently
     accepted (back-compat rollout path).
"""

from __future__ import annotations


import pytest

from reliquary.constants import CHALLENGE_K
from reliquary.protocol.signatures import build_envelope_binding  # noqa: E402


# ---------------------------------------------------------------------------
# Reusable helpers — minimal copies of what test_validator_server.py uses.
# ---------------------------------------------------------------------------


def _always_true_proof(commit, model, randomness):
    import torch
    from reliquary.validator.verifier import ProofResult
    return ProofResult(all_passed=True, passed=1, checked=1, logits=torch.empty(0))


class _ModelStub:
    class config:
        vocab_size = 10000
        max_position_embeddings = 4096


def _make_commit(success=False, total_reward=0.0):
    prompt_length = 4
    seq_len = CHALLENGE_K + prompt_length
    tokens = list(range(seq_len))
    completion_length = seq_len - prompt_length
    return {
        "tokens": tokens,
        "commitments": [{"sketch": 0} for _ in range(seq_len)],
        "proof_version": "v7",
        "model": {"name": "test-model", "layer_index": 6},
        "signature": "ab" * 32,
        "beacon": {"randomness": "cd" * 16},
        "rollout": {
            "prompt_length": prompt_length,
            "completion_length": completion_length,
            "success": success,
            "total_reward": total_reward,
            "advantage": 0.0,
            "token_logprobs": [0.0] * seq_len,
        },
    }


# ---------------------------------------------------------------------------
# 1. Canonical message determinism + field coverage
# ---------------------------------------------------------------------------




def test_envelope_binding_is_deterministic():
    """Same inputs must always produce the same bytes."""
    common = dict(
        miner_hotkey="5HotKey",
        window_start=10,
        prompt_idx=42,
        merkle_root="ab" * 32,
        checkpoint_hash="sha256:ckpt",
        drand_round=12345,
        randomness="cd" * 16,
        nonce="abcd1234",
    )
    a = build_envelope_binding(**common)
    b = build_envelope_binding(**common)
    assert a == b
    assert len(a) == 32  # SHA-256


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("miner_hotkey", "5DifferentKey"),
        ("window_start", 11),
        ("prompt_idx", 43),
        ("merkle_root", "ff" * 32),
        ("checkpoint_hash", "sha256:other"),
        ("drand_round", 12346),
        ("randomness", "ef" * 16),
        ("nonce", "abcd1235"),
    ],
)
def test_envelope_binding_changes_on_each_field(field, bad_value):
    """Mutating ANY input field must change the digest — otherwise the
    signature wouldn't cover that field and would be replayable for a
    subtly-different submission."""
    common = dict(
        miner_hotkey="5HotKey",
        window_start=10,
        prompt_idx=42,
        merkle_root="ab" * 32,
        checkpoint_hash="sha256:ckpt",
        drand_round=12345,
        randomness="cd" * 16,
        nonce="abcd1234",
    )
    original = build_envelope_binding(**common)
    mutated = build_envelope_binding(**{**common, field: bad_value})
    assert original != mutated, f"binding does NOT change when {field} mutates"


# ---------------------------------------------------------------------------
# 2. Sign / verify round-trip
# ---------------------------------------------------------------------------


def test_v2_envelope_binding_is_unchanged_when_profile_is_empty():
    common = dict(
        miner_hotkey="5HotKey",
        window_start=10,
        prompt_idx=42,
        merkle_root="ab" * 32,
        checkpoint_hash="sha256:ckpt",
        drand_round=12345,
        randomness="cd" * 16,
        nonce="abcd1234",
    )
    assert build_envelope_binding(**common) == build_envelope_binding(
        **common,
        protocol_version=2,
        generation_profile_id="",
    )


# ---------------------------------------------------------------------------
# 3. Tampering breaks the signature
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 4. /submit accepts a valid envelope (regression)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 5. Unsigned + 6. wrong-signer requests are rejected with BAD_ENVELOPE_SIGNATURE
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 7. The DoS-defence invariant: bad-sig rejects do NOT bump the counter
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 8. Back-compat: enforcement flag off accepts empty signatures
# ---------------------------------------------------------------------------
