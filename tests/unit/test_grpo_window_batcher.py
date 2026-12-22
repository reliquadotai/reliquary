"""GrpoWindowBatcher: accepts submissions, enforces verification pipeline,
exposes select_batch at window close."""



from reliquary.constants import CHALLENGE_K, M_ROLLOUTS, PROTOCOL_PROFILE_ID, PROTOCOL_VERSION
from reliquary.protocol.submission import BatchSubmissionRequest, RolloutSubmission


class FakeEnv:
    # Generic batcher tests exercise the production Math lane. Tests for the
    # legacy Code lane inject ``PrivateRewardFakeEnv`` explicitly.
    name = "openmathinstruct"
    def __len__(self):
        return 1000
    def get_problem(self, idx):
        return {"prompt": f"p{idx}", "ground_truth": "a", "id": f"pid-{idx}"}
    def compute_reward(self, problem, completion):
        return 1.0 if "CORRECT" in completion else 0.0


class PrivateRewardFakeEnv(FakeEnv):
    name = "opencodeinstruct"
    validator_authoritative_reward = True


def _make_commit(
    *,
    tokens: list[int] | None = None,
    prompt_length: int = 4,
    success: bool = False,
    total_reward: float = 0.0,
) -> dict:
    """Build a minimal commit that passes CommitModel.model_validate.

    Default produces a ``CHALLENGE_K + 4`` token sequence: 4 prompt tokens,
    ``CHALLENGE_K`` completion tokens (the minimum the proof needs).
    """
    if tokens is None:
        tokens = list(range(CHALLENGE_K + prompt_length))
    seq_len = len(tokens)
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


def _request(
    prompt_idx=42, window_start=500,
    rewards=None, hotkey="hk",
) -> BatchSubmissionRequest:
    if rewards is None:
        # Derived, not literal: a submission carries exactly M_ROLLOUTS
        # rollouts, and that count differs between protocol profiles.
        half = M_ROLLOUTS // 2
        rewards = [1.0] * half + [0.0] * (M_ROLLOUTS - half)
    rollouts = []
    for idx, r in enumerate(rewards):
        # Shift token ids by idx so each rollout has a unique sequence;
        # offsets stay well within any test model's vocab_size.
        tokens = [t + idx for t in range(CHALLENGE_K + 4)]
        commit = _make_commit(tokens=tokens, success=r > 0.5, total_reward=r)
        rollouts.append(
            RolloutSubmission(
                tokens=commit["tokens"],
                reward=r,
                commit=commit,
                env_name="openmathinstruct",
            )
        )
    return BatchSubmissionRequest(
        miner_hotkey=hotkey,
        prompt_idx=prompt_idx,
        window_start=window_start,
        merkle_root="00" * 32,
        rollouts=rollouts,
        checkpoint_hash="sha256:test",
        protocol_version=PROTOCOL_VERSION,
        generation_profile_id=PROTOCOL_PROFILE_ID,
    )


# --- seal_batch + cooldown lifecycle ---


# --- v2.1 seal_event + checkpoint_hash gating ---


# ---------------------------------------------------------------------------
# Prompt-binding (canonical_prompt_tokens_fn)
# ---------------------------------------------------------------------------
#
# A miner can pass every other check while having generated under a modified
# prompt (CoT prefix, alternate chat template, few-shot examples) by:
#   1. Running their forward pass on prompt_modified
#   2. Sending the resulting completions + GRAIL sketch to the validator
#   3. Claiming the canonical prompt_idx
# GRAIL alone won't catch this because the validator re-runs forward on the
# *miner-supplied tokens* — both produce the same sketch.
#
# canonical_prompt_tokens_fn closes the gap: the validator computes the
# canonical prompt tokens for the claimed prompt_idx from its own env +
# tokenizer, and rejects any submission whose tokens[:prompt_length] diverges.


# ---------------------------------------------------------------------------
# Per-prompt multi-miner acceptance (v2.3+)
# ---------------------------------------------------------------------------
#
# Drand-anchored ordering at seal time replaced the FIFO SUPERSEDED short-
# circuit. Multiple miners may submit on the same prompt within a window,
# capped at MAX_SUBMISSIONS_PER_PROMPT. Each pays its own GRAIL verify; the
# cap is the only thing bounding worst-case validator GPU load.


# ---------------------------------------------------------------------------
# Drand-round timing gate (v2.3 design A')
# ---------------------------------------------------------------------------


# The drand-round timing gate is now an HTTP-arrival-only check (see
# ``server.py``'s ``stamp_arrival`` middleware + cheap-reject path). The
# batcher's ``_accept_locked`` no longer re-validates drand_round at worker
# dequeue — that re-check was using ``time.time()`` minutes after arrival
# under GRAIL queue backpressure and turning on-time submissions into
# spurious STALE_ROUND rejections (the bug this refactor removes). These
# tests pin the gate's behaviour via the public ``validate_drand_round``
# method that the HTTP cheap-reject calls directly.


def test_drand_round_default_backward_tolerance_is_zero():
    """Pin the default. Changing this in constants is a deliberate
    protocol-tuning decision, not an incidental refactor — make any
    drift loud.

    History:
      * v2.3 original spec: 0 (strict equality).
      * commit 8b7f483: 1 (absorb RTT boundary crossing).
      * PR #31 (1f5d4e7): 10 (absorb worker-side dequeue lag during
        GRAIL queue backpressure).
      * commit 62cbf3f: 1 (worker re-check removed, only RTT remains).
      * This commit: 0 (arrival-time stamping + seal extension + drain
        wait + miner-side boundary safety eliminate the remaining
        legitimate sources of STALE for honest miners).

    Operators can re-widen via the ``DRAND_ROUND_BACKWARD_TOLERANCE``
    env var if their cross-continent RTT profile demands it.
    """
    import os
    # Pin the *unset* default — env-var override would skew the test.
    prior = os.environ.pop("DRAND_ROUND_BACKWARD_TOLERANCE", None)
    try:
        import importlib
        import reliquary.constants
        importlib.reload(reliquary.constants)
        assert reliquary.constants.DRAND_ROUND_BACKWARD_TOLERANCE == 0
    finally:
        if prior is not None:
            os.environ["DRAND_ROUND_BACKWARD_TOLERANCE"] = prior
        import importlib
        import reliquary.constants
        importlib.reload(reliquary.constants)


def test_drand_round_backward_tolerance_env_var_override():
    """``DRAND_ROUND_BACKWARD_TOLERANCE`` env var overrides the constant.
    Lets operators tune for their validator's typical stall profile
    without a code push — same ``RELIQUARY_*``-style ergonomic the
    miner / validator CLI already exposes for env name and resume."""
    import os
    import importlib
    import reliquary.constants
    prior = os.environ.get("DRAND_ROUND_BACKWARD_TOLERANCE")
    os.environ["DRAND_ROUND_BACKWARD_TOLERANCE"] = "25"
    try:
        importlib.reload(reliquary.constants)
        assert reliquary.constants.DRAND_ROUND_BACKWARD_TOLERANCE == 25
    finally:
        if prior is None:
            os.environ.pop("DRAND_ROUND_BACKWARD_TOLERANCE", None)
        else:
            os.environ["DRAND_ROUND_BACKWARD_TOLERANCE"] = prior
        importlib.reload(reliquary.constants)


# ---------------------------------------------------------------------------
# Arrival-time stamping (decouples drand check from handler-execution latency)
# ---------------------------------------------------------------------------


# ----- SchemaValidator wiring -----


# ----- TokenValidator wiring -----
# The verify_tokens function in protocol/tokens.py is now wired into the
# batcher AFTER schema validation. We stub model.config so verify_tokens
# can resolve vocab_size.


# ----- TerminationValidator wiring -----


# Note on "happy path with logits" test: a positive case where the rollout
# DOES end with EOS *and* survives the full pipeline (logprob + distribution)
# requires synthetic logits whose log_softmax matches the miner-claimed
# token_logprobs (which the test fixture sets to all-zero). Building such a
# fixture pulls the test toward an end-to-end integration test. We cover the
# wiring with the reject case above and the empty-logits skip case; the
# happy path is exercised by the existing pipeline tests through the
# empty-logits branch. A real end-to-end happy path lives in tests/integration.


# ----- BoxedAnswerValidator wiring -----


# ---- forced-seed group gate ---------------------------------------------
