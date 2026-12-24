"""``reliquarylogic_v1`` through mix resolution, admission, seal and trainer.

The unit tests prove the generators and checkers are correct in isolation.
This proves the environment actually fits the chain: that its manifest and
contract resolve, that admission overwrites the miner's claimed reward, that
a sealed batch carries the right provenance into the archive, and that the
training payload round-trips.

It deliberately drives one equality-checked family and one
constraint-checked family through the same path, because those take
different branches inside ``check_answer`` and only the first was ever
exercised end to end.
"""

from __future__ import annotations

import json
import time


from reliquary import constants as C
from reliquary.environment.logic_tasks import generate_logic_task
from reliquary.environment.registry import (
    get_environment_spec, resolve_environment_mix,
)
from reliquary.protocol.profiles import resolve_protocol_profile
from reliquary.protocol.submission import (
    BatchSubmissionRequest,
    RolloutSubmission,
)
from reliquary.validator.admission import (
    AdmissionContext,
    AdmissionRuntimeMaterials,
    ParsedSubmission,
    score_and_finalize_submission,
)
from reliquary.validator.dedup import compute_rollout_hash
from reliquary.validator.prompt_content import (
    prompt_content_sha256,
    target_content_sha256,
)
from reliquary.validator.selection_digest import (
    compute_rollouts_selection_digest,
)


ENVIRONMENT = "reliquarylogic_v1"
PROFILE = "qwen3-4b-reliquary-logic-v8-dev1"


class _Tokenizer:
    eos_token_id = None

    def decode(self, _tokens):
        return ""


class _Model:
    class config:
        vocab_size = 100_000
        max_position_embeddings = 4096

    def eval(self):
        return self

    def parameters(self):
        return []

    def gradient_checkpointing_enable(self):
        return None


def _request(environment, prompt_idx: int, hotkey: str):
    problem = environment.get_problem(prompt_idx)
    # Constraint-checked specs carry no answer on the wire, so the reference
    # comes from the generator rather than from the ground truth.
    expected = generate_logic_task(prompt_idx).expected
    completions = []
    rollouts = []
    for rollout_index in range(C.M_ROLLOUTS):
        correct = rollout_index < C.M_ROLLOUTS // 2
        completions.append(
            f"reasoning-{rollout_index}\n```json\n"
            + json.dumps(
                {"result": expected if correct else None},
                separators=(",", ":"),
            )
            + "\n```"
        )
        tokens = [1] + [100 + rollout_index] * C.CHALLENGE_K
        commit = {
            "tokens": tokens,
            "commitments": [{"sketch": 0} for _token in tokens],
            "proof_version": "v7",
            "model": {"name": "test-model", "layer_index": 1},
            "signature": "ab" * 32,
            "beacon": {"randomness": "cd" * 16},
            "rollout": {
                "prompt_length": 1,
                "completion_length": C.CHALLENGE_K,
                # Deliberately false: authoritative admission must overwrite it.
                "success": True,
                "total_reward": 1.0,
                "advantage": 0.0,
                "token_logprobs": [0.0] * len(tokens),
            },
        }
        rollouts.append(
            RolloutSubmission(
                tokens=tokens,
                reward=1.0,
                commit=commit,
                env_name=ENVIRONMENT,
            )
        )
    request = BatchSubmissionRequest(
        miner_hotkey=hotkey,
        prompt_idx=prompt_idx,
        window_start=50,
        merkle_root="00" * 32,
        rollouts=rollouts,
        checkpoint_hash="",
        drand_round=1,
        protocol_version=0,
    )
    return problem, completions, request


def _prepare(environment, prompt_idx: int, hotkey: str):
    problem, completions, request = _request(environment, prompt_idx, hotkey)
    hashes = [
        compute_rollout_hash(rollout.tokens) for rollout in request.rollouts
    ]
    parsed = ParsedSubmission(
        request=request,
        rollout_hashes=hashes,
        selection_digest=compute_rollouts_selection_digest(request.rollouts),
    )
    prepared = score_and_finalize_submission(
        parsed,
        AdmissionRuntimeMaterials(
            canonical_prompt_tokens=None,
            problem=problem,
            completion_texts=completions,
        ),
        AdmissionContext(
            randomness="cd" * 16,
            environment=ENVIRONMENT,
            vocab_size=100_000,
            max_sequence_length=4096,
            eos_token_ids=(),
            canonical_force_ids=(),
            think_close_ids=(),
            bootstrap=False,
            enforce_envelope_signature=False,
            enforce_legacy_merkle=False,
        ),
        time.monotonic() + 5.0,
    )
    prepared.prompt_content_sha256 = prompt_content_sha256(
        ENVIRONMENT, problem["prompt"]
    )
    prepared.target_content_sha256 = target_content_sha256(
        ENVIRONMENT, problem
    )
    prepared.task_family = problem["task_family"]
    prepared.generator_version = problem["generator_version"]
    prepared.operation_id = problem["operation_id"]
    prepared.difficulty = problem["difficulty"]
    return prepared


def test_profile_declares_the_environment_on_the_cpu_lane():
    profile = resolve_protocol_profile(PROFILE)
    mix = resolve_environment_mix(
        [ENVIRONMENT],
        profile_environments=profile.environments,
        default_batch_target=C.B_BATCH,
    )
    assert mix == [(ENVIRONMENT, 16)]
    spec = get_environment_spec(ENVIRONMENT)
    # A logic puzzle must never start the code grader.
    assert spec.admission_resource_class == "cpu"
    assert spec.validator_authoritative_reward is True
