"""The batcher proves, audits and releases signed-episode groups."""
import dataclasses
from types import SimpleNamespace

import pytest

attest = pytest.importorskip("reliquary_sandbox.attest")

from reliquary.protocol.profiles import ACTIVE_PROTOCOL_PROFILE, TOPLOC_DEPLOYED_DEFAULTS  # noqa: E402
from reliquary.validator import batcher as batcher_module  # noqa: E402
from tests.unit.episode_v2_fixtures import EPISODE, PROMPT_TEXT, TASK, make_test_episode_env  # noqa: E402

SHADOW_TOPLOC = dataclasses.replace(TOPLOC_DEPLOYED_DEFAULTS, mode="shadow")
TOPLOC_PROFILE = dataclasses.replace(ACTIVE_PROTOCOL_PROFILE,
                                     proofs=(*ACTIVE_PROTOCOL_PROFILE.proofs, SHADOW_TOPLOC))


def _admit(request, group, contract, *, validator, machine):
    from reliquary.validator.episode_admission import EpisodeGroupChecker, EpisodeGroupFacts, finish_prepared
    from tests.unit.sandbox_fixtures import NOW, directory
    from tests.unit.episode_v2_fixtures import FixedSource
    from tests.unit.test_trajectory_parse import FakeRenderer

    checker = EpisodeGroupChecker(policy=contract.episode_policy(EPISODE), renderer=FakeRenderer(),
                                  source=FixedSource(), chunk_tokens=32)
    facts = checker.check(request, precommit=group.precommit, directory=directory(machine),
                          token_verifier=attest.Ed25519TokenVerifier({validator.key_id: validator.public_key_b64}),
                          seen=frozenset(), received=NOW + 100)
    assert isinstance(facts, EpisodeGroupFacts), facts
    prepared = SimpleNamespace(request=request, rewards=[], completion_texts=[], episode_pending=True,
                               reject_reason=None, reject_stage=None)
    finish_prepared(prepared, facts, contract)
    assert prepared.reject_reason is None


class ChatTokenizer:
    """A tokenizer whose chat template would change the prompt (whatever the profile's prompt encoding)."""
    chat_template = "chat"

    def apply_chat_template(self, messages, **kwargs):
        return "<chat>" + messages[0]["content"]


def test_a_signed_episode_prompt_is_the_task_sources_verbatim(monkeypatch):
    monkeypatch.setattr("reliquary.constants.RAW_COMPLETION_PROMPTS", False)
    env = make_test_episode_env()
    assert batcher_module._render_environment_prompt(env, ChatTokenizer(), TASK) == PROMPT_TEXT


# --- pre-forward stop set, telemetry, texts, debt, seed coverage. ----------------------------------------


# --- every unjudged training-lane outcome hands the group back; validator faults stay ours. ---


# --- a policy-limit refusal and a buffer left at the window close hand the group back. ---


# --- the miner's own resource-limit skip stays consumed; capacity abort and the seal flag hand back. ---
