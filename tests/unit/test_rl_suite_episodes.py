"""Replayed episodes (deterministic tool worlds) on the async RL path: the miner plays a lease's 16 EnvScaler
episodes on the forced episode engine, the validator replays every one through the world and grades it, the group
is buffered and reaches the trainer with its model spans. Over the two-world EnvScaler corpus of
``envscaler_v2_fixtures`` (real world processes, the real runner, ChatML renderer and replay) and a byte
tokenizer whose ChatML markers are one token each; the engine is scripted (no GPU)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from reliquary.corpus.suite_episode import TokenizerCodec
from reliquary.environment.agentic.chatml import ChatMLEpisodeRenderer
from reliquary.environment.agentic.envs.envscaler_tools_v2.environment import EnvScalerToolsV2Environment
from reliquary.environment.agentic.types import AssistantAction
from reliquary.protocol.profiles import PROFILES
from reliquary.validator.rl_submit import Rollout
from reliquary.validator.rl_suite_episodes import is_replayed_env, suite_lease_policy
from tests.unit import envscaler_v2_fixtures as fixtures
from tests.unit.test_suite_episode_miner import IM_END, ByteTokenizer

ENV = "envscaler_tools_v2"
V10 = PROFILES["teutonic-9b-reliquary-suite-v10-gumbel-dev1"]
NONCE = "ab" * 32
CODEC = TokenizerCodec(ByteTokenizer())
ADD_APPLE = AssistantAction(kind="tool", tool="add_item", arguments={"name": "apple", "qty": 1})
FINAL = AssistantAction.final("done")


def _turn(action) -> list[int]:
    return CODEC.encode(ChatMLEpisodeRenderer.action_text(action, reasoning="Think.")) + [IM_END]


def _environment():
    return EnvScalerToolsV2Environment(fixtures.corpus())


def _lease(**kw):
    values = dict(lease_id="lease-suite-1", hotkey="5Hot", environment=ENV, prompt_idx=fixtures.SHOP, checkpoint=3,
                  nonce=NONCE)
    values.update(kw)
    return SimpleNamespace(**values)


def _rollouts(played):
    return [Rollout(r.tokens, None, r.wire()) for r in played]


def test_envscaler_is_a_replayed_env_of_the_v10_profile(real_rl_prompt_ranges):
    from reliquary.protocol.rl_prompt_ranges import rl_prompt_range

    assert is_replayed_env(ENV) and not is_replayed_env("reliquary_dapo_math_v1")
    policy = suite_lease_policy(ENV, profile=V10)
    assert (policy.max_turns, policy.max_tokens_per_turn, policy.max_episode_tokens) == (25, 3276, 65536)
    assert policy.renderer_id == "reliquary-chatml-tools-v1"
    assert rl_prompt_range(ENV, 7825) == (0, 1296)
    with pytest.raises(ValueError):
        suite_lease_policy("reliquary_dapo_math_v1", profile=V10)


class _Pool:
    """``PoolSuiteReplayer``'s surface the lease replayer drives."""

    def __init__(self, futures):
        self.futures, self.dropped = list(futures), []
        self.workers = 2

    def _executor(self):
        return self

    def submit(self, *args, **kwargs):
        return self.futures.pop(0)

    def _settled(self, executor, outcome):
        return outcome

    def _drop(self, executor, why):
        self.dropped.append(why)

    def _timed_out(self, executor, future):
        return RuntimeError("no replay answer")


def test_a_replayed_env_takes_at_most_a_suite_turn():
    # A turn's whole text is one GeneratedAction (16 KiB at most): at 8,192 tokens a turn the H200 probe lost 4 %
    # of its EnvScaler episodes on it, and a lease of 16 with any of them.
    from dataclasses import replace as replaced

    from reliquary.corpus.job import MAX_SUITE_TOKENS_PER_TURN

    assert suite_lease_policy(ENV, profile=V10).max_tokens_per_turn <= MAX_SUITE_TOKENS_PER_TURN
    entry = V10.environments[ENV]
    wide = replaced(V10, environments={**V10.environments,
                                       ENV: replaced(entry, episode=replaced(entry.episode, max_action_tokens=8192))})
    with pytest.raises(ValueError, match="suite turn"):
        suite_lease_policy(ENV, profile=wide)
