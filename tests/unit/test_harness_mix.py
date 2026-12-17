"""A weighted mix of harnesses on one RL episode env: the block's `harness` is a list of `{id, version, digest,
weight}`, and each lease plays one of them, drawn from the lease's nonce (the validator's secret-derived) by both
sides alone, then that harness's surface variant. One harness keeps its block, its bytes and its draw; a window
or a corpus job, with no validator seed, refuses a mix."""

from __future__ import annotations

import asyncio
import collections
import logging
from types import SimpleNamespace

import pytest
from reliquary_harness.spec import BASH_SURFACE_V1, BASH_VF_B2E4E81, MINI_SWE_V2

from reliquary.environment import agentic_swe
from reliquary.protocol.service_contract import ServiceContract, ServiceContractError
from reliquary.validator.rl_async_episodes import (
    async_episode_policy, load_episode_environment, validate_episode_block,
)
from tests.unit.episode_v2_fixtures import EPISODE, episode_block, episode_contract_dict
from tests.unit.harness_tokenizers import TOKENIZERS


def _pin(spec, **extra):
    return {"id": spec.id, "version": spec.version, "digest": spec.digest, **extra}


MIX = [_pin(MINI_SWE_V2, weight=3), _pin(BASH_SURFACE_V1, weight=1)]


def _policy(harness):
    block = episode_block() if harness is None else episode_block(harness=harness)
    return async_episode_policy(EPISODE, validate_episode_block(EPISODE, {"episode": block}))


def _leases(count, prompt_idx=3):
    return [SimpleNamespace(nonce=f"{i:064x}", lease_id=f"L{i}", prompt_idx=prompt_idx) for i in range(count)]


def test_a_block_may_name_a_weighted_mix_and_its_policy_carries_it():
    policy = _policy(MIX)
    assert policy.harness_choices() == ((_pin(MINI_SWE_V2), 3), (_pin(BASH_SURFACE_V1), 1))
    with pytest.raises(ValueError, match="harness mix drawn per lease"):
        policy.harness_pin()
    assert agentic_swe.policy_default_harness(policy) is MINI_SWE_V2
    window = ServiceContract.from_dict(episode_contract_dict(episode=episode_block(harness=MIX)))
    assert window.episode_policy(EPISODE).harness_choices() == policy.harness_choices()
    single = _policy(_pin(MINI_SWE_V2))
    assert single.harness_mix is None and single.harness_choices() == ((_pin(MINI_SWE_V2), 1),)
    assert _policy(None).harness_choices() == ((None, 1),)


@pytest.mark.parametrize("bad, why", [
    ([_pin(MINI_SWE_V2, weight=1)], "2 to 8"),
    ([_pin(MINI_SWE_V2, weight=1), _pin(MINI_SWE_V2, weight=2)], "twice"),
    ([_pin(MINI_SWE_V2, weight=0), _pin(BASH_SURFACE_V1, weight=1)], "weight"),
    ([_pin(MINI_SWE_V2, weight=1.5), _pin(BASH_SURFACE_V1, weight=1)], "weight"),
    ([_pin(MINI_SWE_V2, weight=True), _pin(BASH_SURFACE_V1, weight=1)], "weight"),
    ([_pin(MINI_SWE_V2), _pin(BASH_SURFACE_V1, weight=1)], "weight"),
    ([_pin(MINI_SWE_V2, weight=1), {"id": "bash-surface", "version": "1", "weight": 1}], r"\{id, version, digest\}"),
])
def test_a_malformed_mix_is_refused(bad, why):
    with pytest.raises((ValueError, ServiceContractError), match=why):
        validate_episode_block(EPISODE, {"episode": episode_block(harness=bad)})


def test_each_lease_draws_one_harness_of_the_mix_at_its_weight():
    policy = _policy(MIX)
    leases = _leases(4000)
    drawn = [agentic_swe.lease_surface(policy, lease) for lease in leases]
    assert drawn == [agentic_swe.lease_surface(policy, lease) for lease in leases]    # deterministic
    counts = collections.Counter(spec.key for spec, _ in drawn)
    assert set(counts) == {"mini-swe@2", "bash-surface@1"}
    assert 0.70 < counts["mini-swe@2"] / len(leases) < 0.80                          # weight 3 of 4
    # A mini lease has no variant; a bash-surface lease draws its own, all four reached.
    assert {v for spec, v in drawn if spec is MINI_SWE_V2} == {0}
    assert {v for spec, v in drawn if spec is BASH_SURFACE_V1} == {0, 1, 2, 3}
    for (spec, variant), lease in zip(drawn, leases):
        assert variant == agentic_swe.lease_variant(spec, lease)
    # Another prompt, lease or nonce is another draw; other weights are another mix.
    other = _policy([_pin(MINI_SWE_V2, weight=1), _pin(BASH_SURFACE_V1, weight=1)])
    assert [agentic_swe.lease_surface(other, lease)[0] for lease in leases[:200]] != \
        [spec for spec, _ in drawn[:200]]


def test_one_harness_keeps_its_draw():
    for harness, spec in [(None, BASH_VF_B2E4E81), (_pin(BASH_SURFACE_V1), BASH_SURFACE_V1),
                          (_pin(MINI_SWE_V2), MINI_SWE_V2)]:
        policy = _policy(harness)
        for lease in _leases(64):
            assert agentic_swe.lease_surface(policy, lease) == (spec, agentic_swe.lease_variant(spec, lease))


def test_a_mix_this_build_does_not_fully_serve_is_not_loaded():
    stale = [_pin(MINI_SWE_V2, weight=1), _pin(BASH_SURFACE_V1, weight=1, digest="0" * 64)]
    block = validate_episode_block(EPISODE, {"episode": episode_block(harness=stale)})
    with pytest.raises(ValueError, match="this build serves"):
        load_episode_environment(EPISODE, block)
    assert "this build serves" in agentic_swe.policy_harness_refusal(async_episode_policy(EPISODE, block))
    assert agentic_swe.policy_harness_refusal(_policy(MIX)) is None


def test_a_window_refuses_a_mix():
    from reliquary.miner.episode_mining import _episode_policies
    from reliquary.validator.service import ValidationService

    contract = ServiceContract.from_dict(episode_contract_dict(episode=episode_block(harness=MIX)))
    with pytest.raises(ValueError, match="an RL lease's"):
        _episode_policies(contract, [EPISODE], lambda policy: None)
    with pytest.raises(ValueError, match="an RL lease's"):
        ValidationService._default_episode_renderer(SimpleNamespace(tokenizer=None), contract.episode_policy(EPISODE))


def test_tasks_create_writes_a_weighted_mix():
    from reliquary.cli.main import with_episode_harnesses

    envs = {"swe_v1": {"episode": episode_block()}, "tmax_v1": {"episode": episode_block()}}
    out = with_episode_harnesses(envs, "swe_v1=mini-swe@2:3+bash-surface@1, tmax_v1=bash-surface@1")
    assert out["swe_v1"]["episode"]["harness"] == [_pin(MINI_SWE_V2, weight=3), _pin(BASH_SURFACE_V1, weight=1)]
    assert out["tmax_v1"]["episode"]["harness"] == _pin(BASH_SURFACE_V1)      # one harness: its block as before
    for name, block in out.items():
        validate_episode_block(name, block)
    for bad, why in [("swe_v1=mini-swe@2:2", "at least two"), ("swe_v1=mini-swe@2:x+bash-surface@1", "weight"),
                     ("swe_v1=mini-swe@2+mini-swe@2", "twice"), ("swe_v1=mini-swe@2+openhands@1", "unknown harness"),
                     ("swe_v1=mini-swe@2:0+bash-surface@1", "weight")]:
        with pytest.raises(ValueError, match=why):
            with_episode_harnesses(envs, bad)


class _Renderer:
    def __init__(self, spec, variant):
        self.spec, self.variant = spec, variant

    def initial_ids(self, prompt):
        return [hash(self.spec.key) % 997, self.variant, len(prompt)]


def test_the_validator_grades_each_lease_in_the_surface_it_draws(caplog):
    from reliquary.validator.rl_episode import LeaseEpisodeChecker
    from reliquary.validator.rl_submit import Graded

    policy = _policy(MIX)
    built = []

    def renderer_of(variant, spec=None):
        built.append(((spec or MINI_SWE_V2).key, variant))
        return _Renderer(spec or MINI_SWE_V2, variant)

    checker = LeaseEpisodeChecker(policy=policy, renderer=_Renderer(MINI_SWE_V2, 0),
                                  source=SimpleNamespace(prompt=lambda i: "p" * i), directory=lambda now: None,
                                  token_verifier=None, renderer_of=renderer_of)
    for lease in _leases(64):
        spec, variant = checker.lease_surface(lease)
        assert (spec, variant) == agentic_swe.lease_surface(policy, lease)
        renderer = checker.surface_renderer(spec, variant)
        assert (renderer.spec, renderer.variant) == (spec, variant)
        assert checker.prompt_ids(3, variant, spec) == tuple(_Renderer(spec, variant).initial_ids("ppp"))
    assert sorted(set(built)) == [("bash-surface@1", v) for v in range(4)]     # mini's is the default renderer

    def grade(lease, rollouts, *, received, surface):
        return Graded((1,), reject="episode_parse"), {"rollout": 2, "check": "bad_turns"}

    checker._grade = grade
    with caplog.at_level(logging.INFO, logger="reliquary.validator.rl_episode"):
        for lease in _leases(8):
            checker.grade(lease, [], received=0.0)
    assert sum(checker.outcomes.values()) == 8
    assert {key for key, _ in checker.outcomes} <= {"mini-swe@2", "bash-surface@1"}
    assert "bad_turns" in caplog.text and "mini-swe@2" in caplog.text


def test_the_miner_plays_each_lease_in_the_harness_the_validator_draws(monkeypatch):
    from reliquary.miner import episode_commit, rl_async_episodes
    from reliquary.miner.forced_draw import ForcedDraws
    from reliquary.miner.rl_async_episodes import EpisodeLeaseGenerator
    from tests.unit.test_rl_async_episodes import NONCE, _Runner

    def admissible(outcome, *, policy, renderer, prompt, lease=False):
        tokens = [7, 7, 7] + [outcome.seed_index] * 4 + [5]
        return episode_commit.AdmissibleEpisode(tokens, [(3, 8)], episode_commit.AdmittedStop("agent_completed")), None

    monkeypatch.setattr(episode_commit, "episode_admissible", admissible)
    monkeypatch.setattr(rl_async_episodes, "OPEN_RETRY_S", 0.0)
    played, rendered = [], []

    def factory(policy, held, text, variant=0, harness=None):
        played.append((held.lease_id, harness.key, variant))
        return _Runner()

    def renderer_for(policy, variant=0, spec=None):
        rendered.append((spec.key, variant))
        return SimpleNamespace(initial_ids=lambda t: [7, 7, 7])

    class Engine:
        def take_session(self, session_id):
            return SimpleNamespace(session_id=session_id)

    policy = _policy(MIX)
    from reliquary.miner.rl_async import HeldLease

    leases = [HeldLease(f"lease{i}", EPISODE, 4, 2, f"{i:02x}" * 32 if i else NONCE, 1e12) for i in range(12)]
    generator = EpisodeLeaseGenerator(policies={EPISODE: policy}, runner_factory=factory, engine=Engine(),
                                      draws=ForcedDraws(), renderer_for=renderer_for,
                                      task_prompt=lambda env, idx: "task")
    groups = asyncio.run(generator.agenerate(leases))
    assert all(len(group) == 16 for group in groups)
    expected = [(lease.lease_id, *(lambda s: (s[0].key, s[1]))(agentic_swe.lease_surface(policy, lease)))
                for lease in leases]
    assert sorted(played) == sorted(expected)
    assert {key for _, key, _ in played} == {"mini-swe@2", "bash-surface@1"}
    assert set(rendered) == {(key, variant) for _, key, variant in expected}


@pytest.mark.skipif(not TOKENIZERS, reason="set RELIQUARY_QWEN38_TOKENIZER")
def test_the_validators_renderers_render_each_harness_of_the_mix():
    from reliquary.validator.rl_async_service import renderer_for_checkpoint

    renderer_for = renderer_for_checkpoint(next(iter(TOKENIZERS.values())))
    policy = _policy(MIX)
    default = renderer_for(policy)
    assert default.spec is MINI_SWE_V2
    seen = {}
    for lease in _leases(64):
        spec, variant = agentic_swe.lease_surface(policy, lease)
        renderer = renderer_for(policy, variant=variant, spec=spec)
        assert renderer.spec is spec and renderer is renderer_for(policy, variant=variant, spec=spec)
        seen[spec.key, variant] = renderer.initial_ids("Fix it.")
    assert seen["mini-swe@2", 0] == default.initial_ids("Fix it.")
    assert len(set(map(tuple, seen.values()))) == len(seen)          # every surface renders its own prompt


def test_a_code_scaffold_is_refused_on_an_env_without_bash():
    from reliquary_harness.spec import CLAUDE_CODE_V1, CODEX_V1, OPENENV_STEP_V1, OPENHANDS_XML_V1, TERMINUS_2_V1

    refusal = agentic_swe.harness_value_refusal
    for spec in (CODEX_V1, CLAUDE_CODE_V1, OPENHANDS_XML_V1, TERMINUS_2_V1, MINI_SWE_V2):
        for tools in (["bash"], ["bash", "edit"]):
            assert refusal(_pin(spec), tools=tools) is None
        for tools in (["step"], ["functions"], ["edit"]):
            assert f"{spec.key} plays bash" in refusal(_pin(spec), tools=tools), (spec.key, tools)
        # In a mix too: every harness of it may be drawn.
        assert spec.key in refusal([_pin(BASH_SURFACE_V1, weight=1), _pin(spec, weight=1)], tools=["step"])
    assert refusal(MIX, tools=["bash", "edit"]) is None
    assert refusal(_pin(OPENENV_STEP_V1), tools=["step"]) is None          # not a translated scaffold
    # The block's own tools are read when the env loads.
    block = validate_episode_block(EPISODE, {"episode": episode_block(harness=MIX)})
    with pytest.raises(ValueError, match="mini-swe@2 plays bash"):
        load_episode_environment(EPISODE, {**block, "episode": {**block["episode"], "tools": ["step"]}})


def test_a_mix_with_native_draws_per_lease():
    from reliquary_harness.native import NATIVE_V1

    native = {"id": NATIVE_V1.id, "version": NATIVE_V1.version, "digest": agentic_swe.NATIVE_DIGESTS["qwen38"]}
    choices = ((native, 1), (_pin(BASH_SURFACE_V1), 1))
    drawn = {agentic_swe.harness_mix_index(choices, lease) for lease in _leases(64)}
    assert drawn == {0, 1}


def _old_draws(old, lease, count):
    """The draw an old miner made with `old` installed: ``H(nonce ‖ engagement ‖ prompt ‖ old) mod count``."""
    import hashlib

    h = hashlib.sha256()
    for part in (lease.nonce.encode(), f"rl-lease:{lease.lease_id}".encode(), str(lease.prompt_idx).encode(),
                 old.encode()):
        h.update(len(part).to_bytes(8, "big") + part)
    return int.from_bytes(h.digest(), "big") % count


def _old_mix(entries, lease):
    import hashlib
    import json

    mix = json.dumps([[key, digest, weight] for key, digest, weight in entries], separators=(",", ":")).encode()
    h = hashlib.sha256()
    for part in (lease.nonce.encode(), f"rl-lease:{lease.lease_id}".encode(), str(lease.prompt_idx).encode(),
                 b"harness-mix", mix):
        h.update(len(part).to_bytes(8, "big") + part)
    point = int.from_bytes(h.digest(), "big") % sum(w for _, _, w in entries)
    for index, (_, _, weight) in enumerate(entries):
        if point < weight:
            return index
        point -= weight


def test_a_lease_pinned_at_a_previous_digest_draws_as_that_digest_installed_did():
    """A running RL order pinned before this client release draws its variant and its mix harness from the
    digests it pins, as an old miner (which has those digests installed) does: both sides agree while miners
    lag behind validators."""
    from reliquary_harness.variant import variant_count

    old_surface = agentic_swe.PREVIOUS_HARNESS_DIGESTS[BASH_SURFACE_V1.key][0]
    old_mini = agentic_swe.PREVIOUS_HARNESS_DIGESTS[MINI_SWE_V2.key][0]
    assert old_surface != BASH_SURFACE_V1.digest and old_mini != MINI_SWE_V2.digest
    leases = _leases(256)
    policy = _policy({"id": BASH_SURFACE_V1.id, "version": BASH_SURFACE_V1.version, "digest": old_surface})
    drawn = [agentic_swe.lease_surface(policy, lease) for lease in leases]
    assert [v for _, v in drawn] == [_old_draws(old_surface, lease, variant_count(BASH_SURFACE_V1))
                                     for lease in leases]
    assert {v for _, v in drawn} == {0, 1, 2, 3}
    mix = [{"id": MINI_SWE_V2.id, "version": MINI_SWE_V2.version, "digest": old_mini, "weight": 3},
           {"id": BASH_SURFACE_V1.id, "version": BASH_SURFACE_V1.version, "digest": old_surface, "weight": 1}]
    policy = _policy(mix)
    entries = [(MINI_SWE_V2.key, old_mini, 3), (BASH_SURFACE_V1.key, old_surface, 1)]
    specs = (MINI_SWE_V2, BASH_SURFACE_V1)
    for lease in leases:
        spec, variant = agentic_swe.lease_surface(policy, lease)
        assert spec is specs[_old_mix(entries, lease)]
        if spec is BASH_SURFACE_V1:
            assert variant == _old_draws(old_surface, lease, 4)
    # A job pinned at today's digests draws from today's (a new miner's installed ones).
    for lease in leases[:32]:
        assert agentic_swe.lease_surface(_policy(_pin(BASH_SURFACE_V1)), lease)[1] == \
            _old_draws(BASH_SURFACE_V1.digest, lease, 4)


def test_a_lease_pinned_before_the_last_release_draws_as_the_last_releases_miners():
    """A job pinned at a digest older than the last release (ff8d1af) draws on the digest the last release's miners
    have installed (`PREVIOUS_HARNESS_DIGESTS[key][0]`), as one pinned at ff8d1af's does; a job at today's digest
    draws on today's."""
    previous = agentic_swe.PREVIOUS_HARNESS_DIGESTS
    surface, mini = previous[BASH_SURFACE_V1.key], previous[MINI_SWE_V2.key]
    assert len(surface) > 1 and len(mini) > 1
    leases = _leases(128)

    def surface_pin(digest):
        return {"id": BASH_SURFACE_V1.id, "version": BASH_SURFACE_V1.version, "digest": digest}

    for digest, drawn_on in ((surface[1], surface[0]), (surface[-1], surface[0]), (surface[0], surface[0]),
                             (BASH_SURFACE_V1.digest, BASH_SURFACE_V1.digest)):
        policy = _policy(surface_pin(digest))
        assert [agentic_swe.lease_surface(policy, lease)[1] for lease in leases] == \
            [_old_draws(drawn_on, lease, 4) for lease in leases]
    mix = [{"id": MINI_SWE_V2.id, "version": MINI_SWE_V2.version, "digest": mini[1], "weight": 3},
           {**surface_pin(surface[1]), "weight": 1}]
    entries = [(MINI_SWE_V2.key, mini[0], 3), (BASH_SURFACE_V1.key, surface[0], 1)]
    for lease in leases:
        spec, variant = agentic_swe.lease_surface(_policy(mix), lease)
        assert spec is (MINI_SWE_V2, BASH_SURFACE_V1)[_old_mix(entries, lease)]
        if spec is BASH_SURFACE_V1:
            assert variant == _old_draws(surface[0], lease, 4)
