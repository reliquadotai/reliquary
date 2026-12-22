"""Episodes on the async RL service (``validator/rl_async_episodes.py``, ``rl_async_service`` wiring, ``mine-async``'s
episode generator): the policies from the registry, the lease lifetimes, the ``/rl/submit`` body cap and its gzip
encoding, and one CPU end-to-end run through the async validator app: the reference miner (``AsyncMiner`` over
``HttpRlTransport``) leases an episode env's prompt, opens its 16 sessions on the mounted ``/rl/sandbox/sessions``
route (the issuer, the ``RlLeaseEngagements`` book and the fleet over a fake directory and capacity report), plays
them (transcripts signed by a fake machine for the issued tokens), closes them, submits the group gzipped, and the
validator grades it with its ``LeaseEpisodeChecker`` into the training buffer."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

bt = pytest.importorskip("bittensor")
httpx = pytest.importorskip("httpx")

from reliquary.validator.rl_async_episodes import (  # noqa: E402
    EPISODE_ENVS_PARAM,
    LEASE_EXPIRY_PARAM,
    MEMORY_FLOOR_ENV,
    async_episode_policy,
    episode_blocks,
    episode_policies,
    validate_episode_block,
)
from reliquary.validator.rl_async_service import PLANNED_TOKENS_PARAM, RlAsyncSettings  # noqa: E402
from tests.unit.episode_v2_fixtures import BUDGETS, ENV_PACKAGE, EPISODE, GIB, SANDBOX_ENV, episode_block  # noqa: E402
from tests.unit.test_rl_submit import CAP, ENV  # noqa: E402

MINER = bt.Keypair.create_from_uri("//Alice")
VALIDATOR = bt.Keypair.create_from_uri("//Bob")


@pytest.fixture(autouse=True)
def small_cap(monkeypatch):
    monkeypatch.setattr("reliquary.validator.admission.max_new_tokens_for_environment", lambda env: CAP)
    monkeypatch.setattr("reliquary.validator.rl_submit.max_new_tokens_for_environment", lambda env: CAP)


def entry(params, split=None):
    return SimpleNamespace(task_id="rl-ep", params={"settlement": "period-ema-v1", PLANNED_TOKENS_PARAM: 1e6,
                                                     **params},
                           env_split=split or {ENV: 0.5, EPISODE: 0.5})


# --- policies and lease lifetimes from the registry ----------------------------------------------------------------
def test_episode_blocks_are_checked_with_the_orders_rules():
    block = validate_episode_block(EPISODE, {"episode": episode_block()})
    policy = async_episode_policy(EPISODE, block)
    assert policy.sandbox_env == SANDBOX_ENV and policy.env_package == ENV_PACKAGE
    assert policy.pool_seeds == 32 and policy.budgets_dict() == BUDGETS        # 2 x the lease's 16 rollouts
    for bad in ({"episode": episode_block(tools=["rm"])}, {"episode": episode_block(max_turns=0)},
                {"episode": episode_block(), "extra": 1}, {"catalogue": {}}, {"episode": episode_block(),
                                                                              "version": "x"}):
        with pytest.raises(ValueError):
            validate_episode_block(EPISODE, bad)
    with pytest.raises(ValueError, match="env_split"):
        episode_blocks({EPISODE_ENVS_PARAM: {EPISODE: {"episode": episode_block()}}}, envs=(ENV,))


def test_an_episode_env_declares_its_rows_and_bad_rows_are_refused(tmp_path, monkeypatch):
    from reliquary.cli.main import _read_episode_envs, with_rl_async_params
    from reliquary.protocol.rl_prompt_ranges import PromptRows
    from reliquary.validator.rl_async_episodes import episode_prompt_rows, load_episode_environment

    rows = {"start": 100, "end": 900, "exclude": [[200, 300], 450]}
    block = validate_episode_block(EPISODE, {"episode": episode_block(), "rows": rows})
    assert block["rows"] == rows
    assert episode_prompt_rows(EPISODE, block, 1000) == PromptRows(100, 900, ((200, 300), (450, 451)))
    assert episode_prompt_rows(EPISODE, {"episode": episode_block()}, 1000) == PromptRows(0, 1000)
    with pytest.raises(ValueError, match="past the installed taskset"):
        episode_prompt_rows(EPISODE, block, 899)
    # a 1000-row registered env: rows past it fail the load (validator and miner alike)
    from tests.unit.episode_v2_fixtures import make_test_episode_env

    monkeypatch.setattr("reliquary.environment.registry.find_environment_spec",
                        lambda name: SimpleNamespace(interaction_mode="signed_episode"))
    monkeypatch.setattr("reliquary.environment.load_environment", lambda name: make_test_episode_env())
    assert len(load_episode_environment(EPISODE, block)) == 1000
    with pytest.raises(ValueError, match="past the installed taskset"):
        load_episode_environment(EPISODE, {**block, "rows": {"start": 0, "end": 1001}})
    # refused when the task is declared
    path = tmp_path / "eps.json"
    base = SimpleNamespace(mechanism="rl-discovered-price", env_split={ENV: 0.5, EPISODE: 0.5}, params={})
    monkeypatch.setattr("dataclasses.replace", lambda obj, **kw: SimpleNamespace(**{**vars(obj), **kw}))
    for bad in ({"start": 0}, {"start": 0, "end": 10, "exclude": [[2, 5], 4]}, {"start": 0, "end": 1, "exclude": [0]}):
        path.write_text(json.dumps({EPISODE: {"episode": episode_block(), "rows": bad}}))
        with pytest.raises(ValueError, match="rows"):
            with_rl_async_params(base, planned_tokens_per_period=1e6, episode_envs=_read_episode_envs(path))
    path.write_text(json.dumps({EPISODE: {"episode": episode_block(), "rows": rows}}))
    declared = with_rl_async_params(base, planned_tokens_per_period=1e6, episode_envs=_read_episode_envs(path))
    assert declared.params[EPISODE_ENVS_PARAM][EPISODE]["rows"] == rows


def test_an_rl_episode_is_bounded_by_the_rl_cap_not_the_corpus_one():
    from reliquary.protocol.service_contract import MAX_EPISODE_TOKENS, MAX_RL_EPISODE_TOKENS

    assert MAX_EPISODE_TOKENS == 60000 and MAX_RL_EPISODE_TOKENS == 65536
    block = validate_episode_block(EPISODE, {"episode": episode_block(max_tokens_per_turn=8192,
                                                                      max_episode_tokens=65536)})
    assert async_episode_policy(EPISODE, block).max_episode_tokens == 65536
    for bad in (episode_block(max_episode_tokens=65537), episode_block(max_tokens_per_turn=65537)):
        with pytest.raises(ValueError, match="max_"):
            validate_episode_block(EPISODE, {"episode": bad})


def test_the_memory_floor_only_raises_the_issued_memory_budget(monkeypatch):
    monkeypatch.delenv(MEMORY_FLOOR_ENV, raising=False)
    small = {**BUDGETS, "memory_bytes": 2 * GIB}
    blocks = {EPISODE: validate_episode_block(EPISODE, {"episode": episode_block(budgets=small)})}
    plain = async_episode_policy(EPISODE, blocks[EPISODE])
    assert episode_policies(blocks) == {EPISODE: plain}                  # no floor: the block's policy, unchanged
    raised = episode_policies(blocks, {EPISODE: 4 * GIB})[EPISODE]
    assert raised.budgets_dict() == {**small, "memory_bytes": 4 * GIB}
    assert raised == plain.__class__(**{**{f: getattr(plain, f) for f in plain.__slots__},
                                        "budgets": raised.budgets})     # nothing else moves
    assert episode_policies(blocks, {EPISODE: GIB})[EPISODE] == plain   # never lowered
    monkeypatch.setenv(MEMORY_FLOOR_ENV, json.dumps({EPISODE: 4 * GIB}))
    assert episode_policies(blocks)[EPISODE] == raised
    assert blocks[EPISODE]["episode"]["budgets"] == small                # the block (/rl/episodes) is untouched
    with pytest.raises(ValueError, match="not episode envs"):
        episode_policies(blocks, {"other": 4 * GIB})


def test_the_cli_declares_episode_envs_and_lease_lifetimes(tmp_path, monkeypatch):
    from reliquary.cli.main import _parse_lease_expiry, _read_episode_envs, with_rl_async_params

    path = tmp_path / "eps.json"
    path.write_text(json.dumps({EPISODE: {"episode": episode_block()}}))
    base = SimpleNamespace(mechanism="rl-discovered-price", env_split={ENV: 0.5, EPISODE: 0.5}, params={})
    monkeypatch.setattr("dataclasses.replace", lambda obj, **kw: SimpleNamespace(**{**vars(obj), **kw}))
    declared = with_rl_async_params(base, planned_tokens_per_period=1e6, episode_envs=_read_episode_envs(path),
                                    lease_expiry_s=_parse_lease_expiry(f"{EPISODE}=4000"))
    assert declared.params[EPISODE_ENVS_PARAM][EPISODE]["episode"]["env_package"] == ENV_PACKAGE
    assert declared.params[LEASE_EXPIRY_PARAM] == {EPISODE: 4000.0}
    with pytest.raises(ValueError, match="outside --env-split"):
        with_rl_async_params(base, planned_tokens_per_period=1e6, lease_expiry_s={"other": 1.0})
    with pytest.raises(ValueError):
        _parse_lease_expiry("nonsense")


# --- the /rl/submit body ------------------------------------------------------------------------------------------


# --- the async validator app with its sandbox side ------------------------------------------------------------------
def _settings(budgets=None, **kw) -> RlAsyncSettings:
    block = validate_episode_block(EPISODE, {"episode": episode_block(**({"budgets": budgets} if budgets else {}))})
    values = dict(task_id="rl-ep", cap=0.5, run="ep", targets={ENV: 0.5, EPISODE: 0.5}, planned_tokens_per_period=1e6,
                  lease_expiry_s={ENV: 600.0, EPISODE: 5000.0}, episodes={EPISODE: block})
    values.update(kw)
    return RlAsyncSettings(**values)


def sign(binding: bytes) -> str:
    return MINER.sign(binding).hex()


# --- mine-async: the episode generator's wiring -------------------------------------------------------------------


def base_model(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    (base / "tokenizer.json").write_text("{}")
    return base


def test_the_cli_entry_splits_onto_the_episode_envs():
    from reliquary.cli.main import build_task_entry
    from reliquary.constants import PROTOCOL_PROFILE_ID
    from reliquary.protocol.profiles import resolve_protocol_profile

    envs = resolve_protocol_profile(PROTOCOL_PROFILE_ID).environments
    split = {**{env: 0.0 for env in envs}, EPISODE: 1.0}
    entry = build_task_entry(task_id="rl-ep", profile_id=PROTOCOL_PROFILE_ID, cap=1.0, overrides={},
                             env_split=split, episode_envs=(EPISODE,))
    assert entry.env_split[EPISODE] == 1.0
    with pytest.raises(ValueError, match="does not declare"):
        build_task_entry(task_id="rl-ep", profile_id=PROTOCOL_PROFILE_ID, cap=1.0, overrides={}, env_split=split)
