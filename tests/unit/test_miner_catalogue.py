"""Miners build their prompts from the announced catalogue, and every miner-side reader of the announcement
serves the envs its schedule added."""
import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("reliquary_sandbox_verifiers")
bt = pytest.importorskip("bittensor")

from reliquary.environment.bridged_episode import BridgedEpisodeSource  # noqa: E402
from reliquary.protocol.service_schedule import ScheduleError, next_schedule  # noqa: E402
from tests.unit.episode_v2_fixtures import (
    ADDED,
    ADDED_IDENTITY,
    CATALOGUE,
    CATALOGUE_IMAGES,
    ENV_PACKAGE,
    EPISODE,
    PROMPT_TEXT,
    WINDOW_BEACON,
    added_block,
    bridged_version,
    episode_contract,
    episode_runtime,
)
from tests.unit.service_v2_fixtures import MATH  # noqa: E402

IMAGE = CATALOGUE_IMAGES["base"]
SHARES = {MATH: 4000, EPISODE: 3000, ADDED: 3000}


class FakeVerifiersEnv:
    def __init__(self, split, rows=40, text=PROMPT_TEXT):
        self.split, self.rows, self.text = split, rows, text
        self.lock = SimpleNamespace(images=dict(CATALOGUE_IMAGES))     # the catalogue's lock digest

    def taskset(self, split):
        assert split == self.split
        return list(range(self.rows))

    def task(self, split, index):
        assert split == self.split
        return SimpleNamespace(data=SimpleNamespace(prompt=self.text))

    def sandbox_task(self, split, index):
        return SimpleNamespace(image=IMAGE, limits=SimpleNamespace(cpus=None, memory_bytes=None))


def build_source(identities):
    def build(config):
        return BridgedEpisodeSource(config, env=FakeVerifiersEnv(config.rl_split),
                                    identity=identities[config.environment])
    return build


def forbidden(name):
    raise AssertionError(f"the static registry was used for {name}")


ROWS = 40                                                           # the fake env's taskset


def pinned_added_block():
    """The added env's block as its operator described it: its version is the manifest of the fake install."""
    block = added_block()
    rows = {"id": block["environment"]["dataset"]["id"], "rows": ROWS}
    return added_block(version=bridged_version(block["catalogue"], ADDED_IDENTITY, ROWS), dataset=rows)


def with_added(contract, schedule, *, active=True, block=None):
    block = block or added_block()
    if not active:
        return next_schedule(contract, schedule, add={ADDED: block})
    return next_schedule(contract, schedule, add={ADDED: block}, active=list(SHARES), shares=SHARES)


def announcement(tmp_path, *, added=False, catalogue=CATALOGUE, version=None):
    """The window's announcement; a catalogued order pins the fake install's manifest (``version`` overrides)."""
    if catalogue is not None:
        version = version or bridged_version(catalogue, ENV_PACKAGE, ROWS)
        contract = episode_contract(catalogue=catalogue, rows=ROWS, episode_version=version)
    else:
        contract = episode_contract()
    rt = episode_runtime(tmp_path, contract)
    value = rt.announcement(window=1, randomness=WINDOW_BEACON)
    return value if not added else dict(value, schedule=with_added(contract, rt.schedule,
                                                                   block=pinned_added_block()).to_dict())


# -- the prompts --------------------------------------------------------------------------------------------


# -- the stack and the loop: an added env through every miner-side reader --------------------------------


# -- the group miner -----------------------------------------------------------------------------------------


def test_the_group_miner_mines_an_added_env(tmp_path):
    from reliquary.constants import M_ROLLOUTS
    from reliquary.protocol.seed_pool import pool_from_service_policy
    from reliquary.protocol.service_episode import EpisodePrecommit
    from tests.unit.test_episode_group_miner import Clock, alternating, world

    w = world(tmp_path, alternating(2 * M_ROLLOUTS), clock=Clock())
    plain = w.rt.announcement(window=1, randomness=WINDOW_BEACON)
    value = dict(plain, schedule=with_added(w.rt.contract, w.rt.schedule).to_dict())

    def mine(announcement_):
        return asyncio.run(w.miner.mine_task(announcement=announcement_, randomness="cd" * 32, window=1,
                                             environment=ADDED, task_index=3, open_until=None))

    with pytest.raises(ValueError, match="not in this order"):
        mine(plain)
    mine(value)
    (body,) = w.miner._sessions.bodies
    precommit = EpisodePrecommit.from_dict(body["precommit"])
    pool = pool_from_service_policy(value, environment=ADDED, prompt_idx=3,
                                    checkpoint_hash=plain["checkpoint"]["revision"])
    assert (precommit.environment, precommit.task_index) == (ADDED, 3)
    assert precommit.pool_sha256 == pool.sha256 and precommit.order == w.rt.contract.sha256


# -- the legacy engine's two readers ------------------------------------------------------------------------


def test_the_legacy_engine_reads_an_announcement_with_an_added_env(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from reliquary.miner.engine import MiningEngine, maybe_pull_checkpoint

    # The order's checkpoint policy is task-scoped: the runtime that reads it is too.
    monkeypatch.setenv("RELIQUARY_TASK_SCOPED_CHECKPOINTS", "1")
    monkeypatch.setenv("RELIQUARY_TASK_ID", "next-rl")
    monkeypatch.setenv("RELIQUARY_TRAINING_RUN_ID", "run-1")
    rt = episode_runtime(tmp_path)
    plain = rt.announcement(window=1, randomness=WINDOW_BEACON)
    value = dict(plain, schedule=with_added(rt.contract, rt.schedule).to_dict())
    malformed = dict(plain, schedule=with_added(rt.contract, rt.schedule).to_dict())
    malformed["schedule"]["environments"][ADDED]["added"]["environment"]["episode"]["max_turns"] = 99

    def pull(policy):
        state = SimpleNamespace(service_policy=policy, checkpoint_n=0, checkpoint_repo_id=None,
                                checkpoint_revision=None)
        return asyncio.run(maybe_pull_checkpoint(state, 0, "", "", "cached", download_fn=AsyncMock(),
                                                 load_fn=MagicMock()))

    assert pull(value) == pull(plain) == (0, "", "", "cached")
    with pytest.raises(ScheduleError):
        pull(malformed)

    engine = object.__new__(MiningEngine)
    engine.max_new_tokens = 2
    engine.tokenizer = SimpleNamespace(decode=lambda tokens: str(tokens[0]))
    env = SimpleNamespace(name=MATH, compute_reward=lambda problem, text: None)
    generations = [{"tokens": [99, 0], "prompt_length": 1}] * 8
    binding = engine._service_submission_binding(value, generations, {}, env)
    assert binding == engine._service_submission_binding(plain, generations, {}, env)
    assert binding["contract_sha256"] == rt.contract.sha256
    with pytest.raises(ScheduleError):
        engine._service_submission_binding(malformed, generations, {}, env)
