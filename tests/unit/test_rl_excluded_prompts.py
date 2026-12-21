"""Rows of an RL range that RL never draws (``rl_prompt_ranges.rl_excluded_prompts``): EnvScaler's RL worlds no
policy wins yet. The miner never picks one; the validator refuses a lease of one."""
from __future__ import annotations

import os
import random
from types import SimpleNamespace

import pytest

from reliquary.environment.agentic.envs.envscaler_tools_v2 import corpus as layout
from reliquary.protocol.rl_prompt_ranges import RL_EXCLUDED_WORLDS, PromptRows  # noqa: E402
from reliquary.validator.rl_lease_quota import QuotaConfig, QuotaController
from reliquary.validator.rl_leases import LeaseBook, LeaseBookConfig, LeaseRequest

ENV = "envscaler_tools_v2"
LENGTH = 7825                                   # the split RL_PROMPT_RANGES cut envscaler_tools_v2 against
WORLDS = sorted(RL_EXCLUDED_WORLDS[ENV][0])


class _Env:
    """``len`` and ``scenario(row).env_id``: what ``rl_excluded_prompts`` reads of an environment."""

    def __init__(self, world_of, length=LENGTH):
        self._world_of, self._length = world_of, length

    def __len__(self):
        return self._length

    def scenario(self, row):
        return SimpleNamespace(env_id=self._world_of(row))


@pytest.fixture(autouse=True)
def _real_ranges(real_rl_prompt_ranges):
    """The real RL ranges (the unit conftest offers every env its whole split otherwise)."""


def test_the_validator_refuses_a_lease_of_an_excluded_row(tmp_path):
    book = LeaseBook(tmp_path / "leases.sqlite3",
                     LeaseBookConfig(expiry_s={ENV: 600.0}, prompt_range={ENV: PromptRows(0, 1296, ((3, 4),))}),
                     quota=QuotaController(QuotaConfig(initial=4)), clock=lambda: 1.8e9, rng=random.Random(7))
    book.adopt_checkpoint(0)
    with pytest.raises(ValueError):
        book.check_request(LeaseRequest(hotkey="A", environment=ENV, prompt_ids=(2, 3), checkpoint=0))
    book.check_request(LeaseRequest(hotkey="A", environment=ENV, prompt_ids=(2, 4), checkpoint=0))


@pytest.fixture(scope="module")
def real_corpus():
    if not os.environ.get(layout.DATA_ENV_VAR):
        pytest.skip(f"{layout.DATA_ENV_VAR} not set")
    return layout.default_corpus()
