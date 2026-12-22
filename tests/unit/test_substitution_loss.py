"""The substitution loss (docs/rl-async-design.md 4.7): the policy term scores v*, the forced
Gumbel pick recomputed from the trainer's own logits with the rollout's public uniforms."""

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from reliquary.environment import forced_sampling as fs
from reliquary.validator import verifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GUMBEL_PROFILE = "teutonic-9b-reliquary-suite-v10-gumbel-dev1"
_VOCAB, _HIDDEN, _PROMPT = 48, 16, 3
_RANDOMNESS = "ab" * 32
_GUMBEL = verifier.DrawSettings(draw=fs.DRAW_GUMBEL_MAX, t=1.0, top_k=0, top_p=1.0,
                                stochastic_threshold=0.99, boundary_epsilon=0.05)


@dataclass
class _Rollout:
    tokens: list
    reward: float
    commit: dict = field(default_factory=dict)


@dataclass
class _Group:
    rollouts: list
    prompt_idx: int = 7


class _Base(torch.nn.Module):
    """Embedding-only base: the logits at a position depend on that position's token only."""

    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(_VOCAB, _HIDDEN)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class _Model(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.model = _Base()
        self.lm_head = torch.nn.Linear(_HIDDEN, _VOCAB, bias=False)
        with torch.no_grad():
            self.lm_head.weight.mul_(0.3)  # most positions stochastic (max p < 0.99)


@pytest.fixture
def substitution(monkeypatch):
    monkeypatch.setattr("reliquary.constants.TRAINING_LOSS", "substitution")
    monkeypatch.setattr(verifier, "draw_settings", lambda: _GUMBEL)


def _uniforms(rollout_index, n):
    return [fs.u_at(_RANDOMNESS, 7, "ckpt", rollout_index, j) for j in range(n)]


def _logits_at(model, token):
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        return model.lm_head(model.model.emb(torch.tensor([token])))


def _rollout(model, rollout_index, n, *, honest=True, reward=1.0, seed=0):
    """A rollout drawn with the forced Gumbel pick of ``model`` (honest), or random tokens."""
    gen = torch.Generator().manual_seed(seed + rollout_index)
    tokens = torch.randint(0, _VOCAB, (_PROMPT,), generator=gen).tolist()
    us = _uniforms(rollout_index, n)
    for j in range(n):
        if honest:
            tokens.append(int(fs.pick_rows(_logits_at(model, tokens[-1]), [us[j]],
                                           draw=fs.DRAW_GUMBEL_MAX)[0]))
        else:
            tokens.append(int(torch.randint(0, _VOCAB, (1,), generator=gen)))
    rollout = _Rollout(tokens=tokens, reward=reward, commit={
        "tokens": tokens,
        "rollout": {"prompt_length": _PROMPT, "completion_length": n, "token_logprobs": [-1.0] * n},
    })
    rollout._forced_draw_uniforms = us
    return rollout


def _plan(rollouts, advantages):
    n = sum(len(r.commit["rollout"]["token_logprobs"]) for r in rollouts)
    return [(_Group(rollouts), advantages, 1.0 / n)]


@pytest.mark.parametrize("override,expected", [("", "substitution"), ("current", "current")])
def test_gumbel_profile_defaults_to_substitution_and_the_guard_switches_it(override, expected):
    env = {**os.environ, "RELIQUARY_PROTOCOL_PROFILE": GUMBEL_PROFILE, "RELIQUARY_TRAINING_LOSS": override}
    out = subprocess.run(
        [sys.executable, "-c", "from reliquary import constants as c; print(c.TRAINING_LOSS)"],
        cwd=ROOT, env=env, capture_output=True, text=True, check=True,
    )
    assert out.stdout.strip() == expected


def test_an_unknown_training_loss_is_refused():
    env = {**os.environ, "RELIQUARY_TRAINING_LOSS": "mask"}
    out = subprocess.run([sys.executable, "-c", "import reliquary.constants"],
                         cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode != 0 and "RELIQUARY_TRAINING_LOSS" in out.stderr

