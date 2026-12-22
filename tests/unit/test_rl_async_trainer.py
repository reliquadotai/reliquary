"""The async trainer loop (P4, rl-async-design.md §4.6-4.9): batches at the env mix from the TrainingBuffer, the
training forward as verification (floor mask before the backward, pooled group judgment with a back-out pass),
report_training, checkpoint publication and adoption, price signals; the window path untouched."""
from __future__ import annotations

import contextlib
import sqlite3
import threading
import zlib

import torch

from reliquary.environment import forced_sampling as fs
from reliquary.validator.rl_buffer import SubmittedGroup, TrainingBuffer
from tests.unit.test_substitution_loss import _VOCAB, _Model, _logits_at

N_TOK, ROLLOUTS = 24, 4


class Book:
    """The lease book's surface the buffer and the loop use."""

    def __init__(self, latest=3):
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.lock = threading.RLock()
        self.latest_checkpoint = latest
        self.adopted = []

    @contextlib.contextmanager
    def transaction(self):
        with self.lock:
            yield
            self.db.commit()

    def adopt_checkpoint(self, k):
        self.adopted.append(k)
        self.latest_checkpoint = k


class Clock:
    def __init__(self, on_sleep=None):
        self.t, self.on_sleep = 0.0, on_sleep

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s
        if self.on_sleep is not None:
            self.on_sleep()


def submitted(model, lease, env="math", k=3, arrived=0.0, forged=(), rewards=None, n=N_TOK, prompt_idx=7, noisy=()):
    """A buffered group whose rollouts follow the model's Gumbel pick for the lease's uniforms (forged: random;
    noisy: every 4th token random, honest drift at ~0.8)."""
    base = SubmittedGroup(lease_id=lease, hotkey="A", environment=env, prompt_idx=prompt_idx, checkpoint=k,
                          nonce="cd" * 32, arrived_at=arrived, rewards=tuple(rewards or [1.0, 0.0] * (ROLLOUTS // 2)),
                          truncated=(False,) * ROLLOUTS, prompt_tokens=(1, 2, 3),
                          completions=tuple((0,) * n for _ in range(ROLLOUTS)), force_spans=(None,) * ROLLOUTS)
    gen = torch.Generator().manual_seed(zlib.crc32(lease.encode()) % 1000)
    completions = []
    for i in range(ROLLOUTS):
        us, tokens = base.draw_uniforms(i), [3]
        for j in range(n):
            if i in forged or (i in noisy and j % 4 == 3):
                tokens.append(int(torch.randint(0, _VOCAB, (1,), generator=gen)))
            else:
                tokens.append(int(fs.pick_rows(_logits_at(model, tokens[-1]), [us[j]], draw=fs.DRAW_GUMBEL_MAX)[0]))
        completions.append(tuple(tokens[1:]))
    return SubmittedGroup(**{**base.__dict__, "completions": tuple(completions)})


# --- batch assembly ----------------------------------------------------------------------------------------------


# --- the gate ----------------------------------------------------------------------------------------------------


# --- the loop ----------------------------------------------------------------------------------------------------


def test_a_buffer_file_from_before_the_attempt_count_opens_and_serves():
    model, book = _Model(), Book()
    book.db.execute("CREATE TABLE rl_buffer(lease_id TEXT PRIMARY KEY, environment TEXT NOT NULL, k INTEGER NOT NULL, "
                    "arrived_at REAL NOT NULL, hotkey TEXT NOT NULL, state TEXT NOT NULL, body BLOB NOT NULL)")
    buffer = TrainingBuffer(book)
    buffer.push(submitted(model, "g", n=2))
    assert [g.lease_id for g in buffer.take(1)] == ["g"] and buffer.take_exhausted(1, 10) == []
    buffer.release(["g"])
    assert [g.lease_id for g in buffer.take_exhausted(1, 10)] == ["g"]


# --- prefetch and parallel reports -------------------------------------------------------------------------------
