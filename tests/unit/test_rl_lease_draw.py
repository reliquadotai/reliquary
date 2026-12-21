"""One lease, one draw: the miner, the validator (audits) and the trainer key the forced draw identically from the
lease (``protocol/rl_draw.py``). The miner's side is its real path: the lease answer, ``draw_context``, the vLLM
request's extra args and the runner-keyed processor's per-position uniform."""
from __future__ import annotations

import random

import pytest

from reliquary.environment.forced_sampling import u_at
from reliquary.protocol.rl_draw import lease_draw_context, lease_uniforms, pooled_rate, rollout_rate
from reliquary.validator.rl_lease_quota import QuotaConfig, QuotaController
from reliquary.validator.rl_leases import LeaseBook, LeaseBookConfig, LeaseRequest

ENV = "math"
LENGTHS = [5, 1, 9] + [3] * 13


@pytest.fixture
def lease(tmp_path):
    book = LeaseBook(tmp_path / "leases.sqlite3", LeaseBookConfig(expiry_s={ENV: 600.0}),
                     quota=QuotaController(QuotaConfig(initial=4)), clock=lambda: 1_800_000_000.0,
                     rng=random.Random(0))
    book.adopt_checkpoint(7)
    yield book.grant([LeaseRequest("A", ENV, (42,), 7)])[0].leases[0]
    book.close()


def test_a_malformed_nonce_or_checkpoint_is_refused():
    with pytest.raises(ValueError):
        lease_draw_context("ABCD", 1, 0)
    with pytest.raises(ValueError):
        lease_draw_context("zz", 1, 0)
    with pytest.raises(ValueError):
        lease_draw_context("ab", 1, -1)


def test_a_rollout_too_short_for_a_rate_is_left_to_the_gap_tests():
    """(stochastic, stochastic matches, drawn, drawn matches): one honest near-tie in 3 tokens is no evidence."""
    assert rollout_rate((3, 2, 3, 2)) == 1.0 and rollout_rate((0, 0, 0, 0)) == 0.0
    assert rollout_rate((5, 4, 40, 30)) == 0.75                     # long enough: the rate on every drawn position
    assert rollout_rate((25, 20, 40, 35)) == 0.8                    # enough stochastic positions: their rate
    assert pooled_rate([(3, 2, 3, 2)] * 4) == 8 / 12                # a group pools every position, short or not


def test_a_range_of_uniforms_is_u_at_bit_for_bit():
    from reliquary.environment.forced_sampling import u_range

    rng = random.Random(3)
    for _ in range(5):
        randomness = "".join(rng.choice("0123456789abcdef") for _ in range(64))
        tag = "".join(rng.choice("0123456789abcdef") for _ in range(rng.randint(1, 80)))
        prompt, rollout, n = rng.randrange(2**40), rng.randrange(16), rng.randrange(1, 400)
        assert u_range(randomness, prompt, tag, rollout, n) == [u_at(randomness, prompt, tag, rollout, t)
                                                                 for t in range(n)]
    assert u_range("r", 1, "c", 0, 0) == []


def test_the_parallel_batch_returns_the_same_floats():
    from reliquary.protocol.rl_draw import lease_uniforms_many

    jobs = [("ab" * 16, 10 + i, 7, i % 16, 50 + 13 * i) for i in range(12)]
    expected = [lease_uniforms(*job) for job in jobs]
    assert lease_uniforms_many(jobs, parallel=False) == expected
    assert lease_uniforms_many(jobs, parallel=True) == expected            # a spawned pool, floats bit for bit
    assert lease_uniforms_many([], parallel=True) == []
