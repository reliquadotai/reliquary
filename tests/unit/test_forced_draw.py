"""The miner's forced draw over an episode's model tokens."""
import asyncio
from types import SimpleNamespace

import pytest
import torch
from reliquary.miner.forced_draw import DrawBinding, ForcedDraws, forced_sampling_params
from reliquary.miner.vllm_generation import ForcedSeedVLLMProcessor
from reliquary.protocol.seed_pool import SeedPool
from reliquary.validator.verifier import policy_token_positions
from tests.unit.episode_v2_fixtures import episode_contract, episode_pool

POOL = episode_pool(episode_contract())
SEED = 5


def run(engine, session, prompt):
    return asyncio.run(engine.generate(session, prompt, None))


def test_a_binding_refuses_a_seed_outside_the_pool():
    with pytest.raises(ValueError):
        DrawBinding(POOL, POOL.pool_seeds)


def test_a_session_is_bound_once():
    draws = ForcedDraws()
    draws.bind("t", DrawBinding(POOL, 1))
    draws.bind("t", DrawBinding(POOL, 1))                                 # the same binding again
    with pytest.raises(ValueError, match="already bound"):
        draws.bind("t", DrawBinding(POOL, 2))
    draws.drop("t")
    assert draws.get("t") is None


def test_forced_sampling_takes_the_processors_pick_and_keeps_the_jobs_stops():
    base = {"n": 1, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "stop_token_ids": [2], "ignore_eos": True,
            "logprobs": 1, "detokenize": False}
    draw = DrawBinding(POOL, SEED).extra_args(7)
    params = forced_sampling_params(base, draw)
    assert params["temperature"] == 0.0 and params["top_p"] == 1.0 and params["top_k"] == -1
    assert params["stop_token_ids"] == [2] and params["logprobs"] == 1 and params["extra_args"] == draw
    assert base["temperature"] == 1.0


def test_the_processor_reads_the_episode_stream_at_model_token_positions(monkeypatch):
    """Two turns through ForcedSeedVLLMProcessor read u(seed, 0..n-1) over the concatenated model tokens,
    exactly the validator's ``seed_uniforms`` over the episode's policy positions."""
    read = []
    real = SeedPool.uniform

    def spy(self, seed_index, position):
        read.append((seed_index, position))
        return real(self, seed_index, position)

    monkeypatch.setattr(SeedPool, "uniform", spy)
    binding = DrawBinding(POOL, SEED)
    processor = ForcedSeedVLLMProcessor()
    logits = torch.zeros(1, 16)
    offset = 0
    reads = []
    for turn_tokens in (3, 2):
        params = SimpleNamespace(extra_args=binding.extra_args(offset))
        processor.update_state(SimpleNamespace(removed=(), added=[(0, params)], moved=()))
        read.clear()
        for _ in range(turn_tokens):
            processor.apply(logits)
        assert read == [(SEED, offset + j) for j in range(turn_tokens)]
        reads += read
        processor.update_state(SimpleNamespace(removed=(0,), added=(), moved=()))
        offset += turn_tokens
    # the validator's stream: u(seed, j) for j over the episode's policy positions (batcher.seed_uniforms)
    tokens = list(range(12))
    meta = {"episode": {"assistant_spans": [[3, 6], [8, 10]]}}
    positions = policy_token_positions(tokens, meta)
    assert reads == [(SEED, j) for j in range(len(positions))]
    assert [real(POOL, s, p) for s, p in reads] == [POOL.uniform(SEED, j) for j in range(len(positions))]


class _FakeVllmEngine:
    def __init__(self):
        self.requests = []

    def add_request(self, request_id, prompt, params):
        self.requests.append((request_id, params))


class _FakeLLM:
    kwargs = None

    def __init__(self, **kwargs):
        type(self).kwargs = kwargs
        self.llm_engine = _FakeVllmEngine()


class _FakeRunner:
    def _sample(self, logits, spec_decode_metadata):
        return logits
