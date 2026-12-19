"""The V2-runner processor must draw exactly what the protocol draws.

The V2 runner hands the processor each row's slot and sequence length; the completion position is that
length minus the slot's prompt length. These tests pin that arithmetic and the slot bookkeeping: a wrong
position or a stale slot would silently draw another position's or another rollout's stream.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reliquary.constants import T_PROTO, TOP_K_PROTO, TOP_P_PROTO
from reliquary.environment.forced_sampling import pick, u_at, warp
from reliquary.miner.vllm_forced_draw_v2 import TRACE_ENV, ForcedDrawV2Processor
from reliquary.miner.vllm_generation import FORCED_SEED_KEY, forced_seed_extra_args

RANDOMNESS = "ab" * 32
CHECKPOINT = "c" * 40
VOCAB = 512
SLOTS = 8


def _params(rollout_index: int, prompt_idx: int = 7, base_offset: int = 0, **extra):
    return SimpleNamespace(extra_args=forced_seed_extra_args(
        randomness=RANDOMNESS, prompt_idx=prompt_idx, checkpoint_hash=CHECKPOINT,
        rollout_index=rollout_index, base_offset=base_offset, **extra,
    ))


def _free():
    return SimpleNamespace(extra_args=None)


class _ReqStates(SimpleNamespace):
    """The runner's per-slot lengths, as host arrays (``.np``)."""

    def __init__(self):
        super().__init__(prompt_len=SimpleNamespace(np=np.zeros(SLOTS, dtype=np.int32)),
                         prefill_len=SimpleNamespace(np=np.zeros(SLOTS, dtype=np.int32)))

    def admit(self, slot: int, prompt_len: int, prefill_len: int | None = None):
        self.prompt_len.np[slot] = prompt_len
        self.prefill_len.np[slot] = prompt_len if prefill_len is None else prefill_len


def _ctx(slots, seq_lens):
    return SimpleNamespace(idx_mapping_np=np.asarray(slots, dtype=np.int32),
                           seq_lens_upper_bound_np=np.asarray(seq_lens, dtype=np.int32))


def _processor():
    states = _ReqStates()
    return ForcedDrawV2Processor(SimpleNamespace(speculative_config=None), states), states


def _expected(logits: torch.Tensor, rollout_index: int, step: int, prompt_idx: int = 7) -> int:
    probs = warp(logits, t=T_PROTO, top_k=TOP_K_PROTO, top_p=TOP_P_PROTO)
    return pick(probs, u_at(RANDOMNESS, prompt_idx, CHECKPOINT, rollout_index, step))


def test_v2_picks_what_the_protocol_picks():
    torch.manual_seed(0)
    processor, states = _processor()
    states.admit(4, prompt_len=5)
    assert processor.add_request(4, _params(rollout_index=3)) is True

    logits = torch.randn(1, VOCAB)
    forced = processor.apply(logits.clone(), _ctx([4], [7]))

    chosen = int(forced[0].argmax())
    assert chosen == _expected(logits[0], rollout_index=3, step=2)
    assert forced[0, chosen] == 0.0
    assert torch.isinf(forced[0]).sum() == VOCAB - 1


@pytest.mark.parametrize("base_offset", [0, 40])
def test_v2_first_token_draws_the_base_offset(base_offset):
    torch.manual_seed(1)
    processor, states = _processor()
    states.admit(0, prompt_len=12)
    processor.add_request(0, _params(rollout_index=1, base_offset=base_offset))

    logits = torch.randn(1, VOCAB)
    chosen = int(processor.apply(logits.clone(), _ctx([0], [12]))[0].argmax())

    assert chosen == _expected(logits[0], rollout_index=1, step=base_offset)


def test_v2_a_preempted_request_resumes_where_it_stopped():
    torch.manual_seed(2)
    processor, states = _processor()
    states.admit(1, prompt_len=20)
    processor.add_request(1, _params(rollout_index=6))
    processor.apply(torch.randn(1, VOCAB), _ctx([1], [20]))

    # Preempted, then re-admitted in another slot with its 9 generated tokens folded into the refill.
    states.admit(5, prompt_len=20, prefill_len=29)
    processor.add_request(5, _params(rollout_index=6))
    logits = torch.randn(1, VOCAB)
    chosen = int(processor.apply(logits.clone(), _ctx([5], [29]))[0].argmax())

    assert chosen == _expected(logits[0], rollout_index=6, step=9)


def test_v2_reordered_rows_keep_their_own_streams():
    torch.manual_seed(3)
    processor, states = _processor()
    states.admit(1, prompt_len=10)
    states.admit(3, prompt_len=30)
    processor.add_request(1, _params(rollout_index=1))
    processor.add_request(3, _params(rollout_index=3))

    logits = torch.randn(2, VOCAB)
    forced = processor.apply(logits.clone(), _ctx([3, 1], [34, 12]))

    assert int(forced[0].argmax()) == _expected(logits[0], rollout_index=3, step=4)
    assert int(forced[1].argmax()) == _expected(logits[1], rollout_index=1, step=2)


def test_v2_unforced_rows_are_left_to_the_engine():
    torch.manual_seed(4)
    processor, states = _processor()
    states.admit(0, prompt_len=8)
    states.admit(2, prompt_len=8)
    assert processor.add_request(0, _free()) is False
    processor.add_request(2, _params(rollout_index=0))

    logits = torch.randn(2, VOCAB)
    forced = processor.apply(logits.clone(), _ctx([0, 2], [9, 8]))

    assert torch.equal(forced[0], logits[0])
    assert int(forced[1].argmax()) == _expected(logits[1], rollout_index=0, step=0)


def test_v2_a_reused_slot_starts_fresh():
    torch.manual_seed(5)
    processor, states = _processor()
    states.admit(2, prompt_len=6)
    processor.add_request(2, _params(rollout_index=2))
    processor.add_request(2, _free())

    logits = torch.randn(1, VOCAB)
    forced = processor.apply(logits.clone(), _ctx([2], [6]))

    assert torch.equal(forced, logits)


def test_v2_reads_a_public_pool_by_seed():
    from tests.unit.test_public_pool_sampling import _pool

    pool = _pool()
    torch.manual_seed(17)
    processor, states = _processor()
    states.admit(0, prompt_len=11)
    processor.add_request(0, SimpleNamespace(extra_args=forced_seed_extra_args(
        randomness=pool.randomness, prompt_idx=pool.prompt_idx, checkpoint_hash=pool.checkpoint_hash,
        rollout_index=0, base_offset=1, seed_pool=pool, seed_index=3)))

    logits = torch.randn(1, VOCAB)
    chosen = int(processor.apply(logits.clone(), _ctx([0], [13]))[0].argmax())

    probs = warp(logits[0], t=T_PROTO, top_k=TOP_K_PROTO, top_p=TOP_P_PROTO)
    assert chosen == pick(probs, pool.uniform(3, 3))


def test_v2_a_partial_refill_row_is_left_alone():
    # GPU 2026-12-17: under heavy preemption a partial chunk of a re-prefill reached apply at position -50.
    torch.manual_seed(6)
    processor, states = _processor()
    states.admit(3, prompt_len=100, prefill_len=150)
    processor.add_request(3, _params(rollout_index=4))

    logits = torch.randn(1, VOCAB)
    forced = processor.apply(logits.clone(), _ctx([3], [50]))

    assert torch.equal(forced, logits)


def test_v2_refuses_speculative_decoding():
    config = SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=2))

    with pytest.raises(RuntimeError, match="speculative"):
        ForcedDrawV2Processor(config, _ReqStates())


def test_v2_refuses_a_malformed_draw_at_admission():
    params = _params(rollout_index=0)
    params.extra_args[FORCED_SEED_KEY]["warp"] = {"t": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.0}

    with pytest.raises(ValueError):
        ForcedDrawV2Processor.validate_params(params)
    ForcedDrawV2Processor.validate_params(_free())
    ForcedDrawV2Processor.validate_params(_params(rollout_index=0))


def test_v2_trace_records_each_forced_pick(tmp_path, monkeypatch):
    trace = tmp_path / "trace.jsonl"
    monkeypatch.setenv(TRACE_ENV, str(trace))
    torch.manual_seed(7)
    processor, states = _processor()
    states.admit(0, prompt_len=4)
    states.admit(1, prompt_len=4)
    processor.add_request(0, _params(rollout_index=2, prompt_idx=9))
    processor.add_request(1, _free())

    logits = torch.randn(2, VOCAB)
    forced = processor.apply(logits.clone(), _ctx([1, 0], [5, 7]))

    lines = [json.loads(line) for line in trace.read_text().splitlines()]
    assert lines == [{"prompt_idx": 9, "rollout_index": 2, "position": 3, "pick": int(forced[1].argmax())}]


V2_BUILD = "0.1.dev26393+gf247de72b"


def _fake_vllm(monkeypatch, version):
    import sys
    from types import ModuleType

    from reliquary.miner import vllm_generation

    cls = type("GPUModelRunner", (), {"_sample": lambda self, logits, spec_decode_metadata: None})
    vllm = ModuleType("vllm")
    vllm.__version__ = version
    runner_module = ModuleType("vllm.v1.worker.gpu_model_runner")
    runner_module.GPUModelRunner = cls
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_model_runner", runner_module)
    monkeypatch.setattr(vllm_generation, "_runner_class", lambda: cls)
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    return vllm


def test_the_pinned_v2_build_gets_the_v2_processor(monkeypatch):
    import os

    from reliquary.miner.vllm_generation import forced_draw_engine

    _fake_vllm(monkeypatch, V2_BUILD)

    assert forced_draw_engine() == ("v2", ForcedDrawV2Processor)
    assert os.environ["VLLM_USE_V2_MODEL_RUNNER"] == "1"


def test_another_dev_build_is_refused(monkeypatch):
    from reliquary.miner.vllm_generation import forced_draw_engine

    _fake_vllm(monkeypatch, "0.1.dev26400+gabc")

    with pytest.raises(RuntimeError) as refused:
        forced_draw_engine()
    assert V2_BUILD in str(refused.value) and "0.30" in str(refused.value)


def test_v030_still_gets_the_runner_draw(monkeypatch):
    import os

    from reliquary.miner.vllm_generation import RunnerForcedSeedVLLMProcessor, forced_draw_engine

    _fake_vllm(monkeypatch, "0.30.0")

    assert forced_draw_engine() == ("v1", RunnerForcedSeedVLLMProcessor)
    assert os.environ["VLLM_USE_V2_MODEL_RUNNER"] == "0"


def test_a_v1_env_on_the_v2_build_is_refused(monkeypatch):
    from reliquary.miner.vllm_generation import forced_draw_engine

    _fake_vllm(monkeypatch, V2_BUILD)
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")

    with pytest.raises(RuntimeError, match="VLLM_USE_V2_MODEL_RUNNER"):
        forced_draw_engine()


def test_the_generator_builds_its_engine_with_the_v2_processor(monkeypatch):
    import reliquary.miner.engine_reaper as reaper
    from reliquary.miner.vllm_generation import VLLMRolloutGenerator

    vllm = _fake_vllm(monkeypatch, V2_BUILD)
    built = {}

    class _LLM:
        def __init__(self, **kwargs):
            built.update(kwargs)

    vllm.LLM = _LLM
    monkeypatch.setattr(reaper, "child_pids", lambda: [])
    monkeypatch.setattr(reaper, "reap_engine_children_on_exit", lambda before: None)

    VLLMRolloutGenerator("model")

    assert built["logits_processors"] == [ForcedDrawV2Processor]
