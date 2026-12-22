"""The HF auditor's router replay on a tiny random Qwen4 (transformers 5.27): the claimed experts are the ones used,
rows past the claim keep the model's own top-k, and the statistic counts the completion cells over ``inv_epsilon``."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

EPS = 0.1
IDS = [1, 5, 9, 17, 33, 65, 3, 7, 11, 2]
PROMPT_LEN = 4


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    from reliquary.shared.modeling import load_text_only_model
    from tests.unit.test_moe_loading import _qwen4_moe

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("qwen4")
    _qwen4_moe().save_pretrained(path)
    loaded = load_text_only_model(str(path), torch_dtype=torch.float32).eval()
    with torch.no_grad():
        for m in _routers(loaded):
            m.weight.mul_(20.0)      # random init logits are ~0.1 apart: spread them past the epsilon
    return loaded


def _routers(model):
    return [m for m in model.modules() if type(m).__name__.endswith("TopKRouter")]


def _forward(model, ids=IDS):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids]), use_cache=False).logits[0]


def _captured(model, ids=IDS):
    """Logits, and per layer the (router logits, indices) the routers returned."""
    seen = []
    handles = [r.register_forward_hook(lambda _m, _i, out: seen.append((out[0].detach(), out[2].detach())))
               for r in _routers(model)]
    try:
        logits = _forward(model, ids)
    finally:
        for h in handles:
            h.remove()
    return logits, seen


def _canonical(per_layer, rows):
    """(rows, layers, top_k) uint8 bytes, experts sorted, from per-layer [tokens, top_k] index tensors."""
    stacked = torch.stack([idx[:rows] for idx in per_layer], dim=1)
    return stacked.sort(dim=-1).values.to(torch.uint8).numpy().tobytes()


def _own(model, ids=IDS):
    logits, seen = _captured(model, ids)
    return logits, _canonical([idx for _, idx in seen], len(ids) - 1)


def _bottom(model, ids=IDS):
    _, seen = _captured(model, ids)
    k = _routers(model)[0].top_k
    return _canonical([lg.topk(k, dim=-1, largest=False).indices for lg, _ in seen], len(ids) - 1)


def test_replaying_the_models_own_routing_changes_nothing(model):
    from reliquary.moe.replay import RouterReplay

    plain, canonical = _own(model)
    with RouterReplay(model, inv_epsilon=EPS) as replay:
        replay.set(canonical, rows=len(IDS) - 1, prompt_len=PROMPT_LEN)
        replayed = _forward(model)
    torch.testing.assert_close(replayed, plain, atol=1e-6, rtol=0)
    assert all("forward" not in vars(r) for r in _routers(model)), "the routers are restored on exit"


def test_a_replayed_routing_is_the_one_used(model):
    from reliquary.moe.replay import RouterReplay

    plain = _forward(model)
    canonical = _bottom(model)
    with RouterReplay(model, inv_epsilon=EPS) as replay:
        replay.set(canonical, rows=len(IDS) - 1, prompt_len=PROMPT_LEN)
        logits, seen = _captured(model)
    assert not torch.allclose(logits, plain, atol=1e-3)
    assert _canonical([idx for _, idx in seen], len(IDS) - 1) == canonical


@pytest.mark.parametrize("norm", [True, False])
def test_the_gating_weights_are_the_softmax_at_the_claimed_experts(model, monkeypatch, norm):
    from reliquary.moe.replay import RouterReplay

    for r in _routers(model):
        monkeypatch.setattr(r, "norm_topk_prob", norm)
    canonical = _bottom(model)
    weights = []
    with RouterReplay(model, inv_epsilon=EPS) as replay:
        replay.set(canonical, rows=len(IDS) - 1, prompt_len=PROMPT_LEN)
        handles = [r.register_forward_hook(lambda _m, _i, out: weights.append(out)) for r in _routers(model)]
        _forward(model)
        for h in handles:
            h.remove()
    for router_logits, scores, idx in weights:
        probs = torch.softmax(router_logits.float(), dim=-1).gather(1, idx)
        torch.testing.assert_close(scores, probs / probs.sum(-1, keepdim=True) if norm else probs)


def test_stats_count_cells_over_the_epsilon(model):
    from reliquary.moe.replay import RouterReplay

    layers = len(_routers(model))
    completion_rows = len(IDS) - PROMPT_LEN
    _, own = _own(model)
    with RouterReplay(model, inv_epsilon=EPS) as replay:
        replay.set(own, rows=len(IDS) - 1, prompt_len=PROMPT_LEN)
        _forward(model)
        assert replay.stats() == (0, completion_rows * layers)
        replay.set(_bottom(model), rows=len(IDS) - 1, prompt_len=PROMPT_LEN)
        _forward(model)
        assert replay.stats() == (completion_rows * layers, completion_rows * layers)


def test_rows_past_the_claim_use_the_models_top_k(model):
    from reliquary.moe.replay import RouterReplay

    rows = 5
    canonical = _bottom(model)
    k = _routers(model)[0].top_k
    claimed = len(canonical) // (len(IDS) - 1)
    with RouterReplay(model, inv_epsilon=EPS) as replay:
        replay.set(canonical[:rows * claimed], rows=rows, prompt_len=PROMPT_LEN)
        _, seen = _captured(model)
        assert replay.stats()[1] == (rows - PROMPT_LEN + 1) * len(seen)
    for router_logits, idx in seen:
        assert torch.equal(idx[rows:].sort(-1).values, router_logits[rows:].topk(k, -1).indices.sort(-1).values)
    assert _canonical([idx for _, idx in seen], rows) == canonical[:rows * claimed]


def test_a_batch_of_more_than_one_sequence_is_refused(model):
    from reliquary.moe.replay import RouterReplay

    _, own = _own(model)
    with RouterReplay(model, inv_epsilon=EPS) as replay:
        replay.set(own, rows=len(IDS) - 1, prompt_len=PROMPT_LEN)
        with pytest.raises(ValueError, match="one sequence"), torch.no_grad():
            model(input_ids=torch.tensor([IDS, IDS]), use_cache=False)


def test_a_routing_of_the_wrong_size_is_refused(model):
    from reliquary.moe.replay import RouterReplay

    _, own = _own(model)
    with RouterReplay(model, inv_epsilon=EPS) as replay:
        with pytest.raises(ValueError, match="bytes"):
            replay.set(own[:-1], rows=len(IDS) - 1, prompt_len=PROMPT_LEN)
        with pytest.raises(ValueError, match="prompt_len"):
            replay.set(own, rows=len(IDS) - 1, prompt_len=len(IDS))
        replay.set(own, rows=len(IDS) - 1, prompt_len=PROMPT_LEN)
        with pytest.raises(ValueError, match="rows"), torch.no_grad():
            model(input_ids=torch.tensor([IDS[:5]]), use_cache=False)


def test_stats_before_a_forward_are_refused(model):
    from reliquary.moe.replay import RouterReplay

    _, own = _own(model)
    with RouterReplay(model, inv_epsilon=EPS) as replay:
        replay.set(own, rows=len(IDS) - 1, prompt_len=PROMPT_LEN)
        with pytest.raises(RuntimeError):
            replay.stats()


def test_stats_between_count_one_turns_rows(model):
    from reliquary.moe.replay import RouterReplay

    layers = len(_routers(model))
    rows = len(IDS) - 1
    with RouterReplay(model, inv_epsilon=EPS) as replay:
        replay.set(_bottom(model), rows=rows, prompt_len=PROMPT_LEN)
        _forward(model)
        first, second = replay.stats_between(PROMPT_LEN - 1, 6), replay.stats_between(6, rows)
        assert first == ((6 - PROMPT_LEN + 1) * layers,) * 2 and second == ((rows - 6) * layers,) * 2
        assert (first[0] + second[0], first[1] + second[1]) == replay.stats()
        with pytest.raises(ValueError):
            replay.stats_between(0, 3)          # prompt rows are not measured


def test_stats_between_on_recorded_rows():
    """Without a Qwen4 in this transformers: the per-row record ``_measure`` keeps, read back per turn."""
    from torch import nn

    from reliquary.moe.replay import RouterReplay

    class FakeTopKRouter(nn.Module):
        top_k, num_experts = 2, 8

    model = nn.Sequential(FakeTopKRouter(), FakeTopKRouter())
    replay = RouterReplay(model, inv_epsilon=EPS)
    replay.set(bytes([0, 1] * 2 * 9), rows=9, prompt_len=4)            # completion rows 3..8
    with pytest.raises(RuntimeError):
        replay.stats_between(3, 9)
    logits = torch.zeros(6, 8)
    logits[[0, 4], 5] = 1.0                                           # rows 3 and 7: an unclaimed expert ahead
    for layer in range(2):
        replay._measure(layer, logits, torch.tensor([[0, 1]] * 6))
    assert replay.stats() == (4, 12)
    assert replay.stats_between(3, 5) == (2, 4) and replay.stats_between(5, 7) == (0, 4)
    assert replay.stats_between(7, 9) == (2, 4)
    with pytest.raises(ValueError):
        replay.stats_between(2, 5)
