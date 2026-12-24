"""The HF auditor's router replay on a tiny random Qwen4 (transformers 5.27; before it, on a tiny Qwen3.5 mixture of
experts, whose decoder and routers have the same shape): the claimed experts are the ones used, rows past the claim keep
the model's own top-k, and the statistic counts the completion cells over ``inv_epsilon``."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

EPS = 0.1
IDS = [1, 5, 9, 17, 33, 65, 3, 7, 11, 2]
PROMPT_LEN = 4
IMAGE = 120                               # the image placeholder's id, inside the tiny vocabulary


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    from tests.unit.test_moe_loading import _qwen4_moe, _qwen35_moe

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("moe")
    saved = (_qwen4_moe if hasattr(transformers, "Qwen4MoeForConditionalGeneration") else _qwen35_moe)()
    saved.config.image_token_id = IMAGE
    saved.save_pretrained(path)
    return str(path)


def _spread(loaded):
    with torch.no_grad():
        for m in _routers(loaded):
            m.weight.mul_(20.0)      # random init logits are ~0.1 apart: spread them past the epsilon
            if not hasattr(transformers, "Qwen4MoeForConditionalGeneration"):
                m.norm_topk_prob = True       # a Qwen3.5 router always renormalises
    return loaded


@pytest.fixture(scope="module")
def model(checkpoint):
    from reliquary.shared.modeling import load_text_only_model

    return _spread(load_text_only_model(checkpoint, torch_dtype=torch.float32).eval())


@pytest.fixture(scope="module")
def whole(checkpoint):
    """The same checkpoint loaded with its vision tower."""
    from reliquary.shared.modeling import load_vision_model

    return _spread(load_vision_model(checkpoint, torch_dtype=torch.float32).eval())


def _routers(model):
    return [m for m in model.modules() if type(m).__name__.endswith("TopKRouter")]


def _forward(model, ids=IDS):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids]), use_cache=False).logits[0]


def _with_image(model, ids):
    """The completion states of a sequence holding one image of 2 x 2 patches, read by the whole model."""
    from reliquary.validator.corpus_audit import batch_completion_hidden_states, vision

    inputs = {"pixel_values": torch.randn(4, 12, generator=torch.Generator().manual_seed(1)),
              "image_grid_thw": torch.tensor([[1, 2, 2]]),
              "mm_token_type_ids": (torch.tensor([ids]) == IMAGE).long()}
    with vision(inputs):
        return batch_completion_hidden_states(model, [(ids, PROMPT_LEN)])[0]


def _captured(model, ids=IDS, forward=_forward):
    """Logits, and per layer the (router logits, indices) the routers returned."""
    seen = []
    handles = [r.register_forward_hook(lambda _m, _i, out: seen.append((out[0].detach(), out[2].detach())))
               for r in _routers(model)]
    try:
        logits = forward(model, ids)
    finally:
        for h in handles:
            h.remove()
    return logits, seen


def _canonical(per_layer, rows):
    """(rows, layers, top_k) uint8 bytes, experts sorted, from per-layer [tokens, top_k] index tensors."""
    stacked = torch.stack([idx[:rows] for idx in per_layer], dim=1)
    return stacked.sort(dim=-1).values.to(torch.uint8).numpy().tobytes()


def _own(model, ids=IDS, forward=_forward):
    logits, seen = _captured(model, ids, forward)
    return logits, _canonical([idx for _, idx in seen], len(ids) - 1)


def _bottom(model, ids=IDS, forward=_forward):
    _, seen = _captured(model, ids, forward)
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


@pytest.mark.parametrize("batched", [False, True])
def test_only_the_completion_rows_are_counted(model, batched):
    """The prompt rows claim the worst experts, the completion rows the model's own: counted one by one here."""
    from reliquary.moe.replay import RouterReplay
    from reliquary.validator.corpus_audit import batch_completion_hidden_states

    layers, k = len(_routers(model)), _routers(model)[0].top_k
    cut = (PROMPT_LEN - 1) * layers * k
    mixed = _bottom(model)[:cut] + _own(model)[1][cut:]
    with RouterReplay(model, inv_epsilon=EPS) as replay:
        if batched:
            replay.set_many([(IDS, mixed, len(IDS) - 1, PROMPT_LEN)])
        else:
            replay.set(mixed, rows=len(IDS) - 1, prompt_len=PROMPT_LEN)
        _, seen = _captured(model, IDS, lambda m, ids: batch_completion_hidden_states(m, [(ids, PROMPT_LEN)]))
        got = replay.stats_of(0) if batched else replay.stats()
    claim = torch.frombuffer(bytearray(mixed), dtype=torch.uint8).reshape(-1, layers, k).long()
    over = 0
    for layer, (logits, _) in enumerate(seen):
        for row in range(PROMPT_LEN - 1, len(IDS) - 1):
            claimed, values = set(claim[row, layer].tolist()), logits[row].tolist()
            best = max(v for expert, v in enumerate(values) if expert not in claimed)
            over += best - min(values[expert] for expert in claimed) > EPS
    assert got == (over, (len(IDS) - PROMPT_LEN) * layers)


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
    """Without a model: the per-row record ``_measure`` keeps, read back per turn."""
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


OTHER = [1, 8, 4, 22, 40, 13, 2]          # a second, shorter sequence: padded in a batch with IDS


def _single(model, ids, canonical, prompt_len):
    """One sequence replayed alone: its completion states and stats."""
    from reliquary.moe.replay import RouterReplay
    from reliquary.validator.corpus_audit import batch_completion_hidden_states

    with RouterReplay(model, inv_epsilon=EPS) as replay:
        replay.set(canonical, rows=len(ids) - 1, prompt_len=prompt_len)
        [hidden] = batch_completion_hidden_states(model, [(ids, prompt_len)])
        return hidden, replay.stats()


def test_a_batch_replays_each_sequence_as_alone(model):
    """Right-padded together, each sequence routes to its own claim and gets the stats it gets alone."""
    from reliquary.moe.replay import RouterReplay
    from reliquary.validator.corpus_audit import batch_completion_hidden_states

    claims = [(IDS, _bottom(model), PROMPT_LEN), (OTHER, _own(model, OTHER)[1], 3)]
    alone = [_single(model, ids, c, p) for ids, c, p in claims]
    with RouterReplay(model, inv_epsilon=EPS) as replay:
        replay.set_many([(ids, c, len(ids) - 1, p) for ids, c, p in claims])
        batched = batch_completion_hidden_states(model, [(OTHER, 3), (IDS, PROMPT_LEN)])   # another order
        stats = [replay.stats_of(0), replay.stats_of(1)]
    torch.testing.assert_close(batched[1], alone[0][0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batched[0], alone[1][0], atol=1e-5, rtol=1e-5)
    assert stats == [alone[0][1], alone[1][1]]
    layers = len(_routers(model))
    assert stats[0] == ((len(IDS) - PROMPT_LEN) * layers,) * 2 and stats[1] == (0, (len(OTHER) - 3) * layers)


def test_a_batched_entry_forwarded_alone_keeps_its_claim(model):
    """A row prefilled again on its own (the draw recheck) still finds its claim among the batch's."""
    from reliquary.moe.replay import RouterReplay
    from reliquary.validator.corpus_audit import batch_completion_hidden_states

    hidden, stats = _single(model, IDS, _bottom(model), PROMPT_LEN)
    with RouterReplay(model, inv_epsilon=EPS) as replay:
        replay.set_many([(OTHER, _own(model, OTHER)[1], len(OTHER) - 1, 3),
                         (IDS, _bottom(model), len(IDS) - 1, PROMPT_LEN)])
        [again] = batch_completion_hidden_states(model, [(IDS, PROMPT_LEN)])
        assert replay.stats_of(1) == stats
        with pytest.raises(RuntimeError):
            replay.stats_of(0)                  # never forwarded
    torch.testing.assert_close(again, hidden, atol=1e-6, rtol=0)


def test_a_batch_refuses_a_sequence_it_was_not_given_and_twin_entries(model):
    from reliquary.moe.replay import RouterReplay
    from reliquary.validator.corpus_audit import batch_completion_hidden_states

    own = _own(model)[1]
    with RouterReplay(model, inv_epsilon=EPS) as replay:
        replay.set_many([(IDS, own, len(IDS) - 1, PROMPT_LEN)])
        with pytest.raises(ValueError, match="not given"):
            batch_completion_hidden_states(model, [(IDS, PROMPT_LEN), (OTHER, 3)])
        with pytest.raises(ValueError, match="same tokens"):
            replay.set_many([(IDS, own, len(IDS) - 1, PROMPT_LEN)] * 2)
        replay.clear()
        plain = _forward(model)
    torch.testing.assert_close(plain, _forward(model), atol=0, rtol=0)


def test_the_executor_gives_the_same_verdicts_batched_as_one_by_one(model):
    """The audit executor end to end on the tiny model: real replay, real scorer, forced-draw items. Batched, each
    item's draw diagnostics and routing statistic are the ones it gets scored alone."""
    from reliquary.base_market.draw import audit_spec
    from reliquary.moe.replay import RouterReplay
    from reliquary.moe.routing import RoutingShape, encode_routing
    from reliquary.validator.corpus_audit_executor import AuditExecutor
    from reliquary.validator.corpus_audit_protocol import AUDIT_PROTOCOL_V3, AuditLease

    layers, k = len(_routers(model)), _routers(model)[0].top_k
    shape = RoutingShape(layers=layers, top_k=k, experts=int(_routers(model)[0].num_experts))
    draw = audit_spec("0" * 32, 0, None, 1.0).to_wire()
    third = [3, 9, 27, 81, 4, 16, 64, 2, 6]
    items = [{"tokens": ids, "prompt_len": p, "proofs": [], "draw": draw, "routing": encode_routing(c)}
             for ids, c, p in [(IDS, _bottom(model), PROMPT_LEN), (OTHER, _own(model, OTHER)[1], 3),
                               (third, _own(model, third)[1], 2)]]
    lease = AuditLease.model_validate({
        "protocol": AUDIT_PROTOCOL_V3, "lease_id": "1" * 32, "model_id": "m", "model_revision": "r",
        "chunk_tokens": 8, "topk": 4, "expires_at": 1e12, "items": items, "dtype": "bfloat16"})

    class OneByOne(RouterReplay):
        set_many = property(lambda self: (_ for _ in ()).throw(AttributeError("set_many")))

    def run(replay_class):
        ex = AuditExecutor(http=None, executor_id="e", token="t", model_id="m", model_revision="r",
                           prefix="/rl/internal/audit", base_market=True, routing_shape=shape,
                           replay_for=lambda m: replay_class(m, inv_epsilon=EPS), batch_tokens=4096)
        ex._models = {"bfloat16": model}
        return ex._score(lease)

    batched, alone = run(RouterReplay), run(OneByOne)
    assert [o["status"] for o in batched] == ["ok"] * 3
    assert [o["routing"] for o in batched] == [o["routing"] for o in alone]
    assert batched[0]["routing"]["cells_over"] > 0 and batched[1]["routing"]["cells_over"] == 0
    for b, a in zip(batched, alone):
        assert b["draw"].keys() == a["draw"].keys()
        for key, value in b["draw"].items():
            assert value == pytest.approx(a["draw"][key], rel=1e-4, abs=1e-5), key


def test_a_batch_is_replayed_on_a_checkpoint_loaded_with_its_vision_tower(model, whole):
    """Its text is forwarded through the language model alone: the claims are laid out there."""
    from reliquary.moe.replay import RouterReplay
    from reliquary.validator.corpus_audit import batch_completion_hidden_states

    claims = [(IDS, _bottom(model), PROMPT_LEN), (OTHER, _own(model, OTHER)[1], 3)]
    alone = [_single(model, ids, c, p) for ids, c, p in claims]
    with RouterReplay(whole, inv_epsilon=EPS) as replay:
        replay.set_many([(ids, c, len(ids) - 1, p) for ids, c, p in claims])
        batched = batch_completion_hidden_states(whole, [(IDS, PROMPT_LEN), (OTHER, 3)])
        assert [replay.stats_of(0), replay.stats_of(1)] == [alone[0][1], alone[1][1]]
    for got, (expected, _) in zip(batched, alone):
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_a_sequence_with_an_image_is_replayed_through_the_whole_model(whole):
    """The image is read, the claimed experts are the ones used, and the statistic is the sequence's own."""
    from reliquary.moe.replay import RouterReplay

    ids = [1, *[IMAGE] * 4, 9, 17, 33, 65, 3, 7]
    plain, own = _own(whole, ids, _with_image)
    bottom = _bottom(whole, ids, _with_image)
    cells = (len(ids) - PROMPT_LEN) * len(_routers(whole))
    with RouterReplay(whole, inv_epsilon=EPS) as replay:
        replay.set(own, rows=len(ids) - 1, prompt_len=PROMPT_LEN)
        torch.testing.assert_close(_with_image(whole, ids), plain, atol=1e-6, rtol=0)
        assert replay.stats() == (0, cells)
        replay.set(bottom, rows=len(ids) - 1, prompt_len=PROMPT_LEN)
        assert not torch.allclose(_with_image(whole, ids), plain, atol=1e-3)
        assert replay.stats() == (cells, cells)
    as_text = _single(whole, ids, own, PROMPT_LEN)[0]
    assert not torch.allclose(as_text, plain, atol=1e-3)
