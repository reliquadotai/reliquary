"""A forced-draw position whose gap is past RECHECK_GAP is rescored under the other honest computations of the same
model (``modeling.numerics_variants``): a miss one of them does not make is a fragile position, not an edit, and
counts as its smallest gap. Measured on an ill-conditioned Qwen3.5-9B fine-tune (Affine, 2026-12-10): five honest
samples refused at single positions where the auditor's own computations disagreed by 4 to 14 nats pass, the one
sample whose misses every computation makes stays refused."""
from __future__ import annotations

import contextlib
import math

import torch

from reliquary.corpus import draw_audit, eval_draw
from reliquary.environment import forced_sampling as fs
from reliquary.validator.corpus_audit import SCORE_OK, score_sequences
from tests.unit.test_draw_only_audit import PROMPT, drawn, spec, tiny


def _miss(gap):
    return -math.expm1(-gap)


def _score(model, rows, variants):
    scores, _, _ = score_sequences(model, rows, chunk_tokens=32, topk=8, batch_tokens=1 << 16, variants=variants)
    return scores


def _perturbed(seed=0, sharpen=40.0):
    """The same weights with a sharpened LM head: a computation of the same model whose logits leave the honest
    ones by far at every position, as an ill-conditioned checkpoint's do at a few."""
    model = tiny(seed)
    with torch.no_grad():
        model.lm_head.weight.mul_(sharpen)
    return model


@contextlib.contextmanager
def _swap_weights(model, state):
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    try:
        yield
    finally:
        model.load_state_dict(saved)


def test_far_positions_are_reported_with_the_largest_miss_left():
    model = tiny()
    s = spec()
    tokens = drawn(model, spec(rollout=1))
    hidden = model.model(torch.tensor([tokens])).last_hidden_state[0, len(PROMPT) - 1:-1]
    flagged = {}
    wire = draw_audit.row_diagnostics(model.lm_head, hidden, tokens, len(PROMPT), None, s, flagged=flagged)
    above = {p: m for p, m in flagged.items() if isinstance(p, int)}
    assert above and all(m > draw_audit.RECHECK_MISS for m in above.values())
    assert max(max(above.values()), flagged["rest_max"]) == wire["max_miss"]
    assert flagged["rest_max"] <= draw_audit.RECHECK_MISS
    misses = draw_audit.position_misses(model.lm_head, hidden, tokens, len(PROMPT), s, sorted(above))
    assert misses == above


def test_a_miss_another_computation_does_not_make_is_counted_at_its_smallest_gap():
    wire = {"positions": 100, "stochastic": 30, "exact": 95, "max_miss": _miss(11.6), "last_miss": 0.0,
            "far_misses": 1}
    flagged = {40: _miss(11.6), "rest_max": _miss(1.0)}
    out, excused = draw_audit.excuse_fragile(wire, flagged, [{40: _miss(2.0)}, {40: _miss(6.4)}], last_position=99)
    assert excused == 1
    assert out["far_misses"] == 0 and math.isclose(out["max_miss"], _miss(2.0)) and out["exact"] == 95
    assert eval_draw.judge([draw_audit.diagnostics_from_wire(out)])[0]


def test_a_miss_every_computation_makes_stays_far():
    wire = {"positions": 100, "stochastic": 30, "exact": 95, "max_miss": _miss(5.4), "last_miss": 0.0,
            "far_misses": 1}
    flagged = {40: _miss(5.4), "rest_max": _miss(1.0)}
    out, excused = draw_audit.excuse_fragile(wire, flagged, [{40: _miss(4.6)}, {40: _miss(5.3)}], last_position=99)
    assert excused == 1 and out["far_misses"] == 1 and math.isclose(out["max_miss"], _miss(4.6))
    assert not eval_draw.judge([draw_audit.diagnostics_from_wire(out)])[0]


def test_an_alternative_that_draws_the_token_makes_it_exact_and_the_last_position_follows():
    wire = {"positions": 50, "stochastic": 10, "exact": 47, "max_miss": _miss(9.0), "last_miss": _miss(9.0),
            "far_misses": 1}
    flagged = {49: _miss(9.0), "rest_max": _miss(0.5)}
    out, _ = draw_audit.excuse_fragile(wire, flagged, [{49: 0.0}], last_position=49)
    assert out["exact"] == 48 and out["last_miss"] == 0.0 and out["far_misses"] == 0
    assert math.isclose(out["max_miss"], _miss(0.5))


def test_score_sequences_excuses_a_fragile_far_miss_and_keeps_a_real_one():
    honest_model, auditor = tiny(), _perturbed()
    s = spec()
    tokens = drawn(honest_model, s, n=40)
    row = [(tokens, len(PROMPT), None, None, s.to_wire())]
    ((status, chunks, plain),) = _score(auditor, row, variants=[])
    assert (status, chunks) == (SCORE_OK, ())
    assert not eval_draw.judge([draw_audit.diagnostics_from_wire(plain)])[0], "the perturbation must refuse it"
    other = [("the honest weights", lambda: _swap_weights(auditor, honest_model.state_dict()))]
    ((_, _, rechecked),) = _score(auditor, row, variants=other)
    assert eval_draw.judge([draw_audit.diagnostics_from_wire(rechecked)])[0]
    # Another draw's sample is far under every computation: still refused.
    forged = drawn(honest_model, spec(rollout=1), n=40)
    ((_, _, kept),) = _score(auditor, [(forged, len(PROMPT), None, None, s.to_wire())], variants=other)
    assert not eval_draw.judge([draw_audit.diagnostics_from_wire(kept)])[0]


def test_a_passing_row_is_never_rescored():
    model = tiny()
    s = spec()
    tokens = drawn(model, s)
    calls = []

    @contextlib.contextmanager
    def counting():
        calls.append(1)
        yield

    ((_, _, diag),) = _score(model, [(tokens, len(PROMPT), None, None, s.to_wire())],
                             variants=[("counting", counting)])
    assert eval_draw.judge([draw_audit.diagnostics_from_wire(diag)])[0] and calls == []


def test_numerics_variants_toggle_the_recurrent_state_and_the_attention():
    import types

    from reliquary.shared import modeling

    seen = []

    def kernel(q, k, v, **kw):
        seen.append(q.dtype)
        return v, None

    gdn = torch.nn.Module()
    gdn.chunk_gated_delta_rule = kernel
    model = torch.nn.Module()
    model.linear_attn = gdn
    model.config = types.SimpleNamespace(mamba_ssm_dtype="float32", _attn_implementation="flash_attention_2")
    impls = []
    model.set_attn_implementation = lambda impl: (impls.append(impl),
                                                  setattr(model.config, "_attn_implementation", impl))
    modeling.honour_recurrent_state_dtype(model)
    variants = dict(modeling.numerics_variants(model))
    assert set(variants) == {"bf16 recurrent state", "sdpa attention", "bf16 recurrent state + sdpa attention"}
    bf = torch.ones(1, 2, 1, 4, dtype=torch.bfloat16)
    with variants["bf16 recurrent state"]():
        gdn.chunk_gated_delta_rule(bf, bf, bf)
    gdn.chunk_gated_delta_rule(bf, bf, bf)
    assert seen == [torch.bfloat16, torch.float32]
    with variants["sdpa attention"]():
        assert model.config._attn_implementation == "sdpa"
    assert model.config._attn_implementation == "flash_attention_2" and impls == ["sdpa", "flash_attention_2"]


def test_a_model_with_no_other_computation_has_no_variants():
    import types

    from reliquary.shared import modeling

    model = torch.nn.Module()
    model.config = types.SimpleNamespace(_attn_implementation="sdpa")
    assert modeling.numerics_variants(model) == []


def test_a_sample_far_at_more_positions_than_the_cap_is_judged_as_is():
    """Fragile positions are rare (one to seven per honest sample); a sample far at most of its positions is another
    model's or another draw's, and rescoring it would only cost prefills: the capacity calibration's synthetic rows,
    far everywhere, made a card announce a fifth of its throughput (2026-12-10)."""
    honest_model, auditor = tiny(), _perturbed()
    s = spec()
    tokens = drawn(honest_model, s, n=draw_audit.RECHECK_MAX_POSITIONS + 40)
    calls = []

    @contextlib.contextmanager
    def counting():
        calls.append(1)
        yield

    ((_, _, diag),) = _score(auditor, [(tokens, len(PROMPT), None, None, s.to_wire())],
                             variants=[("counting", counting)])
    assert diag["far_misses"] > draw_audit.RECHECK_MAX_POSITIONS and calls == []


def _flagged_row_with_production_variants(monkeypatch):
    """A row far at a few positions, scored as production does (no ``variants``), with ``numerics_variants``
    counting the prefills it would cost."""
    from reliquary.shared import modeling

    honest_model, auditor = tiny(), _perturbed()
    s = spec()
    tokens = drawn(honest_model, s, n=40)
    calls, built = [], []

    def variants(model):
        built.append(model)
        return [("the honest weights", lambda: (calls.append(1), _swap_weights(auditor, honest_model.state_dict()))[1])]

    monkeypatch.setattr(modeling, "numerics_variants", variants)
    scores, _, _ = score_sequences(auditor, [(tokens, len(PROMPT), None, None, s.to_wire())],
                                   chunk_tokens=32, topk=8, batch_tokens=1 << 16)
    return scores[0][2], calls, built


def test_the_draw_recheck_is_off_by_default(monkeypatch):
    """No other computation re-prefills a flagged row by default: the recheck of #735 ran under the fp32 recurrent
    state it was measured with, which a 27B audit cannot afford on a long row (2026-12-10); its verdicts stay those
    of the pre-#735 audit env."""
    monkeypatch.delenv(draw_audit.DRAW_RECHECK_ENV, raising=False)
    diag, calls, built = _flagged_row_with_production_variants(monkeypatch)
    assert calls == [] and built == []
    assert not eval_draw.judge([draw_audit.diagnostics_from_wire(diag)])[0]


def test_the_draw_recheck_runs_when_switched_on(monkeypatch):
    monkeypatch.setenv(draw_audit.DRAW_RECHECK_ENV, "1")
    diag, calls, built = _flagged_row_with_production_variants(monkeypatch)
    assert calls == [1] and len(built) == 1
    assert eval_draw.judge([draw_audit.diagnostics_from_wire(diag)])[0]


def test_a_default_audit_load_offers_no_recurrent_state_variant(monkeypatch):
    """Off, the loader leaves the gated delta kernels alone, so no variant swaps the recurrent state's dtype: the
    recheck, if switched on, can only change the attention kernel."""
    import types

    from reliquary.shared import modeling

    monkeypatch.delenv(modeling.FP32_RECURRENT_STATE_ENV, raising=False)
    gdn = torch.nn.Module()
    gdn.chunk_gated_delta_rule = lambda q, k, v, **kw: (v, None)
    model = torch.nn.Module()
    model.linear_attn = gdn
    model.config = types.SimpleNamespace(mamba_ssm_dtype="float32", _attn_implementation="flash_attention_2")
    model.set_attn_implementation = lambda impl: setattr(model.config, "_attn_implementation", impl)
    if modeling.fp32_recurrent_state_enabled():
        modeling.honour_recurrent_state_dtype(model)
    assert [name for name, _ in modeling.numerics_variants(model)] == ["sdpa attention"]
