from reliquary.base_market.draw import audit_spec, order_nonce
from reliquary.environment.forced_sampling import Warp
from reliquary.protocol.rl_draw import lease_uniforms

NONCE = "ab" * 16


def test_order_nonce_is_stable_and_seed_sensitive():
    n = order_nonce("o1", 3, 7)
    assert n == order_nonce("o1", 3, 7) and len(n) == 32 and int(n, 16) >= 0
    assert len({n, order_nonce("o1", 3, 8), order_nonce("o1", 3, None), order_nonce("o1", 4, 7),
                order_nonce("o2", 3, 7)}) == 5


def test_audit_spec_uniforms_equal_lease_uniforms():
    draw = {"kind": "gumbel_max", "t": 0.8, "top_k": 20, "top_p": 0.9, "min_p": 0.05}
    for rollout in (0, 1, 5):
        spec = audit_spec(NONCE, rollout, draw, 1.0)
        assert spec.uniforms(9) == lease_uniforms(NONCE, 0, 0, rollout, 9)
        assert spec.warp == Warp(0.8, 20, 0.9, 0.05)
    assert audit_spec(NONCE, 0, None, 0.7).warp == Warp(0.7)


def test_audit_spec_offset_shifts_the_positions():
    spec = audit_spec(NONCE, 2, None, 1.0, offset=4)
    assert spec.uniforms(3) == lease_uniforms(NONCE, 0, 0, 2, 7)[4:]


def test_draw_spec_offset_round_trips_wire():
    from reliquary.corpus.draw_audit import DrawSpec

    spec = audit_spec(NONCE, 2, None, 1.0, offset=4)
    wire = spec.to_wire()
    assert wire["offset"] == 4
    back = DrawSpec.from_wire(wire)
    assert back == spec and back.uniforms(3) == lease_uniforms(NONCE, 0, 0, 2, 7)[4:]


def test_draw_spec_wire_without_offset_unchanged():
    from reliquary.corpus.draw_audit import DrawSpec

    wire = audit_spec(NONCE, 2, None, 1.0).to_wire()
    assert "offset" not in wire
    assert DrawSpec.from_wire(wire).offset == 0
