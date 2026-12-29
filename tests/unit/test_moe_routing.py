import base64
import zlib

import numpy as np
import pytest

from reliquary.models.registry import family_by_id
from reliquary.moe import routing as rt

SHAPE = rt.RoutingShape(layers=1, top_k=2, experts=256)


def test_canonical_sorts_experts_within_each_row_and_layer():
    assert rt.canonical_routing([[[5, 2]]], SHAPE, 1) == bytes([2, 5])


def test_the_hash_is_of_the_canonical_bytes():
    a = rt.canonical_routing([[[5, 2]]], SHAPE, 1)
    b = rt.canonical_routing([[[2, 5]]], SHAPE, 1)
    assert rt.routing_sha256(a) == rt.routing_sha256(b)


def test_a_wrong_row_count_is_invalid():
    with pytest.raises(rt.RoutingInvalid):
        rt.canonical_routing([[[1, 2]]], SHAPE, 2)


def test_an_expert_out_of_range_is_invalid():
    with pytest.raises(rt.RoutingInvalid):
        rt.canonical_routing([[[1, 256]]], SHAPE, 1)


def test_a_duplicate_expert_in_a_layer_is_invalid():
    with pytest.raises(rt.RoutingInvalid):
        rt.canonical_routing([[[3, 3]]], SHAPE, 1)


def test_transport_round_trips():
    c = rt.canonical_routing([[[5, 2]], [[7, 1]]], SHAPE, 2)
    assert rt.decode_routing(rt.encode_routing(c), SHAPE, 2, max_bytes=len(c)) == c


def test_decode_refuses_more_than_max_bytes():
    bomb = base64.b64encode(zlib.compress(bytes(10_000_000), 6)).decode()
    with pytest.raises(rt.RoutingInvalid):
        rt.decode_routing(bomb, SHAPE, 1, max_bytes=1024)


def test_decode_refuses_garbage_and_invalid_content():
    with pytest.raises(rt.RoutingInvalid):
        rt.decode_routing("!!not base64!!", SHAPE, 1, max_bytes=1024)
    bad = base64.b64encode(zlib.compress(bytes([3, 3]), 6)).decode()
    with pytest.raises(rt.RoutingInvalid):
        rt.decode_routing(bad, SHAPE, 1, max_bytes=1024)


def test_rows_are_prompt_plus_completion_minus_one():
    assert rt.routing_rows(10, 5) == 14


def test_qwen4_routing_shape():
    assert rt.routing_shape(family_by_id("qwen4-35b-a3b")) == rt.RoutingShape(40, 8, 256)
    assert rt.routing_shape(family_by_id("qwen3.5-9b")) is None


def test_cross_repo_vector():
    import hashlib

    rng = np.random.default_rng(20261218)
    blob = np.array([[np.sort(rng.choice(256, 8, replace=False)) for _ in range(40)] for _ in range(3)],
                    dtype=np.uint8)
    literal = "873b1f1ca48ba48ade5a49ec544346a512443883d5b603dbfa6d653515a6deb6"
    assert hashlib.sha256(blob.tobytes()).hexdigest() == literal
    shape = rt.RoutingShape(layers=40, top_k=8, experts=256)
    canonical = rt.canonical_routing(blob, shape, 3)
    assert rt.routing_sha256(canonical) == literal
    assert rt.decode_routing(rt.encode_routing(canonical), shape, 3, max_bytes=len(canonical)) == canonical


def test_a_reveal_of_the_most_rows_fits_its_body_whatever_the_routing():
    shape, body, envelope = rt.RoutingShape(layers=4, top_k=8, experts=256), 400_000, 10_000
    rows = rt.reveal_max_rows(shape, body, envelope=envelope)
    rng = np.random.default_rng(0)
    routed = np.argsort(rng.random((rows * shape.layers, shape.experts)), axis=1)[:, :shape.top_k]
    canonical = rt.canonical_routing(routed.reshape(rows, shape.layers, shape.top_k), shape, rows)
    assert len(rt.encode_routing(canonical)) <= body - envelope, "random routing does not compress: the worst case"
    assert len(base64.b64encode(bytes((rows + 1) * shape.layers * shape.top_k))) > body - envelope - 1000


def test_qwen4_reveals_hold_about_157k_rows_in_the_front_s_64_mib():
    rows = rt.reveal_max_rows(rt.routing_shape(family_by_id("qwen4-35b-a3b")), 64 * 1024 * 1024)
    assert 150_000 < rows < 160_000
