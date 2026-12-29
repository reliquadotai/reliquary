"""Routing format of a replayed MoE base: canonical bytes, commitment and transport.

Canonical bytes: uint8, C order, shape (rows, layers, top_k), experts sorted ascending within each (row, layer).
Commitment: sha256 hex of the canonical bytes. Transport: zlib level 6 of the canonical bytes, base64.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import zlib
from dataclasses import dataclass

import numpy as np

from reliquary.models.spec import Family


class RoutingInvalid(ValueError):
    pass


@dataclass(frozen=True)
class RoutingShape:
    layers: int
    top_k: int
    experts: int


def routing_shape(family: Family) -> RoutingShape | None:
    audit = family.moe_audit
    if audit is None or not audit.replay:
        return None
    return RoutingShape(layers=family.shape.num_layers, top_k=audit.top_k, experts=family.shape.experts)


def routing_rows(prompt_len: int, completion_len: int) -> int:
    return prompt_len + completion_len - 1


def reveal_max_rows(shape: RoutingShape, max_body: int, *, envelope: int = 1 << 20) -> int:
    """The most rows a reveal of ``shape`` carries in a request body of ``max_body`` bytes, whatever the routing:
    zlib's worst case (stored blocks, 5 bytes per 16383 and 11 more) in base64, ``envelope`` left for the rest of
    the body. A sequence of more rows cannot be revealed, so it cannot be audited (Qwen4: about 157k rows in 64 MiB:
    routing barely compresses)."""
    per_row = shape.layers * shape.top_k * (1 + 5 / 16383)
    return max(0, int(((max_body - envelope) * 3 / 4 - 11) // per_row))


def _validated(arr: np.ndarray, shape: RoutingShape, rows: int) -> bytes:
    if arr.shape != (rows, shape.layers, shape.top_k):
        raise RoutingInvalid(f"routing shape {arr.shape} != {(rows, shape.layers, shape.top_k)}")
    if arr.size and (arr.min() < 0 or arr.max() >= shape.experts):
        raise RoutingInvalid("expert id out of range")
    arr = np.sort(arr, axis=-1)
    if shape.top_k > 1 and (arr[..., 1:] == arr[..., :-1]).any():
        raise RoutingInvalid("duplicate expert within a layer")
    return arr.astype(np.uint8).tobytes()


def canonical_routing(routed, shape: RoutingShape, rows: int) -> bytes:
    if shape.experts > 256:
        raise RoutingInvalid("more than 256 experts does not fit uint8")
    try:
        arr = np.asarray(routed, dtype=np.int64)
    except (ValueError, TypeError) as e:
        raise RoutingInvalid(f"routing not an integer array: {e}") from e
    return _validated(arr, shape, rows)


def routing_sha256(canonical: bytes) -> str:
    return hashlib.sha256(canonical).hexdigest()


def encode_routing(canonical: bytes) -> str:
    return base64.b64encode(zlib.compress(canonical, 6)).decode("ascii")


def decode_routing(text: str, shape: RoutingShape, rows: int, *, max_bytes: int) -> bytes:
    try:
        raw = base64.b64decode(text, validate=True)
        d = zlib.decompressobj()
        data = d.decompress(raw, max_bytes + 1)
    except (binascii.Error, zlib.error, ValueError, TypeError) as e:
        raise RoutingInvalid(f"undecodable routing: {e}") from e
    if len(data) > max_bytes or d.unconsumed_tail:
        raise RoutingInvalid(f"routing larger than {max_bytes} bytes")
    if len(data) != rows * shape.layers * shape.top_k:
        raise RoutingInvalid("routing length does not match rows")
    arr = np.frombuffer(data, dtype=np.uint8).reshape(rows, shape.layers, shape.top_k)
    return _validated(arr.astype(np.int64), shape, rows)
