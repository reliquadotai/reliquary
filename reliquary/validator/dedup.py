"""RolloutHashSet — per-rollout content dedup across a cooldown horizon.

A miner that re-submits a rollout whose token content matches one already
entered in a sealed batch within the retention window is rejected with
``RejectReason.HASH_DUPLICATE``. Mirrors the lifecycle of
``reliquary.validator.cooldown.CooldownMap``: in-memory set, rebuilt at
validator startup from the recent R2 archive payloads.
"""

from __future__ import annotations

import hashlib
from typing import Any, Iterable


_LOGICAL_GROUP_DOMAIN = b"reliquary/logical-group/v1\x00"


def _uint_bytes(value: Any, width: int, field: str) -> bytes:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    try:
        return value.to_bytes(width, "big", signed=False)
    except OverflowError as exc:
        raise ValueError(f"{field} does not fit in {width} bytes") from exc


def compute_rollout_hash(tokens: Iterable[int]) -> bytes:
    """Return SHA256 digest of *tokens* packed as big-endian uint32.

    Deterministic over Python implementations: each int is serialised as a
    fixed 4-byte big-endian unsigned integer and concatenated before
    hashing. Rejects non-integer, negative, and wider-than-uint32 values
    because accepting a normalized representation would make durable replay
    ambiguous.
    """
    h = hashlib.sha256()
    for t in tokens:
        h.update(_uint_bytes(t, 4, "token id"))
    return h.digest()
