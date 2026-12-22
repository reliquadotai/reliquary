"""Inference-runtime fingerprints for numerical-contract observability.

Profiles are self-reported and integrity-bound to the signed request nonce.
They are useful for correlation and rollout canaries, but are not hardware
attestation and must never be used as proof of honest execution.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def runtime_profile_hash(profile: dict[str, Any]) -> str:
    payload = {
        key: value
        for key, value in profile.items()
        if key != "profile_hash"
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()
