"""A managed order's loop key: the Tinker key its loop calls the order's gateway with.

Derived on the loop host from ``RELIQUARY_LORA_LOOP_KEY_SECRET`` and the task id, so nothing stores it: the loop
derives it again on each start, and the market lists only its sha256 in the pod's gateway config. The platform never
sees it.
"""
from __future__ import annotations

import hashlib
import hmac
import os
from collections.abc import Mapping

SECRET_ENV = "RELIQUARY_LORA_LOOP_KEY_SECRET"
MIN_SECRET_BYTES = 32
_DOMAIN = b"reliquary/lora-loop-key/v1:"


def loop_key(secret: bytes, task_id: str) -> str:
    return "tml-" + hmac.new(secret, _DOMAIN + task_id.encode(), hashlib.sha256).hexdigest()


def loop_key_sha256(key: str) -> str:
    """The key's digest as the gateway keys a tenant (``tenant_digest``)."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def loop_secret(env: Mapping[str, str] = os.environ) -> bytes | None:
    """The host's secret, or None when unset; ``ValueError`` when shorter than 32 bytes."""
    value = str(env.get(SECRET_ENV, "") or "")
    if not value:
        return None
    secret = value.encode("utf-8")
    if len(secret) < MIN_SECRET_BYTES:
        raise ValueError(f"{SECRET_ENV} must be at least {MIN_SECRET_BYTES} bytes")
    return secret
