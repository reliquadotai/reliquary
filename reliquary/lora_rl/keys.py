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
_FINGERPRINT_DOMAIN = b"reliquary/lora-loop-key-fingerprint/v1"
FINGERPRINT_KEY = "key_fingerprint"         # the runner status field (``status.write_runner_status``)


def loop_key(secret: bytes, task_id: str) -> str:
    return "tml-" + hmac.new(secret, _DOMAIN + task_id.encode(), hashlib.sha256).hexdigest()


def loop_key_sha256(key: str) -> str:
    """The key's digest as the gateway keys a tenant (``tenant_digest``)."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def secret_fingerprint(secret: bytes) -> str:
    """16 hex characters that tell two hosts' secrets apart without revealing them: the markets and ``lora-loops``
    must print the same (``python -m reliquary.lora_rl.keys``)."""
    return hashlib.sha256(hmac.new(secret, _FINGERPRINT_DOMAIN, hashlib.sha256).digest()).hexdigest()[:16]


def runner_mismatch(runner_status: Mapping | None, secret: bytes | None) -> str | None:
    """Why this host's secret does not match the loop runner's published one, or None (they match, or the runner's
    is not published yet: an older runner or none)."""
    if secret is None:
        return "no loop key secret on this host"
    published = (runner_status or {}).get(FINGERPRINT_KEY)
    if not published:
        return None
    if published != secret_fingerprint(secret):
        return f"the loop runner's secret fingerprint is {published}, this host's {secret_fingerprint(secret)}"
    return None


def loop_secret(env: Mapping[str, str] = os.environ) -> bytes | None:
    """The host's secret, or None when unset; ``ValueError`` when shorter than 32 bytes."""
    value = str(env.get(SECRET_ENV, "") or "")
    if not value:
        return None
    secret = value.encode("utf-8")
    if len(secret) < MIN_SECRET_BYTES:
        raise ValueError(f"{SECRET_ENV} must be at least {MIN_SECRET_BYTES} bytes")
    return secret


def main(env: Mapping[str, str] = os.environ) -> int:
    """Print this host's secret fingerprint (deploy check: identical in the markets and in ``lora-loops``)."""
    try:
        secret = loop_secret(env)
    except ValueError as exc:
        print(f"error: {exc}")
        return 1
    if secret is None:
        print(f"error: {SECRET_ENV} is unset")
        return 1
    print(secret_fingerprint(secret))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
