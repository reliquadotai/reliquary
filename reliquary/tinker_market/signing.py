"""Miner requests to a ``tinker:<base>`` market, signed by the miner's hotkey for one validator and route (the
sandbox session requests' audience rule): a lease request never verifies as a submission, or at another validator."""
from __future__ import annotations

import hashlib
import json

from reliquary.protocol.signatures import _audience, _bound, verify_hotkey_signature

TINKER_LEASE_DOMAIN = b"reliquary/tinker-lease/v1"
TINKER_SUBMIT_DOMAIN = b"reliquary/tinker-submit/v1"
TINKER_ASK_DOMAIN = b"reliquary/tinker-ask/v1"
TINKER_ASK_USD_DOMAIN = b"reliquary/tinker-ask-usd/v1"
TINKER_REVEAL_DOMAIN = b"reliquary/tinker-reveal/v1"
TINKER_REVEAL_REQUESTS_DOMAIN = b"reliquary/tinker-reveal-requests/v1"


def _canonical_sequence(s) -> dict:
    out = {"tokens": [int(t) for t in s["tokens"]], "logprobs": [float(x) for x in s["logprobs"]],
           "stop_reason": str(s["stop_reason"])}
    for key in ("routing_sha256", "routing"):      # covered only when present: a plain digest is unchanged
        if key in s:
            out[key] = str(s[key])
    return out


def sequences_digest(sequences) -> bytes:
    canonical = [_canonical_sequence(s) for s in sequences]
    return hashlib.sha256(json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode()).digest()


def build_lease_binding(*, hotkey: str, at: int, max_jobs: int, adapters_held, validator_hotkey: str,
                        path: str, free_tokens: int | None = None, max_context: int | None = None,
                        max_images: int | None = None) -> bytes:
    """``free_tokens`` / ``max_context`` (per-base market) and ``max_images`` (a miner whose engine reads images) are
    covered only when given: an old binding is unchanged."""
    held = ",".join(sorted(str(a) for a in adapters_held)).encode()
    extra = []
    if free_tokens is not None:
        extra.append(b"free_tokens:" + int(free_tokens).to_bytes(8, "big"))
    if max_context is not None:
        extra.append(b"max_context:" + int(max_context).to_bytes(8, "big"))
    if max_images is not None:
        extra.append(b"max_images:" + int(max_images).to_bytes(4, "big"))
    return _bound(TINKER_LEASE_DOMAIN, [str(hotkey).encode(), int(at).to_bytes(8, "big"),
                                        int(max_jobs).to_bytes(4, "big"), hashlib.sha256(held).digest(),
                                        *extra, *_audience(validator_hotkey, path)])


def build_submit_binding(*, hotkey: str, at: int, job_id: str, sequences, validator_hotkey: str,
                         path: str) -> bytes:
    return _bound(TINKER_SUBMIT_DOMAIN, [str(hotkey).encode(), int(at).to_bytes(8, "big"), str(job_id).encode(),
                                         sequences_digest(sequences), *_audience(validator_hotkey, path)])


def build_ask_binding(*, hotkey: str, at: int, micro_alpha_per_mtoken: int, capacity: int, validator_hotkey: str,
                      path: str) -> bytes:
    """A hotkey's offer on a market priced by auction: micro-alpha per million verified tokens, jobs held at once."""
    return _bound(TINKER_ASK_DOMAIN, [str(hotkey).encode(), int(at).to_bytes(8, "big"),
                                      int(micro_alpha_per_mtoken).to_bytes(8, "big"), int(capacity).to_bytes(4, "big"),
                                      *_audience(validator_hotkey, path)])


def build_ask_usd_binding(*, hotkey: str, at: int, micro_usd_per_munits: int, validator_hotkey: str,
                          path: str) -> bytes:
    """A hotkey's offer on a per-base market: micro-USD per million work units."""
    return _bound(TINKER_ASK_USD_DOMAIN, [str(hotkey).encode(), int(at).to_bytes(8, "big"),
                                          int(micro_usd_per_munits).to_bytes(8, "big"),
                                          *_audience(validator_hotkey, path)])


def verify_ask_usd(body: dict, *, validator_hotkey: str, path: str) -> bool:
    try:
        binding = build_ask_usd_binding(hotkey=body["miner_hotkey"], at=body["at"],
                                        micro_usd_per_munits=body["micro_usd_per_munits"],
                                        validator_hotkey=validator_hotkey, path=path)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return verify_hotkey_signature(str(body["miner_hotkey"]), binding, str(body.get("signature") or ""))


def verify_ask(body: dict, *, validator_hotkey: str, path: str) -> bool:
    try:
        binding = build_ask_binding(hotkey=body["miner_hotkey"], at=body["at"],
                                    micro_alpha_per_mtoken=body["micro_alpha_per_mtoken"], capacity=body["capacity"],
                                    validator_hotkey=validator_hotkey, path=path)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return verify_hotkey_signature(str(body["miner_hotkey"]), binding, str(body.get("signature") or ""))


def verify_lease(body: dict, *, validator_hotkey: str, path: str) -> bool:
    try:
        binding = build_lease_binding(hotkey=body["miner_hotkey"], at=body["at"], max_jobs=body["max_jobs"],
                                      adapters_held=body.get("adapters_held") or [],
                                      validator_hotkey=validator_hotkey, path=path,
                                      free_tokens=body.get("free_tokens"), max_context=body.get("max_context"),
                                      max_images=body.get("max_images"))
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return verify_hotkey_signature(str(body["miner_hotkey"]), binding, str(body.get("signature") or ""))


def verify_submit(body: dict, *, validator_hotkey: str, path: str) -> bool:
    try:
        binding = build_submit_binding(hotkey=body["miner_hotkey"], at=body["at"], job_id=body["job_id"],
                                       sequences=body["sequences"], validator_hotkey=validator_hotkey, path=path)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return verify_hotkey_signature(str(body["miner_hotkey"]), binding, str(body.get("signature") or ""))


def build_requests_binding(*, hotkey: str, at: int, validator_hotkey: str, path: str) -> bytes:
    """A miner asking which of its sequences' routings a market wants revealed."""
    return _bound(TINKER_REVEAL_REQUESTS_DOMAIN, [str(hotkey).encode(), int(at).to_bytes(8, "big"),
                                                  *_audience(validator_hotkey, path)])


def verify_requests(body: dict, *, validator_hotkey: str, path: str) -> bool:
    try:
        binding = build_requests_binding(hotkey=body["miner_hotkey"], at=body["at"],
                                         validator_hotkey=validator_hotkey, path=path)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return verify_hotkey_signature(str(body["miner_hotkey"]), binding, str(body.get("signature") or ""))


def build_reveal_binding(*, hotkey: str, at: int, job_id: str, index: int, routing: str, validator_hotkey: str,
                         path: str) -> bytes:
    """One sequence's routing (its transport text), revealed on request."""
    return _bound(TINKER_REVEAL_DOMAIN, [str(hotkey).encode(), int(at).to_bytes(8, "big"), str(job_id).encode(),
                                         int(index).to_bytes(4, "big"),
                                         hashlib.sha256(str(routing).encode()).digest(),
                                         *_audience(validator_hotkey, path)])


def verify_reveal(body: dict, *, validator_hotkey: str, path: str) -> bool:
    try:
        binding = build_reveal_binding(hotkey=body["miner_hotkey"], at=body["at"], job_id=body["job_id"],
                                       index=body["index"], routing=body["routing"],
                                       validator_hotkey=validator_hotkey, path=path)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return verify_hotkey_signature(str(body["miner_hotkey"]), binding, str(body.get("signature") or ""))
