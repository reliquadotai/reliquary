"""Signed sandbox session requests, as a session client sends them to the validator's routes."""
from __future__ import annotations

from collections.abc import Callable

from reliquary.protocol.sandbox_session import MAX_SESSION_WANT
from reliquary.protocol.signatures import build_sandbox_close_binding, build_sandbox_open_binding


def signed_open_request(*, hotkey: str, job_id: str, prompt_index: int,
                        sign_binding: Callable[[bytes], str], now: float, request_id: str,
                        validator_hotkey: str, path: str, want: int | None = None) -> dict:
    engagement = {"kind": "corpus", "job_id": job_id, "prompt_index": int(prompt_index)}
    if want is not None:
        engagement["want"] = max(1, min(MAX_SESSION_WANT, int(want)))
    body = {"miner_hotkey": hotkey, "request_id": request_id, "at": int(now),
            "engagement": engagement, "signature": ""}
    body["signature"] = sign_binding(build_sandbox_open_binding(
        body, validator_hotkey=validator_hotkey, path=path))
    return body


def signed_close_request(*, hotkey: str, session_id: str, reason: str, transcript: dict | None,
                         sign_binding: Callable[[bytes], str], now: float, request_id: str,
                         validator_hotkey: str, path: str, open_refusal: dict | None = None) -> dict:
    body = {"miner_hotkey": hotkey, "request_id": request_id, "at": int(now),
            "session_id": session_id, "reason": reason, "transcript": transcript, "signature": ""}
    if open_refusal is not None:
        body["open_refusal"] = dict(open_refusal)
    body["signature"] = sign_binding(build_sandbox_close_binding(
        body, validator_hotkey=validator_hotkey, path=path))
    return body
