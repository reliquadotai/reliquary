"""The orchestrator's sandbox sessions: its own issuer (engagement kind ``orchestrator``), session book and store
prefix, under the validator's sandbox key. Opened by the per-base market for its agentic orders and by the managed
LoRA loop for its agentic envs (``base_market.__main__`` re-exports these).
"""
from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import replace

logger = logging.getLogger("reliquary.base_market")

ORCHESTRATOR_SESSION_PREFIX = "reliquary/sandbox/orchestrator-sessions/"


def _key_path(environ: Mapping[str, str]) -> str:
    return environ.get("RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE") or "(unset)"


def _unavailable(environ: Mapping[str, str], exc: Exception) -> str:
    """One line naming the failure and the key path, never the key."""
    return f"{type(exc).__name__}: {str(exc)[:200]} (key file {_key_path(environ)})"


def key_problem(environ: Mapping[str, str]) -> str | None:
    """Why the sandbox key cannot be used (settings, ownership, mode, missing or bad file), None if it loads or is
    not configured (the unset case is reported by the callers)."""
    try:
        from reliquary.validator.sandbox_wiring import SandboxValidatorConfig

        config = SandboxValidatorConfig.from_env(environ)
        if config is None:
            return None
        from reliquary_sandbox.attest import load_private_key

        load_private_key(config.key_file)
    except Exception as exc:  # noqa: BLE001 - whatever it is, the key is unusable
        return _unavailable(environ, exc)
    return None


def orchestrator_status(environ: Mapping[str, str], *, hotkey: str, **kwargs):
    """``(sessions, status)``: the orchestrator's sessions (None when disabled) and ``{"enabled", "reason"?}`` for
    the market signals. Never raises: a key or wiring problem disables the orchestrator with one ERROR log."""
    if not (environ.get("RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE") or environ.get("RELIQUARY_SANDBOX_VALIDATOR_KEY_ID")):
        return None, {"enabled": False, "reason": "no sandbox key settings"}
    reason = key_problem(environ)
    if reason is None:
        try:
            sessions = orchestrator_sessions(environ, hotkey=hotkey, **kwargs)
        except Exception as exc:  # noqa: BLE001 - never take the market down
            reason = _unavailable(environ, exc)
        else:
            if sessions is not None:
                return sessions, {"enabled": True}
            reason = "no sandbox key settings"
    logger.error("orchestrator disabled, agentic orders are refused: %s", reason)
    return None, {"enabled": False, "reason": reason}


def check_key(environ: Mapping[str, str]) -> tuple[bool, str]:
    """The deploy health check: ``(ok, message)`` loading the key as the orchestrator does."""
    if not (environ.get("RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE") or environ.get("RELIQUARY_SANDBOX_VALIDATOR_KEY_ID")):
        return False, "no sandbox key settings"
    reason = key_problem(environ)
    return (True, f"OK (key file {_key_path(environ)})") if reason is None else (False, reason)


def main(argv=None, environ: Mapping[str, str] | None = None) -> int:
    import argparse
    import os
    import sys

    parser = argparse.ArgumentParser(prog="python -m reliquary.sandbox.orchestrator")
    parser.add_argument("command", choices=["check-key"])
    parser.parse_args(argv)
    ok, message = check_key(os.environ if environ is None else environ)
    print(message, file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 1


def orchestrator_sessions(environ: Mapping[str, str], *, hotkey: str, clock=time.time,
                          prefix: str = ORCHESTRATOR_SESSION_PREFIX, max_live: int | None = None, engagements=None):
    """The orchestrator's sessions (``sessions.OrchestratorSessions``) on its own issuer, book and store prefix,
    under the validator's sandbox key; None without the key settings. ``max_live``: its live cap (in all and per
    job) instead of the env's; ``engagements(views_get, policy)``: its engagement book (default the orchestrator's,
    over signed job views)."""
    if not (environ.get("RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE") or environ.get("RELIQUARY_SANDBOX_VALIDATOR_KEY_ID")):
        return None                       # a host without the sandbox client starts too
    from reliquary.validator.sandbox_wiring import SandboxValidatorConfig

    config = SandboxValidatorConfig.from_env(environ)
    if config is None:
        return None
    from reliquary_sandbox.attest import Ed25519TokenVerifier, Signer, load_private_key

    from reliquary.infrastructure import sandbox_store
    from reliquary.sandbox.fleet import Fleet, http_fetch_report
    from reliquary.sandbox.sessions import SandboxPolicy

    signer = Signer(config.key_id, load_private_key(config.key_file))
    verifier = Ed25519TokenVerifier({**config.retired_keys, config.key_id: signer.public_key_b64})

    async def documents():
        return await sandbox_store.list_machines()

    fleet = Fleet(read_documents=documents, fetch_report=http_fetch_report, clock=clock,
                  directory_refresh_s=config.directory_refresh_s, directory_max_age_s=config.directory_max_age_s,
                  directory_read_timeout_s=config.directory_read_timeout_s, machine_ids=config.machine_ids,
                  machine_prefixes=config.machine_prefixes)
    policy = SandboxPolicy.orchestrator(environ, base=config.policy)
    if max_live is not None:
        policy = replace(policy, max_live_per_hotkey=int(max_live), max_live_per_hotkey_job=int(max_live))
    return orchestrator_sessions_on(
        policy, hotkey=hotkey, signer=signer, verifier=verifier,
        store=sandbox_store.R2SessionStore(prefix=prefix), fleet=fleet, clock=clock, engagements=engagements)


def orchestrator_sessions_on(policy, *, hotkey: str, signer, verifier, store, fleet, clock=time.time,
                             engagements=None):
    """The orchestrator's issuer (kind ``orchestrator`` only) over a session ``store`` and a ``fleet``."""
    from reliquary.sandbox.sessions import (
        ORCHESTRATOR_KIND, OrchestratorEngagements, OrchestratorSessions, SessionBook, SessionIssuer,
    )

    views: dict = {}
    book = (engagements or OrchestratorEngagements)(views.get, policy)
    issuer = SessionIssuer(
        book=SessionBook(policy), store=store, fleet=fleet, signer=signer, token_verifier=verifier,
        engagements={ORCHESTRATOR_KIND: book}, policy=policy, clock=clock)
    fleet.on_drained = issuer.void_machine
    logger.info("base market: orchestrator sessions under key %s, %d live at most (%d per order)", signer.key_id,
                policy.max_live_per_hotkey, policy.max_live_per_hotkey_job)
    return OrchestratorSessions(issuer, hotkey, views, clock=clock, fleet=fleet)


__all__ = ["ORCHESTRATOR_SESSION_PREFIX", "check_key", "key_problem", "orchestrator_sessions",
           "orchestrator_sessions_on", "orchestrator_status"]


if __name__ == "__main__":
    raise SystemExit(main())
