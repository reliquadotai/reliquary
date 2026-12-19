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


__all__ = ["ORCHESTRATOR_SESSION_PREFIX", "orchestrator_sessions", "orchestrator_sessions_on"]
