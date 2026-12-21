"""A corpus validator's signed-sandbox side (plan 3): the validator's token key, the
machine directory and fleet, the session book and issuer with the route, and, per
signed job, its intake, its engagement view and its grader.

Settings:
* `RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE`: an Ed25519 PKCS#8 PEM, mode 0600, owned by
  the validator's user (`python -m reliquary_sandbox.attest.signing generate PATH`);
  the printed public key goes into every machine's VALIDATOR_PUBLIC_KEYS. Only its
  path is ever logged, never its contents;
* `RELIQUARY_SANDBOX_VALIDATOR_KEY_ID`: its key id;
* `RELIQUARY_SANDBOX_VALIDATOR_RETIRED_KEYS`: JSON `{key_id: base64 public key}` of
  earlier keys whose tokens may still be in flight after a rotation;
* `RELIQUARY_SANDBOX_MACHINE_IDS`: optional JSON array of machine names to poll and
  place new sessions on. Unset uses every machine; an empty array or any unknown
  name closes placement and polling. Historical signatures still use the full directory;
* `RELIQUARY_SANDBOX_MACHINE_PREFIXES`: optional JSON array of machine name prefixes (6+
  characters): every directory machine whose name starts with one is in scope too, picked
  up at the next directory read (rented gateways, registered and drained by the platform);
* `RELIQUARY_SANDBOX_DIRECTORY_REFRESH_S` (30), `RELIQUARY_SANDBOX_DIRECTORY_MAX_AGE_S`
  (120), `RELIQUARY_SANDBOX_DIRECTORY_READ_TIMEOUT_S` (15): the machine directory's
  re-read period, the age past which the fleet fails closed, and each read's bound
  (`sandbox.fleet.Fleet`);
* `RELIQUARY_SANDBOX_CLOSE_CONCURRENCY` (4): closes verified at once;
* `RELIQUARY_SANDBOX_CLOSE_PREAUTH_CONCURRENCY` (8): closes read and authenticated at
  once, before their signature is known (one more is refused `close_busy` at once);
* `RELIQUARY_SANDBOX_CLOSE_BODY_TIMEOUT_S` (30): the time a close's body has to arrive;
* `RELIQUARY_SANDBOX_*` policy settings (`sandbox.sessions.SandboxPolicy`), among them
  `RELIQUARY_SANDBOX_CLAIM_TTL_S` (300);
* `RELIQUARY_SANDBOX_CORPUS_QUOTA` (1): the corpus quota (`sandbox.corpus_quota.CorpusQuota`): a hotkey holds
  as many sessions as it asks for, bounded by the fleet serving the signed jobs and the other miners' fair
  shares; the fixed live caps become safety ceilings, `RELIQUARY_SANDBOX_QUOTA_MAX_LIVE_PER_HOTKEY` and
  `RELIQUARY_SANDBOX_QUOTA_MAX_LIVE_PER_HOTKEY_JOB` (0: the fleet's capacity). 0 restores the fixed caps.

This module imports reliquary-sandbox: a validator imports it only when a signed job
is served or the key settings are present.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reliquary.eval.rows import job_row_map
from reliquary.infrastructure.sandbox_store import validated_machine_id, validated_machine_prefix
from reliquary.sandbox.fleet import (
    DIRECTORY_MAX_AGE_SECONDS, DIRECTORY_READ_TIMEOUT_SECONDS, DIRECTORY_REFRESH_SECONDS,
)
from reliquary.sandbox.routes import CLOSE_BODY_TIMEOUT_S, MAX_PREAUTH_CLOSES
from reliquary.sandbox.sessions import (
    CorpusEngagements, JobNotReady, RlPrecommitEngagements, SandboxPolicy, SessionBook, SessionIssuer,
    SignedJobView,
)
from reliquary.sandbox.tasks import SweTaskResolver
from reliquary.validator.signed_grading import SignedEpisodeGrader
from reliquary.validator.signed_intake import build_signed_episode_intake

logger = logging.getLogger(__name__)

CLOSE_CONCURRENCY = 4
SESSION_MAINTAIN_SECONDS = 60.0
# The session restore at start: each read bounded, retried with backoff, then the
# start aborts.
RESTORE_ATTEMPTS = 3
RESTORE_TIMEOUT_S = 60.0
RESTORE_BACKOFF_S = 5.0
# At shutdown, the background state writes (a drained machine's voids) get this long.
STOP_TIMEOUT_S = 10.0


def _positive(environ: Mapping[str, str], name: str, default, kind=float):
    raw = environ.get(name)
    if raw is None:
        return default
    value = kind(raw)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive, finite number")
    return value


def _flag(environ: Mapping[str, str], name: str, default: bool) -> bool:
    raw = (environ.get(name) or "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be 0 or 1")


def _count(environ: Mapping[str, str], name: str) -> int:
    raw = (environ.get(name) or "").strip()
    if not raw:
        return 0
    value = int(raw)
    if value < 0:
        raise ValueError(f"{name} must be 0 (the fleet's capacity) or a positive integer")
    return value


def _machine_ids(environ: Mapping[str, str]) -> frozenset[str] | None:
    name = "RELIQUARY_SANDBOX_MACHINE_IDS"
    if name not in environ:
        return None
    ids = json.loads(environ[name])
    if not isinstance(ids, list):
        raise ValueError(f"{name} must be a JSON array of machine names")
    result = frozenset(validated_machine_id(m) for m in ids)
    if len(result) != len(ids):
        raise ValueError(f"{name} must not repeat a machine name")
    return result


def _machine_prefixes(environ: Mapping[str, str]) -> frozenset[str] | None:
    name = "RELIQUARY_SANDBOX_MACHINE_PREFIXES"
    if name not in environ:
        return None
    prefixes = json.loads(environ[name])
    if not isinstance(prefixes, list) or not prefixes:
        raise ValueError(f"{name} must be a non-empty JSON array of machine name prefixes")
    return frozenset(validated_machine_prefix(p) for p in prefixes)


# The key settings' names; a process with a key of its own (the order control's) reads its own names.
VALIDATOR_KEY_SETTINGS = {"key_file": "RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE",
                          "key_id": "RELIQUARY_SANDBOX_VALIDATOR_KEY_ID",
                          "retired_keys": "RELIQUARY_SANDBOX_VALIDATOR_RETIRED_KEYS",
                          "hotkey": "RELIQUARY_SANDBOX_VALIDATOR_HOTKEY"}


@dataclass(frozen=True)
class SandboxValidatorConfig:
    key_file: Path
    key_id: str
    retired_keys: dict[str, str]
    policy: SandboxPolicy | None = None
    directory_refresh_s: float = DIRECTORY_REFRESH_SECONDS
    directory_max_age_s: float = DIRECTORY_MAX_AGE_SECONDS
    directory_read_timeout_s: float = DIRECTORY_READ_TIMEOUT_SECONDS
    close_concurrency: int = CLOSE_CONCURRENCY
    close_body_timeout_s: float = CLOSE_BODY_TIMEOUT_S
    close_preauth_concurrency: int = MAX_PREAUTH_CLOSES
    # The ss58 address miners sign session requests to, when the process has no wallet to
    # read it from (the split corpus validator's front): public, never a key.
    validator_hotkey: str | None = None
    # The corpus quota (demand-driven, fleet-bounded, fair): on unless RELIQUARY_SANDBOX_CORPUS_QUOTA=0. Its
    # safety ceilings per hotkey (0: the fleet's capacity, never below the policy's own caps).
    quota: bool = True
    quota_max_live_per_hotkey: int = 0
    quota_max_live_per_hotkey_job: int = 0
    machine_ids: frozenset[str] | None = None
    machine_prefixes: frozenset[str] | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ, *,
                 key_settings: Mapping[str, str] = VALIDATOR_KEY_SETTINGS) -> SandboxValidatorConfig | None:
        names = key_settings
        key_file = environ.get(names["key_file"])
        key_id = environ.get(names["key_id"])
        if not key_file and not key_id:
            return None
        if not (key_file and key_file.strip() and key_id and key_id.strip()):
            raise ValueError(f"set both {names['key_file']} and {names['key_id']} (neither blank)")
        retired = json.loads(environ.get(names["retired_keys"]) or "{}")
        if not isinstance(retired, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in retired.items()):
            raise ValueError(f"{names['retired_keys']} must map key ids to keys")
        return cls(
            Path(key_file), key_id, retired, SandboxPolicy.from_env(environ),
            directory_refresh_s=_positive(environ, "RELIQUARY_SANDBOX_DIRECTORY_REFRESH_S",
                                          DIRECTORY_REFRESH_SECONDS),
            directory_max_age_s=_positive(environ, "RELIQUARY_SANDBOX_DIRECTORY_MAX_AGE_S",
                                          DIRECTORY_MAX_AGE_SECONDS),
            directory_read_timeout_s=_positive(
                environ, "RELIQUARY_SANDBOX_DIRECTORY_READ_TIMEOUT_S",
                DIRECTORY_READ_TIMEOUT_SECONDS),
            close_concurrency=_positive(environ, "RELIQUARY_SANDBOX_CLOSE_CONCURRENCY",
                                        CLOSE_CONCURRENCY, int),
            close_body_timeout_s=_positive(environ, "RELIQUARY_SANDBOX_CLOSE_BODY_TIMEOUT_S",
                                           CLOSE_BODY_TIMEOUT_S),
            close_preauth_concurrency=_positive(
                environ, "RELIQUARY_SANDBOX_CLOSE_PREAUTH_CONCURRENCY", MAX_PREAUTH_CLOSES, int),
            validator_hotkey=(environ.get(names["hotkey"]) or "").strip() or None,
            quota=_flag(environ, "RELIQUARY_SANDBOX_CORPUS_QUOTA", True),
            quota_max_live_per_hotkey=_count(environ, "RELIQUARY_SANDBOX_QUOTA_MAX_LIVE_PER_HOTKEY"),
            quota_max_live_per_hotkey_job=_count(environ, "RELIQUARY_SANDBOX_QUOTA_MAX_LIVE_PER_HOTKEY_JOB"),
            machine_ids=_machine_ids(environ), machine_prefixes=_machine_prefixes(environ))


@dataclass
class SandboxServices:
    signer: Any = field(repr=False)
    token_verifier: Any = field(repr=False)
    fleet: Any
    book: SessionBook
    issuer: SessionIssuer
    router: Any
    jobs: dict[str, SignedJobView] = field(default_factory=dict)
    # The corpus quota (None: the fixed per-hotkey caps).
    quota: Any = None
    # The app's CorpusJobRoutes, read at call time (set by `wire_signed_job`).
    routes: Callable[[], Any] | None = None
    # The ss58 address miners sign session requests to: `/corpus/jobs` names it (``sandbox_hotkey``).
    validator_hotkey: str | None = None
    restore_attempts: int = RESTORE_ATTEMPTS
    restore_timeout_s: float = RESTORE_TIMEOUT_S
    restore_backoff_s: float = RESTORE_BACKOFF_S

    def view(self, job_id: Any) -> SignedJobView | None:
        """The engagement book's lookup: a served job's view; a retired (or removed)
        job's view is dropped and the job is no longer served."""
        view = self.jobs.get(job_id) if isinstance(job_id, str) else None
        if view is None:
            return None
        table = self.routes() if self.routes is not None else None
        if table is not None and job_id in table.retired:
            self.forget(job_id)
            return None
        return view

    def not_ready(self, job_id: Any) -> bool:
        """A job without a view that the app's routes are about to serve (restoring after a restart)."""
        table = self.routes() if self.routes is not None else None
        check = getattr(table, "not_ready", None)
        return bool(check is not None and check(job_id))

    def publish(self, w) -> None:
        """Serve sessions for a wired signed job (its `wire_signed_job` view)."""
        self.jobs[str(w.job.job_id)] = w.sandbox_view

    def forget(self, job_id: str) -> None:
        """A job that failed to wire, or retired: no session is opened for it again."""
        if self.jobs.pop(str(job_id), None) is not None:
            logger.info("sandbox sessions no longer opened for job %s", job_id)

    async def start(self) -> None:
        """Before serving: the directory read once (a failure is the fleet's to retry,
        on its backoff; it fails closed meanwhile), then the sessions restored. The
        restore is bounded and retried; when it still fails it raises, and the caller
        (`start_sandbox_services`) disables the signed-sandbox jobs: they would serve opens
        with empty reservations and caps."""
        await self.fleet.refresh_if_due()
        for attempt in range(1, self.restore_attempts + 1):
            try:
                restored = await asyncio.wait_for(self.issuer.restore(), self.restore_timeout_s)
                break
            except Exception as exc:
                if attempt == self.restore_attempts:
                    logger.error("sandbox sessions not restored after %d attempts (%s): the "
                                 "signed-sandbox jobs are not served", attempt,
                                 type(exc).__name__)
                    raise
                delay = self.restore_backoff_s * 2 ** (attempt - 1)
                logger.warning("sandbox session restore failed (%s, attempt %d); retrying in "
                               "%.0f s", type(exc).__name__, attempt, delay)
                await asyncio.sleep(delay)
        logger.info("sandbox sessions restored: %d", restored)

    async def stop(self, timeout: float = STOP_TIMEOUT_S) -> None:
        """At shutdown, after the background loops are cancelled: the state writes
        still in flight get `timeout` seconds."""
        await self.issuer.drain(timeout)

    def background(self) -> list:
        """The fleet's loops and the session maintenance: started after `start`, they
        end when cancelled (the validator's shutdown)."""
        return [self.fleet.run(), self.issuer.maintain_forever(SESSION_MAINTAIN_SECONDS)]


def build_sandbox_services(config: SandboxValidatorConfig, *, validator_hotkey: str,
                           store_kwargs=None, session_store=None, read_documents=None,
                           fetch_report=None, registration=None,
                           clock: Callable[[], float] = time.time,
                           route_prefix: str = "/corpus") -> SandboxServices:
    """``route_prefix``: where the session routes mount; the order control passes
    ``protocol.sandbox_session.JOB_SCOPED_PREFIX``."""
    from reliquary_sandbox.attest import Ed25519TokenVerifier, Signer, load_private_key

    from reliquary.infrastructure import sandbox_store
    from reliquary.sandbox import require_sandbox
    from reliquary.sandbox.fleet import Fleet, http_fetch_report
    from reliquary.sandbox.routes import build_sandbox_sessions_router

    require_sandbox()
    policy = config.policy or SandboxPolicy()
    signer = Signer(config.key_id, load_private_key(config.key_file))
    token_verifier = Ed25519TokenVerifier({**config.retired_keys,
                                           config.key_id: signer.public_key_b64})
    kw = dict(store_kwargs or {})

    async def documents():
        return await sandbox_store.list_machines(**kw)

    async def record(machine_id, *, at, summary):
        return await sandbox_store.record_machine_heartbeat(machine_id, at=at, summary=summary, **kw)

    fleet = Fleet(read_documents=read_documents or documents,
                  fetch_report=fetch_report or http_fetch_report, clock=clock,
                  record_heartbeat=record if read_documents is None else None,
                  directory_refresh_s=config.directory_refresh_s,
                  directory_max_age_s=config.directory_max_age_s,
                  directory_read_timeout_s=config.directory_read_timeout_s,
                  machine_ids=config.machine_ids, machine_prefixes=config.machine_prefixes)
    book = SessionBook(policy)
    jobs: dict[str, SignedJobView] = {}
    services: SandboxServices | None = None

    def view(job_id):
        return None if services is None else services.view(job_id)

    def not_ready(job_id):
        return services is not None and services.not_ready(job_id)

    quota = None
    if config.quota:
        from reliquary.sandbox.corpus_quota import CorpusQuota

        def served() -> set[tuple[str, str]]:
            """The (sandbox env, env package) of every signed job served now."""
            found = set()
            for job_view in list(jobs.values()):
                spec = getattr(getattr(job_view.job, "episode", None), "sandbox", None)
                if spec is not None:
                    found.add((str(spec.env), str(spec.env_package)))
            return found

        quota = CorpusQuota(book=book, capacity=lambda: fleet.slots_serving(served()), policy=policy,
                            max_live_per_hotkey=config.quota_max_live_per_hotkey,
                            max_live_per_hotkey_job=config.quota_max_live_per_hotkey_job, clock=clock)
        quota.install()
    issuer = SessionIssuer(
        book=book, store=session_store or sandbox_store.R2SessionStore(**kw), fleet=fleet,
        signer=signer, token_verifier=token_verifier,
        engagements={"corpus": CorpusEngagements(view, book, clock, not_ready=not_ready),
                     "rl_precommit": RlPrecommitEngagements()},
        policy=policy, clock=clock, quota=quota,
        # 2026-11-24: a warming gateway refused 7 opens with its signed receipt in an hour, each charged to
        # the miner's yield as a failed open of its own.
        record_open_refusals=True, open_refusal_check=fleet.open_refusal_valid)
    fleet.on_drained = issuer.void_machine
    router = build_sandbox_sessions_router(
        issuer, policy=policy, validator_hotkey=validator_hotkey, prefix=route_prefix,
        registration=registration, clock=clock,
        max_concurrent_closes=config.close_concurrency,
        close_body_timeout_s=config.close_body_timeout_s,
        max_preauth_closes=config.close_preauth_concurrency)
    logger.info("sandbox services built: validator key %s, %d retired keys, corpus quota %s", config.key_id,
                len(config.retired_keys), "on" if quota is not None else "off (fixed per-hotkey caps)")
    services = SandboxServices(signer=signer, token_verifier=token_verifier, fleet=fleet,
                               book=book, issuer=issuer, router=router, jobs=jobs, quota=quota,
                               validator_hotkey=validator_hotkey)
    return services


def wire_signed_job(w, *, services: SandboxServices, routes: Callable[[], Any],
                    checkpoint_dir: str, tokenizer, vocab_size, chunk_tokens: int,
                    intake_factory=build_signed_episode_intake,
                    resolver_factory=SweTaskResolver, publish: bool = True) -> None:
    """`w.episode_intake` for a signed job, and its view for the session issuer
    (`w.sandbox_view`; published to the issuer at once, or with `publish=False` only by
    `services.publish(w)` once the rest of the job's wiring succeeded, so no open ever
    sees a job still being wired). `routes`
    returns the app's CorpusJobRoutes (built after the intakes), read at call time.
    Until the job's router is adopted there (a hot add in progress), an open for it is
    refused `job_not_ready` (503, retried); once it is retired, `job_not_served`."""
    job = w.job
    job_id = str(job.job_id)
    services.routes = routes
    w.episode_intake = intake_factory(
        job, checkpoint_dir=checkpoint_dir, tokenizer=tokenizer, vocab_size=vocab_size,
        chunk_tokens=chunk_tokens, directory=services.fleet.directory_if_ready,
        token_verifier=services.token_verifier, sessions=services.issuer,
        seen=services.book.submitted_ids, retry_after_s=services.issuer.policy.retry_after_s)

    async def slots_remaining(index: int) -> int | None:
        table = routes()
        router = None if table is None else table.routers.get(job_id)
        if router is None:
            raise JobNotReady(job_id)
        return await router.slots_remaining(index)

    async def is_banned(hotkey: str) -> bool:
        # Read at call time: the job's ban check (`w.is_banned`) is wired with its
        # auditor, after its intake.
        check = getattr(w, "is_banned", None)
        return False if check is None else bool(await check(hotkey))

    w.sandbox_view = signed_job_view(job, resolver_factory=resolver_factory,
                                     slots_remaining=slots_remaining, is_banned=is_banned)
    if publish:
        services.publish(w)


def signed_job_view(job, *, resolver_factory=SweTaskResolver, slots_remaining=None,
                    is_banned=None) -> SignedJobView:
    """A signed job's view for a session issuer: its rows and the task each one places."""
    rows = job_row_map(job)                   # resolved once: the view keeps it
    if getattr(job.episode, "is_bridged", False) and resolver_factory is SweTaskResolver:
        # A bridged eval env: the image and limits of the env the gateway serves, with
        # its options and lock digests (`episode.bridge`).
        from reliquary.environment.agentic_swe import episode_bridged_source

        resolve_task = episode_bridged_source(job.episode).resolve
    else:
        resolve_task = resolver_factory(rows.split).resolve
    if not rows.is_identity:
        resolve_row = resolve_task

        async def resolve_task(index: int):
            # Row `index` places the image of the task its set's reference names.
            return await resolve_row(rows.index(index))

    return SignedJobView(job=job, resolve_task=resolve_task, slots_remaining=slots_remaining,
                         is_banned=is_banned, rows=rows)


def wire_signed_grader(w, *, judge_records, parse_executor=None) -> None:
    if getattr(w, "grader", None) is None:
        w.grader = SignedEpisodeGrader(job=w.job, records=judge_records,
                                       source=w.episode_intake.source,
                                       parse_executor=parse_executor)


__all__ = ["CLOSE_CONCURRENCY", "SandboxServices", "SandboxValidatorConfig",
           "build_sandbox_services", "signed_job_view", "wire_signed_grader", "wire_signed_job"]
