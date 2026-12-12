"""The validator of a corpus task: one process, one card, no RL machinery.

It serves the submission route, audits every accepted submission on its own
GPU, settles verified tokens into this task's archives, and sets weights only
when told to (the RL validator's setter already pays every task).
"""

from __future__ import annotations

import asyncio
import functools
import logging
import math
import os
import re
import time
from types import SimpleNamespace

from fastapi import FastAPI, HTTPException, Response

from reliquary.protocol.profiles import PROOF_SCHEME_TOPLOC

logger = logging.getLogger(__name__)

# How long `/corpus/tasks` serves one registry read.
TASKS_CACHE_SECONDS = 60.0
# Store connections shared by every job's auditor and settler (32 writes, 16 reads a job).
JUDGE_POOL_CONNECTIONS = 64

_HEX64 = re.compile(r"[0-9a-f]{64}")


def startup_refusal(entry, job, profile, local_fingerprint: str) -> str | None:
    toploc = [p for p in getattr(profile, "proofs", ()) if p.scheme == PROOF_SCHEME_TOPLOC]
    if not toploc:
        return "the task contract names no toploc proof; a corpus task is paid only on audited work"
    if toploc[0].mode != "enforce":
        return "the task contract's toploc proof is not enforce"
    # The contract pins both the repo and the revision its proof thresholds
    # were measured on; a job declared against either the wrong repo or the
    # wrong revision is not the checkpoint the contract describes.
    if profile.model_id != job.checkpoint_repo or profile.model_revision != job.checkpoint_revision:
        return (
            f"the task contract's model {profile.model_id!r}@{profile.model_revision!r} is not "
            f"the job's checkpoint {job.checkpoint_repo!r}@{job.checkpoint_revision!r}"
        )
    if local_fingerprint != job.checkpoint_sha256:
        return "the loaded checkpoint's fingerprint does not match the job's checkpoint_sha256"
    return None


def _contract_toploc(entry):
    """The toploc proof an entry's own carried contract declares, or None."""
    contract = getattr(entry, "contract", None)
    if contract is None:
        return None
    from reliquary.protocol.profiles import profile_from_contract, toploc_proof

    return toploc_proof(profile_from_contract(contract))


def _entry_profile(entry):
    """The profile an entry's own carried contract describes."""
    from reliquary.protocol.profiles import profile_from_contract

    return profile_from_contract(entry.contract)


def multi_job_refusal(pairs, *, proof_of=_contract_toploc,
                      process_contract=None) -> str | None:
    """Why several ``(entry, job)`` pairs cannot share one loaded model, or None.

    One process audits every job with one checkpoint and one toploc proof, so
    the jobs must name the same checkpoint and the entries the same proof; two
    tasks naming one job would pay the same records twice. The environment a
    job draws from renders its rows through the process contract, so there it
    must be exactly the one the job's own task declares.
    """
    first_entry, first_job = pairs[0]
    if process_contract is not None:
        from reliquary.eval.prompt_source import declared_environment

        served = process_contract.get("environments") or {}
        for entry, job in pairs:
            contract = getattr(entry, "contract", None) or {}
            name = declared_environment(contract, job.prompt_source) or job.prompt_source
            own = (contract.get("environments") or {}).get(name)
            if own is None or served.get(name) != own:
                return (
                    f"task {entry.task_id!r}'s contract declares prompt source "
                    f"{job.prompt_source!r} differently from the contract this process runs; "
                    "start it with the merged contract of `reliquary tasks contract`"
                )
    seen: dict[str, str] = {}
    for entry, job in pairs:
        if job.job_id in seen:
            return f"tasks {seen[job.job_id]!r} and {entry.task_id!r} both declare job {job.job_id!r}"
        seen[job.job_id] = entry.task_id
    from reliquary.corpus.job import job_dtype

    for entry, job in pairs[1:]:
        if job_dtype(job) != job_dtype(first_job):
            return (
                f"job {job.job_id!r} computes in {job_dtype(job)} but job {first_job.job_id!r} in "
                f"{job_dtype(first_job)}; one validator serves several jobs only in one dtype"
            )
        for field in ("checkpoint_repo", "checkpoint_revision", "checkpoint_sha256"):
            if getattr(job, field) != getattr(first_job, field):
                return (
                    f"job {job.job_id!r} declares {field} {getattr(job, field)!r} but job "
                    f"{first_job.job_id!r} declares {getattr(first_job, field)!r}; one "
                    "validator serves several jobs only on one checkpoint"
                )
        if proof_of(entry) != proof_of(first_entry):
            return (
                f"task {entry.task_id!r} carries a different toploc proof than task "
                f"{first_entry.task_id!r}; one validator audits every job with one proof"
            )
    return None


# Verified rounds, for the life of the process (rounds never change), and on
# disk when RELIQUARY_CORPUS_DRAND_CACHE names a file (one JSON line a round):
# a restarted judge does not race the rounds of its backlog again.
_BEACONS: dict[int, str] = {}
_DISK_LOADED: set[str] = set()
_BEACONS_LOCK = __import__("threading").Lock()
DRAND_CACHE_ENV = "RELIQUARY_CORPUS_DRAND_CACHE"


def _cached_beacon(round_number: int) -> str | None:
    import json
    import os

    path = os.environ.get(DRAND_CACHE_ENV)
    with _BEACONS_LOCK:
        if path and path not in _DISK_LOADED:
            _DISK_LOADED.add(path)
            try:
                with open(path) as handle:
                    for line in handle:
                        try:
                            doc = json.loads(line)
                            if _HEX64.fullmatch(doc["randomness"]):
                                _BEACONS[int(doc["round"])] = doc["randomness"]
                        except (ValueError, KeyError, TypeError):
                            continue
            except FileNotFoundError:
                pass
        return _BEACONS.get(round_number)


def _remember_beacon(round_number: int, randomness: str) -> None:
    import json
    import os

    path = os.environ.get(DRAND_CACHE_ENV)
    with _BEACONS_LOCK:
        _BEACONS[round_number] = randomness
        if path:
            try:
                with open(path, "a") as handle:
                    handle.write(json.dumps({"round": round_number, "randomness": randomness}) + "\n")
            except OSError:
                logger.warning("drand cache %s not writable", path, exc_info=True)


def drand_beacon(round_number: int) -> str | None:
    """A verified round: from the cache, else the first relay whose answer
    verifies by BLS here, else two agreeing relays, else the cross-checked
    path below (``_drand_beacon_checked``)."""
    from reliquary.infrastructure import drand

    cached = _cached_beacon(round_number)
    if cached is not None:
        return cached
    beacon = None
    for fetch in (drand.get_verified_beacon, drand.get_agreed_beacon):
        try:
            beacon = fetch(round_number)
        except Exception:
            logger.debug("drand %s for round %d failed", fetch.__name__, round_number,
                         exc_info=True)
        if beacon:
            break
    randomness = beacon["randomness"] if beacon else _drand_beacon_checked(round_number)
    if randomness is not None:
        _remember_beacon(round_number, randomness)
    return randomness


def _drand_beacon_checked(round_number: int) -> str | None:
    """The randomness of drand round ``round_number``, lowercased, or
    ``None``: a fetch error, a relay answering for the wrong round, malformed
    randomness, or a signature ``verify_beacon_signature`` cannot confirm --
    which includes ``bittensor_drand`` not being installed in this image, where
    it already fails closed (returns ``False``, never raises). ``None`` means
    "audit this submission" to the caller (spec §6): never a guess at a round
    this validator could not actually check.
    """
    from reliquary.infrastructure import drand

    try:
        data = drand.get_drand_beacon(round_id=round_number, use_fallback=False)
    except Exception:
        logger.warning("drand round %d unavailable; auditing", round_number, exc_info=True)
        return None
    if data.get("round") != round_number:
        logger.error(
            "drand asked for round %d, relay answered round %r; auditing",
            round_number, data.get("round"),
        )
        return None
    randomness = data.get("randomness")
    if not isinstance(randomness, str):
        logger.error("drand round %d gave non-string randomness %r; auditing",
                     round_number, randomness)
        return None
    randomness = randomness.lower()
    if not _HEX64.fullmatch(randomness):
        logger.error("drand round %d gave malformed randomness %r; auditing",
                     round_number, randomness)
        return None
    if not drand.verify_beacon_signature(
        data.get("chain_hash"), round_number, randomness, data.get("signature")
    ):
        logger.error("drand round %d failed signature verification; auditing", round_number)
        return None
    return randomness


def make_round_at(genesis_time: float, period: float):
    """The first drand round published strictly after ``t`` (spec §6): round
    ``r`` is published at ``genesis_time + (r - 1) * period``, so the smallest
    ``r`` whose publication time exceeds ``t`` is
    ``floor((t - genesis_time) / period) + 2``.
    """

    def round_at(t: float) -> int:
        return math.floor((t - genesis_time) / period) + 2

    return round_at


class LazyRoundAt:
    """``round_at``, resolved on first use rather than once at process
    startup: an ``/info`` fetch that fails while this validator boots must
    not turn sampling off for the rest of its life (fix round 1, finding 2).

    A successful resolution is cached forever -- a chain's genesis time and
    period never change once published. A failed one is retried at most once
    every ``retry_seconds``, never on every call (the drand relays are not
    free). While unresolved, calling this raises instead of returning an int;
    ``CorpusAuditor`` catches that and audits the submission, exactly as it
    does a missing beacon (never guesses a round from nothing).
    """

    def __init__(self, *, retry_seconds: float = 60.0, clock=time.time) -> None:
        self._retry_seconds = retry_seconds
        self._clock = clock
        self._resolved = None
        self._last_attempt: float | None = None

    def __call__(self, t: float) -> int:
        if self._resolved is None:
            self._resolve()
        return self._resolved(t)

    def _resolve(self) -> None:
        now = self._clock()
        if self._last_attempt is not None and now - self._last_attempt < self._retry_seconds:
            raise RuntimeError(
                "drand chain genesis/period not resolved yet; retry throttled"
            )
        self._last_attempt = now
        from reliquary.infrastructure import drand

        chain = drand.get_current_chain()
        genesis_time, period = chain.get("genesis_time"), chain.get("period")
        if genesis_time is None or period is None:
            logger.warning(
                "drand chain genesis/period not yet known (genesis_time=%r period=%r); "
                "auditing every sampled submission until they resolve",
                genesis_time, period,
            )
            raise RuntimeError("drand chain genesis/period not yet known")
        self._resolved = make_round_at(genesis_time, period)


def build_corpus_audit_wiring(*, entry, job, records, trust_id: str | None = None):
    """This task's audit parameters, per-hotkey state, ban check, and drand
    draw -- everything ``run_corpus_validator`` hands the auditor and the
    route, assembled apart from the model and HTTP setup so it is cheap to
    build in a test.

    ``entry.params`` may carry no ``audit_*`` keys at all:
    ``AuditParams.from_params`` then defaults to ``q = 1.0``, V0's full audit.
    ``beacon`` and ``round_at`` are always real callables, never ``None``:
    resolving the drand chain's genesis time and period is ``round_at``'s own
    job now (``LazyRoundAt``), deferred to first use and retried on its own
    schedule, so a chain that is not yet known when this process starts still
    turns sampling on later without a restart.

    ``trust_id``: the miners document whose hotkey probation progress this
    job shares with every other job naming it.
    """
    from reliquary.corpus.audit_policy import AuditParams, effective_state
    from reliquary.validator.corpus_miner_states import MinerStates

    params = AuditParams.from_params(entry.params)
    miner_states = MinerStates(records, job.job_id, trust_id=trust_id,
                               trust_cap=params.probation_submissions)

    return params, miner_states, ban_check(miner_states, params), drand_beacon, LazyRoundAt()


# How old the miners document a lease's ban check reads may be. Each lease asks (2026-12-07: one full R2 read
# each was a quarter of the order control's loop at ~350 leases); a ban this process writes is seen at once.
BAN_CHECK_MAX_AGE_SECONDS = 5.0


def ban_check(miner_states, params, *, clock=time.time):
    """``is_banned(hotkey)``: whether ``hotkey`` is banned, from a miners document at most
    BAN_CHECK_MAX_AGE_SECONDS old."""
    from reliquary.corpus.audit_policy import effective_state

    async def is_banned(hotkey: str) -> bool:
        state, _ = await miner_states.state_at_most(hotkey, BAN_CHECK_MAX_AGE_SECONDS)
        return effective_state(state, clock(), params) == "banned"

    return is_banned


WINDOW_SETTLED = ("it is settled by RL window, which corpus tasks no longer are (design "
                  "2026-10-03): it is not served and its window archives are no longer paid; "
                  "close it (`reliquary tasks close`) and take it out of RELIQUARY_TASK_ID")


def window_settled(entry) -> bool:
    """A corpus task declared before every corpus task was period-settled."""
    from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION
    from reliquary.validator.corpus_periods import is_period_task

    return (getattr(entry, "mechanism", None) == MECHANISM_CORPUS_GENERATION
            and not is_period_task(entry))


def period_served(served):
    """``served`` (``(entry, cap)`` pairs) split into the period-settled ones,
    served, and the window-settled entries, left out with an ERROR each: a
    stale RELIQUARY_TASK_ID naming one must not stop the others."""
    kept, dropped = [], []
    for entry, cap in served:
        if window_settled(entry):
            logger.error("corpus task %s (job %s) left out: %s",
                         getattr(entry, "task_id", "?"), getattr(entry, "job_id", "?"),
                         WINDOW_SETTLED)
            dropped.append(entry)
        else:
            kept.append((entry, cap))
    return kept, dropped


def _slot_store():
    from reliquary.infrastructure.corpus_job_store import BucketJobStore

    return BucketJobStore()


def wire_job_judge(w, *, records, judge_records, judge_threads, archives, proof, model,
                   tokenizer, gpu_lock=None, remote=None, scorer=None, vocab_size=None,
                   arrivals_covered=None, auditor_kwargs=None) -> None:
    """One job's auditor, settler and status books, on ``w`` (which carries
    ``entry``, ``job``, ``cap`` and ``stats``): what judges and pays the job,
    in whichever process runs it. Only a period-settled job: a window-settled
    one is refused (``ValueError``).

    ``records`` is the route-side store (the ban check, the status books);
    ``judge_records`` the judges' own (connections and codec threads).
    ``scorer``/``vocab_size`` stand for ``model`` in a process that has none.
    """
    if window_settled(w.entry):
        raise ValueError(f"corpus task {w.entry.task_id!r}: {WINDOW_SETTLED}")
    from reliquary.corpus.eval_draw import has_draw
    from reliquary.validator.corpus_auditor import CorpusAuditor
    from reliquary.validator.corpus_miner_states import MinerStates
    from reliquary.validator.corpus_miner_status import (
        MinerBook, feed, proof_thresholds, read_recent_windows,
    )
    from reliquary.validator.corpus_settlement import SETTLE_FULL_LIST_SECONDS, settler_fed

    params, miner_states, w.is_banned, beacon, round_at = build_corpus_audit_wiring(
        entry=w.entry, job=w.job, records=records
    )
    if not hasattr(w, "pending_record_arrivals"):
        w.pending_record_arrivals = {}

    def covered():
        if w.pending_record_arrivals:
            return None
        return arrivals_covered() if arrivals_covered is not None else math.inf

    # The miner status route's view: in memory, fed by the same reports.
    w.audit_params, w.miner_states = params, miner_states
    w.miners = MinerBook(job_id=w.job.job_id, task_id=w.entry.task_id, records=records,
                         read_windows=read_recent_windows,
                         thresholds=proof_thresholds(proof))
    on_verdict, on_settled = feed(w.stats, w.miners)
    # `entry.cap` does not exist on `TaskEntry` (the cap lives in
    # `params["cap"]`); the CLI passes the value `TaskConfig` already resolved.
    # Fed by the auditor: the store is listed only as the net.
    #
    # Paid on its own clock (design 2026-10-03): closes a period when the
    # auditor holds nothing undecided received in it -- and, for an episode
    # job, its grader nothing ungraded or held (ruling P21).
    from reliquary.infrastructure.corpus_period_store import R2PeriodArchives
    from reliquary.validator import corpus_periods as cp
    from reliquary.shared.task_registry import payout_rail_from
    from reliquary.validator.corpus_period_settlement import CorpusPeriodSettler, oldest_of

    grader = getattr(w, "grader", None)
    sources = [lambda: w.auditor.oldest_pending_received_at()]
    if grader is not None:
        sources.append(lambda: grader.oldest_unready_received_at())
    w.settler = CorpusPeriodSettler(
        task_id=w.entry.task_id, job_id=w.job.job_id, cap=w.cap, records=judge_records,
        collector_from=payout_rail_from(w.entry.params),
        archives=R2PeriodArchives(guard=archives), oldest_pending=oldest_of(*sources),
        on_settled=on_settled, full_list_every_seconds=SETTLE_FULL_LIST_SECONDS,
        executor=judge_threads.codec,
        ready=grader.ready if grader is not None else None,
        max_price=cp.max_price(w.entry.params),
        max_input_price=cp.max_input_price(w.entry.params))
    w.auditor = CorpusAuditor(job_id=w.job.job_id, records=judge_records, model=model,
                              tokenizer=tokenizer, proof=proof, params=params,
                              miner_states=MinerStates(judge_records, w.job.job_id),
                              beacon=beacon, round_at=round_at,
                              gpu_lock=gpu_lock,
                              on_verdict=settler_fed(w.settler, on_verdict),
                              remote=remote, on_voided=w.miners.voided,
                              threads=judge_threads, scorer=scorer, vocab_size=vocab_size,
                              arrivals_covered=covered,
                              draw_job=w.job if has_draw(w.job) else None,
                              slot_store=_slot_store() if has_draw(w.job) else None,
                              **(auditor_kwargs or {}))
    w.settler.on_window = w.miners.window
    w.settler.on_read = w.stats.observe
    if getattr(w, "grader", None) is not None:
        w.grader.on_voided = w.miners.voided


async def settle_forever(task_id: str, settler, every_seconds: float) -> None:
    while True:
        try:
            window = await settler.settle_once()
            if window is not None:
                logger.info("corpus task %s settled window %d", task_id, window)
        except Exception:
            logger.exception("corpus settlement failed; retrying next period")
        await asyncio.sleep(every_seconds)


def judge_jobs(w, *, intake_only: bool, settle_every_seconds: float, settle=None) -> list:
    """The coroutines that judge one job in this process: the auditor and the
    settler unless intake-only, and the grader of an episode job."""
    if getattr(w, "judge_link", None) is not None:
        return []
    settle = settle or settle_forever
    jobs = ([] if intake_only else
            [w.auditor.run(), settle(w.entry.task_id, w.settler, settle_every_seconds)])
    if getattr(w, "grader", None) is not None:
        jobs.append(w.grader.run())
    return jobs


def remote_graded(job) -> bool:
    """An episode job graded by remote grade executors (SWE replay): not a suite
    one, which its validator grades by replay (``suite_grading``), nor a
    signed-sandbox one, graded from its verified transcript. Neither has an
    executor pin, a replay lease or a dispatcher to refuse it."""
    from reliquary.corpus.job import is_signed_sandbox

    episode = getattr(job, "episode", None)
    return episode is not None and not episode.is_suite and not is_signed_sandbox(job)


def grade_refusal(job, dispatcher) -> None:
    """``ValueError`` (permanent until a restart) for an episode job that
    ``dispatcher`` cannot grade: none (the process started without an episode
    job), or another env pin."""
    pin = (job.episode.env.package, job.episode.env.version)
    if dispatcher is None:
        raise ValueError(f"episode job {job.job_id!r} joined a validator started without "
                         "one; restart it to grade the job")
    if tuple(dispatcher.env_pin) != pin:
        raise ValueError(f"this validator grades {tuple(dispatcher.env_pin)}, episode job "
                         f"{job.job_id!r} pins {pin}; restart it to grade the job")


SANDBOX_UNAVAILABLE = "sandbox_unavailable"
SANDBOX_UNAVAILABLE_RETRY_AFTER_S = 300


class SandboxUnavailableIntake:
    """A signed-sandbox job's intake while this validator's sandbox services are down:
    every submission is refused, retryable (503 + Retry-After), nothing consumed. The
    job stays declared and unchanged; a restart with working services serves it again."""

    def __init__(self, why: str, retry_after: int = SANDBOX_UNAVAILABLE_RETRY_AFTER_S) -> None:
        self.why = why
        self.retry_after = int(retry_after)

    def check(self, request, received: float | None = None):
        from reliquary.validator.agentic_intake import IntakeRefusal

        return IntakeRefusal(SANDBOX_UNAVAILABLE, {"why": self.why}, retry_after=self.retry_after)


async def start_sandbox_services(services, wiring, *, on_disabled=None) -> bool:
    """Start the sandbox services (directory read, session restore). When that fails,
    ONLY the signed-sandbox jobs are disabled (their sessions are no longer opened and
    their intake refuses, retryable); every other job keeps serving. False then: the
    caller drops the services (no session route, no background loop)."""
    from reliquary.corpus.job import is_signed_sandbox

    try:
        await services.start()
        return True
    except Exception as exc:  # noqa: BLE001 - isolated: the other jobs still serve
        why = f"sandbox services failed to start: {type(exc).__name__}: {exc}"
        signed = [w for w in wiring if is_signed_sandbox(w.job)]
        logger.error("ALERT: %s. Signed-sandbox jobs NOT SERVED until a restart with working "
                     "sandbox services: %s. Every other job is served.", why,
                     ", ".join(str(w.job.job_id) for w in signed) or "none",
                     exc_info=(type(exc), exc, exc.__traceback__))
        for w in signed:
            forget = getattr(services, "forget", None)
            if forget is not None:
                forget(str(w.job.job_id))
            w.episode_intake = SandboxUnavailableIntake(why)
            if on_disabled is not None:
                on_disabled(w, why)
        return False


def replay_episode_pins(wiring) -> set[tuple[str, str]]:
    """The env pins the replay grade dispatcher serves: episode jobs that are not
    signed-sandbox ones (graded from their transcripts) nor suite ones (graded
    by the validator's own replay)."""
    return {(w.job.episode.env.package, w.job.episode.env.version) for w in wiring
            if remote_graded(w.job)}


async def warm_drand_chain(executor) -> None:
    """Resolve and cache the drand chain's genesis and period on ``executor``
    (blocking HTTP), never the loop. A failure is left to first use, as before."""
    from reliquary.validator.corpus_judge_threads import run_in

    def resolve() -> None:
        from reliquary.infrastructure import drand

        drand.get_current_chain()

    try:
        await run_in(executor, resolve)
    except Exception:  # noqa: BLE001
        logger.warning("drand chain not resolved at start; resolved at first use",
                       exc_info=True)


def wire_job_grader(w, *, records, judge_records, dispatcher, parse_executor=None,
                    beacon_executor=None) -> None:
    """An episode job's grader, on ``w`` (which carries ``entry``, ``job`` and
    ``episode_intake``), leasing to ``dispatcher``; once per job. A job this
    process cannot grade (no dispatcher, another env pin) is refused with a
    ``ValueError``, which the job set takes as permanent until a restart.

    The grader parses with ``w.grade_renderer`` when set (its own lock, never
    the intake's) on ``parse_executor``, and reads drand on ``beacon_executor``:
    in a process serving submit routes, never their default executor."""
    if w.job.episode is None or getattr(w, "grader", None) is not None:
        return
    if w.job.episode.is_suite:
        # Graded by its replay, here: no dispatcher, no executor, no lease.
        from reliquary.validator.suite_grading import LocalEpisodeGrader

        w.grader = LocalEpisodeGrader(job=w.job, records=judge_records,
                                      replayer=w.episode_intake.replayer,
                                      source=w.episode_intake.source)
        return
    grade_refusal(w.job, dispatcher)
    from reliquary.validator.corpus_grading import CorpusGrader

    params, miner_states, _, beacon, round_at = build_corpus_audit_wiring(
        entry=w.entry, job=w.job, records=records)
    w.grader = CorpusGrader(job=w.job, records=judge_records, dispatcher=dispatcher,
                            renderer=(getattr(w, "grade_renderer", None)
                                      or w.episode_intake.renderer),
                            source=w.episode_intake.source,
                            params=params, miner_states=miner_states, beacon=beacon,
                            round_at=round_at, parse_executor=parse_executor,
                            beacon_executor=beacon_executor)
    for executor_id in sorted(getattr(dispatcher, "quarantined", ()) or ()):
        # Quarantined before this grader existed (before a restart, or before
        # a hot add): held now, before any settlement; its first rescan regrades.
        w.grader.hold_executor(executor_id)


async def regrade_everywhere(graders, executor_id: str) -> list:
    """The grade quarantine listener: every grader regrades what the executor
    decided alone; one grader's failure is logged and never stops the others."""
    results = await asyncio.gather(*(g.regrade_executor(executor_id) for g in graders),
                                   return_exceptions=True)
    done = []
    for grader, result in zip(graders, results):
        if isinstance(result, BaseException):
            job = getattr(getattr(grader, "_job", None), "job_id", "?")
            logger.error("regrade of quarantined executor %s failed for job %s: %r",
                         executor_id, job, result)
        else:
            done.append(result)
    return done


def _config_vocab_size(directory) -> int:
    import json

    config = json.loads((directory / "config.json").read_text())
    size = config.get("vocab_size") or (config.get("text_config") or {}).get("vocab_size")
    if not isinstance(size, int):
        raise RuntimeError(f"{directory}/config.json names no vocab_size")
    return size


class JudgedElsewhere:
    """The front's stand-ins for a job judged in another process: what the
    job set calls on a wiring's auditor and settler."""

    settled_count = None
    totals = None

    def __init__(self, records, job_id: str) -> None:
        self._records, self._job_id = records, job_id

    def set_cap(self, cap: float) -> None:
        # The judge process reads the registry itself (`refresh_caps`).
        return None

    def set_max_price(self, price) -> None:
        return None

    async def pending_ids(self) -> list[str]:
        """For the drain check: listed, as the auditor's own net does."""
        submitted = await self._records.list_submission_ids(self._job_id)
        judged = set(await self._records.list_verdict_ids(self._job_id))
        return [sid for sid in submitted if sid not in judged]


def wire_job_front_only(w, *, records, link) -> None:
    """A job whose judge runs in another process: the front keeps its ban
    check and miner states, and hands each accepted id to ``link``."""
    params, miner_states, w.is_banned, _, _ = build_corpus_audit_wiring(
        entry=w.entry, job=w.job, records=records
    )
    w.audit_params, w.miner_states = params, miner_states
    w.judge_link = link
    w.miners = None
    w.auditor = w.settler = JudgedElsewhere(records, str(w.job.job_id))
    job_id = str(w.job.job_id)
    if not hasattr(w, "pending_record_arrivals"):
        w.pending_record_arrivals = {}
    link.pending_record_arrivals[job_id] = w.pending_record_arrivals

    def on_accepted(submission_id: str) -> None:
        w.stats.accepted()
        link.accepted(job_id, submission_id)

    w.on_accepted = on_accepted


SPLIT_EPISODE_REFUSAL = ("episode job {job_id!r} is in a split judge group, but judge processes "
                         "host no grader; leave it out of RELIQUARY_CORPUS_SPLIT_JUDGES (the front "
                         "audits, grades and settles it)")


def split_episode_refusal(split, job):
    """``(REFUSED, why)`` for an episode job a split validator cannot serve
    (one a judge process would judge: judge processes host no grader), else
    None. The front serves every other episode job as the single process does.
    A permanent refusal, not a transient one to retry."""
    if split is None or getattr(job, "episode", None) is None:
        return None
    if str(job.job_id) not in getattr(split, "links", {}):
        return None
    from reliquary.validator.corpus_hot_jobs import REFUSED

    return REFUSED, SPLIT_EPISODE_REFUSAL.format(job_id=str(job.job_id))


def build_corpus_app(*, entry, job, store, records, tokenizer, renderer, verify_signature,
                     auditor, proof_chunk_tokens, prompt_job_for=None,
                     vocab_size=None, is_banned=None, registration=None,
                     contract=None, seen_index=None, verify_skip_signature=None) -> FastAPI:
    return build_corpus_jobs_app(
        jobs=[SimpleNamespace(entry=entry, job=job, renderer=renderer, auditor=auditor,
                              is_banned=is_banned, seen_index=seen_index)],
        store=store, records=records, tokenizer=tokenizer, verify_signature=verify_signature,
        proof_chunk_tokens=proof_chunk_tokens, prompt_job_for=prompt_job_for,
        vocab_size=vocab_size, registration=registration, contract=contract,
        verify_skip_signature=verify_skip_signature,
    )


def _lease_verifier(verify_skip_signature):
    """The lease signature check beside a skip's: none when skips are not verified (a test's router)."""
    if verify_skip_signature is None:
        return None
    from reliquary.protocol.signatures import verify_corpus_lease_signature

    return verify_corpus_lease_signature


def add_public_corpus_routes(app, routes) -> None:
    """The public, read-only routes over ``app.state.corpus_jobs``: `/corpus/pay`,
    `/corpus/tasks` and one hotkey's status per job. The corpus validator and
    the order control both serve them."""
    from reliquary.validator.lease_observations import register
    register(app, routes)

    @app.get("/corpus/pay")
    async def corpus_pay() -> dict:
        # Public: an estimate of what each active period job pays per verified
        # token, recomputed at most once a minute (`corpus_pay`).
        job_set = getattr(app.state, "corpus_jobs", None)
        if job_set is None:
            raise HTTPException(status_code=503, detail="corpus_pay_unavailable")
        board = getattr(app.state, "corpus_pay", None)
        if board is None:
            from reliquary.validator.corpus_pay import PayBoard

            board = app.state.corpus_pay = PayBoard(job_set)
        try:
            return await board.pay()
        except Exception as exc:
            logger.warning("corpus pay unavailable: %r", exc)
            raise HTTPException(status_code=503, detail="corpus_pay_unavailable") from exc

    async def stop_pay_board() -> None:
        board = getattr(app.state, "corpus_pay", None)
        if board is not None:
            await board.close()

    app.router.on_shutdown.append(stop_pay_board)

    tasks_cache: dict = {}

    async def read_tasks() -> dict:
        reader = getattr(app.state, "task_registry_reader", None)
        if reader is None:
            from reliquary.infrastructure.task_registry_store import read_registry as reader
        now = time.time()
        entries, _ = await reader()
        tasks = [
            {"task_id": e.task_id, "mechanism": e.mechanism, "cap": float(e.params["cap"]),
             "status": e.status, "job_id": getattr(e, "job_id", None),
             "admission": getattr(e, "admission", "open"),
             "retired_at": getattr(e, "retired_at", None)}
            for e in sorted(entries.values(), key=lambda e: e.task_id)
        ]
        body = {"as_of": now, "tasks": tasks,
                "active_cap_total": round(math.fsum(t["cap"] for t in tasks
                                                    if t["status"] == "active"), 9)}
        tasks_cache.update(at=now, body=body)
        return body

    async def refresh_tasks() -> None:
        try:
            await read_tasks()
        except Exception as exc:
            logger.warning("corpus tasks: registry unavailable: %r", exc)

    def refresh_tasks_behind() -> None:
        # One refresh at a time; the task is kept so it is not collected mid-read.
        running = tasks_cache.get("refresh")
        if running is None or running.done():
            tasks_cache["refresh"] = asyncio.get_running_loop().create_task(refresh_tasks())

    # The serving process warms it at start (`run_corpus_validator`).
    app.state.warm_corpus_tasks = refresh_tasks

    async def stop_tasks_refresh() -> None:
        task = tasks_cache.get("refresh")
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    app.router.on_shutdown.append(stop_tasks_refresh)

    @app.get("/corpus/tasks")
    async def corpus_tasks() -> dict:
        # Public: every declared task's emission share. Served from the last registry
        # read at once; a stale one is refreshed behind, so no request waits on R2.
        if "body" in tasks_cache:
            if tasks_cache["at"] + TASKS_CACHE_SECONDS <= time.time():
                refresh_tasks_behind()
            return tasks_cache["body"]
        try:
            return await read_tasks()
        except Exception as exc:
            logger.warning("corpus tasks: registry unavailable: %r", exc)
            raise HTTPException(status_code=503, detail="task_registry_unavailable") from exc

    async def miner_status(job_id: str, hotkey: str) -> dict:
        # Public: this hotkey's own state and counts, from memory, cached.
        from reliquary.validator.corpus_miner_status import valid_hotkey

        if not valid_hotkey(hotkey):
            raise HTTPException(status_code=400, detail="invalid_hotkey")
        job_set = getattr(app.state, "corpus_jobs", None)
        try:
            status = await job_set.miner_status(job_id, hotkey) if job_set is not None else None
        except Exception as exc:
            logger.warning("corpus miner status on %s unavailable: %r", job_id, exc)
            raise HTTPException(status_code=503, detail="corpus_miner_status_unavailable") from exc
        if status is None:
            raise HTTPException(status_code=404, detail="corpus_job_not_served")
        return status

    @app.get("/corpus/jobs/{job_id}/miners/{hotkey}")
    async def corpus_miner_status(job_id: str, hotkey: str) -> dict:
        return await miner_status(job_id, hotkey)

    @app.get("/corpus/miners/{hotkey}")
    async def corpus_miner_status_legacy(hotkey: str) -> dict:
        # The legacy paths answer for the default job.
        if routes.default is None:
            raise HTTPException(status_code=404, detail="corpus_job_not_served")
        return await miner_status(routes.default, hotkey)


def refuse_contract_pricing(params) -> None:
    """ValueError for a task priced by contract or base: this validator measures no audit card and has no outage
    signal, so its contracts could be neither paced nor kept from charging miners for our faults. The order control
    serves them."""
    from reliquary.corpus.token_auction import PRICING_BASE, PRICING_CONTRACT, pricing_mode

    try:
        mode = pricing_mode(params)
    except ValueError:
        return                                  # an invalid declaration: ``job_auction`` logs and refuses it
    if mode in (PRICING_CONTRACT, PRICING_BASE):
        raise ValueError(f"pricing {mode!r} is served by the order control (eval_control), not the corpus "
                         "validator: no audit pace nor outage signal here")


def build_corpus_jobs_app(*, jobs, store, records, tokenizer, verify_signature,
                          proof_chunk_tokens, prompt_job_for=None, vocab_size=None,
                          registration=None, contract=None,
                          verify_skip_signature=None, coldkey_of=None) -> FastAPI:
    """One app over one ``build_corpus_router`` per job (each with its own
    renderer, auditor queue and ban check); the registration gate is shared.

    The legacy routes answer for the first job in ``jobs``; the job-scoped ones
    for every job. ``app.state.corpus_routes`` is the live routing table and
    ``app.state.corpus_router_for`` builds a router for a job wired later.
    """
    from reliquary.corpus.eval_draw import has_draw
    from reliquary.validator.corpus_service import (
        CorpusJobRoutes, build_corpus_jobs_router, build_corpus_router, prompt_job_for_spec,
    )

    def router_for(served):
        return build_corpus_router(
            job_id=str(served.entry.job_id), store=store, tokenizer=tokenizer,
            renderer=served.renderer, verify_signature=verify_signature,
            verify_skip_signature=verify_skip_signature,
            # A draw job's light leases: verified for real wherever a skip is (tests pass their own fakes to
            # ``build_corpus_router``).
            verify_lease_signature=_lease_verifier(verify_skip_signature),
            prompt_job_for=(getattr(served, "prompt_job_for", None) or prompt_job_for
                            or prompt_job_for_spec),
            records=records,
            on_accepted=getattr(served, "on_accepted", None) or served.auditor.enqueue,
            # A draw job's samples carry no proof: the draw is their check.
            proof_chunk_tokens=None if has_draw(getattr(served, "job", None)) else proof_chunk_tokens,
            vocab_size=vocab_size, is_banned=getattr(served, "is_banned", None),
            registration=registration,
            seen_index=getattr(served, "seen_index", None),
            episode_intake=getattr(served, "episode_intake", None), job=getattr(served, "job", None),
            pending_record_arrivals=getattr(served, "pending_record_arrivals", None),
            durable_records=False if not hasattr(served, "pending_record_arrivals") else None,
            auction=_auction_of(served),
            # A signed job's leases our sandbox failed: uncharged (set by `run_corpus_validator`).
            lease_fault=getattr(served, "lease_fault", None),
            coldkey_of=coldkey_of,
        )

    def _auction_of(served):
        """The job's token auction when its entry prices it so (``corpus.token_auction``), its leases opened by
        the auditor's queue."""
        from reliquary.corpus.token_auction import job_auction, state_path_for

        if getattr(served, "auction", None) is not None:
            return served.auction
        refuse_contract_pricing(getattr(served.entry, "params", None))
        auditor = getattr(served, "auditor", None)
        auction = job_auction(getattr(served.entry, "params", None),
                              backlog=getattr(auditor, "audit_backlog", None),
                              state_path=state_path_for(str(served.entry.job_id)),
                              job=getattr(served, "job", None))
        try:
            served.auction = auction          # one auction per job, whatever rebuilds its router
        except AttributeError:
            pass
        return auction

    # Miners have no registry access: each job's own task contract. With one
    # job at boot, the contract this process runs.
    routes = CorpusJobRoutes()
    for served in jobs:
        routes.add(str(served.entry.job_id), router_for(served),
                   contract=contract if len(jobs) == 1 else getattr(served.entry, "contract", None),
                   prompt_source=getattr(served.job, "prompt_source", None))
        routes.set_admission(str(served.entry.job_id), getattr(served.entry, "admission", "open"))
    app = FastAPI()
    app.include_router(build_corpus_jobs_router(routes, legacy=True))
    app.state.corpus_routes = routes
    app.state.corpus_router_for = router_for
    default_job = routes.default
    legacy_contract = routes.contracts.get(default_job)
    if len(routes.routers) > 1:
        logger.info("corpus legacy paths serve job %s (first listed); job-scoped paths serve %s",
                    default_job, sorted(routes.routers))

    @app.get("/corpus/contract")
    async def corpus_contract() -> dict:
        if legacy_contract is None:
            raise HTTPException(status_code=404, detail="corpus_contract_unknown")
        return legacy_contract

    @app.get("/corpus/runtime-contract")
    async def corpus_runtime_contract() -> dict:
        runtime = getattr(app.state, "corpus_runtime_contract", None)
        if runtime is None:
            raise HTTPException(status_code=503, detail="corpus_runtime_contract_unavailable")
        job_set = getattr(app.state, "corpus_jobs", None)
        failure = getattr(job_set, "_failure", None)
        healthy = bool(job_set is not None and job_set.running and failure is not None
                       and not failure.done())
        audit_ready = False
        if healthy:
            try:
                audit_ready = await app.state.corpus_audit_ready()
            except Exception:
                logger.warning("corpus runtime: audit readiness unavailable", exc_info=True)
        return {**runtime, "ready": healthy and audit_ready, "audit_ready": audit_ready,
                "jobs": routes.open_jobs()}

    @app.get("/corpus/jobs/{job_id}/status")
    async def corpus_job_status(job_id: str) -> dict:
        # Public: counts only. The job set is attached once the process runs.
        job_set = getattr(app.state, "corpus_jobs", None)
        try:
            status = await job_set.status(job_id) if job_set is not None else None
        except Exception as exc:
            logger.warning("corpus status of %s unavailable: %r", job_id, exc)
            raise HTTPException(status_code=503, detail="corpus_status_unavailable") from exc
        if status is None:
            raise HTTPException(status_code=404, detail="corpus_job_not_served")
        return status

    add_public_corpus_routes(app, routes)

    @app.get("/corpus/jobs/{job_id}/eval-prompts")
    async def corpus_eval_prompts(job_id: str) -> Response:
        """An eval job's prompt lines, byte for byte as its manifest hashes them:
        miners cannot build a frozen set themselves."""
        from reliquary.eval.prompt_source import (
            is_eval_source, job_prompt_lines, parse_eval_source,
        )

        source = routes.prompt_sources.get(job_id)
        if job_id not in routes.routers or source is None:
            raise HTTPException(status_code=404, detail="corpus_job_not_served")
        if not is_eval_source(source):
            raise HTTPException(status_code=404, detail="not_an_eval_job")
        body = await asyncio.to_thread(job_prompt_lines, parse_eval_source(source))
        return Response(content=body, media_type="application/x-ndjson")

    @app.get("/corpus/jobs/{job_id}/contract")
    async def corpus_job_contract(job_id: str) -> dict:
        if job_id not in routes.routers:
            raise HTTPException(status_code=404, detail="corpus_job_not_served")
        if routes.contracts.get(job_id) is None:
            raise HTTPException(status_code=404, detail="corpus_contract_unknown")
        return routes.contracts[job_id]

    from fastapi.exception_handlers import request_validation_exception_handler
    from fastapi.exceptions import RequestValidationError

    @app.exception_handler(RequestValidationError)
    async def log_malformed(request, exc):
        # The miner gets the full 422; the log names the fields, never their content.
        hotkey = exc.body.get("miner_hotkey") if isinstance(exc.body, dict) else None
        fields = sorted({(".".join(str(p) for p in e.get("loc", ())), e.get("type")) for e in exc.errors()})
        logger.warning("corpus submission malformed from %s: %s", str(hotkey)[:48], fields[:10])
        return await request_validation_exception_handler(request, exc)

    return app


async def _run_corpus_services(server, services, *, cleanup=None, check_worker_shutdown=False) -> None:
    """Stop and await every service when HTTP serving ends or a service fails."""
    from contextlib import nullcontext

    # Uvicorn replays captured signals when serve() returns. Keep that replay
    # inside its handler until the other services have finished cleanup.
    with getattr(server, "capture_signals", nullcontext)():
        serving = asyncio.create_task(server.serve())
        workers = [asyncio.create_task(service) for service in services]
        group = asyncio.gather(*workers)
        try:
            done, _ = await asyncio.wait((serving, group) if workers else (serving,),
                                         return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            serving.cancel()
            for task in workers:
                task.cancel()
            outcomes = await asyncio.gather(serving, group, *workers, return_exceptions=True)
            if cleanup is not None:
                await cleanup()
            if check_worker_shutdown:
                for outcome in outcomes:
                    if isinstance(outcome, BaseException) and not isinstance(outcome, asyncio.CancelledError):
                        raise outcome


def _set_lease_fault(w, services) -> None:
    """A signed job's draw leases our sandbox failed are released uncharged (``sandbox.corpus_lease_faults``)."""
    from reliquary.sandbox.corpus_lease_faults import corpus_lease_fault

    w.lease_fault = corpus_lease_fault(services.issuer, str(w.job.job_id))


def sandbox_validator_hotkey(config, wallet) -> str:
    """The ss58 address miners sign session requests to: the configured one
    (``RELIQUARY_SANDBOX_VALIDATOR_HOTKEY``), else the wallet's. The split front
    runs with no wallet, so there it must be configured."""
    if config.validator_hotkey:
        return config.validator_hotkey
    if wallet is None:
        raise ValueError("this process has no wallet (the split front): set "
                         "RELIQUARY_SANDBOX_VALIDATOR_HOTKEY to the ss58 address miners "
                         "sign session requests to")
    return wallet.hotkey.ss58_address


async def run_corpus_validator(*, wallet, netuid, signer_client, http_host, http_port,
                               set_weights: bool, entry=None, cap: float | None = None,
                               jobs=None, settle_every_seconds: float = 60.0,
                               registration_gate: bool = True, read_registry=None,
                               refresh_every_seconds: float | None = None,
                               remote_audit: bool = False,
                               recheck_fraction: float | None = None,
                               split=None, auditor_kwargs=None,
                               intake_only: bool = False,
                               generation_only: bool = False) -> None:
    """Serve one corpus task (``entry``, ``cap``) or several (``jobs``, a list
    of ``(entry, cap)``) from one process and one loaded model.

    With ``read_registry`` (an async callable returning the registry's
    entries) the job set is hot: re-read every ``refresh_every_seconds``, new
    jobs on this model are wired and retired ones drained without a restart.
    Without it the jobs given here are the jobs served, as before.

    With ``remote_audit`` the ``/corpus/internal/audit/...`` routes are mounted
    and connected executors score the audits; with none connected, this
    process's GPU audits as before.

    With ``split`` (``corpus_split.FrontSplit``) this is the front of the split
    validator: no model is loaded (the supervisor checked the checkpoint and
    the GPU process scores), the jobs in ``split.links`` are judged in their
    own processes and every other job here, scoring on the GPU process. An
    episode job is served here exactly as by the single process (intake, audit
    v2 with its spans on the GPU process's wire, grader, grade routes, payment
    gate); one in ``split.links`` is refused (judge processes host no grader).

    With ``intake_only`` no model is loaded and nothing is audited or settled:
    the route takes submissions and episode jobs are graded (the end-to-end
    run, while the miner holds the card). Payment waits for the audits of a
    later start without it.
    """
    if intake_only and (remote_audit or split is not None):
        raise RuntimeError("intake-only serves no audit; unset RELIQUARY_CORPUS_REMOTE_AUDIT "
                           "and RELIQUARY_CORPUS_SPLIT")
    if generation_only and (split is None or split.links or set_weights):
        raise RuntimeError("a pinned generation control needs one external GPU scorer, "
                           "no judge links and no weight setting")
    if split is not None and remote_audit and not generation_only:
        raise RuntimeError("remote audit executors are not served by the split validator; "
                           "unset RELIQUARY_CORPUS_REMOTE_AUDIT or RELIQUARY_CORPUS_SPLIT")
    if split is not None and set_weights:
        raise RuntimeError("the split validator does not set weights; run it with "
                           "--no-set-weights (the RL validator's setter pays every task)")
    import threading
    from pathlib import Path

    import torch
    import uvicorn
    from huggingface_hub import snapshot_download

    from reliquary.constants import ATTN_IMPLEMENTATION
    from reliquary.corpus.encoding import checkpoint_fingerprint
    from reliquary.infrastructure.corpus_job_store import BucketJobStore
    from reliquary.infrastructure.corpus_record_store import BucketRecordStore
    from reliquary.protocol.profiles import ACTIVE_PROTOCOL_PROFILE, toploc_proof
    from reliquary.protocol.signatures import (
        verify_corpus_signature,
        verify_corpus_skip_signature,
    )
    from reliquary.shared.modeling import load_text_only_model, load_tokenizer
    from reliquary.validator.corpus_judge_threads import (
        JudgeThreads, judge_record_store, run_in,
    )
    from reliquary.validator.corpus_hot_jobs import (
        JOB_REFRESH_SECONDS, CorpusJobSet, generation_entry_screen, hot_job_refusal,
        job_drained, order_entry_screen,
    )
    from reliquary.validator.corpus_service import prompt_job_for_spec, renderer_for_job
    from reliquary.validator.corpus_settlement import R2Archives
    from reliquary.shared.log_levels import unmute_reliquary_loggers

    # bittensor (imported by now) set the loggers of every module imported before it to
    # CRITICAL: this module's operator ALERTs would never reach the logs.
    unmute_reliquary_loggers()

    served = list(jobs) if jobs is not None else [(entry, cap)]
    if not served and not generation_only:
        raise RuntimeError("the corpus control requires an initial job")
    from reliquary.eval.prompt_source import is_order_job_id, is_tinker_job_id

    for task_entry, _ in served:
        if is_tinker_job_id(task_entry.job_id):
            raise RuntimeError(f"task {task_entry.task_id!r} is a Tinker market's job: its market serves it, "
                               "never the corpus control")
        if generation_only:
            if generation_entry_screen(task_entry) is not None:
                raise RuntimeError("the pinned generation control serves generation orders only")
        elif is_order_job_id(task_entry.job_id):
            # Its own process serves it; two would pay its records twice.
            raise RuntimeError(f"task {task_entry.task_id!r} is an order job (eval or "
                               "generation): the order control (eval control) serves it, "
                               "never the corpus control")
    served, _ = period_served(served)
    if not served and not generation_only:
        raise RuntimeError("the corpus control has no period-settled job to serve")
    store = BucketJobStore()
    records = BucketRecordStore()

    # A tokenizer isn't loaded yet, but the renderer only calls `encode` once
    # a submission arrives -- by then `tokenizer_box` is populated. Resolving
    # the prompt source here, before any download or model load, makes a bad
    # `prompt_source`/`renderer_id` declaration a refusal that costs seconds,
    # not a checkpoint download and a GPU load.
    tokenizer_box: dict = {}

    def encode(text: str) -> list[int]:
        encoded = tokenizer_box["tokenizer"].encode(text, add_special_tokens=False)
        return list(getattr(encoded, "ids", encoded))

    from reliquary.validator.corpus_service import migrate_ledgers_at_startup, recover_pending_records

    several = len(served) > 1
    manifests = []
    for task_entry, task_cap in served:
        job, _ = await store.read_job(str(task_entry.job_id))
        if job is None:
            raise RuntimeError(
                f"task {task_entry.task_id!r} declares job {task_entry.job_id!r} but it has no manifest"
            )
        manifests.append((task_entry, task_cap, job))
    for task_entry, _, job in manifests:
        if generation_only and job.episode is not None:
            raise RuntimeError("the pinned generation control serves single-turn generation jobs")
        if generation_only:
            from reliquary.corpus.job import job_dtype

            refusal = hot_job_refusal(
                task_entry, job, process_profile=ACTIVE_PROTOCOL_PROFILE,
                process_contract=ACTIVE_PROTOCOL_PROFILE.to_generation_contract(),
                fingerprint=split.fingerprint, generation_only=True,
                process_dtype=job_dtype(manifests[0][2]))
            if refusal is not None:
                raise RuntimeError(refusal[1])
        # Before any download or ledger migration: a judge process cannot grade.
        refusal = split_episode_refusal(split, job)
        if refusal is not None:
            raise RuntimeError(refusal[1])

    if several:
        # Before any ledger is migrated: a start that refuses touches nothing.
        # The CLI refuses a contract-less entry among several ids before this.
        carried = all(getattr(e, "contract", None) is not None for e, _, _ in manifests)
        refusal = multi_job_refusal(
            [(e, job) for e, _, job in manifests],
            process_contract=ACTIVE_PROTOCOL_PROFILE.to_generation_contract() if carried else None,
        )
        if refusal:
            raise RuntimeError(refusal)

    def build_renderer(job, own_profile):
        return renderer_for_job(
            job, encode, tokenizer=lambda: tokenizer_box["tokenizer"], profile=own_profile
        )

    def prepared(task_entry, task_cap, job, own_profile, renderer, seen_index):
        from reliquary.validator.corpus_job_status import JobStats

        w = SimpleNamespace(
            entry=task_entry, cap=task_cap, job=job, renderer=renderer, seen_index=seen_index,
            prompt_job_for=(functools.partial(prompt_job_for_spec, profile=own_profile)
                            if own_profile is not None else None),
            stats=JobStats(),
            pending_record_arrivals={},
        )

        def on_accepted(submission_id: str) -> None:
            w.stats.accepted()
            if not intake_only:
                w.auditor.enqueue(submission_id)
            if getattr(w, "grader", None) is not None:
                w.grader.enqueue(submission_id)

        w.on_accepted = on_accepted
        return w

    wiring = []
    # Episode jobs that failed to wire at startup, by task id: logged, left
    # unserved, and the others start (one job's environment never takes every
    # job's intake down). A hot job set retries them at its refresh.
    unserved: dict[str, str] = {}

    def not_served(task_entry, job, step: str, exc: BaseException, *,
                   retried: bool = True) -> None:
        # ``retried``: a hot job set wires it again at its refresh (a transient
        # failure); a lease refusal or no grade dispatcher is permanent until a restart.
        why = f"{step} failed: {type(exc).__name__}: {exc}"
        unserved[str(task_entry.task_id)] = why
        logger.error("corpus task %s: EPISODE JOB %s IS NOT SERVED: %s. The other jobs are "
                     "served; fix it and restart%s", task_entry.task_id, job.job_id, why,
                     " (the hot job set retries it at each refresh)"
                     if read_registry and retried and not isinstance(exc, ValueError) else "",
                     exc_info=(type(exc), exc, exc.__traceback__))

    for task_entry, task_cap, job in manifests:
        if job.episode is not None:
            try:
                own_profile = (_entry_profile(task_entry) if several
                               and getattr(task_entry, "contract", None) is not None else None)
                renderer = build_renderer(job, own_profile)
                seen_index = await migrate_ledgers_at_startup(store, job)
                await recover_pending_records(store, records, job)
            except Exception as exc:  # noqa: BLE001 - isolated: the others still start
                not_served(task_entry, job, "its renderer or ledger migration", exc)
                continue
            wiring.append(prepared(task_entry, task_cap, job, own_profile, renderer, seen_index))
            continue
        # Before anything serves: the route would otherwise seal a v1 seen set
        # inside its first submission's ledger turn. One ledger, one index, per job.
        seen_index = await migrate_ledgers_at_startup(store, job)
        await recover_pending_records(store, records, job)
        # With several jobs the process runs their merged contract; each job's
        # renderer is still checked against its OWN task's contract.
        own_profile = (_entry_profile(task_entry)
                       if several and getattr(task_entry, "contract", None) is not None else None)
        try:
            renderer = build_renderer(job, own_profile)
        except ValueError as exc:
            # `CorpusPromptSourceError` (an unbuildable/mismatched prompt source)
            # is a `ValueError` subclass; an episode job's `renderer_id` naming no
            # known renderer raises the same plain `ValueError` from `renderer_for`
            # -- `jobs create` never checks that name either. One clause covers
            # both: both are the job declaring a rendering this binary cannot do.
            raise RuntimeError(
                f"job {job.job_id!r} declares renderer {job.renderer_id!r} for "
                f"prompt source {job.prompt_source!r}, which cannot be built: {exc}"
            ) from exc
        wiring.append(prepared(task_entry, task_cap, job, own_profile, renderer, seen_index))

    # Only the rehearsal turns the gate off: its local keys are not on the chain.
    registered = None
    if registration_gate:
        from reliquary.validator.corpus_registration import (
            RegisteredHotkeys, load_registered_hotkeys,
        )

        registered = RegisteredHotkeys(load=lambda: load_registered_hotkeys(netuid))
        if not await registered.refresh():
            logger.warning("subnet registrations unknown at start; miners get 503 until they load")

    # Every job names this one checkpoint (`multi_job_refusal`): load it once.
    first = wiring[0].job if wiring else None
    if split is None:
        directory = Path(snapshot_download(first.checkpoint_repo,
                                           revision=first.checkpoint_revision))
        fingerprint = checkpoint_fingerprint(directory)
        for w in wiring:
            refusal = startup_refusal(w.entry, w.job, ACTIVE_PROTOCOL_PROFILE, fingerprint)
            if refusal:
                raise RuntimeError(refusal if len(wiring) == 1
                                   else f"task {w.entry.task_id!r}: {refusal}")
    else:
        # Checked by the supervisor before any child started.
        directory, fingerprint = Path(split.directory), split.fingerprint

    tokenizer = load_tokenizer(str(directory))
    tokenizer_box["tokenizer"] = tokenizer
    checkpoint_dir = str(directory)
    scorer = None
    from reliquary.corpus.job import job_dtype

    # Every job here computes in one dtype (``multi_job_refusal``): the model is scored in it.
    process_dtype = job_dtype(first)
    if split is None and not intake_only:
        model = load_text_only_model(
            str(directory), torch_dtype=getattr(torch, process_dtype), attn_implementation=ATTN_IMPLEMENTATION,
        ).to("cuda").eval()
        proof = toploc_proof(ACTIVE_PROTOCOL_PROFILE)
        vocab_size = model.get_input_embeddings().num_embeddings
    elif split is None:
        # Intake and grading only: the card is someone else's (the miner's, in
        # the end-to-end run); audits start when the process restarts without it.
        model, proof = None, toploc_proof(ACTIVE_PROTOCOL_PROFILE)
        vocab_size = _config_vocab_size(Path(checkpoint_dir))
    else:
        from reliquary.validator.corpus_gpu import read_info

        model, proof = None, split.proof
        vocab_size = (await read_info(split.run_dir))["vocab_size"]
    # The auditors' and settlers' own connections (miners.json included): their
    # reads and writes in flight (up to 32 a job) never queue the route's behind
    # botocore's 10. The route's ban check keeps the route's client.
    # And their own threads: the route's default executor never waits for
    # a drand race, a forward or a record decode of theirs.
    judge_threads = JudgeThreads()
    judge_records = judge_record_store(judge_threads,
                                       max_pool_connections=JUDGE_POOL_CONNECTIONS)
    # One model, one forward pass at a time across every job; one job needs
    # none, unless more may join it.
    hot = read_registry is not None
    gpu_lock = (asyncio.Lock() if split is not None or len(wiring) > 1 or hot or remote_audit
                else None)
    if split is not None:
        from reliquary.validator.corpus_gpu import GPU_SOCKET, GpuScorer

        # The GPU process orders every forward; the lock keeps this process's
        # auditors from preparing their records all at once.
        scorer = GpuScorer(Path(split.run_dir) / GPU_SOCKET, chunk_tokens=proof.chunk_tokens,
                           topk=proof.topk, executor=judge_threads.codec)
    remote = directory = None
    if remote_audit:
        from reliquary.infrastructure import corpus_executor_store as executor_store
        from reliquary.infrastructure.corpus_attempt_store import AttemptStore
        from reliquary.validator.corpus_audit import rows_of_items, score_sequences
        from reliquary.validator.corpus_audit_remote import (
            RECHECK_FRACTION, ExecutorDirectory, RemoteAuditDispatcher,
        )
        from reliquary.validator.corpus_auditor import AUDIT_BATCH_TOKENS

        async def local_scores(items):
            # The trusted verifier: this GPU, in turn with every job's auditor.
            async with gpu_lock:
                if scorer is not None:
                    scores, _, _ = await scorer(rows_of_items(items))
                    return scores
                scores, _, _ = await run_in(judge_threads.gpu, lambda: score_sequences(
                    model, rows_of_items(items),
                    chunk_tokens=proof.chunk_tokens, topk=proof.topk,
                    batch_tokens=AUDIT_BATCH_TOKENS))
            return scores

        model_id = first.checkpoint_repo if first is not None else ACTIVE_PROTOCOL_PROFILE.model_id
        model_revision = first.checkpoint_revision if first is not None else ACTIVE_PROTOCOL_PROFILE.model_revision
        checkpoint_sha256 = first.checkpoint_sha256 if first is not None else fingerprint
        directory = ExecutorDirectory(model_id=model_id, model_revision=model_revision)
        remote = RemoteAuditDispatcher(
            directory=directory, proof=proof, local_scores=local_scores, dtype=process_dtype,
            attempt_store=AttemptStore({"kind": "audit", "model": model_id,
                "revision": model_revision, "checkpoint_sha256": checkpoint_sha256,
                "chunk_tokens": proof.chunk_tokens, "topk": proof.topk}),
            recheck_fraction=RECHECK_FRACTION if recheck_fraction is None else recheck_fraction,
            quarantine=lambda executor_id, reason: executor_store.set_executor_status(
                executor_id, "quarantined", reason=reason),
            record_heartbeat=lambda executor_id, at, detail: executor_store.record_heartbeat(
                executor_id, at=at, detail=detail),
        )
    async def lease_checked(job) -> None:
        """Ruling P26, at start and on every hot add: a refusal is a
        ``ValueError`` (permanent until a restart), a transient fault (the HF
        Hub) stays itself (retried)."""
        from reliquary.validator import corpus_grade_remote

        try:
            await asyncio.to_thread(corpus_grade_remote.check_replay_lease, job)
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc

    from reliquary.corpus.job import is_signed_sandbox

    # Signed-sandbox jobs (plan 3): the validator's token key, the machine directory,
    # the session route. Without the key settings, signed jobs are not served. A
    # replay-only validator never imports reliquary-sandbox (it may not be installed).
    sandbox_services = None
    routes_ref: dict = {}
    signed_wiring = [w for w in wiring if is_signed_sandbox(w.job)]
    sandbox_configured = bool(os.environ.get("RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE")
                              or os.environ.get("RELIQUARY_SANDBOX_VALIDATOR_KEY_ID"))
    if signed_wiring or sandbox_configured:
        try:
            from reliquary.validator.sandbox_wiring import (
                SandboxValidatorConfig, build_sandbox_services,
            )

            sandbox_config = SandboxValidatorConfig.from_env()
            if sandbox_config is None:
                raise ValueError("set RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE and "
                                 "RELIQUARY_SANDBOX_VALIDATOR_KEY_ID to serve signed-sandbox jobs")
            sandbox_services = build_sandbox_services(
                sandbox_config, validator_hotkey=sandbox_validator_hotkey(sandbox_config, wallet),
                registration=registered.reason if registered is not None else None)
        except Exception as exc:  # noqa: BLE001 - isolated: replay jobs still start
            # The key loader's errors name the path and its mode, never the key.
            logger.error("sandbox services not started: %r", exc)
            for w in signed_wiring:
                not_served(w.entry, w.job, "its sandbox services", exc, retried=False)
                wiring.remove(w)

    # One grade dispatcher for every episode job: one env pin per validator.
    grade_dispatcher = grade_directory = None
    graders: dict[str, object] = {}
    pins = replay_episode_pins(wiring)
    if len(pins) > 1:
        raise RuntimeError(f"one validator grades one env pin, these jobs name {sorted(pins)}")
    if pins:
        from reliquary.infrastructure import corpus_executor_store as grade_store
        from reliquary.infrastructure.corpus_attempt_store import AttemptStore
        from reliquary.validator.corpus_audit_remote import ExecutorDirectory
        from reliquary.validator.corpus_grade_remote import RemoteGradeDispatcher

        (package, version), = pins
        # Ruling P26: never serve a job whose replays outlive the replay lease.
        for w in [w for w in wiring if remote_graded(w.job)]:
            try:
                await lease_checked(w.job)
            except Exception as exc:  # noqa: BLE001 - isolated: the others still start
                not_served(w.entry, w.job, "its replay lease check", exc)
                wiring.remove(w)
        grade_directory = ExecutorDirectory(model_id=package, model_revision=version, scope="grade")
        grade_dispatcher = RemoteGradeDispatcher(
            directory=grade_directory, env_package=package, env_version=version,
            attempt_store=AttemptStore({"kind": "grade", "package": package, "version": version}),
            quarantine=lambda executor_id, reason: grade_store.set_executor_status(
                executor_id, "quarantined", reason=reason, scope="grade"),
            record_heartbeat=lambda executor_id, at, detail: grade_store.record_heartbeat(
                executor_id, at=at, detail=detail))
        # Quarantines survive a restart: the registry's are refused and held
        # before any grader (and so any settlement) is wired.
        try:
            await grade_directory.refresh()
        except Exception as exc:  # noqa: BLE001 - no grader without the quarantines
            for w in [w for w in wiring if remote_graded(w.job)]:
                not_served(w.entry, w.job, "reading the grade executor registry", exc,
                           retried=False)
                wiring.remove(w)
            grade_dispatcher = grade_directory = None
        else:
            grade_dispatcher.load_quarantined()
    # Every grader's trajectory parses, on threads of their own (bounded):
    # never the default executor the submit routes' ledger turns run on.
    grade_parse_threads = None
    if grade_dispatcher is not None or sandbox_services is not None:
        from concurrent.futures import ThreadPoolExecutor

        from reliquary.validator.corpus_grading import GRADE_PARSE_THREADS

        grade_parse_threads = ThreadPoolExecutor(GRADE_PARSE_THREADS,
                                                 thread_name_prefix="corpus-grade-parse")
    job_set: CorpusJobSet | None = None
    archives = R2Archives(
        served=lambda: ((job_set.task_ids() if generation_only else job_set.hot_task_ids())
                        if job_set is not None else ()),
        served_only=generation_only,
    )

    suite_replayer_box: dict = {}

    def episode_intake_for(w):
        # Loads the task set and the renderers: blocking, so a hot-added job
        # builds it off the event loop (`wire_hot`). The grader gets its own
        # renderer: its parses never queue on the intake's renderer lock.
        if is_signed_sandbox(w.job):
            if sandbox_services is None:
                raise ValueError(f"job {w.job.job_id!r} is a signed-sandbox job and this "
                                 "validator has no sandbox key configured")
            from reliquary.validator.sandbox_wiring import wire_signed_job

            wire_signed_job(w, services=sandbox_services, routes=lambda: routes_ref.get("routes"),
                            checkpoint_dir=checkpoint_dir, tokenizer=tokenizer,
                            vocab_size=vocab_size, chunk_tokens=proof.chunk_tokens,
                            publish=False)       # published once the whole job is wired
            return w.episode_intake
        from reliquary.validator import agentic_intake

        if w.job.episode.is_suite:
            # Replayed at intake and graded by the same replay, in one
            # process pool for every suite job here (built at the first).
            from reliquary.validator import suite_intake

            if suite_replayer_box.get("replayer") is None:
                suite_replayer_box["replayer"] = suite_intake.PoolSuiteReplayer.for_tokenizer(
                    tokenizer)
            return suite_intake.build_suite_intake(
                w.job, tokenizer=tokenizer, vocab_size=vocab_size,
                chunk_tokens=proof.chunk_tokens, replayer=suite_replayer_box["replayer"])
        intake = agentic_intake.build_episode_intake(
            w.job, checkpoint_dir=checkpoint_dir, tokenizer=tokenizer,
            vocab_size=vocab_size, chunk_tokens=proof.chunk_tokens)
        w.grade_renderer = agentic_intake.build_grade_renderer(w.job, checkpoint_dir=checkpoint_dir)
        return intake

    def audit_and_settle(w) -> None:
        refusal = split_episode_refusal(split, w.job)
        if refusal is not None:
            raise ValueError(refusal[1])                       # never paid ungraded
        if w.job.episode is not None and getattr(w, "episode_intake", None) is None:
            w.episode_intake = episode_intake_for(w)
        if is_signed_sandbox(w.job):
            from reliquary.validator.sandbox_wiring import wire_signed_grader

            # Not in `graders`: a grade executor's quarantine never holds or regrades
            # a transcript grade (no executor decided it).
            wire_signed_grader(w, judge_records=judge_records,
                               parse_executor=grade_parse_threads)
        elif w.job.episode is not None:
            wire_job_grader(w, records=records, judge_records=judge_records,
                            dispatcher=grade_dispatcher, parse_executor=grade_parse_threads,
                            beacon_executor=judge_threads.beacon)
            graders[str(w.job.job_id)] = w.grader
        link = split.links.get(str(w.job.job_id)) if split is not None else None
        if link is not None:
            wire_job_front_only(w, records=records, link=link)
            return
        wire_job_judge(w, records=records, judge_records=judge_records,
                       judge_threads=judge_threads, archives=archives, proof=proof,
                       model=model, tokenizer=tokenizer, gpu_lock=gpu_lock, remote=remote,
                       scorer=scorer, vocab_size=vocab_size if split is not None else None,
                       auditor_kwargs=auditor_kwargs)

    for w in list(wiring):
        try:
            refuse_contract_pricing(getattr(w.entry, "params", None))
        except ValueError as exc:
            not_served(w.entry, w.job, "its pricing", exc, retried=False)
            wiring.remove(w)
            continue
        if w.job.episode is None:
            audit_and_settle(w)
            continue
        try:
            audit_and_settle(w)
        except Exception as exc:  # noqa: BLE001 - isolated: the others still start
            not_served(w.entry, w.job, "its intake, grader or auditor wiring", exc)
            graders.pop(str(w.job.job_id), None)
            if sandbox_services is not None:
                sandbox_services.forget(str(w.job.job_id))
            wiring.remove(w)
            continue
        if sandbox_services is not None and is_signed_sandbox(w.job):
            sandbox_services.publish(w)
            _set_lease_fault(w, sandbox_services)
    if not wiring and (served or not generation_only):
        raise RuntimeError("no corpus job left to serve: " + "; ".join(
            f"{task}: {why}" for task, why in sorted(unserved.items())))
    if any(w.job.episode is not None for w in wiring):
        # The drand chain once, off the loop: an episode job's auditor and
        # grader here would otherwise resolve it on the loop at first use.
        await warm_drand_chain(judge_threads.beacon)

    if sandbox_services is not None:
        # Before any route serves (it would otherwise serve opens with empty
        # reservations and caps). A failure disables the signed-sandbox jobs only.
        def sandbox_unserved(w, why):
            unserved[str(w.entry.task_id)] = why

        if not await start_sandbox_services(sandbox_services, wiring,
                                            on_disabled=sandbox_unserved):
            sandbox_services = None

    app = build_corpus_jobs_app(jobs=wiring, store=store, records=records, tokenizer=tokenizer,
                                verify_signature=verify_corpus_signature,
                                verify_skip_signature=verify_corpus_skip_signature,
                                proof_chunk_tokens=proof.chunk_tokens,
                                vocab_size=vocab_size,
                                registration=registered.reason if registered is not None else None,
                                coldkey_of=registered.coldkey if registered is not None else None,
                                contract=getattr(wiring[0].entry, "contract", None) if len(wiring) == 1 else None)
    routes_ref["routes"] = app.state.corpus_routes
    if sandbox_services is not None:
        app.state.corpus_routes.sandbox_hotkey = sandbox_services.validator_hotkey
        app.include_router(sandbox_services.router)
        app.state.corpus_sandbox = sandbox_services

    async def wire_hot(task_entry, task_cap, job):
        refusal = split_episode_refusal(split, job)
        if refusal is not None:
            # Backstop: `admit` refuses it first, for good; a ValueError is permanent.
            raise ValueError(refusal[1])
        # The renderer first: a job refused for it leaves its ledger untouched.
        own_profile = _entry_profile(task_entry)
        renderer = build_renderer(job, own_profile)
        if is_signed_sandbox(job):
            if sandbox_services is None:
                raise ValueError(f"signed-sandbox job {job.job_id!r} joined a validator "
                                 "without a sandbox key; configure it and restart")
        elif remote_graded(job):
            # Before its intake (a task set download): a job this process
            # cannot grade is refused for nothing.
            grade_refusal(job, grade_dispatcher)
            await lease_checked(job)
        seen_index = await migrate_ledgers_at_startup(store, job)
        await recover_pending_records(store, records, job)
        w = prepared(task_entry, task_cap, job, own_profile, renderer, seen_index)
        try:
            if job.episode is not None:
                w.episode_intake = await asyncio.to_thread(episode_intake_for, w)
                await warm_drand_chain(judge_threads.beacon)
            audit_and_settle(w)
        except BaseException:
            if sandbox_services is not None and is_signed_sandbox(job):
                sandbox_services.forget(str(job.job_id))     # no session for an unwired job
            raise
        if sandbox_services is not None and is_signed_sandbox(job):
            # Only now: a job still being wired (or failing to be) is never visible to
            # the session issuer. Its router is adopted after this; until then an
            # open is refused `job_not_ready`.
            sandbox_services.publish(w)
            _set_lease_fault(w, sandbox_services)
        unserved.pop(str(task_entry.task_id), None)       # served now
        return w

    async def read_job(job_id):
        job, _ = await store.read_job(job_id)
        return job

    process_contract = (ACTIVE_PROTOCOL_PROFILE.to_generation_contract() if hot else {})

    async def drained(w) -> bool:
        return await job_drained(auditor=w.auditor, records=records, job_id=w.job.job_id)

    from reliquary.validator.corpus_autoclose import AutoClose, autoclose_enabled

    autoclose = None
    if autoclose_enabled() and not intake_only and not generation_only:
        # A finished job's task goes to cap 0 by itself (its earned tail keeps
        # being paid); the admin service's orders keep their own lifecycle.
        async def registry_entries():
            if read_registry is not None:
                return await read_registry()
            from reliquary.infrastructure.task_registry_store import read_registry as read

            found, _ = await read()
            return found

        autoclose = AutoClose(read_entries=registry_entries)
    job_set = CorpusJobSet(
        routes=app.state.corpus_routes, router_for=app.state.corpus_router_for,
        wire=wire_hot,
        jobs_of=lambda w: judge_jobs(w, intake_only=intake_only,
                                     settle_every_seconds=settle_every_seconds),
        read_entries=read_registry, read_job=read_job,
        screen=generation_entry_screen if generation_only else order_entry_screen,
        admit=lambda task_entry, job: split_episode_refusal(split, job) or hot_job_refusal(
            task_entry, job, process_profile=ACTIVE_PROTOCOL_PROFILE,
            process_contract=process_contract, fingerprint=fingerprint,
            generation_only=generation_only, process_dtype=process_dtype),
        drained=drained,
        finals=records if generation_only else None,
        wire_retired=generation_only,
        refresh_every_seconds=(refresh_every_seconds if refresh_every_seconds is not None
                               else JOB_REFRESH_SECONDS),
        autoclose=autoclose,
    )
    app.state.corpus_jobs = job_set
    app.state.corpus_unserved = unserved
    from reliquary.protocol.release_contract import canonical_sha256

    runtime_contract = ACTIVE_PROTOCOL_PROFILE.to_generation_contract()
    app.state.corpus_runtime_contract = {
        "schema": "corpus-runtime-contract/v1",
        "contract": runtime_contract, "contract_sha256": canonical_sha256(runtime_contract),
        "checkpoint_sha256": fingerprint, "registry_refresh_enabled": hot,
        "intake_only": intake_only,
        "execution_scope": "generation-operations" if generation_only else "corpus",
        "durable_executor_attempts": remote is not None or grade_dispatcher is not None,
    }
    if split is not None:
        from reliquary.validator.corpus_feed import UdsClient
        from reliquary.validator.corpus_gpu import GPU_SOCKET

        gpu_status = UdsClient(Path(split.run_dir) / GPU_SOCKET, timeout=2.0)

    async def audit_ready() -> bool:
        if intake_only:
            return False
        if split is None:
            return model is not None
        info = await gpu_status.get("/info")
        if info is None or info.get("ready", True) is not True or (
                info.get("model_id"), info.get("model_revision")) != (
                ACTIVE_PROTOCOL_PROFILE.model_id, ACTIVE_PROTOCOL_PROFILE.model_revision):
            return False
        # One existing job per judge is enough to prove its status route is live.
        judged = {id(w.judge_link): w for w in job_set.served.values()
                  if getattr(w, "judge_link", None) is not None}
        return all(result is not None for result in await asyncio.gather(
            *(w.judge_link.stats(w.job.job_id) for w in judged.values())))

    app.state.corpus_audit_ready = audit_ready
    for w in wiring:
        job_set.adopt(w)

    if set_weights:
        from reliquary.validator.weight_only import WeightOnlyValidator

        threading.Thread(
            target=lambda: asyncio.run(WeightOnlyValidator(wallet=wallet, netuid=netuid,
                                                           signer_client=signer_client).run()),
            name="weight-setter", daemon=True,
        ).start()

    background = [registered.refresh_forever()] if registered is not None else []
    if sandbox_services is not None:
        # After the restore above; cancelled with every other service at shutdown.
        background += sandbox_services.background()
    if split is not None:
        # One sender per judge process, whatever number of jobs it judges.
        background += [link.run() for link in {id(k): k for k in split.links.values()}.values()]
    if remote is not None:
        from reliquary.validator.corpus_audit_remote import build_audit_executor_router

        app.include_router(build_audit_executor_router(remote, directory))
        app.state.corpus_audit_remote = remote
        background.append(remote.run())

    if grade_dispatcher is not None:
        from reliquary.validator.corpus_grade_remote import build_grade_executor_router

        app.include_router(build_grade_executor_router(grade_dispatcher, grade_directory))
        app.state.corpus_grade_remote = grade_dispatcher
        # What a quarantined executor decided alone is graded again, in every
        # episode job this process grades (hot-added ones included).
        grade_dispatcher.hold_on_quarantine(lambda executor_id: [
            grader.hold_executor(executor_id) for grader in list(graders.values())])
        grade_dispatcher.subscribe(
            lambda executor_id: regrade_everywhere(list(graders.values()), executor_id))
        background.append(grade_dispatcher.run())

    server = uvicorn.Server(uvicorn.Config(app, host=http_host, port=http_port, log_level="info"))
    async def cleanup_threads() -> None:
        if sandbox_services is not None:
            try:
                await sandbox_services.stop()      # in-flight session writes, bounded
            except Exception:  # noqa: BLE001 - the other services still clean up
                logger.exception("sandbox services did not stop cleanly")
        replayer = suite_replayer_box.get("replayer")
        if replayer is not None:
            replayer.close()                    # kills the suite replay workers
        await asyncio.to_thread(judge_threads.shutdown, wait=True)
        if grade_parse_threads is not None:
            await asyncio.to_thread(grade_parse_threads.shutdown, wait=True, cancel_futures=True)

    await _run_corpus_services(server, [job_set.run(), app.state.warm_corpus_tasks(), *background],
                               cleanup=cleanup_threads)


__all__ = [
    "JudgedElsewhere",
    "LazyRoundAt",
    "build_corpus_app",
    "build_corpus_audit_wiring",
    "build_corpus_jobs_app",
    "drand_beacon",
    "judge_jobs",
    "make_round_at",
    "multi_job_refusal",
    "run_corpus_validator",
    "settle_forever",
    "startup_refusal",
    "wire_job_front_only",
    "remote_graded",
    "start_sandbox_services",
    "SandboxUnavailableIntake",
    "wire_job_grader",
    "wire_job_judge",
]
