"""The set of corpus jobs one validator process serves, changed without a restart.

Every ``JOB_REFRESH_SECONDS`` the registry is read again. A new active
corpus-generation entry on this process's model is wired (ledger migration,
renderer, auditor, settler, routes); one on another model is ignored; one this
binary cannot serve is refused. A retired entry stops admitting at once, keeps
auditing and settling until drained, and is then unwired. Every decision about
an entry is logged once, never once per refresh.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from typing import Any

logger = logging.getLogger(__name__)

JOB_REFRESH_SECONDS = 60.0

# Transient wiring failures of one task before they are logged as errors.
WIRE_FAILURES_LOUD = 5

# How long a job the registry lists but this process has not wired is waited for (503 `job_not_ready`, listed
# `restoring`), and any unknown job while the registry is unread (`booting`): until RESTORE_ATTEMPTS passes ended
# without wiring it (or registry reads failed), or RESTORE_SECONDS since it was first waited for, whichever comes
# first. Then it is unknown again (404): a miner stops instead of waiting on an order that is not coming back.
# Both are checked when a pass or a failed registry read ends, never when a pass starts: a job not given up yet is
# waited for through the pass that retries it, however late that starts. So they bound only passes that end: a pass
# that never returns, or registry reads failing once one succeeded (the pass stops there), keep the jobs at 503.
# A restart's first pass is one attempt, however long: on 2026-11-24's registry it read 203, then 243, final
# statuses one after another before each SWE order, then spent up to 120 s on its ledgers and 60 s on its gateway
# digest (`STARTUP_LEDGER_TIMEOUT_SECONDS`, `eval_control.GATEWAY_DIGEST_TIMEOUT_S`): about 10 minutes at worst for
# the second SWE order. RESTORE_SECONDS lets that pass end with minutes to spare, and its retry is then waited for
# in full. Three failed passes (a minute apart) are a fault, not a restart: a manifest or ledger that does not parse
# fails the same way every time.
RESTORE_ATTEMPTS = 3
RESTORE_SECONDS = 900.0

# Miner statuses cached at once, across jobs: the oldest is dropped first.
MINER_STATUS_ENTRIES = 4096

OTHER_MODEL = "other_model"
REFUSED = "refused"


def _entry_profile(entry):
    from reliquary.validator.corpus_validator import _entry_profile as own_profile

    return own_profile(entry)


def order_entry_screen(entry) -> tuple[str, str] | None:
    """The corpus control's answer to an order entry (``order-eval-`` or
    ``order-gen-``), before any manifest read: not its job (the order control
    serves it)."""
    from reliquary.eval.prompt_source import is_order_job_id, is_tinker_job_id

    if is_order_job_id(getattr(entry, "job_id", "")):
        return OTHER_MODEL, "an order job, served by the order control"
    if is_tinker_job_id(getattr(entry, "job_id", "")):
        return OTHER_MODEL, "a Tinker market's job, served by its market"
    return None


eval_entry_screen = order_entry_screen


def generation_entry_screen(entry) -> tuple[str, str] | None:
    """The pinned control owns only operator generation-order job ids."""
    from reliquary.eval.prompt_source import gen_job_prefix

    if not str(getattr(entry, "job_id", "") or "").startswith(gen_job_prefix() + "ops-"):
        return OTHER_MODEL, "not an operator generation order, served by another control"
    return None


def hot_job_refusal(entry, job, *, process_profile, process_contract: Mapping[str, Any],
                    fingerprint: str, profile_of=_entry_profile,
                    generation_only: bool = False, process_dtype: str = "bfloat16") -> tuple[str, str] | None:
    """Why a registry entry cannot join this running process, or None.

    ``(OTHER_MODEL, why)`` is an entry for another checkpoint: not ours, not an
    error. ``(REFUSED, why)`` is one on our checkpoint that this process still
    cannot serve. The environment the job draws from renders its rows through
    the PROCESS contract (``render_active_prompt``), so a job is served only
    when its own contract declares that environment exactly as the process does.
    """
    from reliquary.constants import PROTOCOL_GATED_PROMPT_SOURCES
    from reliquary.protocol.profiles import toploc_proof
    from reliquary.validator.corpus_validator import startup_refusal

    screened = (generation_entry_screen(entry) if generation_only else order_entry_screen(entry))
    if screened is not None:
        # Served by the order control alone, whatever its model: two processes
        # auditing and settling one job would pay its records twice.
        return screened
    from reliquary.validator.corpus_validator import WINDOW_SETTLED, window_settled

    if window_settled(entry):
        return REFUSED, WINDOW_SETTLED
    if generation_only and getattr(job, "episode", None) is not None:
        return REFUSED, "the pinned generation control serves single-turn generation jobs"
    if generation_only and getattr(job, "submit", None) != "scoped":
        return REFUSED, "the pinned generation control requires scoped submission routes"
    if getattr(entry, "contract", None) is None:
        return REFUSED, "it carries no contract to check against the one this process runs"
    try:
        own = profile_of(entry)
    except ValueError as exc:
        return REFUSED, f"its contract cannot be read: {exc}"
    if (own.model_id, own.model_revision) != (process_profile.model_id,
                                              process_profile.model_revision):
        return OTHER_MODEL, (
            f"its model {own.model_id!r}@{own.model_revision!r} is not this process's "
            f"{process_profile.model_id!r}@{process_profile.model_revision!r}"
        )
    if toploc_proof(own) != toploc_proof(process_profile):
        return REFUSED, "its toploc proof is not the one this process audits with"
    from reliquary.corpus.job import job_dtype

    if job_dtype(job) != process_dtype:
        # Its rows are scored only in its own dtype: this process holds the model in another.
        return REFUSED, f"it computes in {job_dtype(job)}, this process scores in {process_dtype}; restart"
    refusal = startup_refusal(entry, job, own, fingerprint)
    if refusal:
        return REFUSED, refusal
    from reliquary.eval.prompt_source import declared_environment

    # An eval job reads a frozen set; its contract declares the set's environment.
    source = declared_environment(entry.contract, job.prompt_source) or job.prompt_source
    declared = (entry.contract.get("environments") or {}).get(source)
    served = (process_contract.get("environments") or {}).get(source)
    if declared is None or declared != served:
        return REFUSED, (
            f"its contract declares prompt source {source!r} differently from the contract "
            "this process runs, which renders that source's rows; restart with the merged "
            "contract of `reliquary tasks contract`"
        )
    gate = PROTOCOL_GATED_PROMPT_SOURCES.get(source)
    if gate is not None and gate(entry.contract.get("protocol_version")) != gate(
        process_contract.get("protocol_version")
    ):
        return REFUSED, (
            f"it reads {source!r} under protocol version {entry.contract.get('protocol_version')}, "
            f"whose rows differ from this process's {process_contract.get('protocol_version')}"
        )
    return None


async def job_drained(*, auditor, records, job_id: str) -> bool:
    """Every accepted submission has a verdict and every verdict is settled:
    what `jobs status` prints as ``drained: yes``."""
    if await auditor.pending_ids():
        return False
    from reliquary.validator.corpus_job_status import stored_job_counts

    return (await stored_job_counts(records, job_id))["drained"]


class JudgedStats:
    """A job's ``JobStats`` when its judge runs in another process: the
    unsettled counts as the judge reported them, acceptances counted here."""

    def __init__(self, local, unsettled, unsettled_input=None) -> None:
        self._local = local
        self._unsettled = tuple(int(x) for x in unsettled)
        # A judge that does not report its input: every unsettled passed verdict's is unknown.
        self._input = (tuple(int(x) for x in unsettled_input) if unsettled_input is not None
                       else (0, 0, self._unsettled[1]))

    def unsettled(self) -> tuple[int, int, int]:
        return self._unsettled

    def unsettled_input(self) -> tuple[int, int, int]:
        return self._input

    def accepted_last_hour(self) -> int:
        return self._local.accepted_last_hour()


class JudgedBook:
    """A ``MinerBook``'s answers for one hotkey, as its judge process sent them."""

    def __init__(self, judged: Mapping[str, Any]) -> None:
        self._judged = judged
        self.thresholds = judged.get("thresholds")

    def counts(self, hotkey: str) -> dict:
        return dict(self._judged["counts"])

    def share(self, hotkey: str) -> dict:
        return dict(self._judged["share"])


class CorpusJobSet:
    """The wired jobs, their background tasks, and the refresh that changes them.

    ``wire(entry, cap, job)`` builds a job's wiring (it raises to refuse);
    ``router_for(wiring)`` its router; ``jobs_of(wiring)`` the coroutines that
    run for it (its auditor and its settler). A background task that fails is
    raised out of ``run``, as it was out of the process's gather before.
    """

    def __init__(self, *, routes, router_for, wire: Callable[..., Awaitable[Any]],
                 jobs_of: Callable[[Any], Iterable[Awaitable[Any]]],
                 read_entries: Callable[[], Awaitable[Mapping[str, Any]]] | None = None,
                 read_job: Callable[[str], Awaitable[Any]] | None = None,
                 admit: Callable[[Any, Any], tuple[str, str] | None] | None = None,
                 drained: Callable[[Any], Awaitable[bool]] | None = None,
                 refresh_every_seconds: float = JOB_REFRESH_SECONDS,
                 clock: Callable[[], float] = time.time,
                 screen: Callable[[Any], tuple[str, str] | None] | None = None,
                 on_unwired: Callable[[Any], None] | None = None,
                 finals=None, wire_retired: bool = False, autoclose=None) -> None:
        # ``screen(entry)`` decides from the entry alone, before any manifest
        # read; ``on_unwired(wiring)`` releases what a drained job held.
        # ``finals`` (``read_final_status``/``write_final_status``) keeps a
        # drained job's status across restarts; with ``wire_retired`` a retired
        # entry not yet drained is wired again (admission closed) to finish.
        # ``autoclose`` (``corpus_autoclose.AutoClose``) sets a finished job's
        # task cap to 0, looked for from the same loop as the refresh.
        self._autoclose = autoclose
        self._screen = screen
        self._on_unwired = on_unwired
        self._finals = finals
        self._wire_retired = wire_retired
        self._routes = routes
        self._router_for = router_for
        self._wire = wire
        self._jobs_of = jobs_of
        self._read_entries = read_entries
        self._read_job = read_job
        self._admit = admit
        self._drained = drained
        self._refresh_every = refresh_every_seconds
        self._clock = clock
        self.served: dict[str, Any] = {}
        # Jobs retired and drained, with their final status: the route still answers.
        self.finished: dict[str, dict] = {}
        self._status_cache: dict[str, tuple[float, dict]] = {}
        self._status_locks: dict[str, asyncio.Lock] = {}
        # (job, hotkey) -> (computed at, status).
        self._miner_cache: collections.OrderedDict = collections.OrderedDict()
        self._tasks: dict[str, list[asyncio.Task]] = {}
        self._stopping: set[str] = set()
        # Task ids already decided against (ignored or refused): logged once.
        self._passed_over: set[str] = set()
        self._failure: asyncio.Future | None = None
        self.running = False
        # One refresh at a time: two interleaved would wire one entry twice.
        self._refresh_lock = asyncio.Lock()
        # Jobs retired as of the end of the last refresh: only those may be unwired.
        self._retired_before: set[str] = set()
        # Transient wiring failures per task id, retried every refresh.
        self._wire_failures: collections.Counter = collections.Counter()
        # What the restoring and booting bounds count (`RESTORE_ATTEMPTS`, `RESTORE_SECONDS`): per job id waited
        # for, since when and the passes that ended without wiring it; the jobs no longer waited for.
        self._booted_at = clock()
        self._boot_failures = 0
        self._restoring_since: dict[str, float] = {}
        self._restore_failures: collections.Counter = collections.Counter()
        self._given_up: set[str] = set()
        if self.refreshing:
            # Until the registry is read, a job a miner names may be one about to be wired again.
            routes.booting = True

    @property
    def refreshing(self) -> bool:
        return self._read_entries is not None

    def task_ids(self) -> set[str]:
        return {str(w.entry.task_id) for w in self.served.values()}

    def hot_task_ids(self) -> set[str]:
        """The tasks wired after boot (their archives are not in RELIQUARY_TASK_ID)."""
        return {str(w.entry.task_id) for w in self.served.values()
                if not getattr(w, "at_boot", False)}

    def is_retired(self, job_id: str) -> bool:
        return job_id in self._routes.retired

    def adopt(self, wiring) -> None:
        """A job wired at boot: its routes already exist, start its tasks."""
        wiring.at_boot = True
        self.served[str(wiring.entry.job_id)] = wiring
        self._start(wiring)

    def _start(self, wiring) -> None:
        job_id = str(wiring.entry.job_id)
        tasks = [asyncio.ensure_future(c) for c in self._jobs_of(wiring)]
        for task in tasks:
            task.add_done_callback(self._watch)
        self._tasks[job_id] = tasks

    def _watch(self, task: asyncio.Task) -> None:
        if task.cancelled() or task.exception() is None:
            return
        if self._failure is not None and not self._failure.done():
            self._failure.set_exception(task.exception())

    async def refresh(self) -> None:
        """One pass over the registry. A read that fails changes nothing."""
        async with self._refresh_lock:
            await self._refresh()

    async def _refresh(self) -> None:
        # Use the existing refresh loop for committed records whose publish
        # or cleanup failed. Retired jobs must recover before their drain gate.
        for job_id in list(self.served):
            try:
                await self._routes.recover_records(job_id)
            except Exception:
                logger.exception("corpus job %s: accepted record recovery failed; retrying", job_id)
        try:
            entries = await self._read_entries()
        except Exception:
            logger.exception("corpus job refresh: the task registry could not be read; "
                             "serving the same jobs until the next refresh")
            self._boot_failed()
            return
        from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION

        corpus = {task_id: entry for task_id, entry in sorted(entries.items())
                  if getattr(entry, "mechanism", None) == MECHANISM_CORPUS_GENERATION}
        by_task = {str(w.entry.task_id): job_id for job_id, w in self.served.items()}
        self._mark_restoring(corpus, by_task)
        for task_id, job_id in by_task.items():
            entry = corpus.get(task_id)
            wiring = self.served[job_id]
            if entry is None or entry.status != "active" or str(entry.job_id) != job_id:
                if not self.is_retired(job_id):
                    logger.info("corpus task %s (job %s) is %s: admission stopped, draining",
                                task_id, job_id, "retired" if entry is not None else "gone")
                    self._routes.retire(job_id)
                continue
            cap = float(entry.params["cap"])
            self._routes.set_admission(job_id, getattr(entry, "admission", "open"))
            if cap != float(wiring.cap):
                logger.info("corpus task %s cap %s -> %s", task_id, wiring.cap, cap)
                wiring.cap = cap
                wiring.settler.set_cap(cap)
            from reliquary.validator.corpus_period_settlement import apply_max_price

            apply_max_price(wiring, entry)
        for task_id, entry in corpus.items():
            if task_id in by_task or task_id in self._passed_over:
                continue
            if entry.status != "active":
                if not (self._wire_retired and entry.status == "retired"):
                    continue
                if await self._finished_for_good(task_id, str(entry.job_id)):
                    continue
            await self._consider(entry)
        # Left restoring: the jobs whose wiring failed for now and is retried next refresh.
        self._mark_restoring(corpus, by_task, attempted=True)
        # Never in the refresh that retired it: a submit admitted just before
        # may not have written its record yet.
        for job_id in [j for j in self.served if j in self._retired_before]:
            await self._maybe_unwire(job_id)
        self._retired_before = {j for j in self.served if self.is_retired(j)}

    def _mark_restoring(self, corpus: Mapping[str, Any], by_task: Mapping[str, str], *,
                        attempted: bool = False) -> None:
        """The active jobs this refresh may still wire: a miner asking for one hears `job_not_ready`. ``attempted``:
        the pass is over, each one left failed to wire this time. Only then are the bounds checked
        (`RESTORE_ATTEMPTS`, `RESTORE_SECONDS`, counted from the start for a job a read lists while booting, else from
        the pass that first lists it): past them it is unknown again (404), through the later passes too, while its
        wiring is still retried. One not given up yet is waited for through the next pass, however late that starts:
        its attempt may wire it."""
        now = self._clock()
        waiting = {
            str(entry.job_id) for task_id, entry in corpus.items()
            if entry.status == "active" and task_id not in by_task and task_id not in self._passed_over
            and str(entry.job_id) not in self.served and str(entry.job_id) not in self.finished
            # Passed over from the entry alone (`screen`: another control's job), by this pass: never waited for.
            and (self._screen is None or self._screen(entry) is None)}
        first_read = getattr(self._routes, "booting", False)
        restoring = set()
        for job_id in sorted(waiting):
            since = self._restoring_since.setdefault(job_id, self._booted_at if first_read else now)
            if job_id in self._given_up:
                continue
            if attempted:
                self._restore_failures[job_id] += 1
                failures = self._restore_failures[job_id]
                if failures >= RESTORE_ATTEMPTS or now - since >= RESTORE_SECONDS:
                    self._given_up.add(job_id)
                    logger.error("corpus job %s: still not wired after %d attempt(s) in %d s; miners asking for it "
                                 "hear 404 corpus_job_not_served again (its wiring is still retried)", job_id,
                                 failures, round(now - since))
                    continue
            restoring.add(job_id)
        for job_id in set(self._restoring_since) - waiting:
            # Wired, refused or no longer active: a later wait starts afresh.
            del self._restoring_since[job_id]
            self._restore_failures.pop(job_id, None)
            self._given_up.discard(job_id)
        self._routes.restoring = restoring
        self._routes.booting = False

    def _boot_failed(self) -> None:
        """A registry read failed before any succeeded: past the bounds, a job not served here is unknown again
        (404) and the order list answers with what is served."""
        if not getattr(self._routes, "booting", False):
            return
        self._boot_failures += 1
        waited = self._clock() - self._booted_at
        if self._boot_failures >= RESTORE_ATTEMPTS or waited >= RESTORE_SECONDS:
            self._routes.booting = False
            logger.error("corpus job refresh: the task registry is still unread after %d attempt(s) in %d s; "
                         "jobs not served here answer 404 corpus_job_not_served again", self._boot_failures,
                         round(waited))

    async def _finished_for_good(self, task_id: str, job_id: str) -> bool:
        """A retired job whose final status is stored: never wired again."""
        if job_id in self.finished:
            return True
        try:
            final = await self._finals.read_final_status(job_id) if self._finals else None
        except Exception:
            logger.warning("corpus job %s: final status unreadable; retrying", job_id,
                           exc_info=True)
            return True
        if final is not None:
            self.finished[job_id] = final
            self._passed_over.add(task_id)
            return True
        return False

    async def _consider(self, entry) -> None:
        task_id, job_id = str(entry.task_id), str(entry.job_id)
        if job_id in self.served or job_id in self.finished:
            self._pass_over(task_id, REFUSED, f"job {job_id!r} was already served by this process")
            return
        screened = self._screen(entry) if self._screen is not None else None
        if screened is not None:
            self._pass_over(task_id, *screened)
            return
        try:
            job = await self._read_job(job_id)
        except Exception:
            # Transient: not remembered, tried again next refresh.
            logger.exception("corpus task %s: manifest of job %s could not be read", task_id, job_id)
            return
        if job is None:
            self._pass_over(task_id, REFUSED, f"job {job_id!r} has no manifest")
            return
        verdict = self._admit(entry, job)
        if verdict is not None:
            self._pass_over(task_id, *verdict)
            return
        try:
            wiring = await self._wire(entry, float(entry.params["cap"]), job)
            router = self._router_for(wiring)
        except ValueError as exc:
            # Deterministic (the renderer, the prompt source): remembered.
            logger.exception("corpus task %s refused: job %s could not be wired", task_id, job_id)
            self._pass_over(task_id, REFUSED, f"wiring failed: {exc}", log=False)
            return
        except Exception:
            # A store or transport fault: tried again next refresh, never taking
            # the other jobs down.
            self._wire_failures[task_id] += 1
            failures = self._wire_failures[task_id]
            logger.log(logging.ERROR if failures >= WIRE_FAILURES_LOUD else logging.WARNING,
                       "corpus task %s: wiring job %s failed (%d time(s)); retrying next refresh",
                       task_id, job_id, failures, exc_info=True)
            return
        self._wire_failures.pop(task_id, None)
        self._routes.add(job_id, router, contract=entry.contract,
                         prompt_source=job.prompt_source, spec=job)
        self._routes.set_admission(job_id, getattr(entry, "admission", "open"))
        if entry.status != "active":
            # Wired only to finish its audits and settlement: no admission.
            self._routes.retire(job_id)
        self.served[job_id] = wiring
        self._start(wiring)
        logger.info("corpus task %s wired: job %s now served without a restart", task_id, job_id)

    def _pass_over(self, task_id: str, kind: str, why: str, *, log: bool = True) -> None:
        self._passed_over.add(task_id)
        if log:
            if kind == OTHER_MODEL:
                logger.info("corpus task %s ignored: %s", task_id, why)
            else:
                logger.warning("corpus task %s refused: %s", task_id, why)

    async def _maybe_unwire(self, job_id: str) -> None:
        wiring = self.served[job_id]
        if self._routes.admission_pending(job_id):
            return
        try:
            # The gate is closed and neither handlers nor their detached turns
            # are pending: no record can appear after this check.
            if not await self._drained(wiring) or self._routes.admission_pending(job_id):
                return
        except Exception:
            logger.exception("corpus job %s: drain check failed; retrying next refresh", job_id)
            return
        try:
            final = await self._compute_status(job_id, drained=True)
        except Exception:
            if self._finals is not None:
                # A stored final status cannot be refreshed after unwiring.
                logger.warning("corpus job %s: final status unreadable; retrying", job_id)
                return
            logger.warning("corpus job %s: final status unreadable; keeping the last one", job_id)
            last = self._status_cache.get(job_id)
            final = {**(last[1] if last else {"job_id": job_id}), "state": "drained",
                     "counts_complete": False}
        owed = getattr(getattr(wiring, "settler", None), "outstanding_debts", None)
        owed = owed() if callable(owed) else None
        if owed is not None:
            # A contract order's debts never taken from pay, at its end (a balance, schema in docs/mining-orders.md).
            final = {**final, "outstanding_debts_by_coldkey": owed}
        if self._finals is not None:
            # A durable settlement can become visible before the local totals catch up.
            if final["audited"] > final["settled"]:
                return
            try:
                if not final["counts_complete"]:
                    # A retired job with no verdicts needs no settlement pass to certify zero.
                    if (final["submissions_accepted"] or final["audited"] or final["settled"]
                            or await self._finals.list_verdict_ids(job_id)):
                        return
                    final["counts_complete"] = True
                # Historical settlements may have no totals for some of their settled verdicts.
                if final["audited"] < final["settled"]:
                    final["counts_complete"] = False
                # Kept before anything is released: a restart serves it.
                await self._finals.write_final_status(job_id, final)
            except Exception:
                logger.exception("corpus job %s: final status not written; retrying", job_id)
                return
        closing = getattr(getattr(wiring, "settler", None), "write_closing", None)
        if callable(closing):
            try:
                # A contract task's residual debts, once, before anything stops.
                await closing()
            except Exception:
                logger.exception("corpus job %s: closing not written; retrying", job_id)
                return
        await self._stop_jobs(job_id)
        self._routes.remove(job_id)
        del self.served[job_id]
        self.finished[job_id] = final
        self._status_cache.pop(job_id, None)
        self._status_locks.pop(job_id, None)
        if self._on_unwired is not None:
            try:
                self._on_unwired(wiring)
            except Exception:
                logger.exception("corpus job %s: releasing its wiring failed", job_id)
        logger.info("corpus job %s drained and unwired", job_id)

    async def job_finished(self, job_id: str) -> dict | None:
        """The job's status if it is finished, else None: admitting (not
        retired, not paused), full (every prompt's slots taken, or every eval
        prompt complete), nothing still being admitted, graded or replayed,
        and drained (every submission audited, every verdict settled, so every
        period closed and its archive written). Cheap checks first: the drain
        check lists the job's records."""
        wiring = self.served.get(job_id)
        if (wiring is None or self.is_retired(job_id) or job_id in self._routes.paused
                or self._drained is None):
            return None
        status = await self._compute_status(job_id)
        full = (status.get("complete") is True if "complete" in status
                else int(status.get("prompts_full", 0)) >= int(status.get("prompts_total", 1)))
        if not full or self._routes.admission_pending(job_id):
            return None
        grader = getattr(wiring, "grader", None)
        if grader is not None:
            try:
                if grader.oldest_unready_received_at() is not None:
                    return None
            except LookupError:
                return None  # cannot tell yet what is still graded or replayed
        if not await self._drained(wiring) or self._routes.admission_pending(job_id):
            return None
        from reliquary.validator.corpus_service import end_contracts

        # Full and drained: no slot can reopen, so a contract order's contracts end here.
        await asyncio.to_thread(end_contracts, getattr(self._routes, "routers", {}).get(job_id))
        return status

    async def note_base_progress(self, job_id: str) -> None:
        """A base order's view follows its ledger, not its last lease request: a slot an audit reopened after
        the view said ``ended`` shows again (ruling R21)."""
        from reliquary.validator.corpus_service import _is_base

        wiring = self.served.get(job_id)
        router = getattr(self._routes, "routers", {}).get(job_id)
        auction = getattr(router, "auction", None)
        if wiring is None or not _is_base(auction):
            return
        _, state = await router.ledger_state(wiring.job)
        await asyncio.to_thread(auction.note_progress, state.slots.filled, state.slots.total)

    async def _stop_jobs(self, job_id: str) -> None:
        """Cancel this job once, and retain ownership until its workers exit."""
        tasks = self._tasks.get(job_id, ())
        book = getattr(self.served.get(job_id), "miners", None)
        if job_id not in self._stopping:
            self._stopping.add(job_id)
            for task in tasks:
                task.cancel()
            if book is not None:
                book.close()
        # A shutdown interrupting retirement must not cancel their cleanup
        # again; run() still owns and awaits the same tasks in its finally.
        await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True))
        if book is not None and hasattr(book, "wait_backfill"):
            await asyncio.shield(asyncio.gather(book.wait_backfill(), return_exceptions=True))
        self._tasks.pop(job_id, None)
        self._stopping.discard(job_id)

    async def _compute_status(self, job_id: str, *, drained: bool = False) -> dict:
        from reliquary.validator.corpus_job_status import job_status

        wiring = self.served[job_id]
        # The wired manifest: one ledger GET per recompute, no manifest read.
        job, state = await self._routes.routers[job_id].ledger_state(wiring.job)
        stats = wiring.stats
        settled = getattr(wiring.settler, "settled_count", 0)
        totals = getattr(wiring.settler, "totals", None)
        last_period = getattr(wiring.settler, "last_period", None)
        link = getattr(wiring, "judge_link", None)
        if link is not None:
            # Judged in another process: its counts come from there.
            judged = await link.stats(job_id)
            if judged is None:
                raise RuntimeError(f"the judge of {job_id} does not serve it")
            stats = JudgedStats(wiring.stats, judged["unsettled"], judged.get("unsettled_input"))
            settled, totals = judged["settled_count"], judged["totals"]
            last_period = judged.get("last_period")
        status = job_status(job_id=job_id, job=job or wiring.job, slots=state.slots,
                            stats=stats, settled=settled, totals=totals,
                            retired=self.is_retired(job_id), drained=drained)
        grader = getattr(wiring, "grader", None)
        if grader is not None:
            # An episode job: grading holds payment, so its backlog is public.
            status = {**status, "grading": grader.status()}
        status["admission"] = "paused" if job_id in self._routes.paused else "open"
        if getattr(wiring, "cap", None) is not None:
            from reliquary.validator import corpus_periods as cp
            from reliquary.validator.corpus_job_status import pay_status

            price = (wiring.price if hasattr(wiring, "price")
                     else cp.price_view(getattr(getattr(wiring, "entry", None), "params", None)))
            status["pay"] = pay_status(cap=float(wiring.cap), price=price,
                                       last_period=last_period)
        return status

    async def status(self, job_id: str) -> dict | None:
        """The public status of a served or drained job, recomputed at most once
        per ``STATUS_CACHE_SECONDS``; a failed recompute serves the last one."""
        from reliquary.validator.corpus_job_status import STATUS_CACHE_SECONDS

        if job_id in self.finished:
            return self.finished[job_id]
        if job_id not in self.served:
            if self._finals is None:
                return None
            try:
                final = await self._finals.read_final_status(job_id)
            except ValueError:
                return None  # not a job id at all
            if final is not None:
                self.finished[job_id] = final
            return final
        now = self._clock()
        cached = self._status_cache.get(job_id)
        if cached is not None and now - cached[0] < STATUS_CACHE_SECONDS:
            return self._observed_admission(job_id, cached[1])
        lock = self._status_locks.setdefault(job_id, asyncio.Lock())
        async with lock:
            # One recompute per period, however many requests wait on it.
            cached = self._status_cache.get(job_id)
            if cached is not None and self._clock() - cached[0] < STATUS_CACHE_SECONDS:
                return self._observed_admission(job_id, cached[1])
            status = await self._recompute(job_id, cached)
            return self._observed_admission(job_id, status)

    def _observed_admission(self, job_id: str, status: dict) -> dict:
        status["admission"] = "paused" if job_id in self._routes.paused else "open"
        held_reason = getattr(self._routes, "held_reason", None)  # only an order control holds jobs
        reason = held_reason(job_id) if held_reason is not None else None
        if reason is not None:
            status["awaiting_audit"] = True
            status["held"] = reason
        else:
            status.pop("awaiting_audit", None)
            status.pop("held", None)
        return status

    async def _recompute(self, job_id: str, cached) -> dict:
        now = self._clock()
        try:
            fresh = await self._compute_status(job_id)
        except Exception:
            if cached is None:
                raise
            logger.warning("corpus status of %s: ledger unreadable, serving the last one", job_id)
            return {**cached[1], "counts_complete": False}
        if job_id in self.served:
            self._status_cache[job_id] = (now, fresh)
        return fresh

    async def miner_status(self, job_id: str, hotkey: str) -> dict | None:
        """One hotkey's status on a served job, recomputed at most once per
        ``MINER_STATUS_CACHE_SECONDS``; None for a job not served. The first
        request for a job starts its backfill in the background."""
        from reliquary.validator.corpus_miner_status import (
            MINER_STATUS_CACHE_SECONDS, miner_status,
        )

        wiring = self.served.get(job_id)
        link = getattr(wiring, "judge_link", None)
        book = getattr(wiring, "miners", None)
        if book is None and link is None:
            return None
        now = self._clock()
        cached = self._miner_cache.get((job_id, hotkey))
        if cached is not None and now - cached[0] < MINER_STATUS_CACHE_SECONDS:
            return cached[1]
        if link is not None:
            # Judged in another process: the book and the pending count are there.
            judged = await link.miner(job_id, hotkey)
            if judged is None:
                raise RuntimeError(f"the judge of {job_id} does not serve it")
            book, pending = JudgedBook(judged), int(judged["pending"])
        else:
            seeded = getattr(wiring.auditor, "seeded", None)
            # Not before the auditor's start: after a restart its listing comes first.
            if seeded is None or seeded.is_set():
                book.start_backfill()
            pending = wiring.auditor.pending_count(hotkey)
        state, _ = await wiring.miner_states.state_at_most(hotkey, MINER_STATUS_CACHE_SECONDS)
        status = miner_status(job_id=job_id, hotkey=hotkey, book=book,
                              pending=pending, state=state,
                              params=wiring.audit_params, cap=wiring.cap, now=now)
        self._miner_cache[(job_id, hotkey)] = (now, status)
        self._miner_cache.move_to_end((job_id, hotkey))
        while len(self._miner_cache) > MINER_STATUS_ENTRIES:
            self._miner_cache.popitem(last=False)
        return status

    async def run(self) -> None:
        """Refresh forever (when a registry reader is given) and raise the first
        background task failure."""
        self._failure = asyncio.get_running_loop().create_future()
        self.running = True
        for tasks in self._tasks.values():
            for task in tasks:
                if task.done():
                    self._watch(task)
        try:
            while True:
                if self.refreshing:
                    await self.refresh()
                if self._autoclose is not None:
                    try:
                        await self._autoclose.maybe_run(self)
                    except Exception:
                        logger.exception("corpus autoclose pass failed; retrying later")
                done, _ = await asyncio.wait({self._failure}, timeout=self._refresh_every)
                if done:
                    self._failure.result()
        finally:
            self.running = False
            await asyncio.gather(*(self._stop_jobs(job_id) for job_id in list(self._tasks)))


__all__ = [
    "CorpusJobSet",
    "JudgedBook",
    "JudgedStats",
    "JOB_REFRESH_SECONDS",
    "OTHER_MODEL",
    "REFUSED",
    "eval_entry_screen",
    "order_entry_screen",
    "generation_entry_screen",
    "hot_job_refusal",
    "job_drained",
]
