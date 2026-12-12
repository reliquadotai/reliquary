"""The agentic corpus miner: episodes in parallel, one signed trajectory per
finished episode (spec §5 N1, N2)."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import random
import secrets
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from reliquary.corpus.eval_draw import REASON_DRAW_SLOT_TAKEN, has_draw
from reliquary.corpus.job import PROMPT_ORDER_FREE, job_dtype, scores_model_closes
from reliquary.corpus.slots import OpenMap, parse_open_map
from reliquary.corpus.trajectory import BuiltTrajectory, TrajectoryUnbuildable, build_trajectory
from reliquary.corpus.walk import job_walk_index
from reliquary.miner.order_follow import EXITED_EXIT_CODE, UNCONTRACTED_EXIT_CODE  # noqa: F401  (the CLI's codes)
from reliquary.miner.corpus_miner import (
    _HALT, CONTRACT_ASK_QUIET, CONTRACT_WINDOW_PHASES, NOT_CONTRACTED_WAIT_SECONDS, ContractBids, CorpusJobRetired, CorpusMinerHalted, _retry,
)
from reliquary.miner.forced_draw import EvalDrawBinding, ForcedDraws
from reliquary.protocol.sandbox_session import SessionRefused

logger = logging.getLogger(__name__)

# Session refusals no later request of this identity can clear: it stops. Waiting
# (Retry-After, backoff) is the signed runner's: it holds the hotkey's next open.
SESSION_HALT = frozenset({
    "bad_signature", "hotkey_not_registered", "miner_banned", "job_not_signed",
    "job_complete", "stale_request", "malformed_request", "engagement_kind_unsupported",
    "validator_unavailable",
})
# Of those, the validator not answering (a restart, an outage): no new episode starts, but the running ones go on
# and submit, retrying until their deadline. Their sessions are already open.
SESSION_STOP_STARTING = frozenset({"validator_unavailable"})
SESSION_HALT_HINTS = {
    "bad_signature": " (is --validator-hotkey this validator's hotkey?)",
    "stale_request": " (is this machine's clock right?)",
}
# Reporting unsubmitted sessions when an episode crashes or is cancelled.
REPORT_TIMEOUT_S = 30.0
# How old the job's open map may be when an episode starts; older, it is read again.
OPEN_MAX_AGE_SECONDS = 30.0


def _clock() -> float:
    return time.monotonic()


# Walk positions checked against the map before the launcher yields to the loop.
_OPEN_SCAN = 1024


@dataclass
class Identity:
    hotkey: str
    sign: Callable[[dict], str]
    # A test hook (the end-to-end forgeries): rewrites a built trajectory before it is signed.
    transform: Callable[[BuiltTrajectory, int], BuiltTrajectory] | None = None
    # Episodes to run; None: until the job completes.
    episodes: int | None = None
    # Extra environment for the bash harness program (and the commands it runs).
    harness_env: dict | None = None
    # Signed-sandbox jobs: signs a session request's binding with the hotkey (hex).
    sign_binding: Callable[[bytes], str] | None = None
    # Draw jobs: signs a light lease request or release (``corpus.draw_leases``); None, slots from the open map.
    sign_lease: Callable[[dict], str] | None = None
    # A job priced by auction (``corpus.token_auction``): the alpha per million verified tokens this hotkey works
    # for, posted before its first lease and again as `corpus_miner.mine_steps` does; None posts no ask.
    ask_alpha_per_mtoken: float | None = None
    ask_capacity: int | None = None
    # A job priced by contract, mined for the order follower: not contracted and no window open ends the job here.
    leave_uncontracted: bool = False


def harness_key(harness_env: dict | None) -> tuple:
    return tuple(sorted((harness_env or {}).items()))


def build_trajectory_submission(*, job, hotkey, cursor, prompt_index, rendered_prompt,
                                trajectory: BuiltTrajectory, sign) -> dict:
    body = {
        "job_id": job.job_id,
        "miner_hotkey": hotkey,
        "cursor": cursor,
        "prompt_index": prompt_index,
        "checkpoint_sha256": job.checkpoint_sha256,
        "rendered_prompt": rendered_prompt,
        "completions": [],
        "trajectory": trajectory.wire(),
        "signature": "",
    }
    body["signature"] = sign(body)
    return body


def trajectory_precheck(renderer, *, max_turns: int) -> Callable[[BuiltTrajectory], tuple[str, dict] | None]:
    """The validator's own refusals, run on a built trajectory before it is
    signed (ruling P14): its span check, ``parse_trajectory`` through the
    same pinned renderer and the grade lease bounds (ruling P23). Returns
    ``(reason, detail)`` or None."""
    from reliquary.corpus.checks import REASON_TRAJECTORY_TOO_LARGE, check_turn_spans
    from reliquary.corpus.trajectory_parse import TrajectoryRefused, parse_trajectory
    from reliquary.validator.corpus_grade_protocol import grade_item_bounds_refusal

    def precheck(built: BuiltTrajectory) -> tuple[str, dict] | None:
        spans = [tuple(span) for span in built.spans]
        result = check_turn_spans(spans, len(built.tokens), max_turns)
        if not result.ok:
            return result.reason or "bad_turns", dict(result.detail)
        try:
            parsed = parse_trajectory(renderer, prompt_ids=list(built.prompt_ids),
                                      tokens=list(built.tokens), spans=spans, stop=built.stop,
                                      max_turns=max_turns)
        except TrajectoryRefused as refused:
            return refused.reason, dict(refused.detail)
        # The intake's lease bounds (ruling P23 d), so no slot is lost to them.
        too_large = grade_item_bounds_refusal(parsed.actions, built.final_diff)
        if too_large is not None:
            return REASON_TRAJECTORY_TOO_LARGE, too_large
        return None

    return precheck


def docker_storage_warning(*, refusal: Callable[[], str | None] | None = None) -> str | None:
    """A startup warning when this miner's Docker storage is not on xfs (F6
    M3, ruling P20): executors replay on xfs, so an ext4 directory order
    mismatches every cut ``find``/``grep -r`` listing and spends the
    episode's replay tolerance. A warning, never a refusal."""
    if refusal is None:
        from reliquary.validator.corpus_grade_executor import docker_storage_refusal as refusal
    why = refusal()
    if why is None:
        return None
    return (f"warning: {why}. Grade executors replay on xfs: on this storage your cut "
            f"`find`/`grep -r` listings mismatch theirs and spend each episode's replay "
            f"tolerance (honest episodes can be voided). Put Docker's storage on xfs.")


class OpenPrompts:
    """The job's open prompts (``GET .../open``), shared by every identity and
    read again once ``max_age`` old, so an episode (minutes of GPU and sandbox)
    is not started on a prompt that would answer ``prompt_full``.

    Only a filter: an unknown prompt is open. A validator without the route, a
    map this miner cannot read or a failed read all leave the miner as it was
    before the route existed. Used on a ``free`` job only: there the validator
    does not check the cursor, so walk positions may be passed over.
    """

    def __init__(self, job, client, *, max_age: float = OPEN_MAX_AGE_SECONDS) -> None:
        read = getattr(client, "open_prompts", None)
        self._job = job
        self._read = read if job.prompt_order == PROMPT_ORDER_FREE else None
        self._max_age = max_age
        self._map: OpenMap | None = None
        self._read_at: float | None = None
        self._lock = asyncio.Lock()
        # A forced-draw job's draw slots: the validator's taken ones (a hint), and what this process filled,
        # learnt taken, or is running now, across its identities.
        self._remote_taken: dict[int, set[int]] = {}
        self._remote_cursors: dict[int, int] = {}
        from reliquary.miner.forced_draw import TakenSlots

        self._taken = TakenSlots()
        self._running: set[tuple[int, int]] = set()

    @property
    def exhausted(self) -> bool:
        """The validator said no prompt has a slot left."""
        return self._map is not None and self._map.open_count == 0

    def is_open(self, prompt_index: int) -> bool:
        return self._map is None or self._map.is_open(prompt_index)

    async def refresh(self, counts: Counter) -> None:
        """Read the map if there is none younger than ``max_age``. Raises only
        ``CorpusJobRetired``: every other failure leaves no map (unfiltered)."""
        if self._read is None:
            return
        async with self._lock:
            if self._read is None:
                return
            if self._read_at is not None and _clock() - self._read_at < self._max_age:
                return
            try:
                body = await asyncio.to_thread(self._read)
            except CorpusJobRetired:
                raise
            except Exception as exc:
                counts["open_read_failed"] += 1
                logger.warning("the open prompts could not be read (%r): not filtering", exc)
                self._map, self._read_at = None, _clock()
                return
            self._read_at = _clock()
            if body is None:
                logger.info("the validator does not serve the open prompts: not filtering")
                self._map = self._read = None
                return
            try:
                parsed = parse_open_map(body)
                served = (body.get("job_id"), parsed.prompt_start, parsed.prompt_count)
                mine = (self._job.job_id, self._job.prompt_start, self._job.prompt_count)
                if served != mine:
                    raise ValueError(f"it describes {served}, this miner mines {mine}")
            except ValueError as exc:
                counts["open_map_unusable"] += 1
                logger.warning("the open prompts are unusable (%s): not filtering", exc)
                self._map = self._read = None
                return
            self._map = parsed
            try:
                hint = body.get("draw_slots") or {}
                self._remote_taken = {int(k): {int(x) for x in v} for k, v in (hint.get("taken") or {}).items()}
                self._remote_cursors = {int(k): int(v) for k, v in (hint.get("cursors") or {}).items()}
            except (AttributeError, TypeError, ValueError):
                self._remote_taken, self._remote_cursors = {}, {}

    def take_draw_slot(self, job, rng) -> tuple[int, int] | None:
        """A (prompt, draw slot) to run now: a random open prompt with a slot no one filled or runs, its lowest.
        Reserved until ``end_draw_slot``. None when nothing is left to start."""
        from reliquary.corpus.eval_draw import slot_count

        slots = slot_count(job)
        local = self._taken.view(now=time.monotonic())
        prompts = (self._map.indices() if self._map is not None
                   else range(job.prompt_start, job.prompt_end))
        candidates = []
        for prompt in prompts:
            busy = local.get(prompt, set()) | self._remote_taken.get(prompt, set())
            free = [k for k in range(max(slots, self._remote_cursors.get(prompt, 0)))
                    if k not in busy and (prompt, k) not in self._running]
            if free:
                candidates.append((prompt, free[0]))
        if not candidates:
            return None
        choice = rng.choice(candidates)
        self._running.add(choice)
        return choice

    def run_leased(self, prompt: int, slot: int) -> None:
        """A slot the validator leased this hotkey: running here until ``end_draw_slot``."""
        self._running.add((prompt, slot))

    def end_draw_slot(self, prompt: int, slot: int, *, taken: bool) -> None:
        self._running.discard((prompt, slot))
        if taken:
            self._taken.add(prompt, slot, now=time.monotonic())


class _SubmitDeadline(Exception):
    """The next retry of a submission would land past its `submit_by`."""


def _submit(client, body: dict, counts: Counter, submit_by: float | None = None) -> dict:
    """Submit, retrying; with `submit_by`, a retry that would wait past it stops
    (`_SubmitDeadline`): the validator would refuse it anyway."""
    def sleep(seconds: float) -> None:
        if submit_by is not None and time.time() + seconds > submit_by:
            raise _SubmitDeadline()
        time.sleep(seconds)

    return _retry(lambda: client.submit(body), sleep=sleep, counts=counts,
                  max_consecutive_failures=5)


def drawn_stop(raw, turns, job, stop_ids) -> str:
    """A forced-draw eval episode is submitted however it ended (``corpus.eval_draw``): a last turn the cap cut,
    which verifiers labels ``agent_completed``, is labelled by what cut it."""
    if raw != "agent_completed" or not turns:
        return raw
    last = list(turns[-1].completion_ids)
    if last and last[-1] in stop_ids:
        return raw
    return "max_turns" if len(turns) == job.episode.max_turns else "context_length"


# How long a forced-draw miner with nothing to start waits before reading the open prompts again.
DRAW_SLOT_WAIT_SECONDS = 30.0


async def _mine_identity(*, job, identity: Identity, client, engine, runner, decode,
                         slots: asyncio.Semaphore, counts: Counter, stop: asyncio.Event,
                         precheck=None, open_prompts: OpenPrompts | None = None,
                         stop_ids: frozenset = frozenset()) -> None:
    tasks: set[asyncio.Task] = set()
    # Episodes that have a session (work under way), as against ones still waiting for their open.
    working: set[asyncio.Task] = set()
    if open_prompts is None:
        open_prompts = OpenPrompts(job, client)
    tag = identity.hotkey[:8]
    drawn = has_draw(job)
    rng = random.Random(secrets.randbits(64))
    # A draw job's light leases (``corpus.draw_leases``): on while the validator grants them.
    leasing = [drawn and identity.sign_lease is not None and callable(getattr(client, "lease", None))]
    asking = (leasing[0] and identity.ask_alpha_per_mtoken is not None
              and callable(getattr(client, "ask", None)))
    asked_at: list[float | None] = [None]

    def post_ask(force: bool = False) -> None:
        """This hotkey's ask on a job priced by auction, every ``ASK_REPOST_SECONDS`` (or now, ``force``)."""
        from reliquary.corpus.token_auction import ASK_REPOST_SECONDS
        from reliquary.miner.corpus_miner import ask_body

        now = time.monotonic()
        if not asking or (not force and asked_at[0] is not None and now - asked_at[0] < ASK_REPOST_SECONDS):
            return
        if not force and bids.priced:
            return                          # priced by contract: a bid once per window, never on a timer
        try:
            answer = client.ask(ask_body(job.job_id, identity.hotkey, identity.ask_alpha_per_mtoken,
                                         identity.sign_lease, identity.ask_capacity, dtype=job_dtype(job)))
        except Exception as exc:  # noqa: BLE001 - the next lease asks again
            logger.warning("%s: posting the ask failed (%r)", tag, exc)
            return
        asked_at[0] = now
        if answer is None:
            return
        bids.note(answer.get("detail"), bid=True)
        if not answer.get("accepted"):
            counts[f"ask_{answer.get('reason')}"] += 1
            if not (bids.priced and answer.get("reason") in CONTRACT_ASK_QUIET):
                logger.warning("%s: the validator refused this hotkey's ask: %s", tag, answer.get("reason"))

    bids = ContractBids(client=client, job=job, hotkey=identity.hotkey,
                        alpha_per_mtoken=identity.ask_alpha_per_mtoken, capacity=identity.ask_capacity,
                        sign_lease=identity.sign_lease if asking else None,
                        post_bid=lambda: post_ask(force=True), sleep=time.sleep, counts=counts)
    # How long to wait after the last "wait" outcome (a contract window's close may be later than the default).
    pause = [DRAW_SLOT_WAIT_SECONDS]

    def take_lease():
        """``((prompt, slot), lease_id)``, ``"wait"`` (none free now), ``"complete"``, or None (no leases here:
        slots from the open map)."""
        from reliquary.miner.corpus_miner import _LEASE_FALLBACK, lease_body

        bids.post_standing()
        post_ask()
        pause[0] = DRAW_SLOT_WAIT_SECONDS
        try:
            answer = _retry(lambda: client.lease(lease_body(job.job_id, identity.hotkey, identity.sign_lease,
                                                            job_dtype(job))),
                            sleep=time.sleep, counts=counts, max_consecutive_failures=5)
        except CorpusMinerHalted:
            raise
        except Exception as exc:  # noqa: BLE001 - the open map still works
            logger.warning("%s: lease request failed (%r); slots from the open map", tag, exc)
            return None
        reason = None if answer is None else str(answer.get("reason"))
        if answer is not None and answer.get("leased"):
            return (int(answer["prompt_index"]), int(answer["slot"])), str(answer["lease_id"])
        if reason == "job_complete":
            return "complete"
        if reason in _HALT:
            raise CorpusMinerHalted(f"the validator refused this hotkey: {reason}", counts=dict(counts))
        if answer is None or reason in _LEASE_FALLBACK:
            logger.info("%s: the validator leases no slot (%s); slots from the open map", tag, reason or "no route")
            leasing[0] = False
            return None
        counts[f"lease_{reason}"] += 1
        if reason == "exiting":
            logger.info("%s is leaving its contract on %s: no new lease", tag, job.job_id)
            bids.withdraw()
            return "exited"
        detail = answer.get("detail")
        if (reason == "not_contracted" and identity.leave_uncontracted
                and (detail or {}).get("phase") not in CONTRACT_WINDOW_PHASES):
            # Followed orders: no contract and no window here, so the follower may start another job.
            counts["left_uncontracted"] += 1
            logger.info("%s holds no contract on %s and no window is open: leaving it", tag, job.job_id)
            return "exited"
        if reason in ("bidding", "not_contracted"):
            # Priced by contract: a window open (bid once, wait for its close), or no contract held here.
            wait = bids.refusal_wait(reason, detail) if asking else None
            if wait is None and counts[f"lease_{reason}"] == 1:
                logger.warning("%s: this job is priced by contract: set --ask-alpha-per-mtoken to bid", tag)
            pause[0] = wait if wait is not None else NOT_CONTRACTED_WAIT_SECONDS
            return "wait"
        if reason == "no_ask":
            if asking:
                post_ask(force=True)
            elif counts["lease_no_ask"] == 1:
                logger.warning("%s: this job is priced by auction: set --ask-alpha-per-mtoken to get leases", tag)
        return "wait"

    def release_lease(lease_id: str) -> None:
        from reliquary.miner.corpus_miner import release_body

        try:
            client.release_lease(release_body(job.job_id, identity.hotkey, lease_id, identity.sign_lease))
        except Exception as exc:  # noqa: BLE001 - it expires anyway
            logger.info("%s: releasing lease %s failed (%r)", tag, lease_id[:8], exc)

    def halt() -> None:
        """The identity is done (job complete, retired, the hotkey refused): episodes still
        running would only submit into a refusal, so they are cancelled."""
        stop.set()
        current = asyncio.current_task()
        for task in tasks:
            if task is not current and not task.done():
                task.cancel()

    def stop_starting() -> None:
        """The validator stopped answering (a restart, an outage): nothing more starts and episodes still waiting
        for their session are cancelled, but the ones under way go on and submit, retrying until their deadline."""
        stop.set()
        current = asyncio.current_task()
        for task in tasks:
            if task is not current and not task.done() and task not in working:
                task.cancel()

    def stop_on(exc: BaseException) -> None:
        """Stop for ``exc``: a call the validator kept failing only stops the starts (``stop_starting``), any
        other stop cancels every running episode (``halt``)."""
        counts["halted"] += 1
        if isinstance(exc, CorpusMinerHalted) and exc.failed_call:
            logger.error("%s starts no more episodes, its running ones go on: %s", tag, exc)
            stop_starting()
        else:
            logger.error("%s stops: %s", tag, exc)
            halt()

    async def report(pending: list, prompt_index: int) -> None:
        """Report the signed sessions in `pending` (not submitted), each once."""
        while pending:
            release = pending.pop()
            try:
                await release()
            except Exception:
                logger.warning("reporting the sandbox session of episode %d failed",
                               prompt_index)

    async def bounded_report(pending: list, prompt_index: int) -> None:
        try:
            async with asyncio.timeout(REPORT_TIMEOUT_S):
                await report(pending, prompt_index)
        except TimeoutError:
            logger.warning("reporting the sandbox session of episode %d timed out", prompt_index)

    async def episode(cursor: int, prompt_index: int, sessions: list[str],
                      pending: list) -> str | None:
        deadline = getattr(runner, "deadline", None)
        limit = deadline(prompt_index) if deadline is not None else None
        this = asyncio.current_task()
        binding = EvalDrawBinding(job, prompt_index, cursor) if drawn else None

        def on_session(session_id: str) -> None:
            if binding is not None:
                # A forced-draw eval job: every generate session of the episode draws sample `cursor`'s stream,
                # bound before its first turn (the forced engine refuses an unbound one).
                engine._draws.bind(session_id, binding)
            sessions.append(session_id)
            working.add(this)
        try:
            async with asyncio.timeout(limit):
                result = await runner.run(prompt_index, on_session=on_session)
        except TimeoutError:
            counts["episode_timeout"] += 1
            logger.warning("episode %d of %s passed its %s s deadline", prompt_index, tag, limit)
            return
        except SessionRefused as refused:
            counts[f"session_refused:{refused.reason}"] += 1
            logger.warning("episode %d of %s: no sandbox session (%s)", prompt_index, tag,
                           refused.reason)
            if refused.reason in SESSION_STOP_STARTING:
                counts["halted"] += 1
                logger.error("%s starts no more episodes, its running ones go on: the validator does not "
                             "answer its sandbox opens (%s)", tag, refused.reason)
                stop_starting()
            elif refused.reason in SESSION_HALT:
                counts["halted"] += 1
                logger.error("%s stops: the validator refuses its sandbox sessions (%s)%s", tag,
                             refused.reason, SESSION_HALT_HINTS.get(refused.reason, ""))
                halt()
            return

        if result.release is not None:
            # Until it is submitted and accepted; `one` reports it if this episode crashes.
            pending.append(result.release)

        async def unsubmitted() -> None:
            """A signed session that will not be submitted is reported, so its
            reservation ends now rather than at its deadline."""
            await report(pending, prompt_index)

        if result.session_id:
            sessions.append(result.session_id)
        # Taken whatever the outcome, so a failed episode's log does not linger.
        session = engine.take_session(result.session_id) if result.session_id else None
        if not result.ok or session is None:
            counts["episode_failed"] += 1
            logger.warning("episode %d not submitted: %s", prompt_index,
                           result.error or "no session was logged")
            await unsubmitted()
            return
        if not session.linear:
            counts["not_linear"] += 1
            await unsubmitted()
            return
        try:
            # A suite runner's stop is its replay's (a cut included): relabelling is for verifiers' harnesses.
            relabel = drawn and not getattr(runner, "replays_stop", False)
            built = build_trajectory(session.turns, final_diff=result.final_diff,
                                     stop=drawn_stop(result.stop, session.turns, job, stop_ids)
                                     if relabel else result.stop, drawn=drawn,
                                     closed=scores_model_closes(job.episode))
            if result.transcript is not None:
                built = dataclasses.replace(built, transcript=result.transcript)
        except TrajectoryUnbuildable as exc:
            counts["unbuildable"] += 1
            logger.warning("episode %d not submitted: %s", prompt_index, exc)
            await unsubmitted()
            return
        # Before the forgery hook: the hook tests the validator, the check the honest run.
        if precheck is None:
            refusal = None
        elif getattr(precheck, "takes_prompt_index", False):
            refusal = await asyncio.to_thread(precheck, built, prompt_index)
        else:
            refusal = await asyncio.to_thread(precheck, built)
        # A runner that knows its own validator checks (a suite episode's replay).
        runner_precheck = getattr(runner, "precheck", None)
        if refusal is None and runner_precheck is not None:
            refusal = await asyncio.to_thread(runner_precheck, built, prompt_index)
        if refusal is not None:
            reason, detail = refusal
            counts["precheck_refused"] += 1
            counts[f"precheck_refused:{reason}"] += 1
            logger.warning("episode %d of %s not submitted, the validator would refuse it: %s %s",
                           prompt_index, tag, reason, detail)
            await unsubmitted()
            return
        if identity.transform is not None:
            built = identity.transform(built, prompt_index)
        body = build_trajectory_submission(
            job=job, hotkey=identity.hotkey, cursor=cursor, prompt_index=prompt_index,
            rendered_prompt=decode(list(built.prompt_ids)), trajectory=built, sign=identity.sign)
        if result.submit_by is not None and time.time() > result.submit_by:
            counts["submit_deadline_passed"] += 1
            logger.warning("episode %d of %s not submitted: past the validator's deadline",
                           prompt_index, tag)
            await unsubmitted()
            return
        try:
            answer = await asyncio.to_thread(_submit, client, body, counts, result.submit_by)
        except _SubmitDeadline:
            counts["submit_deadline_passed"] += 1
            logger.warning("episode %d of %s not submitted: its retries reached the validator's "
                           "deadline", prompt_index, tag)
            await unsubmitted()
            return
        except (CorpusJobRetired, CorpusMinerHalted) as exc:
            await unsubmitted()
            stop_on(exc)
            return
        reason = str(answer.get("reason"))
        if reason == "accepted":
            pending.clear()          # the validator ends an accepted session's reservation
            if result.submitted is not None:
                result.submitted()
        else:
            await unsubmitted()
        counts[reason] += 1
        # The reward SweEnv.finalize graded after the rollout; verifiers' own
        # "rollout done: reward=..." line is logged before that grading.
        logger.info("episode %d of %s: %s %s(reward %s)", prompt_index, tag, reason,
                    f"{answer['detail']} " if answer.get("detail") else "", result.reward)
        if reason == "job_complete" or reason in _HALT:
            halt()
        return reason

    async def one(cursor: int, prompt_index: int | None = None, lease_id: str | None = None) -> None:
        """One episode, isolated: whatever it raises is counted and logged
        here, and its generate sessions are dropped, never its siblings'.
        A forced-draw job names its prompt; ``cursor`` is then the draw slot (leased: ``lease_id``)."""
        if prompt_index is None:
            prompt_index = job_walk_index(job, identity.hotkey, cursor)
        sessions: list[str] = []
        pending: list = []
        reason = None
        try:
            reason = await episode(cursor, prompt_index, sessions, pending)
        except asyncio.CancelledError:
            counts["episode_cancelled"] += 1
            await bounded_report(pending, prompt_index)
            raise
        except Exception:
            counts["episode_crashed"] += 1
            logger.exception("episode %d of %s crashed", prompt_index, tag)
            await bounded_report(pending, prompt_index)
        finally:
            working.discard(asyncio.current_task())
            for session_id in dict.fromkeys(sessions):
                try:
                    engine.drop_session(session_id)
                except Exception:
                    logger.exception("dropping session %s failed", session_id)
            if drawn:
                open_prompts.end_draw_slot(prompt_index, cursor,
                                           taken=reason in ("accepted", REASON_DRAW_SLOT_TAKEN))
            if lease_id is not None and reason != "accepted":
                # Not taken by us: free it now for another miner, rather than at its expiry.
                await asyncio.to_thread(release_lease, lease_id)

    # `cursor` is this hotkey's walk position, and the validator of a free job
    # (every episode job) does not check it: positions whose prompt is full
    # are passed over, in the walk's own order. `started` counts episodes.
    try:
        cursor = started = 0
        while not stop.is_set() and (identity.episodes is None or started < identity.episodes):
            await slots.acquire()
            if stop.is_set():
                slots.release()
                break
            if not getattr(engine, "healthy", True):
                # Every turn would fail fast: starting episodes would only burn boxes.
                counts["engine_unhealthy"] += 1
                logger.error("the generate engine is unhealthy: %s stops", tag)
                stop.set()
                slots.release()
                break
            # After the wait for a slot, which can last a whole episode: the map
            # this start is decided on is at most OPEN_MAX_AGE_SECONDS old.
            try:
                await open_prompts.refresh(counts)
            except CorpusJobRetired as exc:
                counts["halted"] += 1
                logger.error("%s stops: %s", tag, exc)
                halt()
                slots.release()
                break
            if open_prompts.exhausted:
                # Running episodes finish and submit; each learns `job_complete` itself.
                counts["no_open_prompt"] += 1
                logger.info("no prompt of %s has a slot left: %s starts no more episodes",
                            job.job_id, tag)
                stop.set()
                slots.release()
                break
            if drawn:
                lease_id = None
                choice = None
                if leasing[0]:
                    try:
                        outcome = await asyncio.to_thread(take_lease)
                    except (CorpusJobRetired, CorpusMinerHalted) as exc:
                        stop_on(exc)
                        slots.release()
                        break
                    if outcome in ("complete", "exited"):
                        if outcome == "complete":
                            counts["job_complete"] += 1
                        stop.set()
                        slots.release()
                        break
                    if outcome == "wait":
                        slots.release()
                        await asyncio.sleep(pause[0])
                        continue
                    if outcome is not None:
                        (prompt, slot), lease_id = outcome
                        open_prompts.run_leased(prompt, slot)
                        choice = (prompt, slot)
                if choice is None:
                    choice = open_prompts.take_draw_slot(job, rng)
                if choice is None:
                    # Every open prompt's free slots are running here: wait for one to end.
                    counts["no_free_draw_slot"] += 1
                    slots.release()
                    if not tasks or all(t.done() for t in tasks):
                        await asyncio.sleep(DRAW_SLOT_WAIT_SECONDS)
                    else:
                        await asyncio.wait([t for t in tasks if not t.done()],
                                           return_when=asyncio.FIRST_COMPLETED)
                    continue
                prompt, slot = choice
                task = asyncio.create_task(one(slot, prompt, lease_id))
                task.add_done_callback(lambda _t: slots.release())
                tasks.add(task)
                started += 1
                continue
            for _ in range(_OPEN_SCAN):
                if open_prompts.is_open(job_walk_index(job, identity.hotkey, cursor)):
                    break
                cursor += 1
                counts["skipped_full"] += 1
            else:
                # A long run of full prompts: let the loop breathe, then go on.
                slots.release()
                await asyncio.sleep(0)
                continue
            task = asyncio.create_task(one(cursor))
            task.add_done_callback(lambda _t: slots.release())
            tasks.add(task)
            cursor += 1
            started += 1
        # return_exceptions: a cancelled or crashed episode never cancels its siblings.
        await asyncio.gather(*tasks, return_exceptions=True)
    except asyncio.CancelledError:
        # The miner is stopping (SIGTERM, `until_terminated`): its running episodes are cancelled here, so each
        # releases its lease and reports its sandbox sessions (`one`) before the engine and runners go away.
        stop.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def mine_agentic(*, job, identities, client, engine, runners, decode,
                       concurrency: int, precheck=None,
                       runner_for: Callable[[Identity], object] | None = None,
                       stop_ids=()) -> dict[str, Counter]:
    """Every identity mines until its episode count or the job's end; at most
    ``concurrency`` episodes run at once across them. ``precheck`` (see
    ``trajectory_precheck``) drops what the validator would refuse, unsigned.
    ``runner_for`` (signed-sandbox jobs) gives each identity its own runner, in
    place of ``runners`` keyed by harness environment."""
    slots = asyncio.Semaphore(concurrency)
    open_prompts = OpenPrompts(job, client)
    counts = {identity.hotkey: Counter() for identity in identities}
    stops = {identity.hotkey: asyncio.Event() for identity in identities}
    outcomes = await asyncio.gather(*(
        _mine_identity(job=job, identity=identity, client=client, engine=engine,
                       runner=(runner_for(identity) if runner_for is not None
                               else runners[harness_key(identity.harness_env)]),
                       decode=decode,
                       slots=slots, counts=counts[identity.hotkey], stop=stops[identity.hotkey],
                       precheck=precheck, open_prompts=open_prompts,
                       stop_ids=frozenset(int(t) for t in stop_ids))
        for identity in identities), return_exceptions=True)
    for identity, outcome in zip(identities, outcomes):
        if isinstance(outcome, BaseException):
            counts[identity.hotkey]["identity_crashed"] += 1
            logger.error("mining for %s stopped: %r", identity.hotkey[:8], outcome)
    return counts


# The exit code of an agentic miner stopped by SIGTERM (the order follower's stop): 128 + SIGTERM.
STOPPED_EXIT_CODE = 143


async def until_terminated(coroutine):
    """Run ``coroutine`` (``run_agentic_miner``) until it returns, or until SIGTERM: then it is cancelled, which
    starts nothing more, cancels the running episodes (each releases its lease and reports its sessions) and stops
    the engine. Returns its result, or None when SIGTERM stopped it."""
    import signal

    task = asyncio.ensure_future(coroutine)
    loop = asyncio.get_running_loop()
    stopping: list[bool] = []

    def on_terminate() -> None:
        if not stopping:
            stopping.append(True)
            logger.warning("SIGTERM: stopping; running episodes are cancelled, their leases released")
            task.cancel()

    try:
        loop.add_signal_handler(signal.SIGTERM, on_terminate)
        installed = True
    except (NotImplementedError, RuntimeError, ValueError):   # not the main thread, or no signals here
        installed = False
    try:
        return await task
    except asyncio.CancelledError:
        if stopping:
            return None
        raise
    finally:
        if installed:
            loop.remove_signal_handler(signal.SIGTERM)


async def serve_loopback(app, port: int):
    """Start ``app`` on 127.0.0.1 only (the generate endpoint has no auth);
    returns the uvicorn server and its serving task once it accepts requests."""
    import uvicorn

    class _Server(uvicorn.Server):
        # uvicorn takes SIGINT/SIGTERM for itself while it serves: the endpoint would stop and the miner hosting
        # it would go on. The miner's own handling (the default: the process ends) is kept.
        @contextlib.contextmanager
        def capture_signals(self):
            yield

        def install_signal_handlers(self) -> None:      # uvicorn < 0.29
            pass

    server = _Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    serving = asyncio.create_task(server.serve())
    while not server.started:
        if serving.done():
            serving.result()  # raises the reason it never started
            raise RuntimeError(f"the generate endpoint did not start on 127.0.0.1:{port}")
        await asyncio.sleep(0.1)
    return server, serving


def declared_want(max_live_per_job: int, concurrency: int, identities: int) -> int:
    """A signed job's declared want per hotkey (``SignedSweEpisodeRunner.want``): its share of the episodes this
    process runs at once (``concurrency``, shared by its identities), within ``max_live_per_job``."""
    return max(1, min(int(max_live_per_job), -(-int(concurrency) // max(1, int(identities)))))


def refuse_engine_dtype(job, core) -> None:
    """Halt before any lease when the engine core does not compute in the job's dtype
    (``corpus_miner.engine_dtype_refusal``)."""
    from reliquary.miner.corpus_miner import engine_dtype_refusal

    refusal = engine_dtype_refusal(job, getattr(core, "dtype", None))
    if refusal is not None:
        logger.error("%s", refusal)
        raise CorpusMinerHalted(refusal, counts={"engine_dtype_mismatch": 1})


async def run_agentic_miner(*, job, checkpoint_dir: str, proof, tokenizer, identities, client,
                            concurrency: int = 8, port: int = 8011,
                            gpu_memory_utilization: float | None = None,
                            max_num_seqs: int = 16, sessions=None,
                            max_live_per_job: int = 64, source=None) -> dict[str, Counter]:
    """The whole miner in one process: engine thread, loopback endpoint, episodes.
    A signed-sandbox job needs ``sessions`` (the validator's session client,
    ``signed_episode.HttpSandboxSessions``) and each identity's ``sign_binding``.
    ``source`` is the job's one source (``suite_support``'s, or the signed job's),
    built here when not given: every runner and check of the process shares it."""
    import contextlib

    from reliquary.corpus.job import is_signed_sandbox
    from reliquary.miner import agentic_episode
    from reliquary.miner.suite_episode import is_suite_episode

    if is_suite_episode(job.episode):
        return await run_suite_miner(
            job=job, checkpoint_dir=checkpoint_dir, proof=proof, tokenizer=tokenizer,
            identities=identities, client=client, concurrency=concurrency,
            gpu_memory_utilization=gpu_memory_utilization, max_num_seqs=max_num_seqs,
            source=source)

    signed = is_signed_sandbox(job)
    if signed:
        if sessions is None:
            raise RuntimeError("a signed-sandbox job needs the validator's session client")
        if any(identity.sign_binding is None for identity in identities):
            raise RuntimeError("a signed-sandbox job needs each identity's sign_binding")
    else:
        refusal = agentic_episode.network_notice_refusal()
        if refusal:
            raise RuntimeError(f"refusing to mine: {refusal}")
    from reliquary.environment.agentic_swe import job_turn_renderer, load_turn_renderer
    from reliquary.miner.agentic_episode import SweEpisodeRunner
    from reliquary.miner.corpus_generate_server import (
        GenerateEngine, VllmTurnCore, build_generate_app,
    )

    renderer = (job_turn_renderer(job, checkpoint_dir) if signed
                else load_turn_renderer(checkpoint_dir, tools=("bash", "edit")))
    stop_ids = sorted(renderer.stop_ids)
    drawn = has_draw(job)
    # A forced-draw eval job: every turn draws its sample's stream over an fp32 LM head (``corpus.eval_draw``).
    # Its turns carry no proof either: the draw is their check (nothing captured, preemption allowed).
    core = VllmTurnCore(checkpoint_dir, sampling=job.sampling, proof=None if drawn else proof,
                        stop_token_ids=stop_ids,
                        max_total_tokens=job.episode.max_total_tokens, max_num_seqs=max_num_seqs,
                        gpu_memory_utilization=gpu_memory_utilization,
                        dtype=job_dtype(job), **({"forced": True, "lm_head_fp32": True} if drawn else {}))
    refuse_engine_dtype(job, core)
    engine = GenerateEngine(core, max_total_tokens=job.episode.max_total_tokens,
                            max_tokens_per_turn=job.episode.max_tokens_per_turn,
                            **({"draws": ForcedDraws()} if drawn else {}))
    engine.start()
    server = serving = None
    try:
        server, serving = await serve_loopback(
            build_generate_app(engine, model_name=job.checkpoint_repo), port)
        async with contextlib.AsyncExitStack() as stack:
            if signed:
                from reliquary.environment.agentic_swe import job_signed_source
                from reliquary.miner.signed_episode import (
                    SignedSweEpisodeRunner, signed_trajectory_precheck,
                )

                if source is None:
                    source = job_signed_source(job)
                per_identity = {}
                want = declared_want(max_live_per_job, concurrency, len(identities))
                for identity in identities:
                    per_identity[identity.hotkey] = await stack.enter_async_context(
                        SignedSweEpisodeRunner(
                            job=job, hotkey=identity.hotkey, sign_binding=identity.sign_binding,
                            sessions=sessions, model_name=job.checkpoint_repo,
                            renderer_model_dir=checkpoint_dir,
                            generate_url=f"http://127.0.0.1:{port}", sampling=job.sampling,
                            harness_env=identity.harness_env, max_live=max_live_per_job,
                            source=source, want=want))
                return await mine_agentic(
                    job=job, identities=identities, client=client, engine=engine, runners={},
                    runner_for=lambda identity: per_identity[identity.hotkey],
                    decode=lambda ids: tokenizer.decode(ids, skip_special_tokens=False,
                                                        clean_up_tokenization_spaces=False),
                    concurrency=concurrency,
                    precheck=signed_trajectory_precheck(
                        renderer, max_turns=job.episode.max_turns, job=job, tokenizer=tokenizer,
                        source=source, chunk_tokens=proof.chunk_tokens),
                    stop_ids=stop_ids)
            runners = {}
            for identity in identities:
                key = harness_key(identity.harness_env)
                if key not in runners:
                    runners[key] = await stack.enter_async_context(SweEpisodeRunner(
                        episode=job.episode, model_name=job.checkpoint_repo,
                        renderer_model_dir=checkpoint_dir, generate_url=f"http://127.0.0.1:{port}",
                        sampling=job.sampling, harness_env=identity.harness_env))
            return await mine_agentic(
                job=job, identities=identities, client=client, engine=engine, runners=runners,
                decode=lambda ids: tokenizer.decode(ids, skip_special_tokens=False,
                                                    clean_up_tokenization_spaces=False),
                concurrency=concurrency,
                precheck=trajectory_precheck(renderer, max_turns=job.episode.max_turns))
    finally:
        if server is not None:
            server.should_exit = True
            await serving
        engine.stop()


async def run_suite_miner(*, job, checkpoint_dir: str, proof, tokenizer, identities, client,
                          concurrency: int = 8, gpu_memory_utilization: float | None = None,
                          max_num_seqs: int = 16, source=None) -> dict[str, Counter]:
    """A suite episode job: the engine thread and episodes in one process. No
    endpoint: the runner's policy calls the engine directly, and nothing but
    the pinned environment wheel runs between turns. A forced-draw job (an
    order) draws every turn as ``run_agentic_miner`` does: a forced core over
    an fp32 LM head, no proof, each episode's session bound to its draw slot
    (``mine_agentic``)."""
    from reliquary.corpus.suite_episode import TokenizerCodec
    from reliquary.miner.corpus_generate_server import GenerateEngine, VllmTurnCore
    from reliquary.miner.suite_episode import SuiteEpisodeRunner, suite_stop_ids

    # Coded as the validator's intake, replay and export code.
    codec = TokenizerCodec(tokenizer)
    encode, decode = codec.encode, codec.decode
    stop_ids = suite_stop_ids(encode)
    drawn = has_draw(job)
    core = VllmTurnCore(checkpoint_dir, sampling=job.sampling, proof=None if drawn else proof,
                        stop_token_ids=stop_ids,
                        max_total_tokens=job.episode.max_total_tokens, max_num_seqs=max_num_seqs,
                        gpu_memory_utilization=gpu_memory_utilization,
                        dtype=job_dtype(job), **({"forced": True, "lm_head_fp32": True} if drawn else {}))
    refuse_engine_dtype(job, core)
    engine = GenerateEngine(core, max_total_tokens=job.episode.max_total_tokens,
                            max_tokens_per_turn=job.episode.max_tokens_per_turn,
                            **({"draws": ForcedDraws()} if drawn else {}))
    engine.start()
    try:
        runner = SuiteEpisodeRunner(job=job, engine=engine, encode=encode, decode=decode,
                                    chunk_tokens=proof.chunk_tokens, source=source)
        return await mine_agentic(
            job=job, identities=identities, client=client, engine=engine,
            runners={harness_key(identity.harness_env): runner for identity in identities},
            decode=decode, concurrency=concurrency, stop_ids=stop_ids)
    finally:
        engine.stop()


__all__ = ["Identity", "OpenPrompts", "declared_want", "build_trajectory_submission", "harness_key", "mine_agentic",
           "run_agentic_miner", "run_suite_miner", "serve_loopback", "trajectory_precheck"]
