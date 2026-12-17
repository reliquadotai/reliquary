"""Judge every accepted submission: audit it with the job's model, wait out its
hold, or pass it unaudited, and record a verdict.

With `audit_q = 1` (the default) every record is audited on arrival, as in V0.
A submission is paid only once a passing verdict exists for it. A
validator-side error writes no verdict, so the submission stays pending instead
of being charged to a miner for our fault.
"""

from __future__ import annotations

import asyncio
import bisect
import contextlib
from collections import Counter, deque
from dataclasses import replace
import heapq
import logging
import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence

import torch


from reliquary.shared.async_tasks import gather_owned

from reliquary.corpus.audit_policy import (
    PASS_IDS,
    AuditParams,
    MinerState,
    after_confirmed_failure,
    after_operator_failure,
    after_pass,
    decision,
    drawn,
    effective_state,
    forfeits,
)
from reliquary.corpus.encoding import prompt_token_ids
from reliquary.protocol.profiles import ProofProfile
from reliquary.infrastructure.corpus_record_store import RECORD_SCHEMA_V2
from reliquary.validator.corpus_audit import check_spans, outcome_from_scores, score_sequences, trajectory_outcome
from reliquary.validator.corpus_text import REASON_TOKEN_OUT_OF_VOCAB

logger = logging.getLogger(__name__)

VERDICT_SCHEMA = "reliquary/corpus-verdict/v1"
# A pass withdrawn after the executor that scored it was quarantined.
VOIDED_SCHEMA = "reliquary/corpus-voided/v1"

RESCAN_SECONDS = 60.0
# The minute rescan requeues pending records the auditor already knows; the
# store is listed only this often (100k keys took 100-300 s on 2026-09-28).
FULL_RESCAN_SECONDS = 1800.0
MAX_CONSECUTIVE_VALIDATOR_ERRORS = 5
# Padded size (rows x longest sequence) a sub-batch's forward pass may reach.
# What fits depends on the card and checkpoint (131,072 overran an H100 beside
# Qwen3.8-27B), so the operator may lower it.
AUDIT_BATCH_TOKENS = int(os.environ.get("RELIQUARY_CORPUS_AUDIT_BATCH_TOKENS", "131072"))
# Store reads in flight at once when many records must be read before judging. At 16 a 9B order's pass read
# ~9 records/s on 2026-11-19, its arrival rate: each pass spent ~17 min reading and the audit card idled.
READ_CONCURRENCY = 64
# Records read at once only for their shortest completion (`_learn_shortest`), then dropped.
SHORTEST_READ_SLICE = 64
# Verdict writes in flight at once. One at a time, each create-only PUT took
# ~1.5 s on 2026-10-02 and capped a job near 2,400 verdicts an hour.
WRITE_CONCURRENCY = 32
# drand rounds fetched at once when a pass needs many (one per sampled record).
DRAND_CONCURRENCY = 32
# The background prefetch of the pending records' rounds: rounds per batch,
# in flight at once (below the pass's, which shares the beacon threads), and
# how long it rests once every pending round is cached.
PREFETCH_ROUNDS = 512
PREFETCH_CONCURRENCY = 16
PREFETCH_IDLE_SECONDS = 5.0
# Records read at once when a restart seeds the hold window's arrivals.
SEED_SLICE_IDS = 2048
# Metadata (tail) reads in flight at once while seeding: a few KB each.
SEED_META_CONCURRENCY = 64
# `stake_at_receipt`: forfeitable receipts kept past the hold for records still pending behind a backlog.
STAKE_KEEP_SECONDS = 6 * 3600.0
# Decisions at q weighing in `expected_audits` before the job's own count.
EXPECTED_AUDIT_PRIOR_DECISIONS = 50


def _settlement_period(t: float) -> int:
    """The settlement period a receipt belongs to (``corpus_periods``'s clock)."""
    from reliquary.validator.corpus_periods import PERIOD_EPOCH, PERIOD_SECONDS

    return int((t - PERIOD_EPOCH) // PERIOD_SECONDS)
# `run()` judges at most this many due ids per pass, the earliest due first.
RUN_BATCH_IDS = int(os.environ.get("RELIQUARY_CORPUS_RUN_BATCH_IDS", "512"))
# Records one pass audits at most (its own and its siblings'), and their
# tokens: one GPU call, then the pass's verdicts are written. What is over is
# judged in the next passes. Unbounded, the first pass after a 110k restart
# backlog audited every drawn sibling in one call and wrote nothing for an
# hour (2026-10-02 20:05).
PASS_AUDIT_ROWS = int(os.environ.get("RELIQUARY_CORPUS_PASS_AUDIT_ROWS", "512"))
PASS_AUDIT_TOKENS = int(os.environ.get("RELIQUARY_CORPUS_PASS_AUDIT_TOKENS", "2000000"))
# Trajectory rows sent to the GPU process per request (a longer one goes
# alone): a pass of tens of 60k-token trajectories is many short requests, so
# the other judges' requests interleave in the GPU process's FIFO instead of
# waiting minutes behind one, and each fits its queue (never refused 503 for
# its size alone). Single-turn rows still cross in one request.
EPISODE_GPU_REQUEST_TOKENS = 65_536
# Siblings one pass decides for its payable records (each may need a drand
# round): the oldest payable records first, the rest wait for the next passes.
# Unbounded, the first pass after a 130k restart decided thousands of siblings
# over ~1.5k rounds and never finished (2026-10-02 23:02).
PASS_SIBLINGS = int(os.environ.get("RELIQUARY_CORPUS_PASS_SIBLINGS", "2048"))
# How soon a record whose draw round is not out yet is judged again: one
# quicknet period. Every arrival of those seconds then shares one pass.
UNDECIDABLE_RETRY_SECONDS = 3.0
# Past the instant a hotkey's last 1/q arrivals leave the hold window, so a
# waiting record is judged again once the slow-hotkey rule may audit it.
WINDOW_EPSILON_SECONDS = 1e-3
# Propagation slack after the draw round's publication before it is fetched:
# asking too early reads as "no beacon", which audits (safe, but wastes the sampling).
BEACON_GRACE_SECONDS = 2.0
# Verdicts a failure reconcile reads at once: read one by one, 10k verdicts took ~10 minutes (2026-11-11).
RECONCILE_READS = 16
# Ids a failure reconcile or a slot reopen schedules at once, each slice read whole before the next: a start's
# reconcile or a large forfeit never holds a task, or a record, per failure (read all at once, a 7,000-record
# forfeit of ~3,200-token records would hold ~0.85 GiB of decoded records: measured in a synthetic benchmark
# (fake store, synthetic records), 2026-11-25).
RECONCILE_SLICE_IDS = 2048
# A quarantine re-audit (`reaudit_executor`; at each judge start, `EvalAuditor.restore_scored` re-audits every pass an
# executor still quarantined scored) reads and audits those passes in slices, filled as they are read
# (`_reaudit_in_slices`), each dropped once audited: a slice holds at most REAUDIT_SLICE_RECORDS records and
# REAUDIT_SLICE_TOKENS audit tokens (`_audit_tokens`: what its audit's items hold; a longer record alone), and
# REAUDIT_SLICES_IN_FLIGHT slices are read and audited at once. The bound is records and tokens, never bytes:
# 2,000 records of ~3,200 tokens held 433 MiB read all at once, 111 MiB with these bounds; 256 records of 60,000
# tokens held 519 MiB in slices of 128 records alone, 130 MiB with these (synthetic benchmark: fake store and remote,
# synthetic records, 2026-11-25).
# On the order judge each slice is one PairedAuditDispatcher.score request (`EvalAuditor._forward` ignores `local`):
# its leases (MAX_LEASE_ITEMS = 64 items, MAX_LEASE_TOKENS each; two by records or tokens for a full slice) join the
# tail of the model's FIFO, shared with every judging pass. A toy FIFO model (not production data; 0.2 s an item of
# ~3,200 tokens) gives for 2,000 passes 0.9 min with 8 idle executors (as with every pass in one request; 3.4 min one
# slice at a time) and 9.6 min with 4 executors at 70 % background load and a 50-lease backlog (4.5; 13.2). Under
# load the pool's spare capacity bounds a re-audit that does not queue all its leases at once: 7,000 passes with 2
# such executors took 46.8 min (17.1 in one request, holding every record; 41.0 with 8 slices in flight, at twice
# the memory). Past RESTORE_WAIT_SECONDS (`order_judge_process`, 45 min) the first settlement runs without the
# restore: a pass settled before its void stays paid, as before, likelier under load.
REAUDIT_SLICE_RECORDS = 128
REAUDIT_SLICE_TOKENS = 524_288
REAUDIT_SLICES_IN_FLIGHT = 4
# How long after its receipt a sampled record's draw round is out (the round after receipt's next, two drand
# periods, plus BEACON_GRACE_SECONDS) and the undecidable retry has come back to it (`audit_backlog`).
DRAW_WAIT_SECONDS = 12.0
# Audit ahead: a drawn record is sent to the executor as soon as its draw is known, so a judge pass finds its
# outcome ready instead of waiting on the card (2026-11-12: cards idle 63-83 % behind serial passes). At most
# AHEAD_BATCHES leases of up to AHEAD_ROWS records in flight, and AHEAD_KEEP outcomes waiting for their pass.
AHEAD_ROWS = int(os.environ.get("RELIQUARY_CORPUS_AHEAD_ROWS", "32"))
AHEAD_BATCHES = int(os.environ.get("RELIQUARY_CORPUS_AHEAD_BATCHES", "2"))
AHEAD_KEEP = int(os.environ.get("RELIQUARY_CORPUS_AHEAD_KEEP", "1024"))
AHEAD_IDLE_SECONDS = 1.0
# Eager intake: each arriving record's metadata (a tail read) is read at once, not when a pass reaches it. The audit
# ahead only sees read records: read 512 per pass, a 7.8k burst was half unread when its generation ended and the card
# idled 23 % while 4-6k records queued (2026-12-15, order c112ae90). Off: "0".
EAGER_INTAKE = os.environ.get("RELIQUARY_CORPUS_EAGER_INTAKE", "1") != "0"
# Close release: once the front says the job takes no more records (`note_closed`), a record waiting out its hold is
# paid as soon as every record of its operator in the job is decided, its drawn ones audited in the same pass: no
# sibling can arrive any more, so the rest of the hold protects nothing. Orders waited 17-25 min after their last
# record for the hold (600 s) and accept slack (420 s) alone (2026-12-15/16). Off: "0".
CLOSE_RELEASE = os.environ.get("RELIQUARY_CORPUS_CLOSE_RELEASE", "1") != "0"
# A close said less than this after a failure, or after the ledger write reopening its slot, is not trusted: the
# front may have read its ledger before it learned of that write (one sync, 2 s).
CLOSE_AFTER_FAILURE_SECONDS = 30.0
# How long a round that just failed to fetch is left unfetched before the next
# attempt: every sampled submission whose draw lands on a bad round would
# otherwise refetch it once per judging pass.
NEGATIVE_BEACON_CACHE_SECONDS = 30.0
# The same for a round older than OLD_ROUND_ROUNDS: relays that fail on an old
# round (2026-10-02: "All relays/paths failed" for rounds of a 15 h backlog)
# keep failing, and every pass that races it again waits out the whole race.
OLD_ROUND_NEGATIVE_CACHE_SECONDS = 1800.0
OLD_ROUND_ROUNDS = 200
# The route stamps received_at before its record write, which it tries
# RECORD_WRITE_ATTEMPTS (3) times, each up to 3 botocore attempts of 15 s
# connect + 30 s read: 405 s. An unaudited pass waits this long past the hold,
# so every sibling received inside that hold is visible before it is paid.
ACCEPT_SLACK_SECONDS = 420.0
# How long a pending id whose arrival cannot be read holds a period-settled
# task's periods open: two periods.
UNKNOWN_ARRIVAL_GIVE_UP_SECONDS = 2 * 4320.0
# How much of the accept slack is margin over the route's record-write bound
# (420 - 405): a sibling received inside a record's hold was handed over by
# its receipt + hold + (slack - this margin).
FEED_MARGIN_SECONDS = 15.0
_HEX64 = re.compile(r"[0-9a-f]{64}")
_WORST_ZERO = {"worst_exp": 0, "worst_mant_mean": 0.0, "worst_mant_median": 0.0}
_BANNED_VOID = {"passed": False, "audited": False, "reason": "banned"}
# Unpaid work of a hotkey received up to one of its confirmed failures (`forfeits`).
_FORFEITED = {"passed": False, "audited": False, "reason": "forfeited"}
# A re-audit's void document: these fields, then its failure's outcome (`reaudit_executor`).
_VOID_ONLY = ("schema", "submission_id", "hotkey", "executor_id", "voided_at")


# A hotkey refused at least this often, this unlikely at the rate of the job's other hotkeys, is charged.
FREQUENT_REFUSALS_MIN = 3
FREQUENT_REFUSALS_P = 1e-4


def frequent_refusals(refused: int, audited: int, others_refused: int, others_audited: int) -> bool:
    """Whether ``refused`` of ``audited`` is far above the others' rate: P(X >= refused) under Binomial(audited,
    p) below FREQUENT_REFUSALS_P, p the others' rate with one refusal and one pass added (no evidence yet: 1/2, so
    nothing is charged before the others have been audited). More refusals than audits is no count the auditor
    keeps (each audit counts at most one refusal, `CorpusAuditor._count_draw`): nothing is charged on it, where the
    binomial tail, empty, would charge whatever the others' rate."""
    if refused < FREQUENT_REFUSALS_MIN or audited <= 0 or refused > audited:
        return False
    p = (others_refused + 1) / (others_audited + 2)
    if p >= 1.0:
        return False
    log_p, log_q = math.log(p), math.log1p(-p)
    tail = 0.0
    for x in range(refused, audited + 1):
        term = math.exp(math.lgamma(audited + 1) - math.lgamma(x + 1) - math.lgamma(audited - x + 1)
                        + x * log_p + (audited - x) * log_q)
        tail += term
        if term < 1e-300:
            break
    return tail < FREQUENT_REFUSALS_P


class CorpusAuditorHalted(Exception):
    """Too many audits in a row failed on our side: this validator cannot audit."""


class CorpusAuditor:
    def __init__(self, *, job_id: str, records, model, tokenizer, proof: ProofProfile,
                 rescan_every_seconds: float = RESCAN_SECONDS,
                 max_validator_errors: int = MAX_CONSECUTIVE_VALIDATOR_ERRORS,
                 params: AuditParams = AuditParams(), miner_states=None,
                 beacon: Callable[[int], str | None] | None = None,
                 round_at: Callable[[float], int] | None = None,
                 clock: Callable[[], float] = time.time,
                 accept_slack_seconds: float = ACCEPT_SLACK_SECONDS,
                 gpu_lock: asyncio.Lock | None = None,
                 on_verdict: Callable[[str, dict], None] | None = None,
                 remote=None,
                 on_voided: Callable[[str, dict], None] | None = None,
                 threads=None,
                 scorer: Callable | None = None,
                 vocab_size: int | None = None,
                 arrivals_covered: Callable[[], float | None] | None = None,
                 prefetch_rounds: bool = True, draw_job=None, slot_store=None,
                 operator_of: Callable[[str], str | None] | None = None, standing=None) -> None:
        # A contract or base order's `Standing` (``corpus.miner_standing``): each audited verdict feeds its operator's
        # clean tokens, the trust its next leases' audit share (``lease_q``) is drawn from. None: not fed.
        self._standing = standing
        # A hotkey's chain operator (its registration's coldkey), None when unknown: the stake, the guards that
        # keep it unpaid, and a failure's forfeit then span the operator's every hotkey (`_operator`).
        self._operator_of = operator_of
        # Each hotkey's operator as this process first resolved it, and each operator's hotkeys seen.
        self._operators: dict[str, str] = {}
        self._members: dict[str, set[str]] = {}
        # Why each record this process audited was audited (`_audit_reason`), counted once its verdict lands,
        # and the reason of each record decided "audit" and not judged yet.
        self.audit_reasons: Counter = Counter()
        self._audit_reason_of: dict[str, str] = {}
        # The pending records this process found at its start (`_start`) until judged: a restart's backlog, not
        # the leases' (`audit_backlog`).
        self._restart_backlog: set[str] = set()
        # Fetch, in the background, every drand round the pending records need.
        self._prefetch = prefetch_rounds
        self._job_id = job_id
        # Each hotkey's standing as its last pass read it (``_ahead_candidates``).
        self._state_cache: dict[str, MinerState] = {}
        # A forced-draw job (``corpus.eval_draw``): its samples carry no proof; each is judged against its draw
        # alone, from the diagnostics whichever forward scores it computes (``corpus.draw_audit``).
        self._draw_job = draw_job
        # The job's ledger store: a failed sample of a forced-draw job reopens its prompt's slot there, so the next
        # draw slot replaces it (else the prompt stays full without the sample and the job never completes).
        self._slot_store = slot_store if draw_job is not None else None
        # In a judge process: ``await scorer(rows)`` scores (tokens,
        # prompt_len, proofs) rows on the GPU process, as ``score_sequences``
        # would here, and ``vocab_size`` stands for the model's embeddings.
        self._scorer = scorer
        self._vocab_size = vocab_size
        # In a judge process: the instant up to which every arrival the front
        # accepted has been enqueued here (None: not known yet). A record is
        # passed unaudited only once it covers all the siblings that could
        # catch it (`_covers`); otherwise it waits.
        self._arrivals_covered = arrivals_covered
        # A `JudgeThreads`: drand races, forwards and record preparation run
        # on these, never on the loop's default executor the route needs.
        self._threads = threads
        # A `RemoteAuditDispatcher`: used while an executor is connected.
        self._remote = remote
        # Per executor, the passes written from its scores: re-audited here if
        # it is ever quarantined.
        self._remote_scored: dict[str, list[str]] = {}
        if remote is not None and callable(getattr(remote, "subscribe", None)):
            remote.subscribe(self.reaudit_executor)
        # Told of every verdict that stands, for the job's in-memory status.
        self._on_verdict = on_verdict
        # Told of every pass voided after its executor's quarantine.
        self._on_voided = on_voided
        # Shared by every job's auditor on one loaded model: one forward pass
        # at a time, and asyncio.Lock wakes waiters FIFO so no job starves.
        self._gpu_lock = gpu_lock if gpu_lock is not None else contextlib.nullcontext()
        self._records = records
        self._model = model
        self._tokenizer = tokenizer
        self._proof = proof
        # Scheduled or in flight: a rescan must not audit the same id twice at once.
        self._queued: set[str] = set()
        # Each scheduled id's next judging time, and a heap of (time, received,
        # id) over them: a pass takes only what is due, earliest (then oldest)
        # first, so a record waiting out its hold is not re-judged every minute.
        # A heap entry whose time is not `_due[id]` is stale and skipped.
        self._due: dict[str, float] = {}
        # A job priced by auction: each record's lease terms (``lease_price``, ``lease_debit``), copied to its verdict,
        # with its ``prompt_token_count`` when the record holds one.
        self._lease_terms: dict[str, dict[str, float]] = {}
        # A job priced by contract: each record's lease audit share (``lease_q``), frozen when its lease was taken.
        self._lease_q: dict[str, float] = {}
        self._heap: list[tuple[float, float, str]] = []
        self._wake: asyncio.Event | None = None
        # Set by a pass for the ids it leaves pending: when to judge them again.
        self._next_due: dict[str, float] = {}
        # Write errors of the current judge_many, raised after its backward audit.
        self._deferred: list[BaseException] = []
        # Forced-draw audits per hotkey [audited, refused], the job's totals, the ids counted and those counted as
        # refusals (`_count_draw`); the outcome each id a re-audit refused came back with (`_recount_refusal`).
        self._draw_counts: dict[str, list[int]] = {}
        self._draw_totals = [0, 0]
        self._draw_counted: set[str] = set()
        self._draw_refused: set[str] = set()
        self._draw_recounted: dict[str, dict] = {}
        # Set while a judge's restart counts the audits written before it (`EvalAuditor.restore_scored`): the
        # counts are partial, so no refusal is charged for frequent refusals on them (`_charged_if_frequent`).
        self._draw_restoring = False
        # Passes this process wrote, per hotkey (received_at, id), and whether the job's earlier ones
        # were read once: a forfeit then never lists the job again (`_void_forfeited`).
        self._paid: dict[str, list[tuple[float, str]]] = {}
        self._paid_loaded = False
        self._voided_ids: set[str] | None = None
        # Pending ids whose draw is known and undrawn: as a sibling they can
        # neither be audited nor be undecidable, so a pass need not decide them.
        self._undrawn: set[str] = set()
        # Draws read from cached randomness for the backlog count (``_undrawn_by_cached_draw``).
        self._draw_known: dict[str, bool] = {}
        # `stake_at_receipt`: per operator (`_operator`), sorted (receipt, pay, held, id) of what a later failure
        # could forfeit (held: left unaudited and undrawn; else an audited pass); each record's stake as first
        # counted; the records already in an operator's list.
        self._forfeitable_at: dict[str, list[tuple[float, float, bool, str]]] = {}
        self._stake: dict[str, float] = {}
        self._staked: set[str] = set()
        # Its shortest completion's tokens, from a full read (a metadata read leaves it unknown).
        self._shortest: dict[str, int] = {}
        # Records read in full once for their shortest completion (`_learn_shortest`).
        self._read_for_shortest: set[str] = set()
        # Since when no pending record may still need an audit (`audits_pending`), None while one may.
        self._audits_idle_since: float | None = None
        # The fewest arrivals in a hold that keep a hotkey off the slow-hotkey rule, per q (`_enough_for`).
        self._enough: dict[float, int] = {}
        self._rescan_every = rescan_every_seconds
        self._max_validator_errors = max_validator_errors
        self._validator_errors = 0
        self._params = params
        self._miner_states = miner_states
        self._beacon = beacon
        self._round_at = round_at
        self._clock = clock
        self._accept_slack = accept_slack_seconds
        # Records are immutable: (hotkey, received_at, token_count) read once,
        # so a rescan every minute does not re-read every record from the store.
        self._meta: dict[str, tuple[str, float, int]] = {}
        # Per hotkey, the sorted arrival times still inside the hold window;
        # `recent_submissions` is counted from here, never from a job listing.
        self._arrivals: dict[str, list[float]] = {}
        # Pending records are read once per process to seed `_arrivals`; judged
        # ones are not re-read, so `recent` can only undercount (more audits).
        self._seeded = False
        # When this process first heard of each id (enqueued or seeded): the
        # arrival bound of a pending id whose record is not read yet.
        self._seen_at: dict[str, float] = {}
        # Set once `run` listed and read the job's pending records: a restarted control holds the job from
        # miners and its backfills until then, so its first pass is not queued behind them.
        self.seeded = asyncio.Event()
        # Pending ids with no known arrival (found by a listing, unreadable):
        # when this process first counted them, and those given up on.
        self._unknown_since: dict[str, float] = {}
        self._given_up: set[str] = set()
        self._randomness: dict[int, str] = {}
        # Audit ahead: outcomes computed before their pass (a dict each; never an error), and the batches in
        # flight by id. Dropped once judged, or when the executor that scored them is quarantined.
        self._ahead: dict[str, dict] = {}
        self._ahead_flight: dict[str, asyncio.Future] = {}
        # Enqueued ids whose metadata is not read yet, oldest first (`_intake_forever`).
        self._intake: dict[str, None] = {}
        self._intake_wake: asyncio.Event | None = None
        # The front's word that the job is closed: (its clock then, hotkeys still holding an open twin lease), or None
        # (`note_closed`). A confirmed failure after it voids it (its slot reopens) until the front says it again.
        self._closed: tuple[float, frozenset[str]] | None = None
        self._failure_seen_at = -math.inf
        # This pass's operators the close releases (`_close_released`), None when the close does not apply.
        self._released_open: frozenset[str] | None = None
        # Ids a pass is auditing (its outcome taken from ahead, or scored now) until it returns: never sent ahead
        # meanwhile. 2026-11-19: they were in no other set from the pass taking their outcome to their verdict's
        # write, the oldest drawn records, so the loop sent each again: half the card's scores were thrown away,
        # and the auction, sized on the card's scores, opened twice the leases its verdicts could take.
        self._in_pass: set[str] = set()
        # Outcomes scored ahead and thrown away (their record judged first): GPU work no verdict used.
        self.ahead_wasted = 0
        # Rounds raced in the current judge_many: one race per round per pass,
        # never one per record whose draw lands on a failing round.
        self._raced: set[int] = set()
        # This pass's rounds: [needed, found cached] (the prefetcher's hit rate).
        self._pass_rounds = [0, 0]
        # Round -> when its fetch last failed; a negative cache, so a bad
        # round is retried at most once every NEGATIVE_BEACON_CACHE_SECONDS.
        self._failed_rounds: dict[int, float] = {}
        # Ids whose verdict stands (written, found, or listed): never judged again.
        self._judged: set[str] = set()
        # Per hotkey, the ids read but not judged yet: the siblings an unaudited
        # pass must wait for (queue lag can exceed the hold).
        self._unjudged: dict[str, set[str]] = {}
        # Pending ids whose read failed, until one succeeds or a verdict stands:
        # their hotkey is unknown, so every unaudited pass waits for them.
        self._unreadable: set[str] = set()
        # Seconds per phase and decisions of the current judge pass, logged
        # once per pass so an idle GPU shows what it was waiting for.
        self._phase: Counter = Counter()
        self._choices: Counter = Counter()
        # Verdicts this process wrote ("audit" / "pass_unaudited"), and the completions of the records read in
        # full (an audit scores one item per completion), for `expected_audits`.
        self._decided: Counter = Counter()
        self._completions_read = [0, 0]

    async def _in(self, pool: str, func, *args):
        """``func`` on the judges' ``pool`` threads, or the default executor."""
        from reliquary.validator.corpus_judge_threads import run_in

        return await run_in(getattr(self._threads, pool, None), func, *args)

    @contextlib.contextmanager
    def _timed(self, phase: str):
        start = time.monotonic()
        try:
            yield
        finally:
            self._phase[phase] += time.monotonic() - start

    @staticmethod
    def _fewest_not_slow(q: float) -> int:
        # decision(): a hotkey is slow while recent_submissions < 1 / q.
        n = max(0, math.ceil(1.0 / q))
        while n > 0 and n - 1 >= 1.0 / q:
            n -= 1
        while n < 1.0 / q:
            n += 1
        return n

    def _enough_for(self, q: float) -> int:
        enough = getattr(self, "_enough", None)
        if not isinstance(enough, dict):
            enough = self._enough = {}
        if q not in enough:
            enough[q] = self._fewest_not_slow(q)
        return enough[q]

    def _q_of(self, submission_id: str) -> float:
        """The audit share a record is sampled at: its lease's ``lease_q`` (a contract order), else the job's q. At
        q = 1 (an eval order) every record is audited, whatever its lease says."""
        q = self._params.q
        if q >= 1.0:
            return q
        lease = getattr(self, "_lease_q", {}).get(submission_id)
        return q if lease is None else lease

    def _params_of(self, submission_id: str) -> AuditParams:
        q = self._q_of(submission_id)
        return self._params if q == self._params.q else replace(self._params, q=q)

    def _sampled(self) -> bool:
        """Whether any record of the job may go unaudited. A lease's q is read only below a job q of 1, so this is
        the job's q < 1."""
        return self._params.q < 1.0

    def enqueue(self, submission_id: str, *, live: bool = True) -> None:
        """Judge ``submission_id`` now, unless it is already scheduled.

        ``live``: it was just admitted, so it was received no later than now. A
        record found by a listing (start, rescan) may be old: it bounds nothing
        until its own arrival time is read."""
        if submission_id in self._queued or submission_id in self._judged:
            return
        if live:
            self._seen_at.setdefault(submission_id, self._clock())
        if submission_id not in self._meta:
            self._intake[submission_id] = None
            if self._intake_wake is not None:
                self._intake_wake.set()
        self._schedule(submission_id, self._clock())

    def _schedule(self, submission_id: str, at: float) -> None:
        self._queued.add(submission_id)
        self._due[submission_id] = at
        received = self._meta[submission_id][1] if submission_id in self._meta else at
        heapq.heappush(self._heap, (at, received, submission_id))
        if len(self._heap) > 4 * len(self._due) + 1024:
            self._heap = [(t, r, s) for t, r, s in self._heap if self._due.get(s) == t]
            heapq.heapify(self._heap)
        if self._wake is not None:
            self._wake.set()

    def _take_due(self, now: float, limit: int) -> list[str]:
        """Up to ``limit`` scheduled ids due by ``now``; they stay in `_queued`."""
        batch: list[str] = []
        while self._heap and self._heap[0][0] <= now and len(batch) < limit:
            at, _, submission_id = heapq.heappop(self._heap)
            if self._due.get(submission_id) != at:
                continue
            del self._due[submission_id]
            if submission_id in self._judged:
                self._queued.discard(submission_id)
                continue
            batch.append(submission_id)
        return batch

    def _reschedule(self, batch: list[str]) -> None:
        """After a pass: every id it left pending is due again when the pass
        said, or at the next rescan (a read or validator error)."""
        retry = self._clock() + self._rescan_every
        for submission_id in batch:
            self._queued.discard(submission_id)
            if submission_id not in self._judged:
                self._schedule(submission_id, self._next_due.get(submission_id, retry))
        self._next_due.clear()

    def note_closed(self, closed: Mapping | None) -> None:
        """The front's view of the job's intake (`OrderJudgeFront`): ``{"as_of": t, "open": [hotkeys]}`` when every
        slot was full and no record write in flight at its clock ``t``, ``open`` naming the hotkeys whose twin lease
        may still deliver; None while it may take more. Closing reschedules every record waiting out its hold."""
        if not CLOSE_RELEASE or not closed:
            self._closed = None
            return
        was = self._closed
        self._closed = (float(closed["as_of"]), frozenset(str(h) for h in closed.get("open") or ()))
        if was is None or was[1] != self._closed[1]:
            now = self._clock()
            for submission_id, at in list(self._due.items()):
                if at > now:
                    self._schedule(submission_id, now)

    def _close_open_operators(self, covered: float | None) -> frozenset[str] | None:
        """The operators the close does not release this pass, or None when it does not apply: no close, the
        feed not yet past its instant (a record accepted before it may not be here), or a failure since."""
        closed = self._closed
        if (closed is None or covered is None or covered < closed[0]
                or closed[0] <= self._failure_seen_at + CLOSE_AFTER_FAILURE_SECONDS
                or getattr(self, "_reopen_backlog", None)):
            return None
        return frozenset(self._operator(hotkey) for hotkey in closed[1])

    def _note_failure(self) -> None:
        """A confirmed failure, or the ledger write reopening its slot: the job may take records again."""
        self._failure_seen_at = self._clock()

    def _close_released(self, operator: str) -> bool:
        return self._released_open is not None and operator not in self._released_open

    def _reach(self, operator: str) -> float:
        """How far after a record its operator's siblings can catch it before it is paid: its hold, or every
        record of a closed job (the whole operator decided in one pass)."""
        return math.inf if self._close_released(operator) else self._params.hold_seconds

    def _covered(self) -> float | None:
        if self._arrivals_covered is None:
            return math.inf
        try:
            return self._arrivals_covered()
        except Exception:
            logger.exception("corpus arrival feed state unreadable; holding unaudited passes")
            return None

    def _covers(self, covered: float | None, received_at: float) -> bool:
        """Every sibling received inside this record's hold has been handed
        over: each was accepted by receipt + hold + (slack - margin)."""
        if covered is None:
            return False
        return covered >= (received_at + self._params.hold_seconds
                           + self._accept_slack - FEED_MARGIN_SECONDS)

    def _wait_until(self, submission_id: str, now: float) -> float:
        """When a record decided "wait" at ``now`` could be decided otherwise
        with nothing else happening: its hold (and slack) ends, or its hotkey's
        arrivals inside the hold fall below 1/q. A failure of its hotkey is
        acted on in the pass that confirms it (the backward audit)."""
        hotkey, received_at, _ = self._meta[submission_id]
        at = received_at + self._params.hold_seconds + self._accept_slack
        if self.stake_at_receipt:
            return max(at, now)  # its stake is counted once: only the hold's end changes the decision
        return max(min(at, self._window_ends(hotkey, now, self._q_of(submission_id))), now)

    def _retry_at(self, hotkey: str, now: float, q: float | None = None) -> float:
        """A record left undecided this pass (its or a sibling's draw round
        not out yet): one drand period on, or sooner if its hotkey turns slow."""
        return max(min(now + UNDECIDABLE_RETRY_SECONDS, self._window_ends(hotkey, now, q)), now)

    def _window_ends(self, hotkey: str, now: float, q: float | None = None) -> float:
        """When ``hotkey``'s arrivals inside the hold, as counted at ``now``,
        fall below 1/q (the job's q by default) if no other arrives."""
        enough = self._enough_for(self._params.q if q is None else q)
        arrivals = self._arrivals.get(hotkey, [])
        seen = bisect.bisect_right(arrivals, now)
        if not enough or seen < enough:
            return math.inf
        return arrivals[seen - enough] + self._params.hold_seconds + WINDOW_EPSILON_SECONDS

    def oldest_pending_received_at(self) -> float | None:
        """The earliest instant a submission still undecided may have been
        received, from memory; None when nothing is pending and nothing can
        still arrive unseen. A period ending before it can gain no more work.

        - read: its own arrival time;
        - admitted live, not read yet: when it was enqueued, less the accept
          slack (the route stamps the arrival before a write that can take that
          long);
        - fed by a front (a split judge): never later than the feed's coverage,
          less the slack;
        - found by a listing and never readable: it holds every period open for
          ``UNKNOWN_ARRIVAL_GIVE_UP_SECONDS``, then is logged and left out, so one
          corrupt record cannot freeze a task's pay for ever;
        - an order's record parked past its give-up (`_left_out_of_close`): left out
          the same way, for the same reason.

        Raises ``LookupError`` before the seed, or while the feed's coverage is
        unreadable: until then an unknown backlog may hold anything."""
        if not self._seeded:
            raise LookupError("the pending records are not seeded yet")
        covered = self._covered()
        if covered is None:
            raise LookupError("the arrival feed's coverage is unreadable")
        oldest = None if covered == math.inf else covered - self._accept_slack
        now = self._clock()
        for sid in dict.fromkeys((*self._meta, *self._unreadable, *self._queued)):
            if sid in self._judged or self._left_out_of_close(sid, now):
                continue
            if sid in self._meta:
                at = self._meta[sid][1]
            elif sid in self._seen_at:
                at = self._seen_at[sid] - self._accept_slack
            else:
                first = self._unknown_since.setdefault(sid, now)
                if now - first > UNKNOWN_ARRIVAL_GIVE_UP_SECONDS:
                    if sid not in self._given_up:
                        self._given_up.add(sid)
                        logger.error("corpus job %s: pending %s has had no readable arrival "
                                     "for %.0f s; periods close without it (its verdict, if "
                                     "one comes, is paid late)", self._job_id, sid, now - first)
                    continue
                at = -math.inf
            oldest = at if oldest is None else min(oldest, at)
        return oldest

    # -- an order's parked records (`eval_control`): none here ---------------

    def _is_parked(self, submission_id: str) -> bool:
        """Whether a pending record is parked: an audit no executor could return. Never sent ahead."""
        return False

    def _parked_wait(self, submission_id: str, now: float) -> float | None:
        """While a parked record is not due to be tried again, the next instant it changes: tried again, or let go of
        its period's close (None: due, or not parked). Until then no pass audits it, and as a sibling it holds its
        operator's unaudited passes received within their hold of it, as an undecided record does."""
        return None

    def _left_out_of_close(self, submission_id: str, now: float) -> bool:
        """Whether an undecided record no longer holds its period's close, nor its operator's unaudited passes as a
        sibling (a parked record past its give-up)."""
        return False

    def _note_held(self, submission_id: str, parked) -> None:
        """``submission_id`` waits for these parked siblings: judged again once one is decided (none here)."""

    def audits_pending(self) -> int | None:
        """Pending records that may still need a GPU audit: every one not decided yet, and every one waiting out
        its hold whose decision at the hold's end could still be an audit. Not counted: a record known undrawn
        whose stake was counted enough (`stake_at_receipt`), which its hold's end only pays (or forfeits, or
        voids) -- unless its hotkey's state changes meanwhile, which the next call counts. None before the
        seed (an unknown backlog may hold anything). Updates `audits_idle_since`."""
        if not self._seeded:
            self._audits_idle_since = None
            return None
        pending = 0
        for sid in dict.fromkeys((*self._meta, *self._unreadable, *self._queued)):
            if sid in self._judged:
                continue
            q = self._q_of(sid)
            if (self.stake_at_receipt and q < 1.0 and sid in self._undrawn
                    and self._stake.get(sid, 0.0) >= 1.0 / q):
                continue
            pending += 1
        if pending:
            self._audits_idle_since = None
        elif self._audits_idle_since is None:
            self._audits_idle_since = self._clock()
        return pending

    def expected_audits(self, pending: int | None) -> float | None:
        """The items (completions) the GPU will audit of ``pending`` records (`audits_pending`): at the share of
        this job's verdicts audited so far, which starts at q and also counts probation and slow-hotkey audits,
        times the completions per record read. None while ``pending`` is unknown (before the seed)."""
        if pending is None:
            return None
        if not pending:
            return 0.0
        records, completions = self._completions_read
        per_record = completions / records if records else 1.0
        return pending * self.audit_share() * per_record

    def audit_decisions(self) -> int:
        """How many verdicts ``audit_share`` stands on (since this process started)."""
        return int(self._decided["audit"] + self._decided["pass_unaudited"])

    def audit_share(self) -> float:
        """The share of this job's records the GPU audits: its verdicts audited so far (probation and slow-hotkey
        audits included) against q as a prior, never below q."""
        audited, unaudited = self._decided["audit"], self._decided["pass_unaudited"]
        prior = EXPECTED_AUDIT_PRIOR_DECISIONS
        share = (audited + self._params.q * prior) / (audited + unaudited + prior)
        return min(1.0, max(self._params.q, share))

    @property
    def audits_idle_since(self) -> float | None:
        """When `audits_pending` last reached 0 and stayed there (None while it is not 0)."""
        return self._audits_idle_since

    async def pending_ids(self) -> list[str]:
        with self._timed("list"):
            submitted = await self._records.list_submission_ids(self._job_id)
            judged = set(await self._records.list_verdict_ids(self._job_id))
        for sid in judged - self._judged:
            self._mark_judged(sid)
        return [sid for sid in submitted if sid not in judged]

    def audit_backlog(self) -> int:
        """Records due for judging now and not yet taken: the audit queue a job priced by auction opens its leases
        by (``corpus.token_auction``). Records waiting out their hold are not counted, nor, on a sampled job,
        records received less than DRAW_WAIT_SECONDS ago: their draw round is not out yet, so they wait for the
        clock, not for the audit, and counting them would cap the job's flow at the backlog mark whatever its
        audit card could take. Nor are records known undrawn or already audited ahead: no GPU work is left in
        them (2026-11-12: a backlog of 174 such records cut the budget while the card idled). Nor the records
        found pending at this process's start: no lease open now sent them, so fewer leases would not drain
        them sooner (2026-11-19: 6k of them cut k from 1 to 0.25 after a restart, the card then waiting)."""
        now = self._clock()
        sampled = self._sampled()
        cutoff = now - DRAW_WAIT_SECONDS
        count = 0
        for submission_id, at in self._due.items():
            if at > now:
                continue
            # Known undrawn (paid or held at its hold's end), or already audited ahead: no GPU work left.
            if (submission_id in self._undrawn or submission_id in self._ahead
                    or submission_id in getattr(self, "_restart_backlog", ())):
                continue
            if sampled:
                received = (self._meta[submission_id][1] if submission_id in self._meta
                            else self._seen_at.get(submission_id))
                if received is not None and received > cutoff:
                    continue
                if received is not None and self._undrawn_by_cached_draw(submission_id, received):
                    continue
            count += 1
        return count

    def _undrawn_by_cached_draw(self, submission_id: str, received_at: float) -> bool:
        """Whether the record's draw, read from randomness already cached, leaves it undrawn. After a restart
        every due record is seeded and none is in ``_undrawn`` until its pass meets it, so without this the
        backlog counted them all and cut the auction's budget for a quarter of an hour (2026-11-14)."""
        known = self._draw_known.get(submission_id)
        if known is not None:
            return not known
        if self._round_at is None:
            return False
        try:
            randomness = self._randomness.get(int(self._round_at(received_at)) + 1)
            if randomness is None:
                return False
            known = drawn(randomness, submission_id, self._q_of(submission_id))
            if submission_id in self._meta:
                # Cached once read only: before, its lease's q is unknown and the job's stands in.
                self._draw_known[submission_id] = known
        except Exception:
            return False
        return not known

    def pending_count(self, hotkey: str) -> int:
        """Records of ``hotkey`` read and awaiting a verdict."""
        return len(self._unjudged.get(hotkey, ()))

    def _mark_judged(self, submission_id: str) -> None:
        self._judged.add(submission_id)
        self._unreadable.discard(submission_id)
        self._undrawn.discard(submission_id)
        self._draw_known.pop(submission_id, None)
        self._stake.pop(submission_id, None)
        self._shortest.pop(submission_id, None)
        if self._ahead.pop(submission_id, None) is not None:
            self.ahead_wasted = getattr(self, "ahead_wasted", 0) + 1
        self._read_for_shortest.discard(submission_id)
        getattr(self, "_restart_backlog", set()).discard(submission_id)
        getattr(self, "_audit_reason_of", {}).pop(submission_id, None)
        if submission_id in self._meta:
            self._unjudged.get(self._meta[submission_id][0], set()).discard(submission_id)

    def queue_lag(self, pending: list[str]) -> float | None:
        """Seconds since the oldest pending record we have read was received."""
        times = [self._meta[sid][1] for sid in pending if sid in self._meta]
        return self._clock() - min(times) if times else None

    def _prepare(self, records: list[dict]) -> tuple[list[dict | None], list[tuple]]:
        """The records failed before any forward pass, and every completion the
        rest need scored as ``(record, completion, tokens, prompt_len, proofs, spans)``."""
        worst_zero = _WORST_ZERO
        results: list[dict | None] = [None] * len(records)
        vocabulary = (self._vocab_size if self._vocab_size is not None
                      else self._model.get_input_embeddings().num_embeddings)
        items = []
        for i, record in enumerate(records):
            if record.get("schema") == RECORD_SCHEMA_V2:
                item = self._prepare_trajectory(record)
                if min(item[1]) < 0 or max(item[1]) >= vocabulary:
                    results[i] = {"passed": False, "reason": REASON_TOKEN_OUT_OF_VOCAB, **worst_zero}
                elif self._draw_job is not None:
                    items.append((i, *item[:3], None, item[4]))
                else:
                    items.append((i, *item))
                continue
            if not record["completions"]:
                # Fail closed like sequence_verdict does for an empty chunk sequence:
                # no completions must never read as a vacuous pass paid like honest work.
                results[i] = {"passed": False, "reason": "no_completions", **worst_zero}
                continue
            # The miner's fault, not ours: checked before the prefill so it becomes
            # a failed verdict instead of a validator-side error that halts the
            # auditor.
            out_of_vocab = any(
                completion["tokens"]
                and (min(completion["tokens"]) < 0 or max(completion["tokens"]) >= vocabulary)
                for completion in record["completions"]
            )
            if out_of_vocab:
                results[i] = {"passed": False, "reason": REASON_TOKEN_OUT_OF_VOCAB, **worst_zero}
                continue
            prompt = prompt_token_ids(self._tokenizer, record["rendered_prompt"])
            for c_idx, completion in enumerate(record["completions"]):
                items.append((i, c_idx, prompt + list(completion["tokens"]), len(prompt),
                              None if self._draw_job is not None else completion["proofs"], None))
        return results, items

    def _aggregate(self, records: list[dict], results: list[dict | None],
                   outcomes: dict) -> list[dict]:
        """One verdict body per record: the first failing completion's reason and
        the worst chunk measures over all of them."""
        for i, record in enumerate(records):
            if results[i] is not None:
                continue
            passed, reason = True, None
            worst = dict(_WORST_ZERO)
            for c_idx in range(len(record["completions"])):
                outcome = outcomes[i, c_idx]
                for result in outcome.results:
                    worst["worst_exp"] = max(worst["worst_exp"], result.exp_mismatches)
                    worst["worst_mant_mean"] = max(worst["worst_mant_mean"], float(result.mant_err_mean))
                    worst["worst_mant_median"] = max(worst["worst_mant_median"], float(result.mant_err_median))
                if not outcome.passed and passed:
                    passed, reason = False, outcome.reason
            results[i] = {"passed": passed, "reason": reason, **worst}
        return results

    @staticmethod
    def _prepare_trajectory(record: dict) -> tuple:
        """``(0, tokens, prompt_len, proofs, spans)`` of a stored v2 record. The
        record was written by this validator's intake, so a malformed one is
        our fault: a ValueError (a validator-side error, no miner verdict)."""
        try:
            (trajectory,) = record["completions"]
            prompt = [int(t) for t in trajectory["prompt_tokens"]]
            tokens = [int(t) for t in trajectory["tokens"]]
            turns = trajectory["turns"]
            spans = [(len(prompt) + int(t["start"]), len(prompt) + int(t["end"])) for t in turns]
            proofs = [p for t in turns for p in t["proofs"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"malformed trajectory record: {exc!r}") from None
        check_spans(spans, len(prompt) + len(tokens))
        if not tokens:
            raise ValueError("malformed trajectory record: no tokens")
        return 0, prompt + tokens, len(prompt), proofs, spans

    @staticmethod
    def _refuse_trajectories(items: list[tuple]) -> None:
        """For the eval auditor only: eval jobs never carry trajectories, and
        the eval executors speak v1, so a trajectory there is a validator-side
        error (no miner verdict)."""
        if any(item[5] is not None for item in items):
            raise RuntimeError("trajectory audit is not available on remote executors")

    def _outcome(self, item: tuple, status: str, chunks):
        spans = item[5]
        if spans is None:
            return outcome_from_scores(status, chunks, self._proof)
        return trajectory_outcome(status, chunks, [end - start for start, end in spans], self._proof)

    def _judge_many(self, records: list[dict]) -> list[dict]:
        """Judge several records at once: every completion of every record that
        needs the GPU is packed, sorted by length, into shared forward passes."""
        results, items = self._prepare(records)
        scores, forward_seconds, verify_seconds = score_sequences(
            self._model, self._rows(records, items),
            chunk_tokens=self._proof.chunk_tokens, topk=self._proof.topk,
            batch_tokens=AUDIT_BATCH_TOKENS)
        self._verdicts(records, results, items, scores)
        self._log_batch(records, [(len(item[2]), item[0], item[1]) for item in items],
                        forward_seconds, verify_seconds)
        return results

    def _draw_spec(self, record: dict, item: tuple):
        """The public draw context of one sample of a draw job (``corpus.draw_audit``)."""
        from reliquary.corpus.draw_audit import spec_for

        return spec_for(self._draw_job, int(record["prompt_index"]), int(record["cursor"]), item[1])

    def _rows(self, records: list[dict], items: list[tuple]) -> list[tuple]:
        """``score_sequences`` rows of ``items``: a draw job's carry no proof and their draw context."""
        if self._draw_job is None:
            return [(tokens, n, proofs) if spans is None else (tokens, n, proofs, spans)
                    for _, _, tokens, n, proofs, spans in items]
        return [(tokens, n, None, spans, self._draw_spec(records[i], item).to_wire())
                for item in items for i, _, tokens, n, _, spans in (item,)]

    def _wire_items(self, records: list[dict], items: list[tuple]) -> list[dict]:
        """The rows as a remote scorer's items (``corpus_audit_protocol``)."""
        return [{"tokens": row[0], "prompt_len": row[1], "proofs": row[2],
                 **({"spans": row[3]} if len(row) > 3 and row[3] is not None else {}),
                 **({"draw": row[4]} if len(row) > 4 else {})}
                for row in self._rows(records, items)]

    def _verdicts(self, records: list[dict], results: list[dict | None], items: list[tuple],
                  scores: list) -> list[dict]:
        """Each record's verdict from its items' scores: the proof's thresholds over the chunk scores, or a draw
        job's judge over the draw diagnostics (a score's third field)."""
        if self._draw_job is None:
            outcomes = {(item[0], item[1]): self._outcome(item, score[0], score[1])
                        for item, score in zip(items, scores)}
            return self._aggregate(records, results, outcomes)
        from reliquary.corpus.draw_audit import diagnostics_from_wire
        from reliquary.validator.corpus_audit import SCORE_OK, AuditOutcome

        outcomes, draws = {}, {}
        for k, (item, score) in enumerate(zip(items, scores)):
            status = score[0]
            outcomes[item[0], item[1]] = AuditOutcome(status == SCORE_OK, None if status == SCORE_OK else status)
            if status == SCORE_OK:
                if len(score) < 3 or score[2] is None:
                    raise RuntimeError("a draw job's row was scored without its draw diagnostics")
                draws[k] = diagnostics_from_wire(score[2])
        self._aggregate(records, results, outcomes)
        self._judge_draws(results, items, draws)
        return results

    def _judge_draws(self, results: list[dict], items: list[tuple], draws: dict[int, object]) -> None:
        """A record still passing fails when any of its samples does not follow the draw."""
        from reliquary.corpus import eval_draw

        by_record: dict[int, list] = {}
        for k, item in enumerate(items):
            if k in draws:
                by_record.setdefault(item[0], []).append(draws[k])
        for i, diags in by_record.items():
            if not results[i].get("passed"):
                continue
            ok, detail = eval_draw.judge(diags, getattr(self._draw_job, "judge", None))
            results[i] = {**results[i], "forced_draw": detail} if ok else {
                **results[i], "passed": False, "reason": eval_draw.REASON_DRAW_MISMATCH, "forced_draw": detail,
                # Kernel drift (``eval_draw.judge``): refused, its slot reopened, the miner not charged.
                **({} if detail.get("penalty", True) else {"penalty": False})}

    def _log_batch(self, records: list[dict], queue: list, forward: float,
                   verify: float, called: float | None = None) -> None:
        """One line per judged batch: what it held, how long its oldest record
        had waited, and the speed of the GPU forward and the proof check."""
        completion_tokens = sum(len(records[i]["completions"][c]["tokens"]) for _, i, c in queue)
        arrivals = [float(r["received_at"]) for r in records if r.get("received_at") is not None]
        wait = f"{self._clock() - min(arrivals):.1f}s" if arrivals else "-"
        busy = forward + verify
        logger.info(
            "corpus audit batch: job=%s records=%d completions=%d completion_tokens=%d "
            "oldest_wait=%s call=%.1fs forward=%.3fs verify=%.3fs tokens_per_s=%.0f",
            self._job_id, len(records), len(queue), completion_tokens, wait,
            busy if called is None else called, forward, verify,
            completion_tokens / busy if busy > 0 else 0.0,
        )

    async def _read(self, submission_id: str) -> dict | None:
        try:
            record = await self._records.read_submission(self._job_id, submission_id)
        except Exception:
            # Isolated per id: one bad read must not stall the rest of the batch.
            logger.exception("corpus read of %s failed; leaving it pending", submission_id[:12])
            self._unreadable.add(submission_id)
            return None
        if record is None:
            logger.error("corpus submission %s has no record", submission_id[:12])
            self._unreadable.add(submission_id)
            return None
        self._unreadable.discard(submission_id)
        self._remember(submission_id, record)
        return record

    def _remember(self, submission_id: str, meta) -> None:
        """A record's (hotkey, arrival, size), from the record or its metadata."""
        completions = meta.get("completions")
        read = getattr(self, "_completions_read", None)
        if isinstance(completions, list) and completions and read is not None:
            read[0] += 1
            read[1] += len(completions)
        # A forced-draw record's shortest completion: the stake and the short-sample audit read it.
        if ((self.stake_at_receipt or getattr(self, "_draw_job", None) is not None) and isinstance(completions, list)
                and completions):
            try:
                self._shortest[submission_id] = min(len(c["tokens"]) for c in completions)
            except (KeyError, TypeError):
                pass
        if submission_id in self._meta:
            return
        received = meta.get("received_at")
        # An older record carries no arrival time: its hold counts from when
        # we first saw it, never as already over.
        received_at = float(received) if received is not None else self._clock()
        self._meta[submission_id] = (meta["hotkey"], received_at, int(meta["token_count"]))
        terms = {k: float(meta[k]) for k in ("lease_price", "lease_debit") if meta.get(k) is not None}
        if meta.get("lease_q") is not None:
            # Its draw states this q (`_decide`); kept off the verdict's lease terms.
            self._lease_q[submission_id] = float(meta["lease_q"])
        if meta.get("prompt_token_count") is not None:
            # What an input-priced ceiling pays its prompt for (absent: unknown, unpaid).
            terms["prompt_token_count"] = int(meta["prompt_token_count"])
        if meta.get("tail_twin") is True:
            # A contract order's tail twin: paid, never delivered nor billed (its verdict says so).
            terms["tail_twin"] = True
        if terms:
            self._lease_terms[submission_id] = terms
        bisect.insort(self._arrivals.setdefault(meta["hotkey"], []), received_at)
        # Its hotkey joins its operator's members now: a record read and never decided is still a sibling.
        self._operator(meta["hotkey"])
        if submission_id not in self._judged:
            self._unjudged.setdefault(meta["hotkey"], set()).add(submission_id)

    async def _read_meta_all(self, submission_ids, reader, *, timed: bool = True) -> None:
        """Each id's metadata (``reader``: the store's tail read),
        SEED_META_CONCURRENCY at a time; a failed one is unreadable, as a
        failed record read is. ``timed``: counted in the pass's read time."""
        gate = asyncio.Semaphore(SEED_META_CONCURRENCY)

        async def one(submission_id):
            async with gate:
                try:
                    meta = await reader(self._job_id, submission_id)
                except Exception:
                    logger.exception("corpus metadata read of %s failed; leaving it pending",
                                     submission_id[:12])
                    self._unreadable.add(submission_id)
                    return
            if meta is None:
                logger.error("corpus submission %s has no record", submission_id[:12])
                self._unreadable.add(submission_id)
                return
            self._unreadable.discard(submission_id)
            self._remember(submission_id, meta)

        with self._timed("read") if timed else contextlib.nullcontext():
            await gather_owned(one(sid) for sid in dict.fromkeys(submission_ids))

    async def _intake_forever(self) -> None:
        """Read the metadata of each enqueued record as it arrives (`EAGER_INTAKE`), SEED_SLICE_IDS at a time, so the
        audit ahead and the draw prefetch see it before a pass reaches it. A read that fails leaves it to its pass."""
        reader = getattr(self._records, "read_submission_meta", None)
        if reader is None:
            return
        if self._intake_wake is None:
            self._intake_wake = asyncio.Event()
        while True:
            batch = []
            for sid in list(self._intake)[:SEED_SLICE_IDS]:
                del self._intake[sid]
                if sid not in self._meta and sid not in self._judged:
                    batch.append(sid)
            if not batch:
                self._intake_wake.clear()
                if not self._intake:
                    await self._intake_wake.wait()
                continue
            try:
                await self._read_meta_all(batch, reader, timed=False)
            except Exception:
                logger.warning("corpus job %s: intake of %d record(s) failed; their pass reads them",
                               self._job_id, len(batch), exc_info=True)

    async def _read_all(self, submission_ids) -> dict[str, dict]:
        """_read for many ids, READ_CONCURRENCY at a time; the readable ones."""
        gate = asyncio.Semaphore(READ_CONCURRENCY)

        async def one(submission_id):
            async with gate:
                return submission_id, await self._read(submission_id)

        with self._timed("read"):
            pairs = await gather_owned(one(sid) for sid in dict.fromkeys(submission_ids))
        return {sid: record for sid, record in pairs if record is not None}

    def _pay(self, submission_id: str) -> float:
        """What a record's work pays, in output-token units: its output tokens plus its prompt tokens at the
        job's input price over its output price (`corpus_periods.work_value`)."""
        tokens = self._meta[submission_id][2]
        prompt = self._lease_terms.get(submission_id, {}).get("prompt_token_count", 0)
        return float(tokens) + self.stake_input_weight * float(prompt)

    def _operator(self, hotkey: str) -> str:
        """The operator a hotkey's records are staked, guarded and forfeited with: ``coldkey:<ss58>`` when
        ``operator_of`` knows its coldkey, else ``hotkey:<ss58>`` (the hotkey alone). Fixed for this process at
        first sight, so every structure keyed by it agrees; a later coldkey swap only takes effect at a restart,
        whose stakes are counted afresh."""
        if getattr(self, "_operators", None) is None:
            self._operators, self._members = {}, {}
        operator = self._operators.get(hotkey)
        if operator is None:
            coldkey = None
            operator_of = getattr(self, "_operator_of", None)
            if operator_of is not None:
                try:
                    coldkey = operator_of(hotkey)
                except Exception:
                    logger.warning("operator of %s unavailable; staked alone", hotkey[:12], exc_info=True)
            operator = f"coldkey:{coldkey}" if isinstance(coldkey, str) and coldkey else f"hotkey:{hotkey}"
            self._operators[hotkey] = operator
            self._members.setdefault(operator, set()).add(hotkey)
        return operator

    def _stake_of(self, submission_id: str, now: float) -> float:
        """`stake_at_receipt`'s count for decision(), once per record: 1 + the pay of its operator's records
        received in the hold before it, in its own settlement period, that a charged failure of it is sure to
        forfeit, over its own pay:

        - left unaudited and undrawn: it lies inside each one's hold, so none is paid before it is decided and,
          drawn or slow, audited (the sibling guards);
        - an audited pass: the period settles only once nothing received in it is undecided, so not before
          its verdict, which a failure writes after the forfeit. An order's parked record left out of the close
          (`_left_out_of_close`) keeps that guarantee for its operator: the settler holds the operator's verdicts of
          its period until it is decided (`EvalAuditor.settle_hold`).

        One period: its records are paid at one rate (a capped period scales them all alike). Cheating on it
        then costs at least q · (that count) of its pay: at least its pay from 1/q on.

        Its operator's, not its hotkey's: a confirmed failure forfeits the operator's every hotkey's unpaid work
        up to it (`after_operator_failure`), and every guard that keeps a held record unpaid until the records
        that may catch it are decided spans the operator (`_judge_once`). An operator splitting its hotkeys over
        several coldkeys is staked per coldkey: what one hotkey alone is staked at worst."""
        stake = self._stake.get(submission_id)
        if stake is None:
            hotkey, received_at, _ = self._meta[submission_id]
            entries = self._forfeitable_at.get(self._operator(hotkey), [])
            # Older than any record still pending could need: dropped (a backlog past it only audits more).
            cut = bisect.bisect_left(entries, (now - self._params.hold_seconds - STAKE_KEEP_SECONDS,))
            for entry in entries[:cut]:
                self._staked.discard(entry[3])
            del entries[:cut]
            low = bisect.bisect_left(entries, (received_at - self._params.hold_seconds,))
            high = bisect.bisect_left(entries, (received_at,))
            period = _settlement_period(received_at)
            held = sum(pay for at, pay, _, _ in entries[low:high] if _settlement_period(at) == period)
            own = self._pay(submission_id)
            # Nothing it earns is no reason to pay it unaudited: an empty record is audited.
            stake = 1.0 + held / own if own > 0 else 0.0
            self._stake[submission_id] = stake
        return stake

    def _count_forfeitable(self, submission_id: str, *, held: bool) -> None:
        """A record a later failure of its hotkey may forfeit: part of the later records' stake."""
        if submission_id in self._staked or submission_id not in self._meta:
            return
        self._staked.add(submission_id)
        hotkey, received_at, _ = self._meta[submission_id]
        bisect.insort(self._forfeitable_at.setdefault(self._operator(hotkey), []),
                      (received_at, self._pay(submission_id), held, submission_id))

    def _unstake(self, submission_id: str) -> None:
        """A pass voided uncharged (`reaudit_executor`): no failure can forfeit it any more. It leaves its
        operator's list (it stays in `_staked`, never counted again), and the stakes that may have counted it, of
        its operator's records received in the hold after it and in its settlement period (each counted once,
        `_stake_of`), are counted again at their next decision."""
        if submission_id not in self._meta:
            return
        hotkey, received_at, _ = self._meta[submission_id]
        operator = self._operator(hotkey)
        entries = self._forfeitable_at.get(operator, [])
        at = bisect.bisect_left(entries, (received_at,))
        while at < len(entries) and entries[at][0] == received_at:
            if entries[at][3] == submission_id:
                del entries[at]
                break
            at += 1
        period = _settlement_period(received_at)
        for sid in [sid for sid in self._stake if sid in self._meta]:
            other, other_at, _ = self._meta[sid]
            if (received_at < other_at <= received_at + self._params.hold_seconds
                    and _settlement_period(other_at) == period and self._operator(other) == operator):
                del self._stake[sid]

    def _stake_applies(self, submission_id: str) -> bool:
        """Whether a failure of this record would be charged, and so forfeit its stake: a forced-draw refusal
        is charged per completion, only from EVAL_CHARGE_MIN_POSITIONS positions (or an edit), so a record with
        a shorter completion, or not read in full, is judged on its hotkey's arrivals up to now (corpus rule)."""
        from reliquary.corpus.eval_draw import EVAL_CHARGE_MIN_POSITIONS

        if self._draw_job is None:
            return True
        shortest = self._shortest.get(submission_id)
        return shortest is not None and shortest >= EVAL_CHARGE_MIN_POSITIONS

    async def _learn_shortest(self, submission_ids, states: dict, now: float) -> None:
        """The shortest completion of known records the stake rule may pay on: seeded from their metadata after a
        restart, it is unknown and `_stake_applies` would fall back to the arrivals rule, which audits every record
        decided once its hotkey stopped submitting (2026-11-09: 99 % of an order). Each is read in full once, in
        slices kept only for their length; a failed read is tried again on a later pass."""
        if not self.stake_at_receipt or self._draw_job is None or not self._sampled():
            return
        wanted = [sid for sid in dict.fromkeys(submission_ids)
                  if sid in self._meta and sid not in self._shortest and sid not in self._read_for_shortest
                  and sid not in self._judged and self._meta[sid][0] in states
                  and effective_state(states[self._meta[sid][0]], now, self._params) == "sampled"]
        if not wanted:
            return
        gate = asyncio.Semaphore(READ_CONCURRENCY)

        async def one(sid):
            async with gate:
                try:
                    record = await self._records.read_submission(self._job_id, sid)
                except Exception:
                    logger.warning("corpus read of %s for its length failed; retried later", sid[:12])
                    return
                if record is not None:
                    self._remember(sid, record)
                    self._read_for_shortest.add(sid)

        with self._timed("read"):
            for i in range(0, len(wanted), SHORTEST_READ_SLICE):
                await gather_owned((one(sid) for sid in wanted[i:i + SHORTEST_READ_SLICE]))

    def _recent(self, hotkey: str, now: float) -> int:
        arrivals = self._arrivals.get(hotkey, [])
        # Older than the hold window: never counted again, as `now` only grows.
        del arrivals[:bisect.bisect_left(arrivals, now - self._params.hold_seconds)]
        return bisect.bisect_right(arrivals, now)

    async def _forward(self, records: list[dict], *, local: bool = False) -> list[dict]:
        if not local and self._remote is not None and self._remote.connected():
            # An executor computes the chunk scores; the decision stays here.
            results, items = await self._in("codec", self._prepare, records)
            # Trajectory rows carry their spans, a draw job's rows their draw; the dispatcher leases each to
            # the executors that speak its protocol, or scores it here.
            scores = await self._remote.score(self._wire_items(records, items))
            scored_by = {}
            for item, (_, _, executor, *_) in zip(items, scores):
                if executor is not None:
                    scored_by.setdefault(item[0], set()).add(executor)
            judged = self._verdicts(records, results, items,
                                    [(status, chunks, *extra) for status, chunks, _, *extra in scores])
            for i, executors in scored_by.items():
                judged[i] = {**judged[i], "scored_by": sorted(executors)}
            return judged
        if self._scorer is not None:
            return await self._scored(records)
        waited = time.monotonic()
        async with self._gpu_lock:
            # Shared FIFO with every job's auditor: the wait is not this job's work.
            self._phase["gpu_wait"] += time.monotonic() - waited
            with self._timed("forward"):
                return await self._in("gpu", self._judge_many, records)

    async def _score_in_requests(self, rows: list) -> tuple[list, float, float]:
        """``self._scorer`` over ``rows``: the single-turn rows in one request
        (as always), the trajectory rows in requests of at most
        EPISODE_GPU_REQUEST_TOKENS (one trajectory alone if longer)."""
        def single_turn(row):
            return len(row) == 3 or row[3] is None

        single = [k for k, row in enumerate(rows) if single_turn(row)]
        requests = [single] if single else []
        current, tokens = [], 0
        for k, row in enumerate(rows):
            if single_turn(row):
                continue
            size = len(row[0])
            if current and tokens + size > EPISODE_GPU_REQUEST_TOKENS:
                requests.append(current)
                current, tokens = [], 0
            current.append(k)
            tokens += size
        if current:
            requests.append(current)
        scores: list = [None] * len(rows)
        forward = verify = 0.0
        for request in requests:
            got, f, v = await self._scorer([rows[k] for k in request])
            for k, score in zip(request, got):
                scores[k] = score
            forward, verify = forward + f, verify + v
        return scores, forward, verify

    async def _scored(self, records: list[dict]) -> list[dict]:
        """``_judge_many`` with the forward on the GPU process: the same
        preparation and decision here, only the chunk scores cross."""
        waited = time.monotonic()
        async with self._gpu_lock:
            # As in-process: one job of this process prepares and scores at a
            # time, so their record preparations never pile up at once.
            self._phase["gpu_wait"] += time.monotonic() - waited
            results, items = await self._in("codec", self._prepare, records)
            forward = verify = 0.0
            scores: list = []
            called = time.monotonic()
            if items:
                with self._timed("forward"):
                    scores, forward, verify = await self._score_in_requests(self._rows(records, items))
            called = time.monotonic() - called
        self._verdicts(records, results, items, scores)
        self._log_batch(records, [(len(item[2]), item[0], item[1]) for item in items], forward, verify,
                        called)
        return results

    async def _audit_outcomes(self, records: list[dict], *,
                              local: bool = False) -> list[dict | str]:
        """One outcome per record; a string is a validator-side error message."""
        batch_failed, batch_error = False, ""
        try:
            judged: list = await self._forward(records, local=local)
        except (ValueError, RuntimeError, torch.cuda.OutOfMemoryError) as exc:
            # Record only the message here, then leave the block: `exc` and its
            # traceback pin every frame that was live when the batch failed
            # (including this batch's hidden states), and the retries below
            # must not run while any of that memory is still referenced.
            batch_failed, batch_error = True, str(exc)
            del exc

        if batch_failed:
            # Ours, not the miner's: one record's fault must not stall the rest
            # of the batch, so retry each alone before giving up on any of them.
            logger.error(
                "corpus audit batch of %d failed on the validator: %s; retrying one by one",
                len(records), batch_error,
            )
            if torch.cuda.is_available():
                # The failed batch's activations are unreachable now; hand that
                # memory back before the smaller retries ask for their own.
                torch.cuda.empty_cache()
            judged = []
            for record in records:
                try:
                    judged.append((await self._forward([record], local=local))[0])
                except (ValueError, RuntimeError, torch.cuda.OutOfMemoryError) as solo_exc:
                    # A message, not the exception object: so this record's
                    # traceback (and whatever activations it pins) cannot
                    # outlive this line, into the next record's retry.
                    judged.append(str(solo_exc))
                    del solo_exc
        return judged

    def _count_draw(self, submission_id: str, hotkey: str, refused: bool) -> bool:
        """One forced-draw audit of ``hotkey``, a pass or a refusal, counted once per submission: whether this call
        counted it. The only path that adds an audit to the counts. A judging pass (`_count_refusal`), a re-audit and
        a judge's restart (`_count_restored`) each count an id here, checked as they add it: an id one of them
        counted, even while another awaited a read of it, is skipped by the others."""
        if submission_id in self._draw_counted:
            return False
        self._draw_counted.add(submission_id)
        if refused:
            self._draw_refused.add(submission_id)
        counts = self._draw_counts.setdefault(hotkey, [0, 0])
        counts[0] += 1
        counts[1] += int(refused)
        self._draw_totals[0] += 1
        self._draw_totals[1] += int(refused)
        return True

    def _count_refusal(self, submission_id: str, hotkey: str, outcome: dict) -> dict:
        """Count a forced-draw audit for its hotkey; an uncharged refusal is charged when its hotkey is refused far
        more often than the job's other hotkeys (``frequent_refusals``): one edit at a time, repeated. Counted once
        per submission (`_count_draw`), in this process; a judge's restart counts again the audits written before
        it (`_count_restored`)."""
        if self._draw_job is None:
            return outcome
        refused = not outcome["passed"] and outcome.get("reason") == "draw_mismatch"
        if not (outcome["passed"] or refused) or not self._count_draw(submission_id, hotkey, refused):
            return outcome
        return self._charged_if_frequent(hotkey, outcome) if refused else outcome

    def _charged_if_frequent(self, hotkey: str, outcome: dict) -> dict:
        """A counted refusal without penalty, charged when its hotkey's counts are far above the job's other
        hotkeys' (``frequent_refusals``). Not while a judge's restart is still counting the audits written before
        it (`_draw_restoring`): a hotkey whose earlier audits are not all counted yet reads refused far more often
        than it is (2026-11-26 probe: 3 of 3, where its 103 audits hold 3 refusals). The refusal stays counted, and
        the hotkey's later refusals are judged on whole counts."""
        counts = self._draw_counts[hotkey]
        if outcome.get("penalty") is False and not self._draw_restoring and frequent_refusals(
                counts[1], counts[0], self._draw_totals[1] - counts[1], self._draw_totals[0] - counts[0]):
            logger.warning("corpus job %s: %s refused %d of %d audits, far above the job's other hotkeys: charged",
                           self._job_id, hotkey[:12], counts[1], counts[0])
            return {**outcome, "penalty": True, "charged_for": "frequent_refusals"}
        return outcome

    def _recount_refusal(self, submission_id: str, hotkey: str, outcome: dict) -> dict:
        """A forced-draw refusal that the re-audit of a quarantined executor's pass repeats (`reaudit_executor`),
        counted as a judging pass that refused it counts one (`_count_refusal`): the passing audit its judging pass
        counted becomes a refusal, and the same rule charges a drift when its hotkey is now refused far more often
        than the job's other hotkeys (a penalised refusal comes back as it is). An id already counted as a refusal
        (its judging pass refused it, its verdict write failed, and a later pass wrote a pass) is not counted again;
        an id never counted (no judging pass of this process, and no restart's count, `_count_restored`) is counted
        in full. Once per submission: a later re-audit of it (the pair's other executor's, or a retry after
        `_escalate` or a void write raised) counts nothing and gets back the outcome this one came back with, a
        frequent-refusals charge included, so a retry still escalates it (`after_confirmed_failure` is idempotent)."""
        if self._draw_job is None or outcome.get("reason") != "draw_mismatch":
            return outcome
        if submission_id in self._draw_recounted:
            return self._draw_recounted[submission_id]
        if not self._count_draw(submission_id, hotkey, True) and submission_id not in self._draw_refused:
            self._draw_refused.add(submission_id)
            self._draw_counts.setdefault(hotkey, [0, 0])[1] += 1
            self._draw_totals[1] += 1
        outcome = self._draw_recounted[submission_id] = self._charged_if_frequent(hotkey, outcome)
        return outcome

    def _count_restored(self, submission_id: str, verdict: Mapping, void: Mapping | None) -> None:
        """A verdict written before this process (a judge's restart, ``EvalAuditor.restore_scored``), counted as the
        judging pass that wrote it counted its audit (`_count_refusal`): an audited pass, or one forfeited as its
        verdict was written (``{**_FORFEITED, "audited": True}``), as a passing audit; a forced-draw refusal as a
        refusal; nothing else. ``void``: its void, read for an audited pass an executor scored. A re-audit's void
        (it names its executor; its "reason" is the failure's own) of a forced-draw refusal adds the refusal that
        re-audit counted (`_recount_refusal`), penalised or not, and keeps the outcome it came back with; any other
        void adds nothing (a forfeit changes no count). Through `_count_draw`: an id this process counted already
        (judged or re-audited since its start, or an earlier attempt of the restore) is left as it is. Never
        charges: the judging pass or re-audit that wrote it decided that.

        Two audits a restart cannot see, both of a hotkey already charged: a pass audited in the batch that banned
        its hotkey is written as a ban, unaudited, and is not counted, where its judging pass counted a passing
        audit; and a pass another failure's forfeit voided before its executor's re-audit refused it keeps that
        forfeit's void (create-only), so it counts as the passing audit its judging pass counted, without the
        refusal that re-audit added."""
        if self._draw_job is None or not verdict.get("audited"):
            return
        reason = verdict.get("reason")
        passed = bool(verdict.get("passed")) or reason == "forfeited"
        refused = not verdict.get("passed") and reason == "draw_mismatch"
        if not (passed or refused):
            return
        recounted = (passed and isinstance(void, Mapping) and void.get("executor_id") is not None
                     and void.get("reason") == "draw_mismatch")
        if self._count_draw(submission_id, str(verdict.get("hotkey")), refused or recounted) and recounted:
            self._draw_recounted[submission_id] = {key: value for key, value in void.items()
                                                   if key not in _VOID_ONLY}

    def _received(self, submission_id: str, record: Mapping | None = None) -> float | None:
        meta = self._meta.get(submission_id)
        if meta is not None:
            return float(meta[1])
        value = (record or {}).get("received_at")
        return float(value) if isinstance(value, (int, float)) else None

    def _verdict(self, submission_id: str, hotkey: str, token_count: int, outcome: dict,
                 draw: dict | None) -> dict:
        verdict = {
            "schema": VERDICT_SCHEMA,
            "submission_id": submission_id,
            "hotkey": hotkey,
            "token_count": int(token_count),
            "audited_at": self._clock(),
            **outcome,
        }
        if submission_id in self._meta:
            # The work's own time: a period-settled task pays it in the period
            # it was submitted in, not the one its verdict landed in.
            verdict["received_at"] = float(self._meta[submission_id][1])
        # Paid at its lease's price, less the debt it carried (``corpus.token_auction``); its prompt length.
        verdict.update(self._lease_terms.get(submission_id, {}))
        if draw is not None:
            verdict["draw"] = draw
        # A diagnostic can be inf (e.g. a token outside the warp's support): JSON
        # records refuse it, and an unwritable verdict blocks its period forever.
        return _finite(verdict)

    async def _write(self, submission_id: str, verdict: dict) -> tuple[dict, bool]:
        """Create-only: the verdict that stands, and whether this call wrote it."""
        written = await self._records.write_verdict(self._job_id, submission_id, verdict)
        standing = verdict if written else await self._records.read_verdict(self._job_id, submission_id)
        reasons = getattr(self, "audit_reasons", None)
        if written and verdict.get("audited") and reasons is not None:
            reasons[getattr(self, "_audit_reason_of", {}).get(submission_id, "other")] += 1
        self._mark_judged(submission_id)
        # Reopen before reporting: the status must not see the verdict while the ledger still counts it passing.
        if standing is not None and not standing.get("passed"):
            await self._reopen_slot(submission_id)
        elif standing is not None and isinstance(standing.get("received_at"), (int, float)):
            self._paid.setdefault(standing.get("hotkey"), []).append(
                (float(standing["received_at"]), submission_id))
        decided = getattr(self, "_decided", None)
        if written and decided is not None:
            # Once per record: a decision deferred or held back to a later pass is counted when it lands.
            decided["audit" if verdict.get("audited") else "pass_unaudited"] += 1
        self._report(submission_id, standing)
        return standing, written

    async def _reopen_slot(self, submission_id: str) -> None:
        """A failed sample of a forced-draw job: its prompt's slot reopens (idempotent). Never raises: a failure
        not recorded is recorded by the next start's reconcile."""
        if self._slot_store is None:
            return
        from reliquary.validator.corpus_service import draw_failure_slot, record_prompt_failure

        # One ledger CAS at a time (verdicts themselves write in parallel): failures never race each other.
        if getattr(self, "_reopen_lock", None) is None:
            self._reopen_lock = asyncio.Lock()
        async with self._reopen_lock:
            try:
                record = await self._records.read_submission(self._job_id, submission_id)
                if record is None or record.get("tail_twin"):
                    return                    # a tail twin consumed no slot: its failure reopens none
                outcome = await record_prompt_failure(self._slot_store, self._draw_job,
                                                      int(record["prompt_index"]), submission_id,
                                                      **draw_failure_slot(record))
                if outcome is False:
                    logger.warning("corpus job %s: prompt %s used every attempt", self._job_id,
                                   record["prompt_index"])
            except Exception:
                logger.exception("corpus job %s: failure of %s not recorded in the ledger", self._job_id,
                                 submission_id[:12])

    async def _failure_entries(self, submission_ids: Sequence[str], *, draw: bool) -> list[tuple]:
        """What ``record_prompt_failures`` takes for these submissions, in their order (one no longer stored is
        skipped). A record is dropped as soon as its entry is taken, so at most READ_CONCURRENCY (64) are held, and
        RECONCILE_SLICE_IDS ids are scheduled at a time: only the entries, ~200 bytes each, outlive their reads."""
        from reliquary.validator.corpus_service import draw_failure_slot

        gate = asyncio.Semaphore(READ_CONCURRENCY)

        async def entry(submission_id):
            async with gate:
                record = await self._records.read_submission(self._job_id, submission_id)
            if record is None or record.get("tail_twin"):
                return None                   # a tail twin consumed no slot
            slot = draw_failure_slot(record) if draw else {}
            return int(record["prompt_index"]), submission_id, slot.get("slot"), slot.get("hotkey")

        ids, entries = list(submission_ids), []
        for start in range(0, len(ids), RECONCILE_SLICE_IDS):
            found = await gather_owned(entry(sid) for sid in ids[start:start + RECONCILE_SLICE_IDS])
            entries.extend(item for item in found if item is not None)
        return entries

    async def _reopen_slots(self, submission_ids: Sequence[str]) -> None:
        """Many failed samples of a forced-draw job, in one ledger write. Never raises, as ``_reopen_slot``."""
        if self._slot_store is None or not submission_ids:
            return
        from reliquary.validator.corpus_service import record_prompt_failures

        if getattr(self, "_reopen_lock", None) is None:
            self._reopen_lock = asyncio.Lock()
        async with self._reopen_lock:
            try:
                entries = await self._failure_entries(submission_ids, draw=True)
                outcomes = await record_prompt_failures(self._slot_store, self._draw_job, entries)
                used = sum(1 for outcome in outcomes.values() if outcome is False)
                if used:
                    logger.warning("corpus job %s: %d failure(s) used their prompt's last attempt",
                                   self._job_id, used)
            except Exception:
                logger.exception("corpus job %s: %d failure(s) not recorded in the ledger", self._job_id,
                                 len(submission_ids))

    async def _reconcile_quietly(self) -> None:
        try:
            count = await self.reconcile_failures()
            if count:
                logger.info("corpus job %s: %d failed samples recorded in the ledger", self._job_id, count)
        except Exception:
            logger.exception("corpus job %s: failure reconcile failed", self._job_id)

    async def reconcile_failures(self) -> int:
        """Every failed or voided sample of a forced-draw job recorded in the ledger: a stop between a verdict and
        its ledger write would leave its prompt full without it. Only those the ledger may lack are read
        (``unrecorded_failures``)."""
        if self._slot_store is None:
            return 0
        failed, unrecorded = await unrecorded_failures(self._records, self._job_id, self._slot_store,
                                                       self._draw_job)
        await self._reopen_slots(unrecorded)
        return len(failed)

    # Verdict writes of this auditor in flight at once, over every concurrent
    # `_write_all`; 1 writes them one at a time.
    write_concurrency = WRITE_CONCURRENCY

    # The slow-hotkey rule on what a failure forfeits (`_stake_of`), for a job whose confirmed failures forfeit
    # the unpaid work received before them: counted once, when the record's draw is known, so a hotkey that
    # stopped submitting does not have its held records audited at their hold's end. False: the hotkey's
    # arrivals inside the hold up to now (`_recent`), counted again at every decision.
    stake_at_receipt = False
    # Its stake's prompt tokens: the job's input price over its output price (0: prompts unpaid).
    stake_input_weight = 0.0

    async def _write_all(self, items: list[tuple[str, dict]]) -> list:
        """_write for each (id, verdict), `write_concurrency` at a time: per item
        (standing, written), or the exception its write raised. Every write
        is tried, so one store error does not leave the others unwritten."""
        if not items:
            return []
        # One gate per auditor (and event loop), shared by overlapping calls.
        key = (asyncio.get_running_loop(), self.write_concurrency)
        if getattr(self, "_write_gate", (None, None))[0] != key:
            self._write_gate = (key, asyncio.Semaphore(max(1, self.write_concurrency)))
        gate = self._write_gate[1]

        async def one(submission_id, verdict):
            async with gate:
                return await self._write(submission_id, verdict)

        with self._timed("write"):
            return await gather_owned((one(sid, v) for sid, v in items),
                                        return_exceptions=True)

    @staticmethod
    def _raise_first(results: list) -> None:
        for result in results:
            if isinstance(result, BaseException):
                raise result

    def _report(self, submission_id: str, verdict: dict | None) -> None:
        if self._on_verdict is None or verdict is None:
            return
        try:
            self._on_verdict(submission_id, verdict)
        except Exception:
            logger.exception("corpus verdict report for %s failed", submission_id[:12])

    def _report_voided(self, submission_id: str, document: dict) -> None:
        if self._on_voided is None:
            return
        try:
            self._on_voided(submission_id, document)
        except Exception:
            logger.exception("corpus void report for %s failed", submission_id[:12])

    async def _state(self, hotkey: str, now: float) -> MinerState:
        return (await self._states([hotkey], now))[hotkey]

    async def _states(self, hotkeys, now: float) -> dict[str, MinerState]:
        """Each hotkey's state: miners.json is one document, so it is read once
        for all of them (one read per hotkey was 8 s of a pass on 2026-10-02)."""
        hotkeys = sorted(set(hotkeys))
        if self._miner_states is None:
            return {hotkey: MinerState() for hotkey in hotkeys}
        if not hotkeys:
            return {}
        with self._timed("state"):
            many = getattr(self._miner_states, "get_many", None)
            if many is not None:
                got = await many(hotkeys)
            else:
                got = dict(zip(hotkeys, await gather_owned(
                    self._miner_states.get(hotkey) for hotkey in hotkeys)))
        return {hotkey: await self._end_ban(hotkey, got[hotkey], now) for hotkey in hotkeys}

    async def _end_ban(self, hotkey: str, state: MinerState, now: float) -> MinerState:
        if state.banned_until is not None and now >= state.banned_until:
            # Persist the end of a ban as a fresh probation (§7.3), so passes
            # counted before or during the ban never shorten it.
            def end_ban(m: MinerState) -> MinerState:
                if m.banned_until is not None and now >= m.banned_until:
                    return replace(m, banned_until=None, audited_passed=0)
                return m

            state = await self._miner_states.update(hotkey, end_ban)
        return state

    async def audit_many(self, submission_ids: list[str],
                         draws: dict[str, dict] | None = None) -> list[dict | None]:
        ids: list[str] = []
        records: list[dict] = []
        for submission_id in submission_ids:
            record = await self._read(submission_id)
            if record is not None:
                ids.append(submission_id)
                records.append(record)
        if not records:
            return []
        results, _ = await self._audit_records(ids, records, draws or {})
        return results

    async def _outcomes_ahead_or_now(self, ids: list[str], records: list[dict]) -> list[dict | str]:
        """`_audit_outcomes` of ``records``, taking each one audited ahead (`_audit_ahead_forever`) as it is: the
        same records scored by the same executors, only earlier. A batch still in flight is waited for."""
        outcomes: list[dict | str | None] = [None] * len(ids)
        for k, submission_id in enumerate(ids):
            flight = self._ahead_flight.get(submission_id)
            if flight is not None:
                with contextlib.suppress(Exception):
                    await asyncio.shield(flight)
            outcomes[k] = self._ahead.pop(submission_id, None)
        rest = [k for k, outcome in enumerate(outcomes) if outcome is None]
        if len(rest) < len(ids):
            self._choices["audit_ahead_used"] += len(ids) - len(rest)
        if rest:
            for k, outcome in zip(rest, await self._audit_outcomes([records[k] for k in rest])):
                outcomes[k] = outcome
        return outcomes

    def _ahead_candidates(self, limit: int) -> list[str]:
        """Pending records sure to be audited whatever their pass decides, oldest first: on a sampled job those
        of a hotkey its last pass found in probation or suspect, or too slow to be sampled (fewer than 1/q
        submissions in a hold), and those whose draw round is out (its randomness cached) and drawn; at q = 1,
        every one.

        2026-11-18: only drawn records were sent ahead, while most audits of a 27B order were new hotkeys in
        probation: they waited for their pass, and the audit card idled between passes (50-70 % busy)."""
        now = self._clock()
        found: list[tuple[float, str]] = []
        for sids in self._unjudged.values():
            for submission_id in sids:
                if (submission_id in self._judged or submission_id in self._ahead
                        or submission_id in self._ahead_flight or submission_id not in self._meta
                        or submission_id in getattr(self, "_in_pass", ()) or self._is_parked(submission_id)):
                    # A parked record is tried again by its pass alone, after its cool-down (`_parked_wait`).
                    continue
                hotkey, received_at, _ = self._meta[submission_id]
                q = self._q_of(submission_id)
                if q < 1.0:
                    state = self._state_cache.get(hotkey)
                    if state is not None:
                        standing = effective_state(state, now, self._params)
                        if standing == "banned":
                            continue
                        if standing in ("probation", "suspect") or (
                                not self.stake_at_receipt and self._recent(hotkey, now) < 1.0 / q):
                            found.append((received_at, submission_id))
                            continue
                    if self._round_at is None:
                        continue
                    try:
                        randomness = self._randomness.get(int(self._round_at(received_at)) + 1)
                        if randomness is None or not drawn(randomness, submission_id, q):
                            continue
                    except Exception:
                        continue
                found.append((received_at, submission_id))
        return [sid for _, sid in heapq.nsmallest(limit, found)]

    async def _audit_ahead_batch(self, submission_ids: list[str]) -> None:
        try:
            records = await self._read_all(submission_ids)
            ids = [sid for sid in submission_ids if sid in records and sid not in self._judged]
            if not ids:
                return
            for sid, outcome in zip(ids, await self._audit_outcomes([records[sid] for sid in ids])):
                # A validator-side error is left for the pass to meet itself.
                if not isinstance(outcome, dict):
                    continue
                # A record its pass took while this batch flew is not wasted: that pass waits for this batch
                # and takes the outcome (`_outcomes_ahead_or_now`).
                if sid in self._judged:
                    self.ahead_wasted = getattr(self, "ahead_wasted", 0) + 1
                else:
                    self._ahead[sid] = outcome
        except Exception:
            logger.warning("corpus job %s: audit ahead of %d record(s) failed; their pass audits them",
                           self._job_id, len(submission_ids), exc_info=True)
        finally:
            for sid in submission_ids:
                self._ahead_flight.pop(sid, None)

    async def _audit_ahead_forever(self) -> None:
        """Keep the executors fed: while one is connected, send the records sure to be audited as soon as they are
        known, up to AHEAD_BATCHES leases at once, instead of only when a judge pass reaches them."""
        while True:
            flights = set(self._ahead_flight.values())
            if (len(flights) < AHEAD_BATCHES and len(self._ahead) < AHEAD_KEEP
                    and self._remote is not None and self._remote.connected()):
                ids = self._ahead_candidates(AHEAD_ROWS)
                if ids:
                    task = asyncio.ensure_future(self._audit_ahead_batch(ids))
                    for sid in ids:
                        self._ahead_flight[sid] = task
                    continue
            if flights:
                await asyncio.wait(flights, timeout=AHEAD_IDLE_SECONDS, return_when=asyncio.FIRST_COMPLETED)
            else:
                await asyncio.sleep(AHEAD_IDLE_SECONDS)

    async def _audit_records(self, ids: list[str], records: list[dict],
                             draws: dict[str, dict], *,
                             deferred: list | None = None) -> tuple[list[dict | None], set[str]]:
        """Audit, re-audit each failure alone, write the verdicts and move each
        hotkey's state. Returns the verdicts and the hotkeys with a confirmed failure."""
        in_pass = getattr(self, "_in_pass", None)
        if in_pass is None:
            in_pass = self._in_pass = set()
        mine = set(ids) - in_pass
        in_pass |= mine
        try:
            return await self._audit_records_in_pass(ids, records, draws, deferred=deferred)
        finally:
            in_pass -= mine

    async def _audit_records_in_pass(self, ids: list[str], records: list[dict],
                                     draws: dict[str, dict], *,
                                     deferred: list | None = None) -> tuple[list[dict | None], set[str]]:
        outcomes = await self._outcomes_ahead_or_now(ids, records)
        failing = [k for k, outcome in enumerate(outcomes)
                   if isinstance(outcome, dict) and not outcome["passed"]]
        if failing:
            # §7.2: only a failure that a second, separate audit repeats counts.
            # Always on this GPU: an executor alone can never fail a miner. One
            # call for all of them (one each was 10-22 s a call, GPU idle).
            again = await self._audit_outcomes([records[k] for k in failing], local=True)
            for k, outcome in zip(failing, again):
                outcomes[k] = outcome
            if len(failing) > 1:
                await self._charges_alone(records, outcomes, failing)

        for submission_id, outcome in zip(ids, outcomes):
            if isinstance(outcome, dict):
                self._validator_errors = 0
            elif getattr(outcome, "undecided", False):
                # An order's parked record (`eval_control._Parked`): neither the miner's fault nor ours. Pending, it
                # counts nowhere towards a halt; whoever parked it logged it.
                continue
            else:
                # Ours, not the miner's: leave it pending for the next rescan.
                self._validator_errors += 1
                logger.error(
                    "corpus audit of %s failed on the validator: %s", submission_id[:12], outcome
                )

        results: list[dict | None] = [None] * len(ids)
        judged = [k for k, outcome in enumerate(outcomes) if isinstance(outcome, dict)]
        for k in judged:
            outcomes[k] = self._count_refusal(ids[k], records[k]["hotkey"], outcomes[k])
        now = self._clock()
        failures: dict[str, list[str]] = {}
        for k in judged:
            # A refusal without penalty (forced-draw drift) is no confirmed failure: no suspicion, no ban.
            if not outcomes[k]["passed"] and outcomes[k].get("penalty", True):
                failures.setdefault(records[k]["hotkey"], []).append(ids[k])
        failed_hotkeys = set(failures)
        states: dict[str, MinerState] = {}
        if failures:
            # Escalate before the verdicts exist: a crash in between then
            # re-audits the records, and the retry counts nothing twice
            # (idempotent by submission id), instead of leaving a caught
            # cheater unsuspected while its held records are paid.
            states.update(await self._escalate(failures, now, {
                ids[k]: self._received(ids[k], records[k]) for k in judged}))

        # Failures first: a ban they cause must void this batch's passes of that hotkey.
        order = sorted(judged, key=lambda k: outcomes[k]["passed"])
        # Read after the escalation, as each pass's own read was.
        states.update(await self._states(
            {records[k]["hotkey"] for k in order if outcomes[k]["passed"]} - set(states), now))
        planned = []
        for k in order:
            submission_id, record = ids[k], records[k]
            hotkey = record["hotkey"]
            outcome = {**outcomes[k], "audited": True}
            if outcome["passed"]:
                if effective_state(states[hotkey], now, self._params) == "banned":
                    outcome = dict(_BANNED_VOID)
                elif forfeits(states[hotkey], self._received(submission_id, record)):
                    outcome = {**_FORFEITED, "audited": True}
            planned.append((k, outcome, self._verdict(
                submission_id, hotkey, record["token_count"], outcome,
                draws.get(submission_id) if outcome["audited"] else None)))
        landed = await self._write_all([(ids[k], verdict) for k, _, verdict in planned])
        passes: dict[str, list[float]] = {}
        clean: dict[str, float] = {}
        for (k, outcome, _), result in zip(planned, landed):
            if isinstance(result, BaseException):
                continue
            results[k], written = result
            # Only the call that wrote a passing verdict counts it: a repeat audit
            # (stale queue entry, restart) must never count twice.
            if written and outcome["passed"] and outcome["audited"]:
                if self.stake_at_receipt:
                    self._count_forfeitable(ids[k], held=False)
                hotkey = records[k]["hotkey"]
                passes.setdefault(hotkey, []).append((ids[k], outcome["worst_mant_mean"]))
                operator = self._operator(hotkey)
                clean[operator] = clean.get(operator, 0.0) + float(records[k]["token_count"])
                for executor_id in outcome.get("scored_by", ()):
                    self._remote_scored.setdefault(executor_id, []).append(ids[k])

        def count(batch: list[tuple[str, float]]) -> Callable[[MinerState], MinerState]:
            def change(m: MinerState) -> MinerState:
                for sid, mant_mean in batch:
                    if effective_state(m, now, self._params) == "banned":
                        return m
                    m = after_pass(m, self._params, mant_mean, sid)
                return m
            return change

        self._feed_standing(clean)
        # At most PASS_IDS per hotkey per write: a retry of a write that landed
        # finds every one of its ids still in pass_ids and counts none twice.
        while passes and self._miner_states is not None:
            chunk = {hotkey: batch[:PASS_IDS] for hotkey, batch in passes.items()}
            passes = {hotkey: batch[PASS_IDS:] for hotkey, batch in passes.items()
                      if batch[PASS_IDS:]}
            await self._miner_states.update_many(
                {hotkey: count(batch) for hotkey, batch in chunk.items()})
        # Counted first: a write that failed leaves its record pending, the rest stand.
        if deferred is not None:
            deferred.extend(r for r in landed if isinstance(r, BaseException))
        else:
            self._raise_first(landed)
        return results, failed_hotkeys

    async def _charges_alone(self, records: list[dict], outcomes: list, failing: list[int]) -> None:
        """A forced-draw refusal about to be charged, judged once more in a batch of its own: a sanction must not
        depend on what its sample was packed with (2026-11-23: one gap 4.097 packed, 3.016 alone, threshold 4.0).
        The outcome alone stands, whatever it is; a validator error there leaves the record pending, uncharged."""
        if getattr(self, "_draw_job", None) is None:
            return
        charged = [k for k in failing if isinstance(outcomes[k], dict) and not outcomes[k]["passed"]
                   and outcomes[k].get("reason") == "draw_mismatch" and outcomes[k].get("penalty", True)]
        alone = await gather_owned(self._audit_outcomes([records[k]], local=True) for k in charged)
        for k, outcome in zip(charged, alone):
            outcomes[k] = outcome[0]

    def _feed_standing(self, clean: Mapping[str, float], failed=()) -> None:
        """A contract or base order's audits into its operators' standing (``Standing.audited`` only): the tokens of
        the audited passes this process wrote (each once), and a confirmed failure, which resets the operator's clean
        count. A standing write never stops judging."""
        standing = getattr(self, "_standing", None)
        if standing is None:
            return
        try:
            for operator in failed:
                standing.audited(operator, 0.0, clean=False)
            for operator, tokens in clean.items():
                if operator not in failed:
                    standing.audited(operator, tokens, clean=True)
        except Exception:
            logger.exception("corpus job %s: standing update failed", self._job_id)

    async def _escalate(self, failures: dict[str, list[str]], now: float,
                        received: Mapping[str, float] | None = None, *,
                        documents: Mapping[str, dict] | None = None) -> dict[str, MinerState]:
        """Each hotkey's confirmed failures, in one write (miners.json is one key);
        then its unpaid passes received up to them are voided (`forfeits`). The other hotkeys of its operator
        (`_operator`) forfeit theirs too, and turn suspect (`after_operator_failure`): they made the stake.
        ``documents``: a re-audit's own voids, written for its passes that the forfeit voids (`_void_forfeited`)."""
        if failures:
            self._note_failure()
        if self._miner_states is None:
            return {}
        # At q = 1 every submission is audited, so no cheat is ever paid: nothing to forfeit.
        received = (received or {}) if self._sampled() else {}

        def escalate(sids: list[str]) -> Callable[[MinerState], MinerState]:
            def change(m: MinerState) -> MinerState:
                for sid in sids:
                    m = after_confirmed_failure(m, self._params, now, sid,
                                                received_at=received.get(sid))
                return m
            return change

        changes = {hotkey: escalate(sids) for hotkey, sids in failures.items()}
        if self._sampled():
            # Per operator, the latest receipt among its hotkeys' failures (None: no receipt known).
            latest: dict[str, float | None] = {}
            for hotkey, sids in failures.items():
                operator = self._operator(hotkey)
                times = [received[sid] for sid in sids if received.get(sid) is not None]
                if latest.get(operator) is not None:
                    times.append(latest[operator])
                latest[operator] = max(times, default=None)
            for operator, at in latest.items():
                for member in self._members.get(operator, ()):
                    if member not in failures:
                        changes[member] = (lambda at: lambda m: after_operator_failure(
                            m, self._params, now, at))(at)
            siblings = sorted(set(changes) - set(failures))
            if siblings:
                logger.warning("corpus job %s: %d hotkey(s) of a failing operator forfeit and turn suspect: %s",
                               self._job_id, len(siblings), ", ".join(h[:12] for h in siblings))
        states = await self._miner_states.update_many(changes)
        self._feed_standing({}, failed={self._operator(hotkey) for hotkey in failures})
        # Before the failing verdicts are written: a stop in between re-audits them, which voids again.
        await self._void_forfeited({hotkey: states[hotkey] for hotkey in changes
                                    if states[hotkey].forfeit_before is not None}, now, documents)
        return states

    async def _void_forfeited(self, states: Mapping[str, MinerState], now: float,
                              documents: Mapping[str, dict] | None = None) -> list[str]:
        """Void every written, unsettled pass of these hotkeys that their failures forfeit. The job's
        verdicts are read once per process (a pass written before a restart counts); after that, the
        passes this process wrote are enough. A pass in ``documents`` (a re-audit's failures, `reaudit_executor`)
        gets its document there, the void that re-audit would write: voids are create-only, and a "forfeited" one
        would leave no trace of the refusal that re-audit counted for a judge's restart to count again
        (`_count_restored`)."""
        writer = getattr(self._records, "write_voided", None)
        if not states or writer is None:
            return []
        if self._voided_ids is None:
            lister = getattr(self._records, "list_voided_ids", None)
            self._voided_ids = set(await lister(self._job_id)) if lister is not None else set()
        settlement = getattr(self._records, "read_settlement", None)
        settled = set(((await settlement(self._job_id))[0] or {}).get("settled") or ()) \
            if callable(settlement) else set()
        if not self._paid_loaded:
            await self._load_paid(settled)
        work: list[tuple[str, tuple[float, str], dict]] = []
        for hotkey, state in states.items():
            kept = []
            for paid in self._paid.get(hotkey, ()):
                received_at, sid = paid
                if sid in settled or sid in self._voided_ids:
                    continue
                if not forfeits(state, received_at):
                    kept.append(paid)
                    continue
                work.append((hotkey, paid, (documents or {}).get(sid) or {
                    "schema": VOIDED_SCHEMA, "submission_id": sid, "hotkey": hotkey,
                    "reason": "forfeited", "voided_at": now, "forfeit_before": state.forfeit_before}))
            self._paid[hotkey] = kept
        # In parallel: 2,077 written one at a time held the judge, and the audit card, for 7 min (2026-11-23).
        gate = asyncio.Semaphore(max(1, self.write_concurrency))

        async def void(document):
            async with gate:
                await writer(self._job_id, document["submission_id"], document)

        outcomes = await gather_owned((void(document) for _, _, document in work), return_exceptions=True)
        written = []
        for (hotkey, paid, document), outcome in zip(work, outcomes):
            if isinstance(outcome, BaseException):
                # Still owed: raised below, and the re-audit of the failure voids it again.
                self._paid[hotkey].append(paid)
                continue
            self._voided_ids.add(document["submission_id"])
            written.append(document)
        forfeited = [document["submission_id"] for document in written]
        # Before the status hears of them: it must not see a void while the ledger still counts its slot taken.
        await self._reopen_slots(forfeited)
        for document in written:
            self._report_voided(document["submission_id"], document)
        if forfeited:
            logger.warning("corpus job %s: %d unpaid pass(es) forfeited by confirmed failures of %s",
                           self._job_id, len(forfeited), ", ".join(sorted(states)))
        self._raise_first(outcomes)
        return forfeited

    async def _load_paid(self, settled: set[str]) -> None:
        """The job's unsettled passing verdicts written before this process (every hotkey: one read for all),
        READ_CONCURRENCY at a time (`_in_order`): only a pass's hotkey and receipt outlive its read (a task and a
        verdict per id held ~143 MiB for ~59k verdicts with read latency: synthetic benchmark, fake store)."""
        known = {sid for paid in self._paid.values() for _, sid in paid}
        ids = [sid for sid in await self._records.list_verdict_ids(self._job_id)
               if sid not in known and sid not in self._voided_ids and sid not in settled]

        async def one(sid):
            verdict = await self._records.read_verdict(self._job_id, sid)
            if verdict and verdict.get("passed") and isinstance(verdict.get("received_at"), (int, float)):
                return verdict.get("hotkey"), float(verdict["received_at"])
            return None

        for sid, paid in zip(ids, await _in_order(one, ids, READ_CONCURRENCY)):
            if paid is not None:
                self._paid.setdefault(paid[0], []).append((paid[1], sid))
        self._paid_loaded = True

    async def _reopen_reaudited(self, submission_ids: Sequence[str], *, drift: bool) -> None:
        """Called by the re-audit (`reaudit_executor`) with the drifts it voids, charged for frequent refusals or
        not, once every void is written or one raised (those whose void write returned), then with its penalised
        refusals once every void is written. Here only a drift's slot reopens, as a judging pass reopens every
        refused sample's (`_write`); a penalised refusal's reopens with its forfeit (q < 1, unsettled) or at the next
        start's reconcile. Never raises."""
        if drift:
            for submission_id in submission_ids:
                await self._reopen_slot(submission_id)

    async def reaudit_executor(self, executor_id: str) -> list[str]:
        """Re-audit on this GPU every pass written from a quarantined executor's
        scores that is unsettled or settled inside the hold window. A failure
        (confirmed by a second audit, as §7.2 asks) is charged to its miner as
        any failed audit is, and its submission is voided: not paid, unless it
        was already settled inside the hold window. A refusal without penalty
        (forced-draw drift) is voided uncharged, as a judging pass refuses it
        uncharged (`_audit_records_in_pass`), unless that pass would charge it
        for frequent refusals; charged or not, its slot reopens once every void
        is written, before the status hears of its void, as that pass reopens
        every refused sample's (`_write`). The draw counts take what that pass
        counts: each forced-draw refusal repeated as a refusal of its hotkey
        (`_recount_refusal`, in receipt order), and each pass confirmed that
        this process never counted as a passing audit (`_count_refusal`); a
        judge's restart counts every audit written before it first
        (`EvalAuditor.restore_scored`)."""
        # Its outcomes computed ahead are not taken either: those records are audited again by their pass.
        self._ahead = {sid: outcome for sid, outcome in self._ahead.items()
                       if executor_id not in (outcome.get("scored_by") or ())}
        sids = self._remote_scored.pop(executor_id, [])
        if not sids:
            return []
        now = self._clock()
        state, _ = await self._records.read_settlement(self._job_id) \
            if callable(getattr(self._records, "read_settlement", None)) else ({}, None)
        settled = set((state or {}).get("settled") or ())
        chosen = []
        for sid in dict.fromkeys(sids):
            if sid in settled:
                verdict = await self._records.read_verdict(self._job_id, sid)
                audited_at = float((verdict or {}).get("audited_at") or 0.0)
                if now - audited_at > self._params.hold_seconds:
                    continue
            chosen.append(sid)
        # Read and audited a slice at a time, a few slices at once (`_reaudit_in_slices`), each slice's confirmed
        # passes counted in it; every other effect below after the last slice, as after one audit of them all: a
        # confirmed failure keeps its hotkey and receipt, nothing else of its record.
        audited, confirmed = await self._reaudit_in_slices(chosen)
        failed = {sid: outcome for sid, (outcome, _, _) in confirmed.items()}
        held = {sid: (hotkey, received) for sid, (_, hotkey, received) in confirmed.items()}
        del confirmed
        drifts = {sid for sid, outcome in failed.items() if not outcome.get("penalty", True)}
        if failed:
            # In receipt order, as the judging passes that wrote them took them: the rule then charges the latest
            # drifts, whose forfeit (q < 1) reaches furthest. After a restart, the passes of an executor are listed in
            # verdict id order (`EvalAuditor.restore_scored`), which has nothing to do with time.
            failed = dict(sorted(failed.items(), key=lambda item: (held[item[0]][1] or 0.0, item[0])))
            for sid, outcome in failed.items():
                # Its judging pass counted a pass: a forced-draw refusal now, as a judging pass that refused it
                # counts one. A drift is charged if its hotkey is now refused far more often than the job's other
                # hotkeys, as that pass would charge it; a penalised refusal comes back as it is. After every
                # slice's passes are counted, as after one audit of them all.
                failed[sid] = self._recount_refusal(sid, held[sid][0], outcome)
            writer = getattr(self._records, "write_voided", None)
            documents = {sid: {"schema": VOIDED_SCHEMA, "submission_id": sid, "hotkey": held[sid][0],
                               "executor_id": executor_id, "reason": "executor_quarantined", "voided_at": now,
                               **outcome}
                         for sid, outcome in failed.items()}
            # A refusal without penalty (forced-draw drift) is no confirmed failure: no suspicion, no ban, no forfeit,
            # not even of its own pass. Still voided below: a judging pass would have refused it.
            uncharged = {sid for sid, outcome in failed.items() if not outcome.get("penalty", True)}
            if writer is not None:
                for sid in uncharged:
                    # Out of the stake before anything below awaits, so no decision meanwhile counts it. If the
                    # escalation or a void write raises, it stays unvoided and payable until a retry voids it, but
                    # out of the stake: its operator's later records are audited more often, never less, and a later
                    # forfeit still voids it (it stays in `_paid`).
                    self._unstake(sid)
            by_hotkey: dict[str, list[str]] = {}
            for sid in failed:
                if sid not in uncharged:
                    by_hotkey.setdefault(held[sid][0], []).append(sid)
            if by_hotkey:
                # Its forfeit writes this re-audit's own void for each of its failures it voids (`_void_forfeited`).
                await self._escalate(by_hotkey, now, {sid: held[sid][1] for sid in failed}, documents=documents)
            if writer is not None:
                landed: list[str] = []
                try:
                    for sid, document in documents.items():
                        await writer(self._job_id, sid, document)
                        if sid in uncharged:
                            # Out of the forfeit books: a later forfeit must not void it again (a list of the job's
                            # voids read later holds it).
                            if self._voided_ids is not None:
                                self._voided_ids.add(sid)
                            hotkey = held[sid][0]
                            if hotkey in self._paid:
                                self._paid[hotkey] = [paid for paid in self._paid[hotkey] if paid[1] != sid]
                        if sid in drifts:
                            landed.append(sid)
                        else:
                            self._report_voided(sid, document)
                finally:
                    if landed:
                        # Refused samples, charged for frequent refusals or not: their slots reopen once every void
                        # is written, or one raised (a slow ledger write must not hold back the next voids while the
                        # settler may pay them), and before the status hears of their voids, as a judging pass
                        # reopens every refused sample's (`_write`). A forfeit may have voided a pass and reopened its
                        # slot already: that of a charged failure of its hotkey or operator received at or after it,
                        # in this re-audit or in an earlier or concurrent judging pass or re-audit (a pass stays
                        # listed for its executor's re-audit, voided or not). Its void above was then refused
                        # (create-only), and this reopen changes nothing (idempotent per submission).
                        await self._reopen_reaudited(landed, drift=True)
                        for sid in landed:
                            self._report_voided(sid, documents[sid])
        logger.warning("corpus job %s: re-audited %d pass(es) scored by quarantined executor "
                       "%s; %d failed (%d uncharged)", self._job_id, audited, executor_id, len(failed),
                       sum(1 for outcome in failed.values() if not outcome.get("penalty", True)))
        await self._reopen_reaudited(sorted(set(failed) - drifts), drift=False)
        return sorted(failed)

    async def _reaudit_in_slices(self, chosen: list[str]) -> tuple[int, dict[str, tuple]]:
        """``_reaudit_slice`` over ``chosen`` in slices of at most REAUDIT_SLICE_RECORDS records and
        REAUDIT_SLICE_TOKENS audit tokens (`_audit_tokens`; a longer record alone), up to REAUDIT_SLICES_IN_FLIGHT of
        them read and audited at once: how many records were read, and the confirmed failures in the order of
        ``chosen``.

        A record's size is known once it is read, so each slice is filled as it is read: one record first, alone,
        then each worker takes the next ids of ``chosen`` in groups no larger than the room left in its slice at the
        size of the widest record the slice holds (an empty slice: the largest of the last group read;
        READ_CONCURRENCY at most), and closes the slice once that room is under one such record. Each record read
        joins the slice while it fits; the rest is left to the next slice any worker fills: a slice is cut at most
        one group past its end. Every id is read once; an unreadable one joins no slice. At most
        REAUDIT_SLICES_IN_FLIGHT slices' records are alive at once, besides what a group read past its slice. A
        slice's records need not be consecutive in ``chosen``, and the slices end in any order: the failures are
        returned in the order of ``chosen``."""
        spare: deque[tuple[str, dict, int]] = deque()      # read past a slice, for the next: (id, record, size)
        position, largest, audited = 0, 0, 0
        confirmed: dict[str, tuple] = {}

        async def read(count: int) -> None:
            nonlocal position, largest
            group = chosen[position:position + count]
            position += len(group)
            records = await self._read_all(group)
            sized = [(sid, records[sid], _audit_tokens(records[sid])) for sid in group if sid in records]
            del records
            if sized:
                largest = max(size for _, _, size in sized)
            spare.extend(sized)

        async def fill() -> dict[str, dict]:
            records: dict[str, dict] = {}
            tokens = widest = 0
            while True:
                while spare:
                    sid, record, size = spare[0]
                    if records and (len(records) >= REAUDIT_SLICE_RECORDS or tokens + size > REAUDIT_SLICE_TOKENS):
                        return records
                    spare.popleft()
                    records[sid] = record
                    tokens, widest = tokens + size, max(widest, size)
                if position >= len(chosen) or len(records) >= REAUDIT_SLICE_RECORDS:
                    return records
                # The next records sized as the widest one the slice holds, or as the last group's largest.
                expected, room = max(1, widest if records else largest), REAUDIT_SLICE_TOKENS - tokens
                if records and room < expected:
                    return records
                await read(min(REAUDIT_SLICE_RECORDS - len(records), max(1, room // expected), READ_CONCURRENCY))

        async def work() -> None:
            nonlocal audited
            while True:
                records = await fill()
                if not records:
                    return
                # `_reaudit_slice` empties the dict once the slice's first audit is done.
                count, found = await self._reaudit_slice(records)
                audited += count
                confirmed.update(found)

        while not spare and position < len(chosen):
            await read(1)           # a size to start from
        await gather_owned(work() for _ in range(max(1, REAUDIT_SLICES_IN_FLIGHT)))
        return audited, {sid: confirmed[sid] for sid in chosen if sid in confirmed}

    async def _reaudit_slice(self, records: dict[str, dict]) -> tuple[int, dict[str, tuple]]:
        """One slice of ``reaudit_executor``, read (id -> record; the dict is emptied once their first audit is
        done): how many records it held, and each failure a second audit, of its record alone, confirmed: (outcome,
        hotkey, receipt). Each pass it confirms, by its first audit or its second, is counted here, as a judging pass
        counts its final outcome (`_count_refusal`). A record that passes the first audit, packed with its slice, is
        dropped then (its hotkey kept to be counted); one that fails it, once audited alone."""
        ids = list(records)
        if not ids:
            return 0, {}
        outcomes = await self._audit_outcomes(list(records.values()), local=True)
        firsts = [(sid, outcome, records[sid] if isinstance(outcome, dict) and not outcome["passed"]
                   else records[sid]["hotkey"]) for sid, outcome in zip(ids, outcomes)]
        records.clear()
        del outcomes
        confirmed: dict[str, tuple] = {}
        for k, (sid, outcome, kept) in enumerate(firsts):
            firsts[k], hotkey = None, kept
            if isinstance(outcome, dict) and not outcome["passed"]:
                record, hotkey = kept, kept["hotkey"]
                again = (await self._audit_outcomes([record], local=True))[0]
                if isinstance(again, dict) and not again["passed"]:
                    confirmed[sid] = (again, hotkey, self._received(sid, record))
                    continue
                outcome = again
            if isinstance(outcome, dict) and outcome["passed"]:
                # Counted once per submission, as its judging pass counted it (`_count_refusal`): a pass this process
                # counted already, judged here or counted by a restart (`EvalAuditor.restore_scored`), stays as it is;
                # the drifts are counted after the last slice. A pass's count decides nothing (only a refusal is ever
                # charged), so the order the slices in flight end in changes no count.
                self._count_refusal(sid, hotkey, outcome)
        return len(ids), confirmed

    async def _randomness_for(self, round_number: int) -> str | None:
        """The drand randomness of a round, lowercased, or None (fetch error,
        malformed): the caller then audits. A round that just failed is not
        refetched for NEGATIVE_BEACON_CACHE_SECONDS -- every sampled
        submission whose draw lands on that round would otherwise repeat the
        same failing network call, one per judging pass."""
        randomness = self._randomness.get(round_number)
        if randomness is not None:
            return randomness
        failed_at = self._failed_rounds.get(round_number)
        if failed_at is not None and self._clock() - failed_at < self._negative_window(round_number):
            return None
        if round_number in self._raced:
            return None  # failed already in this pass
        self._raced.add(round_number)
        return await self._fetch_round(round_number)

    async def _fetch_round(self, round_number: int, *, timed: bool = True) -> str | None:
        """One race for a round; the randomness is cached, a failure noted."""
        randomness = None
        try:
            with (self._timed("drand") if timed else contextlib.nullcontext()):
                value = await self._in("beacon", self._beacon, round_number)
        except Exception:
            logger.warning("drand round %d unavailable; auditing", round_number, exc_info=True)
            value = None
        if isinstance(value, str) and _HEX64.fullmatch(value.lower()):
            randomness = self._randomness[round_number] = value.lower()
            self._failed_rounds.pop(round_number, None)
        else:
            if value is not None:
                logger.error("drand round %d gave malformed randomness %r; auditing",
                             round_number, value)
            self._failed_rounds[round_number] = self._clock()
        return randomness

    def _negative_window(self, round_number: int) -> float:
        try:
            old = int(self._round_at(self._clock())) - round_number > OLD_ROUND_ROUNDS
        except Exception:
            old = False
        return OLD_ROUND_NEGATIVE_CACHE_SECONDS if old else NEGATIVE_BEACON_CACHE_SECONDS

    async def _prefetch_rounds(self, submission_ids, now: float, states: dict) -> int:
        """Fetch together the drand rounds _decide will ask for one by one; it
        then reads them from the cache. A round that fails is not raced again
        this pass (``_raced``). Returns how many rounds were raced."""
        if not self._sampled() or self._beacon is None or self._round_at is None:
            return 0
        rounds, cached = set(), set()
        for sid in submission_ids:
            hotkey, received_at, _ = self._meta[sid]
            if effective_state(states[hotkey], now, self._params) != "sampled":
                continue
            try:
                round_number = int(self._round_at(received_at)) + 1
                if int(self._round_at(now - BEACON_GRACE_SECONDS)) <= round_number:
                    continue  # not out yet: _decide calls it undecidable
            except Exception:
                return 0
            failed_at = self._failed_rounds.get(round_number)
            if round_number in self._randomness:
                cached.add(round_number)
            elif (round_number not in self._raced
                    and (failed_at is None
                         or now - failed_at >= self._negative_window(round_number))):
                rounds.add(round_number)
        gate = asyncio.Semaphore(DRAND_CONCURRENCY)

        async def one(round_number):
            async with gate:
                await self._randomness_for(round_number)

        await gather_owned(one(r) for r in sorted(rounds))
        self._pass_rounds[0] += len(cached) + len(rounds)
        self._pass_rounds[1] += len(cached)
        return len(rounds)

    async def _decide(self, submission_id: str, now: float,
                      state: MinerState) -> tuple[str, dict | None]:
        """decision() for one known record, with its draw; "undecidable" while
        its draw round is not out yet (the rescan comes back for it)."""
        hotkey, received_at, _ = self._meta[submission_id]
        randomness, draw, recent = None, None, 0
        # Its lease's audit share (a contract order), else the job's.
        params = self._params_of(submission_id)
        if params.q < 1.0 and effective_state(state, now, self._params) == "sampled":
            if not self._seeded:
                await self._seed(await self.pending_ids())
            # The stake needs the draw first (a drawn record is audited whatever it holds).
            staked = self.stake_at_receipt and self._stake_applies(submission_id)
            recent = math.inf if staked else self._recent(hotkey, now)
            if (recent >= 1.0 / params.q and self._beacon is not None
                    and self._round_at is not None):
                # round_at(t) is the first round published strictly after t;
                # one more round keeps the miner signing before its
                # randomness exists even with our clock a period behind (§6).
                # It may raise -- the drand chain's genesis/period can still
                # be unresolved (a lazy `round_at` retries on its own
                # schedule) -- caught here rather than propagated, so an
                # unresolved chain audits this submission (randomness stays
                # None below, decision() then reads that as "audit") instead
                # of crashing the whole batch out of the drain loop.
                try:
                    round_number = int(self._round_at(received_at)) + 1
                    round_not_out_yet = int(self._round_at(now - BEACON_GRACE_SECONDS)) <= round_number
                except Exception:
                    logger.warning(
                        "round_at unavailable for %s; auditing", submission_id[:12],
                        exc_info=True,
                    )
                else:
                    if round_not_out_yet:
                        return "undecidable", None
                    randomness = await self._randomness_for(round_number)
                    if randomness is not None:
                        draw = {"round": round_number, "q": params.q,
                                "drawn": drawn(randomness, submission_id, params.q)}
                        if not draw["drawn"] and submission_id not in self._judged:
                            self._undrawn.add(submission_id)
            if staked:
                recent = self._stake_of(submission_id, now) if draw is not None else 0
        choice = decision(state, params=params, now=now, received_at=received_at,
                          recent_submissions=recent, randomness_hex=randomness,
                          submission_id=submission_id, slack_seconds=self._accept_slack)
        reason = None
        if choice == "wait" and self._close_released(self._operator(hotkey)):
            choice = "pass_unaudited"
            self._choices["close_released"] += 1
        if choice == "pass_unaudited" and self._short_draw(submission_id):
            # Never paid unaudited: its refusal is not charged, so only an audit stops a cheap short sample.
            choice, reason = "audit", "short"
        if choice == "audit" and getattr(self, "_audit_reason_of", None) is not None:
            self._audit_reason_of[submission_id] = reason or self._audit_reason(
                state, now, recent, randomness, draw, staked=self.stake_at_receipt and self._stake_applies(
                    submission_id), q=params.q)
        if self.stake_at_receipt and choice in ("wait", "pass_unaudited"):
            self._count_forfeitable(submission_id, held=True)
        return choice, draw

    def _audit_reason(self, state: MinerState, now: float, recent: float, randomness: str | None,
                      draw: dict | None, *, staked: bool, q: float | None = None) -> str:
        """Which rule of decision() audits a record: its hotkey's standing, a full audit (q = 1), the slow-hotkey
        rule on its operator's stake or on its hotkey's arrivals, no randomness, or the draw."""
        standing = effective_state(state, now, self._params)
        if standing in ("probation", "suspect"):
            return standing
        q = self._params.q if q is None else q
        if q >= 1.0:
            return "full"
        if staked and draw is None:
            return "no_randomness"  # the stake is counted only once the draw is known
        if recent < 1.0 / q:
            return "slow_stake" if staked else "slow_arrivals"
        if randomness is None or draw is None:
            return "no_randomness"
        return "drawn"

    def _short_draw(self, submission_id: str) -> bool:
        """Whether a forced-draw record holds a completion too short for its refusal to be charged."""
        from reliquary.corpus.eval_draw import EVAL_CHARGE_MIN_POSITIONS

        shortest = self._shortest.get(submission_id) if getattr(self, "_draw_job", None) is not None else None
        return shortest is not None and shortest < EVAL_CHARGE_MIN_POSITIONS

    async def _judge_once(self, submission_ids: list[str]) -> set[str]:
        now = self._clock()
        self._released_open = self._close_open_operators(self._covered())
        # The backward audit and the rescan bring a caught hotkey's records back.
        submission_ids = [sid for sid in submission_ids if sid not in self._judged]
        for submission_id in submission_ids:
            # This pass's word on when to judge it again replaces an earlier one.
            self._next_due.pop(submission_id, None)
        # A parked record cooling down is not tried in this pass, nor in its backward audit: judged again once due.
        cooling = {sid: at for sid in submission_ids if (at := self._parked_wait(sid, now)) is not None}
        if cooling:
            self._next_due.update(cooling)
            self._choices["parked_cooling"] += len(cooling)
            submission_ids = [sid for sid in submission_ids if sid not in cooling]
        read: dict[str, dict] = {}
        read.update(await self._read_all(
            [sid for sid in submission_ids if sid not in self._meta]))
        known = [sid for sid in dict.fromkeys(submission_ids) if sid in self._meta]
        if self.stake_at_receipt:
            # Oldest first: a record's stake counts the earlier ones this pass leaves unaudited.
            known.sort(key=lambda sid: self._meta[sid][1])
        states = await self._states({self._meta[sid][0] for sid in known}, now)
        # What the audit ahead reads to send a probation hotkey's records before their pass.
        self._state_cache.update(states)
        await self._learn_shortest(known, states, now)

        audit_ids, draws, unaudited, voided = [], {}, [], []
        # Per operator, (receipt, when it next changes, id) of its parked siblings cooling down (`_parked_wait`).
        parked_siblings: dict[str, list[tuple[float, float, str]]] = {}
        # Per operator (`_operator`: the hotkey alone unless its coldkey is known), arrival times of records whose
        # draw round is not out yet. Every guard below that keeps a record unpaid until the records that could
        # catch it are decided spans its operator, as its stake does (`_stake_of`).
        undecided: dict[str, list[float]] = {}
        with self._timed("decide"):
            rounds_needed = await self._prefetch_rounds(known, now, states)
        for submission_id in known:
            hotkey, received_at, _ = self._meta[submission_id]
            with self._timed("decide"):
                choice, draw = await self._decide(submission_id, now, states[hotkey])
            self._choices[choice] += 1
            if choice == "audit":
                audit_ids.append(submission_id)
                if draw is not None:
                    draws[submission_id] = draw
            elif choice == "pass_unaudited":
                unaudited.append((submission_id, draw))
            elif choice == "void_banned":
                voided.append(submission_id)
            elif choice == "undecidable":
                undecided.setdefault(self._operator(hotkey), []).append(received_at)
                self._next_due[submission_id] = self._retry_at(hotkey, now, self._q_of(submission_id))
            elif choice == "wait":
                self._next_due[submission_id] = self._wait_until(submission_id, now)

        if not unaudited:
            logger.info("corpus judge pass started: job=%s ids=%d payable=0 payable_waiting=0 "
                        "siblings=0 rounds_needed=%d rounds_cached=%d/%d", self._job_id,
                        len(known), rounds_needed, self._pass_rounds[1], self._pass_rounds[0])
        covered: float | None = math.inf
        if unaudited:
            # Sampled BEFORE the siblings are collected: only what was enqueued
            # by then is considered, so only that may vouch for X (a listing
            # finishing mid-pass must not).
            covered = self._covered()
            # Queue lag can exceed the hold: a drawn sibling received within X's
            # hold may still sit in the queue. Decide every such sibling now and
            # audit the drawn ones in this pass, so a failure among them reaches
            # X through the same-pass guard below instead of after X is paid.
            await self._read_all(sorted(
                sid for sid in self._queued | self._unreadable
                if sid not in self._meta and sid not in self._judged))
            in_pass = set(known)
            # A sibling known undrawn decides "wait" or "pass_unaudited" here:
            # its hotkey's state and recent count are X's, its draw is fixed.
            # Siblings are the operator's records, whichever of its hotkeys.
            # A parked record past its give-up is no sibling any more (`_left_out_of_close`).
            candidates = {}
            for operator in {self._operator(self._meta[sid][0]) for sid, _ in unaudited}:
                candidates[operator] = sorted(
                    (self._meta[sid][1], sid) for member in self._members.get(operator, ())
                    for sid in self._unjudged.get(member, ())
                    if sid not in in_pass and sid not in self._undrawn and not self._left_out_of_close(sid, now))
            # The oldest payable records first, while their siblings fit the
            # pass; the others wait for the next passes (nothing is paid early).
            hold_end: dict[str, float] = {}
            taken: dict[str, int] = {}
            # Per hotkey cut short: the receipt of its first sibling not decided.
            horizon: dict[str, float] = {}
            kept, waiting = [], []
            for submission_id, draw in sorted(unaudited, key=lambda u: self._meta[u[0]][1]):
                hotkey, received_at, _ = self._meta[submission_id]
                operator = self._operator(hotkey)
                until = max(hold_end.get(operator, 0.0), received_at + self._reach(operator))
                count = bisect.bisect_right(candidates[operator], (until, "\uffff"))
                grown = sum(taken.values()) - taken.get(operator, 0) + count
                if grown > PASS_SIBLINGS:
                    if not hold_end:
                        # Even the oldest does not fit: decide the first of its
                        # siblings now (their draws become known, the undrawn
                        # leave its set) and pay it in a later pass. Only what
                        # lies before the first sibling left out is decided.
                        hold_end[operator], taken[operator] = until, PASS_SIBLINGS
                        horizon[operator] = candidates[operator][PASS_SIBLINGS][0]
                    waiting.append(submission_id)
                    continue
                hold_end[operator], taken[operator] = until, count
                kept.append((submission_id, draw))
            for submission_id in waiting:
                self._next_due[submission_id] = now
            unaudited = [u for u in unaudited if u in kept]
            siblings = {operator: [sid for _, sid in candidates[operator][:taken[operator]]]
                        for operator in hold_end}
            # A sibling of another hotkey of the operator is decided under its own hotkey's state.
            states.update(await self._states(
                {self._meta[sid][0] for sids in siblings.values() for sid in sids} - set(states), now))
            with self._timed("decide"):
                rounds_needed += await self._prefetch_rounds(
                    [sid for sids in siblings.values() for sid in sids], now, states)
            logger.info("corpus judge pass started: job=%s ids=%d payable=%d payable_waiting=%d "
                        "siblings=%d rounds_needed=%d rounds_cached=%d/%d", self._job_id,
                        len(known), len(kept), len(waiting), sum(taken.values()), rounds_needed,
                        self._pass_rounds[1], self._pass_rounds[0])
            await self._learn_shortest([sid for sids in siblings.values() for sid in sids], states, now)
            reused: list[tuple[str, dict | None]] = []
            for operator, sids in siblings.items():
                for sid in sids:
                    at = self._parked_wait(sid, now)
                    if at is not None:
                        # Parked, cooling down: undecided until it is tried again (or let go of the close).
                        self._choices["sibling_parked"] += 1
                        parked_siblings.setdefault(operator, []).append((self._meta[sid][1], at, sid))
                        continue
                    with self._timed("decide"):
                        choice, draw = await self._decide(sid, now, states[self._meta[sid][0]])
                    self._choices["sibling_" + choice] += 1
                    if choice == "audit":
                        audit_ids.append(sid)
                        if draw is not None:
                            draws[sid] = draw
                    elif choice == "undecidable":
                        undecided.setdefault(operator, []).append(self._meta[sid][1])
                    elif (choice == "pass_unaudited"
                          and (self._meta[sid][1] + self._reach(operator)
                               < horizon[operator] if operator in horizon
                               else self._meta[sid][1] + self._reach(operator)
                               <= hold_end[operator])):
                        # Payable, and every sibling that could catch it is
                        # decided in this pass too (its hold ends inside the
                        # window): paid here under the same guards, not decided
                        # again by a later pass.
                        reused.append((sid, draw))
            self._choices["sibling_payable"] += len(reused)
            unaudited = unaudited + reused

        # The pass's budget: the oldest audits first, the rest in later passes.
        # An operator with a deferred audit pays nothing unaudited this pass (the
        # deferred one may be the drawn sibling that would catch it).
        audit_ids, later = self._within_budget(audit_ids, set(submission_ids))
        # Per operator, the oldest receipt among its deferred audits: a record
        # whose hold reaches it waits; an older one does not.
        deferred_from: dict[str, float] = {}
        for sid in later:
            hotkey, received_at, _ = self._meta[sid]
            operator = self._operator(hotkey)
            deferred_from[operator] = min(deferred_from.get(operator, math.inf), received_at)
        for sid in later:
            self._next_due[sid] = now
            self._schedule(sid, now)

        failed: set[str] = set()
        errored: set[str] = set()
        pairs: list[tuple[str, dict]] = []
        if audit_ids:
            # Known records (seeded, siblings) are not in `read`: fetched together.
            read.update(await self._read_all([sid for sid in audit_ids if sid not in read]))
            records = [read.get(sid) for sid in audit_ids]
            pairs = [(sid, r) for sid, r in zip(audit_ids, records) if r is not None]
            errored = {self._operator(self._meta[sid][0]) for sid, r in zip(audit_ids, records) if r is None}
        # Nothing the audit does reads the store: what is unreadable is known now.
        unreadable = bool(self._unreadable)
        if unaudited and unreadable:
            logger.error(
                "%d pending corpus record(s) unreadable (e.g. %s); every unaudited pass "
                "waits until they read or get a verdict",
                len(self._unreadable), min(self._unreadable)[:12])
        if unaudited:
            # And again now: the lesser of the two (a new front since resets it).
            after = self._covered()
            covered = None if covered is None or after is None else min(covered, after)
        uncovered = 0
        audited_operators = {self._operator(self._meta[sid][0]) for sid in audit_ids}
        early, late = [], []
        for submission_id, draw in unaudited:
            hotkey, received_at, token_count = self._meta[submission_id]
            operator = self._operator(hotkey)
            # Wait while a sibling that could still catch this record is
            # undecided or hit a validator error this pass, or while any
            # pending record is unreadable (its hotkey could be this one).
            if unreadable or operator in errored:
                continue  # judged again at the next rescan
            reach = self._reach(operator)
            if not (reach == math.inf and covered is not None) and not self._covers(covered, received_at):
                # A sibling the front accepted may not have been handed over
                # yet: as with an unreadable record, it could catch this one.
                uncovered += 1
                if covered is not None:
                    self._next_due[submission_id] = self._retry_at(hotkey, now, self._q_of(submission_id))
                continue
            if (operator in deferred_from and deferred_from[operator] <= received_at + reach) or any(
                    t <= received_at + reach
                    for t in undecided.get(operator, ())):
                self._next_due[submission_id] = self._retry_at(hotkey, now, self._q_of(submission_id))
                continue
            parked_until = [(at, sid) for t, at, sid in parked_siblings.get(operator, ())
                            if t <= received_at + reach]
            if parked_until:
                # A parked sibling could still catch it: judged again when that sibling is tried or let go, or as soon
                # as it is decided (`_note_held`).
                self._next_due[submission_id] = max(now, min(at for at, _ in parked_until))
                self._note_held(submission_id, [sid for _, sid in parked_until])
                continue
            paid = {"passed": True, "audited": False, "reason": None, **_WORST_ZERO}
            if forfeits(states[hotkey], received_at):
                paid = dict(_FORFEITED)
            verdict = (submission_id, self._verdict(submission_id, hotkey, token_count, paid, draw))
            # No record of this operator is audited in this pass, so no failure
            # or error of it can come from the audit: written alongside it.
            (late if operator in audited_operators else early).append(verdict)
        if uncovered:
            logger.warning("corpus job %s: arrival feed covers up to %s; %d unaudited pass(es) "
                           "wait", self._job_id, "nothing" if covered is None
                           else f"{now - covered:.0f} s ago", uncovered)
        for submission_id in voided:
            hotkey, _, token_count = self._meta[submission_id]
            early.append((submission_id, self._verdict(
                submission_id, hotkey, token_count, dict(_BANNED_VOID), None)))
        alongside = asyncio.ensure_future(self._write_all(early))
        try:
            if pairs:
                with self._timed("audit"):
                    results, failed = await self._audit_records(
                        [sid for sid, _ in pairs], [r for _, r in pairs], draws,
                        deferred=self._deferred)
                # A parked record past its give-up holds nobody's pass, even when it parks again here.
                errored |= {self._operator(r["hotkey"]) for (sid, r), result in zip(pairs, results)
                            if result is None and not self._left_out_of_close(sid, now)}
        finally:
            landed = await alongside
        failed_operators = {self._operator(hotkey) for hotkey in failed}
        # After the audits and escalations are durable, as before.
        landed += await self._write_all([
            (sid, verdict) for sid, verdict in late
            # A failed operator is suspect now: the backward audit decides its records.
            if self._operator(verdict["hotkey"]) not in failed_operators
            and self._operator(verdict["hotkey"]) not in errored])
        # Raised by judge_many once the backward audit of `failed` has run.
        self._deferred.extend(r for r in landed if isinstance(r, BaseException))
        return failed

    def _within_budget(self, audit_ids: list[str], in_pass: set[str]) -> tuple[list[str], list[str]]:
        """The audits this pass makes (oldest first, at least one) and those
        over PASS_AUDIT_ROWS / PASS_AUDIT_TOKENS, left for the next passes."""
        if not audit_ids:
            return [], []
        order = sorted(dict.fromkeys(audit_ids), key=lambda sid: (self._meta[sid][1], sid))
        kept, tokens = [], 0
        for sid in order:
            size = int(self._meta[sid][2])
            if kept and (len(kept) >= PASS_AUDIT_ROWS or tokens + size > PASS_AUDIT_TOKENS):
                break
            kept.append(sid)
            tokens += size
        later = order[len(kept):]
        if later:
            self._choices["audit_deferred"] += len(later)
            logger.info("corpus job %s: pass audits %d record(s) (%d tokens); %d deferred to the "
                        "next passes", self._job_id, len(kept), tokens, len(later))
        keep = set(kept)
        return [sid for sid in audit_ids if sid in keep], later

    async def judge_many(self, submission_ids: list[str]) -> None:
        """Decide each record: audit now, wait out its hold, pass it unaudited, or
        void it for a ban; then audit backwards after every confirmed failure."""
        start = time.monotonic()
        self._next_due.clear()
        self._deferred = []
        self._raced = set()
        self._pass_rounds = [0, 0]
        try:
            tried: set[str] = set()
            failed = await self._judge_once(list(submission_ids))
            # At q = 1 every held record is already being audited on arrival.
            while failed and self._sampled():
                # §7.2: every record of a hotkey just found cheating that has no
                # verdict yet is audited (it is suspect now) before it can be paid.
                # From memory, never a listing (670-850 s a pass at 146k pending,
                # 2026-10-03): every pending record this process knows -- seeded at
                # start, enqueued since, listed every FULL_RESCAN_SECONDS. One not
                # known yet is decided when it arrives, under the suspect state.
                pending = [sid for sid in dict.fromkeys(
                    (*self._meta, *self._unreadable, *self._queued)) if sid not in self._judged]
                await self._read_all([sid for sid in pending if sid not in self._meta])
                # Each held record once per pass: one whose verdict did not land (a write error) waits for
                # the next pass, instead of being audited again here forever while the queue waits.
                failed_operators = {self._operator(hotkey) for hotkey in failed}
                held = [sid for sid in pending if sid in self._meta
                        and self._operator(self._meta[sid][0]) in failed_operators and sid not in tried]
                tried.update(held)
                if not held:
                    break
                failed = await self._judge_once(held)
            # A write that failed leaves its record pending; raised only now, so
            # it never kept a caught hotkey's held records from their audit.
            self._raise_first(self._deferred)
        finally:
            # decide includes drand; audit includes gpu_wait, forward and the writes of
            # audited verdicts; drand sums its concurrent fetches, the others are wall time.
            logger.info(
                "corpus judge pass: job=%s ids=%d total=%.1fs list=%.1fs read=%.1fs "
                "state=%.1fs decide=%.1fs drand=%.1fs audit=%.1fs gpu_wait=%.1fs "
                "forward=%.1fs write=%.1fs choices=%s audit_reasons_total=%s ahead_wasted_total=%d",
                self._job_id, len(submission_ids), time.monotonic() - start,
                *(self._phase[p] for p in ("list", "read", "state", "decide", "drand", "audit",
                                           "gpu_wait", "forward", "write")),
                dict(self._choices), dict(getattr(self, "audit_reasons", {})), getattr(self, "ahead_wasted", 0))
            self._phase.clear()
            self._choices.clear()

    async def audit(self, submission_id: str) -> dict | None:
        results = await self.audit_many([submission_id])
        return results[0] if results else None

    def _known_pending(self) -> list[str]:
        """Pending records this process knows of: read and not judged, or unreadable."""
        return [sid for sid in (*self._meta, *self._unreadable) if sid not in self._judged]

    async def _rescan_once(self, *, full: bool) -> None:
        # Only what is not scheduled yet: a record waiting out its hold keeps its time.
        pending = await self.pending_ids() if full else self._known_pending()
        for submission_id in pending:
            self.enqueue(submission_id, live=False)
        lag = self.queue_lag(pending)
        # An undrawn record waits one hold plus the accept slack by design;
        # far beyond that, the auditor is not keeping up with the traffic.
        level = (logging.WARNING if lag is not None
                 and lag > self._params.hold_seconds + self._accept_slack
                 + 2 * self._rescan_every
                 else logging.INFO)
        logger.log(level, "corpus audit queue lag: %d pending, oldest received %s s ago",
                   len(pending), "-" if lag is None else f"{lag:.0f}")

    async def rescan_store(self) -> None:
        """List the store now and schedule every pending record not yet
        scheduled (the arrival feed's net after a front restart)."""
        await self._rescan_once(full=True)

    async def _rescan_forever(self) -> None:
        # The retry for an id whose audit failed or that was waiting out its
        # hold: from memory every period, from a store listing every
        # FULL_RESCAN_SECONDS as the net for anything the route did not hand over.
        last_full = time.monotonic()
        while True:
            await asyncio.sleep(self._rescan_every)
            full = time.monotonic() - last_full >= FULL_RESCAN_SECONDS
            try:
                await self._rescan_once(full=full)
                if full:
                    last_full = time.monotonic()
            except Exception:
                logger.exception("corpus pending rescan failed; retrying next period")

    async def _seed(self, pending: list[str]) -> None:
        """Read every pending record once, for the hold window's arrivals. In
        slices: only the arrival times are kept, so 50k records read after a
        restart are never all in memory at once."""
        unread = [sid for sid in pending if sid not in self._meta]
        reader = getattr(self._records, "read_submission_meta", None)
        started = time.monotonic()
        for i in range(0, len(unread), SEED_SLICE_IDS):
            if reader is not None:
                # The tail of each record (hotkey, arrival, size), never the
                # whole: a restart on 122k records read 12-24 GB before (2026-10-02).
                await self._read_meta_all(unread[i:i + SEED_SLICE_IDS], reader)
            else:
                await self._read_all(unread[i:i + SEED_SLICE_IDS])
            if (i // SEED_SLICE_IDS) % 10 == 9:
                logger.info("corpus job %s: seeded %d/%d pending record(s) in %.0f s",
                            self._job_id, min(i + SEED_SLICE_IDS, len(unread)), len(unread),
                            time.monotonic() - started)
        if unread:
            logger.info("corpus job %s: seeded %d pending record(s) in %.0f s (%s)", self._job_id,
                        len(unread), time.monotonic() - started,
                        "metadata" if reader is not None else "whole records")
        self._seeded = True

    async def _start(self) -> None:
        """List the job once, read every pending record (the hold window's
        arrivals, which the first sampled decision needs) and schedule them all
        now: the first passes then take them oldest first."""
        pending = await self.pending_ids()
        await self._seed(pending)
        self._restart_backlog.update(pending)
        # All due at one instant, so the heap takes them by arrival: each enqueue read its own clock, a few µs
        # apart, and the first passes took them in listing (hash) order. A record decided before its operator's
        # earlier records then found no stake and was audited (2026-11-19: 789 slow-stake audits after a restart).
        now = self._clock()
        for submission_id in pending:
            if submission_id not in self._queued and submission_id not in self._judged:
                self._schedule(submission_id, now)

    async def _next_batch(self) -> list[str]:
        """The due ids, at most RUN_BATCH_IDS, once at least one is due."""
        idle = time.monotonic()
        while True:
            batch = self._take_due(self._clock(), RUN_BATCH_IDS)
            if batch:
                if time.monotonic() - idle > 5.0:
                    logger.info("corpus auditor idle %.1fs waiting for work",
                                time.monotonic() - idle)
                return batch
            wait = self._heap[0][0] - self._clock() if self._heap else self._rescan_every
            if self._wake is None:
                self._wake = asyncio.Event()
            self._wake.clear()
            # An enqueue wakes it early; a long wait is capped so a clock that
            # jumped is noticed within one rescan period.
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._wake.wait(),
                                       timeout=min(max(wait, 0.01), self._rescan_every))

    def _rounds_wanted(self, now: float) -> list[int]:
        """Rounds the pending records' draws use, out and not cached nor
        failed lately, oldest first (their records are judged first)."""
        try:
            out = int(self._round_at(now - BEACON_GRACE_SECONDS))
            rounds = {int(self._round_at(received_at)) + 1
                      for sid, (_, received_at, _) in list(self._meta.items())
                      if sid not in self._judged}
        except Exception:
            return []
        wanted = []
        for round_number in sorted(rounds):
            if round_number >= out or round_number in self._randomness:
                continue
            failed_at = self._failed_rounds.get(round_number)
            if failed_at is not None and now - failed_at < self._negative_window(round_number):
                continue
            wanted.append(round_number)
        return wanted

    async def _prefetch_forever(self) -> None:
        """Fill the beacon cache ahead of the passes: PREFETCH_ROUNDS at a time,
        PREFETCH_CONCURRENCY in flight, resting once every pending round is cached."""
        gate = asyncio.Semaphore(PREFETCH_CONCURRENCY)

        async def one(round_number):
            async with gate:
                if round_number not in self._randomness:
                    await self._fetch_round(round_number, timed=False)

        scanned = (-1, -math.inf)
        while True:
            try:
                # One scan of the pending index, then its rounds in batches; the
                # scan again only once records arrived (or a minute passed, for
                # rounds whose failure has aged out).
                if (len(self._meta), ) == scanned[:1] and self._clock() - scanned[1] < 60.0:
                    await asyncio.sleep(PREFETCH_IDLE_SECONDS)
                    continue
                scanned = (len(self._meta), self._clock())
                # One round_at per pending record: off the event loop.
                wanted = await asyncio.to_thread(self._rounds_wanted, self._clock())
                for i in range(0, len(wanted), PREFETCH_ROUNDS):
                    await gather_owned(one(r) for r in wanted[i:i + PREFETCH_ROUNDS])
                if wanted:
                    logger.info("corpus job %s: drand prefetch fetched %d round(s) (%d cached)",
                                self._job_id, len(wanted), len(self._randomness))
            except Exception:
                logger.exception("corpus drand prefetch failed; retrying")
            await asyncio.sleep(PREFETCH_IDLE_SECONDS)

    async def run(self) -> None:
        await self._start()
        self.seeded.set()
        reconcile = (asyncio.create_task(self._reconcile_quietly()) if self._slot_store is not None else None)
        rescan = asyncio.create_task(self._rescan_forever())
        ahead = asyncio.create_task(self._audit_ahead_forever()) if self._remote is not None else None
        intake = asyncio.create_task(self._intake_forever()) if EAGER_INTAKE else None
        prefetch = (asyncio.create_task(self._prefetch_forever())
                    if self._prefetch and self._sampled() and self._beacon is not None
                    and self._round_at is not None else None)
        try:
            while True:
                batch = await self._next_batch()
                try:
                    await self.judge_many(batch)
                except Exception:
                    # A store hiccup (e.g. a transient ConnectionError) must not kill
                    # the drain loop: the submissions stay pending and are
                    # judged again at the next rescan period.
                    logger.exception("corpus audit of a batch crashed the drain loop")
                finally:
                    self._reschedule(batch)
                if self._validator_errors >= self._max_validator_errors:
                    # Spec §6: a validator-side fault stops the worker loudly. A
                    # process that looks healthy while paying nobody is worse.
                    logger.critical(
                        "corpus audit failed on the validator %d times in a row; stopping",
                        self._validator_errors,
                    )
                    raise CorpusAuditorHalted(
                        f"{self._validator_errors} consecutive validator-side audit errors"
                    )
        finally:
            others = [t for t in (prefetch, reconcile, ahead, intake, *set(self._ahead_flight.values()))
                      if t is not None]
            for task in (rescan, *others):
                task.cancel()
            await asyncio.gather(rescan, *others, return_exceptions=True)


def _audit_tokens(record: Mapping) -> int:
    """The tokens a record's audit items hold (`_prepare`; what `_lease_units` bounds a lease by): the prompt once
    per completion with each completion's tokens, or a trajectory's prompt and tokens. The prompt is counted by the
    record's ``prompt_token_count``, or else by the UTF-8 length of its text (a byte-level token spells at least a
    byte). A malformed record counts its ``token_count``."""
    try:
        completions = record["completions"]
        if record.get("schema") == RECORD_SCHEMA_V2:
            return sum(len(completion["prompt_tokens"]) + len(completion["tokens"]) for completion in completions)
        prompt = record.get("prompt_token_count")
        if not isinstance(prompt, int):
            prompt = len(record["rendered_prompt"].encode())
        return sum(prompt + len(completion["tokens"]) for completion in completions)
    except (KeyError, TypeError, AttributeError):
        count = record.get("token_count")
        return count if isinstance(count, int) else 0


async def _in_order(call: Callable, items: Sequence, workers: int) -> list:
    """``await call(item)`` for each of ``items``, ``workers`` at once, the results in their order: as many tasks
    as workers, each taking the next item once its call returns. Bounded as a slice at a time is, but a slow call
    holds up one worker, never every call of its slice (`RECONCILE_SLICE_IDS`'s slices wait on their slowest)."""
    results: list = [None] * len(items)
    indexes = iter(range(len(items)))

    async def work():
        for k in indexes:
            results[k] = await call(items[k])

    await gather_owned(work() for _ in range(min(max(1, workers), len(items))))
    return results


async def failed_verdicts(records, job_id: str, ids: list[str]) -> list[str]:
    """The ids among ``ids`` whose verdict failed or whose record was voided, in their order: read RECONCILE_READS
    at a time, RECONCILE_SLICE_IDS scheduled at once. A task per id held ~83-143 MiB for ~59k verdicts with read
    latency, by Python version, measured in a synthetic benchmark (fake store, synthetic records)."""
    lister = getattr(records, "list_voided_ids", None)
    voided = set(await lister(job_id)) if lister is not None else set()
    gate = asyncio.Semaphore(RECONCILE_READS)

    async def failed(submission_id):
        async with gate:
            verdict = await records.read_verdict(job_id, submission_id)
        return bool(verdict) and (not verdict.get("passed") or submission_id in voided)

    found = []
    for start in range(0, len(ids), RECONCILE_SLICE_IDS):
        part = ids[start:start + RECONCILE_SLICE_IDS]
        outcomes = await asyncio.gather(*(failed(sid) for sid in part))
        found.extend(sid for sid, out in zip(part, outcomes) if out)
    return found


async def unrecorded_failures(records, job_id: str, store, job) -> tuple[list[str], list[str]]:
    """Every failed or voided id of the job (``failed_verdicts`` of all its verdicts), and, in the same order, those
    its ledger may not record yet: the only ones a reconcile reads, so a judge start does not read every failed
    record of every open order again. A failed ledger write's log line counts only these.

    The skip assumes that a failure is recorded at its own record's prompt, under its id's first 12 hex; that no
    write of a running validator drops one; that verdicts are never deleted or moved; that the listing holds every
    verdict written before it began; and that a failure is recorded only after its verdict is written. One write
    breaks the last: when a verdict's create conflicts and the re-read finds none (R2's 409, a create of that key
    still in flight, such as its own earlier attempt), ``EvalAuditor._write`` records the failure of the verdict it
    tried to write, before any verdict of that id can be listed, and the one that lands may pass. It stays: waiting
    for a verdict read back would leave that failure unrecorded until the next start when the create in flight is
    its own.

    With the ledger read before the verdicts are listed, a recorded prefix that a single listed verdict carries is
    that submission's own failure, which ``record_prompt_failures`` would leave as it is. A prefix two listed
    verdicts share is read (the ledger tells failures apart by prefix within one prompt only), and so is every
    failure when ``store`` is None or the ledger cannot be read. Every listed verdict counts toward its prefix,
    failed or not, so the pass that lands after the exception still shares its prefix. Until it is listed, a
    failure carrying that prefix on another prompt is skipped (for random ids about n/2^48 per such conflict, n the
    job's failures), and read by the first reconcile that lists both."""
    recorded: set[str] = set()
    # First: a failure this read finds had its verdict written before it, so before the listing below, which then
    # carries its prefix (the exception above aside). Listed first, a twin judged in between would not be.
    if store is not None and job is not None:
        from reliquary.validator.corpus_service import recorded_failure_ids

        try:
            recorded = await recorded_failure_ids(store, job)
        except Exception:
            logger.warning("corpus job %s: ledger unread before the failure reconcile; every failure is read",
                           job_id, exc_info=True)
    ids = list(await records.list_verdict_ids(job_id))
    failed = await failed_verdicts(records, job_id, ids)
    # Every listed verdict, failed or not: the one `EvalAuditor._write` recorded a failure for may land as a pass.
    listed = Counter(sid[:12] for sid in ids)
    return failed, [sid for sid in failed if sid[:12] not in recorded or listed[sid[:12]] > 1]


def _finite(value):
    """``value`` with every non-finite float replaced by None."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value
