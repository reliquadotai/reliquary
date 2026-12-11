"""The control's half of remote auditing: executor tokens, leases, rechecks.

An executor pulls a lease (token ids, prompt length, committed proofs), returns
each item's chunk comparisons, and never writes a verdict. Each batch is drawn
for a recheck on the control's own GPU independently, with an unpredictable
source; a recheck vouches only for its own batch. A recheck that disagrees
quarantines the executor, and every auditor re-audits locally what that
executor scored, penalising the miners whose work fails. With no executor
connected, work is scored locally.
"""

from __future__ import annotations

import asyncio
import collections
import hashlib
import hmac
import itertools
import logging
import os
import random
import secrets
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response

from reliquary.protocol.toploc import MIN_CHUNK_TOKENS, ChunkResult
from reliquary.corpus.job import DEFAULT_DTYPE
from reliquary.infrastructure.corpus_attempt_store import AttemptRefused
from reliquary.validator.durable_attempts import DurableAttempts
from reliquary.validator.corpus_audit_protocol import (
    AUDIT_PROTOCOL,
    AUDIT_PROTOCOL_V2,
    AUDIT_PROTOCOL_V3,
    AUDIT_PROTOCOL_V4,
    ITEM_ERROR,
    ITEM_OK,
    MAX_LEASE_ITEMS,
    MAX_LEASE_TOKENS,
    AuditResult,
    ClaimRequest,
    draw_protocol,
    HeartbeatRequest,
)

logger = logging.getLogger(__name__)


def _bounded_env(name: str, default: float, low: float, high: float) -> float:
    value = float(os.environ.get(name, default))
    if not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}], got {value}")
    return value


# A lease's life; bounded so an executor cannot hold work for long.
AUDIT_LEASE_SECONDS = _bounded_env("RELIQUARY_CORPUS_AUDIT_LEASE_SECONDS", 300.0, 30.0, 600.0)
RECHECK_FRACTION = 0.05
# Cross-hardware drift a recheck tolerates per chunk: far below the acceptance
# thresholds, so a measure under-reported to cross one is a divergence.
RECHECK_EXP_DRIFT = int(_bounded_env("RELIQUARY_CORPUS_RECHECK_EXP_DRIFT", 2, 0, 64))
RECHECK_MANT_DRIFT_FRACTION = _bounded_env(
    "RELIQUARY_CORPUS_RECHECK_MANT_DRIFT_FRACTION", 0.1, 0.0, 0.5)
# An executor not heard from for this long is not connected.
EXECUTOR_LIVE_SECONDS = 90.0
REGISTRY_REFRESH_SECONDS = 30.0
# Leases one executor may hold at once, and lease expiries in a row that quarantine it.
MAX_LEASES_PER_EXECUTOR = 2
LEASE_EXPIRY_STRIKES = 3
# Leases expired in a row bench their executor this long: no lease, its past
# results standing. A box that died or fell behind is not a liar (ruling P26).
EXPIRY_BENCH_SECONDS = 1800.0
# A batch no executor claimed within this long is scored locally.
QUEUE_WAIT_SECONDS = 60.0
# Remote attempts at one batch before the control scores it itself.
REMOTE_ATTEMPTS = 2
SWEEP_SECONDS = 2.0
HEARTBEAT_WRITE_SECONDS = 30.0

# (status, chunk comparisons, executor id or None when scored locally)
Score = tuple[str, tuple[ChunkResult, ...]]


class LeaseRefused(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


def token_sha256(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class ExecutorDirectory:
    """The executor registry as this control last read it, re-read every 30 s.

    A token is accepted only if it hashes to an active, unexpired registration
    for this process's model; one quarantined here is refused at once, before
    the registry shows it.
    """

    def __init__(self, *, model_id: str, model_revision: str,
                 list_documents: Callable[[], Awaitable[list[dict]]] | None = None,
                 clock: Callable[[], float] = time.time,
                 refresh_seconds: float = REGISTRY_REFRESH_SECONDS,
                 scope: str = "corpus") -> None:
        if list_documents is None:
            from reliquary.infrastructure.corpus_executor_store import list_executors

            list_documents = list_executors
        self.model_id, self.model_revision = model_id, model_revision
        self._scope = scope
        self._list = list_documents
        self._clock = clock
        self._refresh_every = refresh_seconds
        self._by_hash: dict[str, dict] = {}
        self._by_id: dict[str, dict] = {}
        self._read_at: float | None = None
        self._revoked: set[str] = set()

    async def refresh(self) -> None:
        documents = await self._list()
        self._by_hash = {d["token_sha256"]: d for d in documents if d.get("token_sha256")}
        self._by_id = {d["executor_id"]: d for d in documents if d.get("executor_id")}
        self._read_at = self._clock()

    async def maybe_refresh(self) -> None:
        if self._read_at is None or self._clock() - self._read_at >= self._refresh_every:
            try:
                await self.refresh()
            except Exception:
                logger.exception("executor registry unreadable; keeping the last read")

    def revoke_locally(self, executor_id: str) -> None:
        self._revoked.add(executor_id)

    def _refusal(self, document: dict | None) -> str | None:
        if document is None:
            return "unknown_token"
        if (document.get("scope") or "corpus") != self._scope:
            # An executor of another scope serves another control (or the
            # grade leases), never this one.
            return "wrong_scope"
        if document.get("status") != "active" or document["executor_id"] in self._revoked:
            return "revoked"
        if float(document.get("expires_at") or 0) <= self._clock():
            return "expired"
        if (document.get("model_id"), document.get("model_revision")) != (
                self.model_id, self.model_revision):
            return "wrong_model"
        return None

    def authenticate(self, token: str | None, executor_id: str | None = None):
        """``(document, None)`` for a token this control accepts, else ``(None, why)``."""
        if not token:
            return None, "missing_token"
        digest = token_sha256(token)
        document = None
        for known, candidate in self._by_hash.items():
            if hmac.compare_digest(known, digest):
                document = candidate
        refusal = self._refusal(document)
        if refusal is not None:
            return None, refusal
        if executor_id is not None and executor_id != document["executor_id"]:
            return None, "wrong_executor"
        return document, None

    def document(self, executor_id: str) -> dict | None:
        return self._by_id.get(executor_id)

    def executor_ids(self) -> list[str]:
        """Every executor the registry, as last read, holds (any status)."""
        return sorted(self._by_id)

    def quarantined_ids(self) -> list[str]:
        """This scope's executors the registry, as last read, says are quarantined."""
        return sorted(eid for eid, d in self._by_id.items()
                      if (d.get("scope") or "corpus") == self._scope
                      and d.get("status") == "quarantined")

    def is_authorized(self, executor_id: str) -> bool:
        return self._refusal(self._by_id.get(executor_id)) is None


@dataclass
class _Work:
    id: int
    items: list[dict]
    future: asyncio.Future
    queued_at: float
    attempts: int = 0
    protocol: str = AUDIT_PROTOCOL


@dataclass
class _Lease:
    lease_id: str
    work: _Work
    executor_id: str
    expires_at: float


def _lease_units(items: Sequence[dict]) -> list[list[int]]:
    """Item indexes grouped into leases under the item and token bounds."""
    units: list[list[int]] = []
    current: list[int] = []
    tokens = 0
    for k, item in enumerate(items):
        size = len(item["tokens"])
        if current and (len(current) >= MAX_LEASE_ITEMS or tokens + size > MAX_LEASE_TOKENS):
            units.append(current)
            current, tokens = [], 0
        current.append(k)
        tokens += size
    if current:
        units.append(current)
    return units


def _misfit(score, item: dict) -> bool:
    """A result item that does not fit its lease item: a drawn item scores no chunk and returns its draw's
    diagnostics; a proven one, one chunk per proof."""
    if score.status != ITEM_OK:
        return False
    if item.get("draw") is not None:
        return bool(score.chunks) or score.draw is None
    return score.draw is not None or len(score.chunks) != len(item["proofs"])


def converted_scores(scores) -> list:
    """A result's ``ItemScore``s as ``(status, chunks[, diagnostics])``."""
    return [(s.status, tuple(ChunkResult(int(e), float(m), float(d)) for e, m, d in s.chunks),
             *(() if s.draw is None else (s.draw,))) for s in scores]


def scores_agree(remote: Sequence[Score], local: Sequence[Score], proof, *,
                 exp_drift: int = RECHECK_EXP_DRIFT,
                 mant_drift_fraction: float = RECHECK_MANT_DRIFT_FRACTION) -> bool:
    """The same decision per item, and every chunk measure within the
    cross-hardware drift (a small fraction of the threshold, never a whole one).
    A drawn item's diagnostics: the same positions, exact picks within one."""
    from reliquary.corpus.draw_audit import diagnostics_agree
    from reliquary.validator.corpus_audit import outcome_from_scores

    if len(remote) != len(local):
        return False
    for r, l in zip(remote, local):
        if (len(r) > 2) != (len(l) > 2):
            return False
        if len(r) > 2 and (r[0] != l[0] or not diagnostics_agree(r[2], l[2])):
            return False
    pairs = [(r[:2], l[:2]) for r, l in zip(remote, local) if len(r) <= 2]
    thresholds = proof.thresholds()
    mean_drift = mant_drift_fraction * thresholds.mant_mean
    median_drift = mant_drift_fraction * thresholds.mant_median
    for (r_status, r_chunks), (l_status, l_chunks) in pairs:
        if r_status != l_status or len(r_chunks) != len(l_chunks):
            return False
        if (outcome_from_scores(r_status, r_chunks, proof).passed
                != outcome_from_scores(l_status, l_chunks, proof).passed):
            return False
        for r, l in zip(r_chunks, l_chunks):
            if abs(r.exp_mismatches - l.exp_mismatches) > exp_drift:
                return False
            if abs(r.mant_err_mean - l.mant_err_mean) > mean_drift:
                return False
            if abs(r.mant_err_median - l.mant_err_median) > median_drift:
                return False
    return True


class ExecutorLeases(DurableAttempts):
    """What every control-side lease dispatcher shares, whatever its executors
    compute: executor liveness, the per-executor lease cap, lease expiry
    strikes, quarantine (written to the registry until it lands, then announced
    to listeners) and heartbeat writes. A subclass leases its own work and
    says, in ``_take_back``, what becomes of a lease it loses."""

    kind = "executor"

    def __init__(self, *, directory: ExecutorDirectory,
                 quarantine: Callable[[str, str], Awaitable[Any]] | None,
                 record_heartbeat: Callable[[str, float, dict], Awaitable[Any]] | None,
                 clock: Callable[[], float], live_seconds: float,
                 max_leases_per_executor: int, expiry_strikes: int, attempt_store=None) -> None:
        self._init_attempts(attempt_store)
        self._directory = directory
        self._quarantine_write = quarantine
        self._heartbeat_write = record_heartbeat
        self._clock = clock
        self._live = live_seconds
        self._max_leases = max_leases_per_executor
        self._strikes_limit = expiry_strikes
        self._ids = itertools.count()
        self._leases: dict[str, Any] = {}
        self._strikes: collections.Counter = collections.Counter()
        self._seen: dict[str, float] = {}
        self._detail: dict[str, dict] = {}
        self._written: dict[str, float] = {}
        self._unwritten_quarantines: dict[str, str] = {}
        self._listeners: list[Callable[[str], Awaitable[Any]]] = []
        self._background: set[asyncio.Task] = set()
        self.quarantined: set[str] = set()
        # Executor -> until when it is benched for expired leases.
        self._benched: dict[str, float] = {}
        self.stats = collections.Counter()

    def subscribe(self, listener: Callable[[str], Awaitable[Any]]) -> None:
        """``listener(executor_id)`` runs when an executor is quarantined."""
        self._listeners.append(listener)

    def _live_executors(self):
        now = self._clock()
        return [eid for eid, seen in self._seen.items()
                if now - seen <= self._live and self._directory.is_authorized(eid)
                and eid not in self.quarantined and not self._is_benched(eid)]

    def connected(self) -> bool:
        return bool(self._live_executors())

    def _contact(self, executor_id: str) -> None:
        self._seen[executor_id] = self._clock()

    def heartbeat(self, executor_id: str, detail: dict | None = None) -> None:
        self._contact(executor_id)
        if detail is not None:
            self._detail[executor_id] = dict(detail)

    def _held(self, executor_id: str) -> int:
        return sum(1 for lease in self._leases.values() if lease.executor_id == executor_id)

    def _spawn(self, coroutine) -> None:
        task = asyncio.ensure_future(coroutine)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _take_back(self, lease, *, expired: bool) -> None:
        """The lease is gone (expired, or its executor quarantined): its work
        goes back to be leased again, or is resolved."""
        raise NotImplementedError

    def _strike(self, executor_id: str) -> bool:
        """One more strike; True when it reaches the limit."""
        self._strikes[executor_id] += 1
        return self._strikes[executor_id] >= self._strikes_limit

    def _is_benched(self, executor_id: str) -> bool:
        until = self._benched.get(executor_id)
        return until is not None and self._clock() < until

    def _bench(self, executor_id: str, reason: str) -> None:
        """Leases expired in a row: no new lease for ``EXPIRY_BENCH_SECONDS``.
        Never a quarantine: an expiry says the box died or fell behind, not that
        anything it returned was wrong, so nothing it computed is redone."""
        self._strikes[executor_id] = 0
        self._benched[executor_id] = self._clock() + EXPIRY_BENCH_SECONDS
        self.stats["benched"] += 1
        logger.warning("%s %s benched for %.0f s: %s; its past results stand", self.kind,
                       executor_id, EXPIRY_BENCH_SECONDS, reason)

    async def _expire_leases(self) -> None:
        async with self._attempt_lock:
            await self._expire_owned_leases()
            await self._flush_attempts()

    async def _expire_owned_leases(self) -> None:
        now = self._clock()
        for lease_id, lease in list(self._leases.items()):
            if lease.expires_at <= now:
                del self._leases[lease_id]
                logger.warning("%s lease %s of %s expired; re-queued", self.kind, lease_id[:8],
                               lease.executor_id)
                self._take_back(lease, expired=True)
                self._attempt_changed(lease.work, "expired", error=[410, "lease_expired"])
                if self._strike(lease.executor_id):
                    self._bench(lease.executor_id,
                                f"{self._strikes_limit} leases expired in a row")

    def _on_quarantined(self, executor_id: str) -> None:
        """Called synchronously as an executor is quarantined, before any await:
        a subclass drops what it must no longer count from that executor."""

    def _mark_quarantined(self, executor_id: str, reason: str) -> bool:
        """The synchronous half of a quarantine: refused from now on, its
        leases taken back. False when it already was."""
        if executor_id in self.quarantined:
            return False
        logger.error("%s %s quarantined: %s", self.kind, executor_id, reason)
        self.quarantined.add(executor_id)
        self._directory.revoke_locally(executor_id)
        self.stats["quarantined"] += 1
        for lease_id, lease in list(self._leases.items()):
            if lease.executor_id == executor_id:
                del self._leases[lease_id]
                self._take_back(lease, expired=False)
                self._attempt_changed(lease.work, "quarantined", error=[403, "executor_binding_changed"])
        self._on_quarantined(executor_id)
        self._unwritten_quarantines[executor_id] = reason
        return True

    async def _publish_quarantine(self, executor_id: str) -> None:
        await self._write_quarantines()
        for listener in self._listeners:
            self._spawn(self._notify(listener, executor_id))

    async def quarantine(self, executor_id: str, reason: str) -> None:
        """Refuse the executor from now on, take back its leases, and tell the
        listeners (who re-check what it computed)."""
        if self._mark_quarantined(executor_id, reason):
            await self._publish_quarantine(executor_id)

    @staticmethod
    async def _notify(listener, executor_id: str) -> None:
        try:
            await listener(executor_id)
        except Exception:
            logger.exception("re-check after quarantining %s failed", executor_id)

    async def _write_quarantines(self) -> None:
        # Retried every sweep until it lands, so a restart cannot forget it.
        if self._quarantine_write is None:
            self._unwritten_quarantines.clear()
            return
        for executor_id, reason in list(self._unwritten_quarantines.items()):
            try:
                await self._quarantine_write(executor_id, reason)
                del self._unwritten_quarantines[executor_id]
            except Exception:
                logger.exception("executor %s quarantine not written yet; retrying", executor_id)

    async def write_heartbeats(self) -> None:
        if self._heartbeat_write is None:
            return
        for executor_id, seen in list(self._seen.items()):
            if self._written.get(executor_id) == seen:
                continue
            if seen - self._written.get(executor_id, float("-inf")) < HEARTBEAT_WRITE_SECONDS \
                    and executor_id in self._written:
                continue
            try:
                await self._heartbeat_write(executor_id, seen, self._detail.get(executor_id, {}))
                self._written[executor_id] = seen
            except Exception:
                logger.exception("heartbeat of executor %s not written", executor_id)

    async def sweep(self) -> None:
        raise NotImplementedError

    async def run(self, *, sweep_seconds: float = SWEEP_SECONDS) -> None:
        try:
            while True:
                try:
                    await self._directory.maybe_refresh()
                    await self.sweep()
                    await self._flush_attempts()
                    await self.write_heartbeats()
                except Exception:
                    logger.exception("%s dispatcher sweep failed; retrying", self.kind)
                await asyncio.sleep(sweep_seconds)
        finally:
            while self._background:
                tasks = list(self._background)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)


class RemoteAuditDispatcher(ExecutorLeases):
    """Batches the auditors hand over, leased to executors or scored locally.

    ``local_scores(items)`` is the trusted verifier (the control's GPU), used
    for rechecks and whenever no executor will take the work; ``quarantine``
    and ``record_heartbeat`` write the executor registry. ``score`` answers,
    per item, the scores and the executor that computed them (None: here).
    """

    kind = "corpus audit executor"
    _result_model = AuditResult

    def __init__(self, *, directory: ExecutorDirectory, proof, local_scores,
                 quarantine: Callable[[str, str], Awaitable[Any]] | None = None,
                 record_heartbeat: Callable[[str, float, dict], Awaitable[Any]] | None = None,
                 clock: Callable[[], float] = time.time, rng: random.Random | None = None,
                 recheck_fraction: float = RECHECK_FRACTION,
                 lease_seconds: float = AUDIT_LEASE_SECONDS,
                 live_seconds: float = EXECUTOR_LIVE_SECONDS,
                 queue_wait_seconds: float = QUEUE_WAIT_SECONDS,
                 max_leases_per_executor: int = MAX_LEASES_PER_EXECUTOR,
                 expiry_strikes: int = LEASE_EXPIRY_STRIKES, attempt_store=None,
                 dtype: str = DEFAULT_DTYPE) -> None:
        super().__init__(directory=directory, quarantine=quarantine,
                         record_heartbeat=record_heartbeat, clock=clock,
                         live_seconds=live_seconds,
                         max_leases_per_executor=max_leases_per_executor,
                         expiry_strikes=expiry_strikes, attempt_store=attempt_store)
        self._proof = proof
        self._local_scores = local_scores
        # Each batch is drawn on its own, from the OS: an executor cannot predict it.
        self._rng = rng or secrets.SystemRandom()
        self._fraction = recheck_fraction
        self._lease_seconds = lease_seconds
        self._queue_wait = queue_wait_seconds
        self._queue: collections.deque[_Work] = collections.deque()
        self._local: collections.deque[_Work] = collections.deque()
        self._protocols: dict[str, tuple[str, ...]] = {}
        # Every job this control serves is computed in this one dtype (``multi_job_refusal``): leased only to
        # executors that last claimed holding the model in it (none named: bfloat16), else scored here.
        self.dtype = dtype
        self._dtypes: dict[str, tuple[str, ...]] = {}

    # -- the auditor's side ------------------------------------------------

    def connected_for(self, protocol: str) -> bool:
        """A live, authorised executor that last claimed with ``protocol``, holding the model in this dtype."""
        return any(protocol in self._protocols.get(eid, (AUDIT_PROTOCOL,))
                   and self.dtype in self._dtypes.get(eid, (DEFAULT_DTYPE,))
                   for eid in self._live_executors())

    def dtype_demand(self) -> dict[str, int]:
        """The heartbeat answer's ``dtypes``: this control's dtype and its batches waiting."""
        return {self.dtype: sum(1 for work in self._queue if not work.future.done())}

    async def score(self, items: Sequence[dict]) -> list[tuple]:
        """``(status, chunks, scored_by[, diagnostics])`` for each item (``tokens``,
        ``prompt_len``, ``proofs``; a drawn item's ``draw`` adds its diagnostics);
        ``scored_by`` is None when the control computed it."""
        loop = asyncio.get_running_loop()
        units = []
        # Rows with spans lease apart: v1 rows never wait for a v2 executor; drawn rows go v3.
        drawn = [k for k, item in enumerate(items) if item.get("draw") is not None]
        spanned = [k for k, item in enumerate(items)
                   if item.get("spans") is not None and item.get("draw") is None]
        plain = [k for k, item in enumerate(items) if item.get("spans") is None and item.get("draw") is None]
        # Greedy draws (top_k 1) go v4: an executor that predates v4 never scores them.
        lanes = [(AUDIT_PROTOCOL, plain, False), (AUDIT_PROTOCOL_V2, spanned, True)]
        for draw_lane in (AUDIT_PROTOCOL_V3, AUDIT_PROTOCOL_V4):
            mine = [k for k in drawn if draw_protocol(items[k]["draw"]) == draw_lane]
            lanes += [(draw_lane, [k for k in mine if items[k].get("spans") is None], False),
                      (draw_lane, [k for k in mine if items[k].get("spans") is not None], True)]
        for protocol, group, alone in lanes:
            # One trajectory per lease: a 60k prefill takes ~16 s (M3), and
            # several would outrun the lease and strike an honest executor.
            grouped = ([[k] for k in range(len(group))] if alone
                       else _lease_units([items[k] for k in group]))
            for unit in grouped:
                indexes = [group[k] for k in unit]
                work = _Work(id=next(self._ids), items=[items[k] for k in indexes],
                             future=loop.create_future(), queued_at=self._clock(),
                             protocol=protocol)
                units.append((indexes, work))
                if not await self.prepare_work(work):
                    self._queue.append(work)
        scored: list = [None] * len(items)
        for indexes, work in units:
            scores, scored_by = await (asyncio.shield(work.future) if self._attempt_store else work.future)
            for k, (status, chunks, *extra) in zip(indexes, scores):
                scored[k] = (status, chunks, scored_by, *extra)
        return scored

    # -- the executor's side -----------------------------------------------

    def claim(self, executor_id: str, protocols=(AUDIT_PROTOCOL,), dtypes=None) -> dict | None:
        self._contact(executor_id)
        self._protocols[executor_id] = tuple(protocols)
        self._dtypes[executor_id] = tuple(dtypes or (DEFAULT_DTYPE,))
        if self.dtype not in self._dtypes[executor_id]:
            return None                         # never scored in another dtype
        if self._is_benched(executor_id) or self._held(executor_id) >= self._max_leases:
            return None
        skipped: list[_Work] = []
        lease_doc = None
        while self._queue:
            work = self._queue.popleft()
            if work.future.done():
                continue
            if work.protocol not in protocols:
                skipped.append(work)            # left for an executor that takes it
                continue
            lease = _Lease(lease_id=secrets.token_hex(16), work=work, executor_id=executor_id,
                           expires_at=self._clock() + self._lease_seconds)
            self._leases[lease.lease_id] = lease
            self.stats["leased"] += 1
            lease_doc = {
                "protocol": work.protocol, "lease_id": lease.lease_id,
                "model_id": self._directory.model_id,
                "model_revision": self._directory.model_revision,
                "chunk_tokens": self._proof.chunk_tokens, "topk": self._proof.topk,
                "expires_at": lease.expires_at,
                "items": [{"tokens": list(i["tokens"]), "prompt_len": int(i["prompt_len"]),
                           "proofs": list(i.get("proofs") or ()),
                           **({"spans": [list(s) for s in i["spans"]]}
                              if i.get("spans") is not None else {}),
                           **({"draw": i["draw"]} if i.get("draw") is not None else {})}
                          for i in work.items],
            }
            if work.protocol == AUDIT_PROTOCOL_V2:
                lease_doc["min_chunk_tokens"] = MIN_CHUNK_TOKENS
            if self.dtype != DEFAULT_DTYPE:
                lease_doc["dtype"] = self.dtype
            break
        self._queue.extendleft(reversed(skipped))
        return lease_doc

    def result(self, executor_id: str, lease_id: str, result: AuditResult) -> str:
        """Take an executor's scores for its lease; raises ``LeaseRefused``."""
        self._contact(executor_id)
        lease = self._leases.get(lease_id)
        if lease is None or lease.executor_id != executor_id:
            raise LeaseRefused(410, "lease_unknown")
        del self._leases[lease_id]
        work = lease.work
        if lease.expires_at <= self._clock():
            self._requeue(work)
            raise LeaseRefused(410, "lease_expired")
        self._strikes[executor_id] = 0
        scores = result.scores
        if len(scores) != len(work.items) or any(_misfit(s, item) for s, item in zip(scores, work.items)):
            self._requeue(work)
            raise LeaseRefused(422, "result_does_not_fit_the_lease")
        if any(s.status == ITEM_ERROR for s in scores):
            # The executor's own fault: the batch goes back, nobody is judged.
            self.stats["executor_errors"] += 1
            self._requeue(work)
            return "requeued"
        converted = converted_scores(scores)
        self.stats["scored"] += 1
        if getattr(work, "recheck_drawn", None) is None:
            work.recheck_drawn = self._rng.random() < self._fraction
        if work.recheck_drawn:
            # Held until this GPU agrees; vouches for this batch alone.
            self._spawn(self._recheck(executor_id, work, converted))
        else:
            self._resolve(work, converted, executor_id)
        return "accepted"

    # -- rechecks, expiry, fallback ------------------------------------------

    def _requeue(self, work: _Work) -> None:
        if work.future.done():
            return
        work.attempts += 1
        work.recheck_drawn = None
        if work.attempts >= REMOTE_ATTEMPTS:
            self._local.append(work)
        else:
            # Its wait for an executor starts over.
            work.queued_at = self._clock()
            self._queue.appendleft(work)

    def _take_back(self, lease: _Lease, *, expired: bool) -> None:
        self._requeue(lease.work)

    @staticmethod
    def _resolve(work: _Work, scores: list[Score], scored_by: str | None) -> None:
        if not work.future.done():
            work.future.set_result((scores, scored_by))

    async def _recheck(self, executor_id: str, work: _Work, remote: list[Score]) -> None:
        try:
            local = await self._local_scores(work.items)
        except Exception:
            # Ours, not the executor's: the batch is scored again, here or by another.
            logger.exception("corpus audit recheck of executor %s failed locally", executor_id)
            self._requeue(work)
            self._attempt_changed(work, "requeued")
            return
        self.stats["rechecks"] += 1
        self._resolve(work, local, None)
        self._attempt_changed(work, "accepted")
        await self._flush_attempts()
        if executor_id not in self.quarantined and not scores_agree(remote, local, self._proof):
            await self.quarantine(
                executor_id, f"recheck of batch {work.id} disagreed beyond the drift tolerance")

    async def sweep(self) -> None:
        """One pass: expire leases (striking their executor), score locally what
        no executor will take, write pending quarantines."""
        await self.recover_uncertain()
        await self._expire_leases()
        now = self._clock()
        # Work no connected executor can take (none at all, or none that speaks
        # its protocol) is scored here; the rest waits its turn.
        waiting: collections.deque[_Work] = collections.deque()
        while self._queue:
            work = self._queue.popleft()
            if not self.connected_for(work.protocol) or now - work.queued_at > self._queue_wait:
                self._local.append(work)
            else:
                waiting.append(work)
        self._queue = waiting
        while self._local:
            work = self._local.popleft()
            if work.future.done():
                continue
            try:
                self._resolve(work, await self._local_scores(work.items), None)
                self.stats["local"] += 1
            except Exception as exc:
                if not work.future.done():
                    work.future.set_exception(exc)
        if self._unwritten_quarantines:
            await self._write_quarantines()


def bearer_authenticator(directory: ExecutorDirectory) -> Callable[..., dict]:
    """``authenticated(request, executor_id=None)``: the registration behind
    ``Authorization: Bearer <executor token>``, or a 401 naming the refusal."""

    def authenticated(request: Request, executor_id: str | None = None) -> dict:
        header = request.headers.get("authorization", "")
        token = header[len("Bearer "):] if header.startswith("Bearer ") else None
        document, refusal = directory.authenticate(token, executor_id)
        if document is None:
            raise HTTPException(status_code=401, detail=refusal)
        return document

    return authenticated


def build_audit_executor_router(dispatcher: RemoteAuditDispatcher,
                                directory: ExecutorDirectory) -> APIRouter:
    """``/corpus/internal/audit/...``: claim, result, heartbeat, each behind
    ``Authorization: Bearer <executor token>``."""
    router = APIRouter()
    _authenticated = bearer_authenticator(directory)

    @router.post("/corpus/internal/audit/claim")
    async def claim(body: ClaimRequest, request: Request):
        document = _authenticated(request, body.executor_id)
        if (body.model_id, body.model_revision) != (document["model_id"],
                                                    document["model_revision"]):
            raise HTTPException(status_code=409, detail="wrong_model")
        try:
            # The dtypes only when named: a claim without them is taken as it always was.
            lease = await dispatcher.durable_claim(document["executor_id"], tuple(body.protocols),
                                                   *([body.dtypes] if body.dtypes else []))
        except AttemptRefused as exc:
            raise HTTPException(status_code=exc.status, detail=exc.detail) from exc
        except Exception as exc:
            logger.exception("audit claim ownership unavailable")
            raise HTTPException(status_code=503, detail="attempt_store_unavailable") from exc
        if lease is None:
            return Response(status_code=204)
        return lease

    @router.post("/corpus/internal/audit/heartbeat")
    async def heartbeat(body: HeartbeatRequest, request: Request) -> dict:
        document = _authenticated(request, body.executor_id)
        dispatcher.heartbeat(document["executor_id"], body.detail)
        return {"executor_id": document["executor_id"], "model_id": document["model_id"],
                "model_revision": document["model_revision"], "dtypes": dispatcher.dtype_demand()}

    @router.post("/corpus/internal/audit/{lease_id}/result")
    async def result(lease_id: str, body: AuditResult, request: Request) -> dict:
        document = _authenticated(request)
        try:
            outcome = await dispatcher.durable_result(document["executor_id"], lease_id, body)
        except (LeaseRefused, AttemptRefused) as exc:
            raise HTTPException(status_code=exc.status, detail=exc.detail) from exc
        except Exception as exc:
            logger.exception("audit result ownership unavailable")
            raise HTTPException(status_code=503, detail="attempt_store_unavailable") from exc
        return {"lease_id": lease_id, "outcome": outcome}

    return router


__all__ = [
    "AUDIT_LEASE_SECONDS",
    "EXPIRY_BENCH_SECONDS",
    "LEASE_EXPIRY_STRIKES",
    "MAX_LEASES_PER_EXECUTOR",
    "RECHECK_EXP_DRIFT",
    "RECHECK_MANT_DRIFT_FRACTION",
    "ExecutorDirectory",
    "ExecutorLeases",
    "LeaseRefused",
    "RECHECK_FRACTION",
    "RemoteAuditDispatcher",
    "bearer_authenticator",
    "build_audit_executor_router",
    "scores_agree",
    "token_sha256",
]
