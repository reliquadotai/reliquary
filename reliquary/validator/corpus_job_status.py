"""What a corpus job's public status is computed from, kept in memory.

Settled verdicts are counted by the settler into its own settlement object
(``totals``); verdicts written since and not yet settled are held here, as the
auditor reports them, and dropped once settled. Nothing is read to build it
beyond what the settler and the ledger reads already do. Nothing names a hotkey.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import math
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

logger = logging.getLogger(__name__)

STATUS_CACHE_SECONDS = 30.0
ACCEPTED_WINDOW_SECONDS = 3600.0


class JobStats:
    """Unsettled verdicts and recent acceptances of one job.

    After a restart, verdicts written before it count once settled (the
    settler's totals), not before; ``accepted_last_hour`` counts from the start.
    """

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        # Unsettled verdicts: id -> (passed, token_count).
        self._unsettled: dict[str, tuple[bool, int]] = {}
        self._accepted: collections.deque[float] = collections.deque()

    def observe(self, submission_id: str, verdict: dict | None) -> None:
        from reliquary.infrastructure.corpus_record_store import is_turn_pay

        if verdict is None or verdict.get("tail_twin") or is_turn_pay(verdict):
            return                            # a tail twin or a market turn's pay: paid, never the job's work
        passed = bool(verdict.get("passed"))
        self._unsettled[submission_id] = (passed, int(verdict.get("token_count") or 0))

    def settled(self, submission_ids: Iterable[str]) -> None:
        for sid in submission_ids:
            self._unsettled.pop(sid, None)

    def unsettled(self) -> tuple[int, int, int]:
        """(verdicts, passed, verified tokens) not yet settled."""
        passed = [tokens for ok, tokens in self._unsettled.values() if ok]
        return len(self._unsettled), len(passed), sum(passed)

    def accepted(self) -> None:
        self._accepted.append(self._clock())

    def accepted_last_hour(self) -> int:
        horizon = self._clock() - ACCEPTED_WINDOW_SECONDS
        while self._accepted and self._accepted[0] < horizon:
            self._accepted.popleft()
        return len(self._accepted)


def job_status(*, job_id: str, job: Any, slots: Any, stats: JobStats, settled: int | None,
               totals: dict | None, retired: bool, drained: bool = False) -> dict[str, Any]:
    """The public status document: counts only, never a hotkey.

    ``counts_complete`` is False until the settler has read its totals, and
    for a job settled before totals were kept.
    """
    full = sum(1 for index in slots.snapshot() if slots.remaining(index) <= 0)
    if drained:
        state = "drained"
    elif retired:
        state = "retired"
    elif full >= job.prompt_count:
        state = "full"
    else:
        state = "open"
    verdicts, passed, tokens = stats.unsettled()
    base = totals or {}
    audited = int(base.get("verdicts", 0)) + verdicts
    return {
        "job_id": job_id,
        "state": state,
        "prompts_total": int(job.prompt_count),
        "prompts_full": full,
        "submissions_accepted": int(slots.filled),
        "audited": audited,
        "passed": int(base.get("passed", 0)) + passed,
        "verified_tokens": int(base.get("verified_tokens", 0)) + tokens,
        "settled": int(settled or 0),
        "accepted_last_hour": stats.accepted_last_hour(),
        "counts_complete": bool(totals is not None and totals.get("complete", True)),
        **_eval_prompt_counts(job, slots, unaudited=int(slots.filled) - audited),
    }


def pay_status(*, cap: float, price: Mapping | None, last_period: Mapping | None) -> dict:
    """What a period of work may pay and what the last one paid: the cap (a
    share of the miners' pool), the price ceiling in alpha per million verified
    tokens (None: the cap alone), and the last settled period's pay per
    million tokens, in alpha when the ceiling names the emission it used."""
    view = dict(price) if price else None
    pay = {"cap": float(cap),
           "max_price_alpha_per_mtoken": (view or {}).get("max_price_alpha_per_mtoken"),
           "price_ceiling": view, "last_period": None}
    if last_period and int(last_period.get("verified_tokens") or 0) > 0:
        tokens, paid = int(last_period["verified_tokens"]), float(last_period["paid"])
        emission = (view or {}).get("miner_alpha_per_period")
        pay["last_period"] = {
            "work_period": int(last_period["work_period"]), "verified_tokens": tokens,
            "paid_pool_share": paid,
            "paid_pool_share_per_mtoken": paid / tokens * 1e6,
            "paid_alpha_per_mtoken": (None if emission is None
                                      else paid / tokens * 1e6 * float(emission))}
    return pay


def miner_pay(state: Mapping | None, miner_alpha_per_period: float | None) -> dict[str, Any]:
    """What the job's miners were paid, per settled period: its verified tokens, the pool share paid for
    them, and that share in alpha at the emission the job's price was set with (None without one). What
    the platform bills an order on: the miners' pay at the auction's price (``corpus.token_auction``)."""
    from reliquary.validator import corpus_periods as cp

    paid = (state or {}).get("period_paid") or {}
    tokens = (state or {}).get("period_tokens") or {}
    emission = None if miner_alpha_per_period is None else float(miner_alpha_per_period)
    periods = []
    for period in sorted(paid, key=int):
        share, count = float(paid[period]), int(tokens.get(period) or 0)
        alpha = None if emission is None else share * emission
        periods.append({
            "work_period": int(period),
            "ended_at": cp.period_end(int(period)),
            "verified_tokens": count,
            "paid_pool_share": share,
            "paid_alpha": alpha,
            "alpha_per_mtoken": None if alpha is None or count <= 0 else alpha / count * 1e6})
    alphas = [p["paid_alpha"] for p in periods]
    return {"periods": periods,
            "verified_tokens": sum(p["verified_tokens"] for p in periods),
            "paid_alpha": None if emission is None else math.fsum(alphas)}


def _eval_prompt_counts(job: Any, slots: Any, *, unaudited: int) -> dict[str, Any]:
    """An eval job's completeness: ``prompts_complete`` (V slots of work not
    failed), ``prompts_exhausted`` (every attempt used) and ``complete`` (each
    prompt one or the other, and no accepted submission still awaiting its
    verdict: a pending one counts as passing until then, and a failure reopens
    its slot, which only an open job can fill). Absent for every other job."""
    from reliquary.eval.prompt_source import is_eval_source

    from reliquary.corpus.eval_draw import has_draw

    if not (is_eval_source(getattr(job, "prompt_source", "")) or has_draw(job)):
        return {}
    counts = slots.prompt_counts()
    return {"prompts_complete": counts["complete"], "prompts_exhausted": counts["exhausted"],
            "complete": counts["open"] == 0 and unaudited <= 0}


async def stored_job_counts(records: Any, job_id: str, *, with_final: bool = False,
                            verdict_passed: dict[str, bool] | None = None) -> dict[str, Any]:
    """What the bucket says of a job's drain, by listing it: the counts
    `jobs status` prints and the admin service proxies.

    ``final``: what the job delivers can no longer change (``final_records``),
    which may come a period before ``drained``: pay settles on its own clock.
    It reads every verdict of a quiet job, so only ``with_final`` computes it;
    otherwise it is ``drained`` (a caller after the drain alone, e.g. the
    control's unwire check every minute, never pays for it).
    ``verdict_passed`` caches verdict outcomes across calls (verdicts are
    create-only)."""
    from reliquary.validator.corpus_service import rebuild_ledgers

    # These reads must use the record store's own bucket, not ambient storage
    # defaults. An implementation without them cannot certify a drain.
    job, _ = await records.read_job(job_id)
    before, before_etag = await records.read_ledgers(job_id)
    before = {} if before is None else before
    pending_records = len(rebuild_ledgers(job, before).records) if job is not None else 0
    if job is None and before:
        raise ValueError("stored ledger has no job manifest")
    submissions = set(await records.list_submission_ids(job_id))
    verdicts = set(await records.list_verdict_ids(job_id))
    state, _ = await records.read_settlement(job_id)
    state = state or {}
    settled = verdicts & set(state.get("settled") or ())
    pending = state.get("pending")
    unaudited = len(submissions - verdicts)
    unsettled = len(verdicts - settled)
    after, after_etag = await records.read_ledgers(job_id)
    after = {} if after is None else after
    after_pending = len(rebuild_ledgers(job, after).records) if job is not None else 0
    if job is None and after:
        raise ValueError("stored ledger has no job manifest")
    pending_records = max(pending_records, after_pending)
    quiet = (unaudited == 0 and pending_records == 0
             and before_etag == after_etag and before == after)
    drained = quiet and unsettled == 0 and pending is None
    # A market episode job's verdicts also hold its turns' pay documents (no submission of their own): settled and
    # drained with the rest, reported as the submissions' verdicts only.
    market_episodes = _market_episodes(job)
    final = drained or (with_final and quiet and job is not None and await final_records(
        records, job, after, verdicts & submissions if market_episodes else verdicts, verdict_passed))
    return {
        "submissions": len(submissions), "verdicts": len(verdicts & submissions if market_episodes else verdicts),
        "unaudited": unaudited,
        "settled": len(settled), "unsettled": unsettled,
        "pending_records": pending_records,
        # The ledger's ETag when it stood still for the whole count, else None: what a caller hands back to
        # a retire that must happen only if nothing was admitted or reopened since (``if_ledger_etag``).
        "ledger_etag": after_etag if before_etag == after_etag else None,
        "pending_window": (pending.get("window", pending.get("work_period"))
                           if pending else None),
        "last_window": state.get("last_window"),
        "drained": drained,
        "final": final,
    }


def _market_episodes(job: Any) -> bool:
    return bool(getattr(job, "episode", None) is not None and getattr(job, "market", None))


async def final_records(records: Any, job: Any, ledgers: Mapping, verdict_ids: Iterable[str],
                        verdict_passed: dict[str, bool] | None = None) -> bool:
    """Whether a quiet eval or forced-draw job (every submission audited, no
    record pending, ledgers unchanged across the read) is final: no prompt
    still open, and every failed verdict recorded in the ledgers (the auditor
    writes the verdict, then reopens its slot). A market's episode job also
    needs every passing episode graded: that grade is read from its signed
    transcript, once. Any other job is final once drained: another episode
    job's grade may still change, and a job retired before it filled may still
    take a submission it admitted."""
    from reliquary.corpus.eval_draw import has_draw
    from reliquary.corpus.slots import _failure_id
    from reliquary.eval.prompt_source import is_eval_source
    from reliquary.validator.corpus_service import rebuild_ledgers

    if getattr(job, "episode", None) is not None and not _market_episodes(job):
        return False
    if not (is_eval_source(getattr(job, "prompt_source", "")) or has_draw(job)):
        return False
    slots = rebuild_ledgers(job, ledgers).slots
    if slots.prompt_counts()["open"]:
        return False
    cache = {} if verdict_passed is None else verdict_passed
    unread = [sid for sid in verdict_ids if sid not in cache]
    for start in range(0, len(unread), 64):
        chunk = unread[start:start + 64]
        read = await asyncio.gather(*(records.read_verdict(job.job_id, sid) for sid in chunk))
        for sid, verdict in zip(chunk, read):
            if verdict is None:
                return False  # listed before it was readable
            cache[sid] = bool(verdict.get("passed"))
    recorded = {_failure_id(entry) for ids in slots.failed_snapshot().values() for entry in ids}
    if not all(cache[sid] or sid[:12] in recorded for sid in verdict_ids):
        return False
    if not _market_episodes(job):
        return True
    graded = set(await records.list_grade_ids(job.job_id))
    return all(sid in graded for sid in verdict_ids if cache[sid])


__all__ = [
    "ACCEPTED_WINDOW_SECONDS",
    "JobStats",
    "STATUS_CACHE_SECONDS",
    "job_status",
    "stored_job_counts",
]
