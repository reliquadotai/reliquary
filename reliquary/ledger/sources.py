"""What the payout ledger reads, and only reads.

- period archives: the bucket's ``reliquary/corpus-periods/`` prefix
  (``corpus_period_store``), listed once with each object's time (when it was
  settled), or a local directory laid out the same way;
- closing documents of ended contract tasks: the bucket's
  ``reliquary/corpus-closings/`` prefix (``corpus_closing_store``), listed once
  with each object's time (when the task closed) and each listed one fetched,
  or ``<root>/closings/``, where the time is the document's ``closed_at``;
- price ceilings: the task registry (each task's params), or the public job
  status (``pay.price_ceiling``);
- work awaiting audit: the public ``/corpus/pay`` and job statuses;
- the miners' incentive per epoch: the chain, at historical blocks (an archive
  node), through the SDK's metagraph reads.

No function here writes, signs or holds a key: list, get, and chain queries.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import math
import os
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from reliquary.ledger.obligations import (
    PRICING_AUCTION,
    PRICING_FIXED,
    ArchiveRef,
    Ceiling,
    Closing,
    PendingWork,
)
from reliquary.ledger.reconcile import EpochPay
from reliquary.validator import corpus_periods as cp

logger = logging.getLogger(__name__)

ARCHIVE_READ_CONCURRENCY = 16
HTTP_TIMEOUT_SECONDS = 30.0
USER_AGENT = "reliquary-ledger/1"
DEFAULT_API = "https://api.reliqua.ai"
CHAIN_READ_TIMEOUT_SECONDS = 120.0
CHAIN_READ_ATTEMPTS = 4
CHAIN_READ_BACKOFF_SECONDS = 3.0
# What one epoch read fetches of the metagraph.
EPOCH_FIELDS = ("Hotkeys", "Coldkeys", "Emission", "Dividends", "Incentives", "LastStep", "Tempo",
                "OwnerHotkey", "OwnerColdkey")


# -- period archives -------------------------------------------------------------------------------------------


async def list_bucket_archives(**client_kwargs) -> list[tuple[str, int, int, float | None]]:
    """Every period archive in the bucket: (task id, work period, entry period,
    the object's time), in one paginated listing of the prefix."""
    from reliquary.infrastructure import storage
    from reliquary.infrastructure.corpus_period_store import PERIODS_PREFIX, parse_key

    bucket = client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")
    found = []
    async with storage.get_s3_client(**client_kwargs) as client:
        paginator = client.get_paginator("list_objects_v2")
        async for page in paginator.paginate(Bucket=bucket, Prefix=PERIODS_PREFIX):
            for obj in page.get("Contents", []) or []:
                row = _bucket_row(obj["Key"], obj.get("LastModified"), PERIODS_PREFIX, parse_key)
                if row is not None:
                    found.append(row)
    return sorted(found, key=lambda row: row[:3])


def _bucket_row(key: str, modified, prefix: str, parse_key) -> tuple[str, int, int, float | None] | None:
    task, _, name = key[len(prefix):].partition("/") if key.startswith(prefix) else ("", "", "")
    parsed = parse_key(name) if task and name and "/" not in name else None
    if parsed is None:
        return None
    return task, parsed[0], parsed[1], None if modified is None else float(modified.timestamp())


def selected(task: str, work: int, entry: int, *, work_from: int, work_to: int | None = None,
             entry_from: int | None = None, full_tasks: Iterable[str] = ()) -> bool:
    """Whether to read an archive: every archive of a task in ``full_tasks`` (its
    whole history: what is still owed never drops out of view); else one whose
    work is in [work_from, work_to], or that entered from ``entry_from`` on (a
    late part of older work, settled recently; ``entry_from`` defaults to
    ``work_from``)."""
    if task in set(full_tasks):
        return True
    if work >= work_from and (work_to is None or work <= work_to):
        return True
    entry_from = work_from if entry_from is None else entry_from
    return work_to is None and entry >= entry_from


class BucketArchives:
    """The period archives in the bucket, read-only. The storage client's arguments it is given (an
    identity handed in, a bucket) are used for the listing and for each archive read alike. One client reads all
    the archives of a call: there are more each day, and opening one per archive took most of the watch's time."""

    def __init__(self, *, concurrency: int = ARCHIVE_READ_CONCURRENCY, **client_kwargs) -> None:
        self._concurrency = concurrency
        self._client_kwargs = client_kwargs

    def _client(self):
        from reliquary.infrastructure import storage

        return storage.get_s3_client(**self._client_kwargs, max_pool_connections=self._concurrency)

    async def refs(self, *, work_from: int, work_to: int | None = None, tasks: Iterable[str] | None = None,
                   entry_from: int | None = None, full_tasks: Iterable[str] = ()) -> list[ArchiveRef]:
        """The archives ``selected`` keeps, of ``tasks`` or of every task."""
        from reliquary.infrastructure.corpus_period_store import read_period_archive

        wanted = None if tasks is None else {str(task) for task in tasks}
        full = {str(task) for task in full_tasks}
        listed = [row for row in await list_bucket_archives(**self._client_kwargs)
                  if (wanted is None or row[0] in wanted)
                  and selected(row[0], row[1], row[2], work_from=work_from, work_to=work_to,
                               entry_from=entry_from, full_tasks=full)]
        gate = asyncio.Semaphore(self._concurrency)

        async def one(client, task, work, entry, modified):
            async with gate:
                doc = await read_period_archive(task, work, entry, client=client, **self._client_kwargs)
            if doc is None:
                raise RuntimeError(f"period archive {task} {work}-{entry} listed but unreadable")
            return ArchiveRef(task_id=task, work_period=work, entry_period=entry, document=doc,
                              settled_at=modified)

        if not listed:
            return []
        async with self._client() as client:
            return list(await asyncio.gather(*(one(client, *row) for row in listed)))

    async def closings(self, tasks: Iterable[str], *, as_of: float | None = None) -> ClosingsRead:
        """The closing documents of ``tasks`` closed by ``as_of`` (None: any), those well formed and those that are
        not: one listing of the prefix, then each listed one of ``tasks`` fetched. The listing and every fetch
        raise on any error, a refusal (403) included: only a closing the listing does not show is absent."""
        from reliquary.infrastructure import corpus_closing_store

        listed = await corpus_closing_store.list_closings(**self._client_kwargs)
        store = corpus_closing_store.R2ClosingStore(**self._client_kwargs)
        async with self._client() as client:
            return await _read_closings(partial(store.get, client=client), tasks, self._concurrency, as_of=as_of,
                                        listed_at=listed)


class DirectoryArchives:
    """Period archives copied to a local directory, laid out as in the bucket:
    ``<root>/<task id>/<work period>-<entry period>.json[.gz]`` (both periods
    zero-padded to 10 digits). A file's modification time stands for when it
    was settled, unless its body carries ``settled_at``."""

    def __init__(self, root: str | os.PathLike) -> None:
        self._root = Path(root)

    async def refs(self, *, work_from: int, work_to: int | None = None, tasks: Iterable[str] | None = None,
                   entry_from: int | None = None, full_tasks: Iterable[str] = ()) -> list[ArchiveRef]:
        from reliquary.infrastructure.corpus_period_store import parse_key

        wanted = None if tasks is None else {str(task) for task in tasks}
        full = {str(task) for task in full_tasks}
        out = []
        for path in sorted(self._root.glob("*/*.json*")):
            task = path.parent.name
            parsed = parse_key(path.name if path.name.endswith(".gz") else path.name + ".gz")
            if parsed is None or (wanted is not None and task not in wanted):
                continue
            work, entry = parsed
            if not selected(task, work, entry, work_from=work_from, work_to=work_to, entry_from=entry_from,
                            full_tasks=full):
                continue
            raw = path.read_bytes()
            doc = json.loads(gzip.decompress(raw) if path.name.endswith(".gz") else raw)
            settled = doc.get("settled_at", path.stat().st_mtime)
            out.append(ArchiveRef(task_id=task, work_period=work, entry_period=entry, document=doc,
                                  settled_at=float(settled)))
        return out

    async def closings(self, tasks: Iterable[str], *, as_of: float | None = None) -> ClosingsRead:
        """The closing documents of ``tasks`` in ``<root>/closings/`` closed by ``as_of`` (None: any), those well
        formed and those that are not. When each closed is the document's own ``closed_at``, never a file's time:
        one without it cannot be parsed."""
        from reliquary.infrastructure.corpus_closing_store import DirectoryClosings

        store = DirectoryClosings(self._root)
        listed = set(store.listed())
        return await _read_closings(store.get, [t for t in tasks if str(t) in listed], ARCHIVE_READ_CONCURRENCY,
                                    as_of=as_of)


@dataclass(frozen=True, slots=True)
class ClosingsRead:
    """The closing documents read: those the ledger takes, by task, and the tasks whose document is there but
    cannot be parsed (bad JSON, schema, task, residual map or, outside the bucket, close time). Neither kind is a
    reason to stop: a task with no closing taken holds its own pay, and only its own (``obligations.contract_holds``)."""

    found: dict[str, Closing]
    unreadable: tuple[str, ...] = ()


# A closing whose body cannot be read as a document.
_NOT_JSON = object()


async def _read_closings(get, tasks: Iterable[str], concurrency: int, *, as_of: float | None,
                         listed_at: Mapping[str, float | None] | None = None) -> ClosingsRead:
    """``get``: a listed closing's document by task. ``listed_at``: each closing the bucket lists, with its
    object's time, which is when it closed: one of ``tasks`` it does not list is absent, one closed after
    ``as_of`` is not read yet (as an archive written after it), one listed with no time cannot be parsed. Without
    it (``tasks`` are those listed outside the bucket), when it closed is the document's ``closed_at``."""
    wanted = sorted({str(task) for task in tasks})
    unreadable: list[str] = []
    if listed_at is not None:
        unreadable = [task for task in wanted if task in listed_at and listed_at[task] is None]
        wanted = [task for task in wanted if listed_at.get(task) is not None
                  and (as_of is None or listed_at[task] <= as_of)]
    gate = asyncio.Semaphore(concurrency)

    async def one(task: str):
        async with gate:
            try:
                return task, await get(task)
            except ValueError as exc:      # not JSON, or an unusable task id; any other error still raises
                logger.warning("closing of %s skipped: %s", task, exc)
                return task, _NOT_JSON

    found: dict[str, Closing] = {}
    for task, document in await asyncio.gather(*(one(t) for t in wanted)):
        closed_at = listed_at[task] if listed_at is not None else _closed_at(task, document)
        if closed_at is not None and as_of is not None and closed_at > as_of:
            continue
        closing = None if document is _NOT_JSON or closed_at is None else closing_of(task, document, closed_at)
        if closing is None:
            unreadable.append(task)
        else:
            found[task] = closing
    return ClosingsRead(found=found, unreadable=tuple(sorted(unreadable)))


def _closed_at(task: str, document) -> float | None:
    """When a closing kept outside the bucket says its task closed (``closed_at``, a finite number); None (logged)
    when it does not."""
    at = document.get("closed_at") if isinstance(document, Mapping) else None
    if isinstance(at, bool) or not isinstance(at, (int, float)) or not math.isfinite(at):
        if document is not _NOT_JSON:
            logger.warning("closing of %s skipped: closed_at is %r, not a time", task, at)
        return None
    return float(at)


def closing_of(task: str, document, closed_at: float) -> Closing | None:
    """A closing document as the ledger takes it; None (logged) when its schema, task or residual map is not
    what the order control writes."""
    from reliquary.infrastructure.corpus_closing_store import CLOSING_SCHEMA

    if not isinstance(document, Mapping) or document.get("schema") != CLOSING_SCHEMA:
        logger.warning("closing of %s skipped: schema is not %s", task, CLOSING_SCHEMA)
        return None
    if document.get("task_id") not in (None, task):
        logger.warning("closing of %s skipped: it names task %r", task, document.get("task_id"))
        return None
    raw = document.get("residual_debts_by_hotkey")
    if not isinstance(raw, Mapping) or not all(
            isinstance(hotkey, str) and hotkey and not isinstance(share, bool) and isinstance(share, (int, float))
            and math.isfinite(share) and share >= 0 for hotkey, share in raw.items()):
        logger.warning("closing of %s skipped: residual_debts_by_hotkey is not a map of finite shares >= 0", task)
        return None
    return Closing(task_id=task, closed_at=float(closed_at),
                   residual={hotkey: float(share) for hotkey, share in sorted(raw.items())})


# -- price ceilings --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RegistryView:
    """What the ledger and the payer read of the registry: each period task's
    price ceiling (with its pricing, known for sure here: no ``pricing`` param
    is a fixed ceiling), each one's pay ceiling (``cp.pay_ceiling``), the tasks
    declaring an incentive floor (the weight setter then pays their small
    hotkeys less than they earned), and the tasks on the collector rail."""

    ceilings: dict[str, list[Ceiling]]
    pay_ceilings: dict[str, float]
    floored: list[str]
    collector_tasks: list[str]
    # Each collector-rail task's first work period on the rail.
    collector_from: dict[str, int] = field(default_factory=dict)
    # Whether the registry object was there at all (absent reads as no task).
    present: bool = True
    contract_tasks: tuple[str, ...] = ()
    # Period tasks whose registry entry is retired.
    retired_tasks: tuple[str, ...] = ()
    # Period tasks whose order ended: retired (for good), or capped at 0 (what the corpus validator writes once
    # the job is full and drained, ``corpus_autoclose``). Read again at each computation: a cap raised again
    # makes the task open again (``surplus.closed_rails``).
    ended_tasks: tuple[str, ...] = ()
    # Period tasks retired in the registry, and the job each names (None: none). The validator stops admitting
    # and drains a retired task's job at the cap it held when it was retired, whatever the registry writes since
    # (``corpus_hot_jobs`` updates the cap of active tasks only): only the job's public status says when it has
    # drained (``job_drained``).
    retired_jobs: dict[str, str | None] = field(default_factory=dict)
    # The most one work period of each capped period task may ever pay, in pool share
    # (``corpus_periods.period_ceiling``): its pay ceiling, or the cap its order asked for (``cap_max``) when
    # that is higher. A sized cap moves up to it, and the settler pays a period with the cap the task holds when
    # the period settles: a late part of an old period may be paid at a cap the task did not hold yet when the
    # period was worked. On the collector rail no registry write raises it (``task_registry``).
    period_ceilings: dict[str, float] = field(default_factory=dict)


def terms_changed(before: RegistryView, after: RegistryView, anomalies: Iterable[Mapping] = ()) -> str | None:
    """Why what the collector owes, as valued with ``before``, may not hold under ``after``, the registry read again
    (None: it holds).

    The registry is written all day: an order's cap is sized again every few minutes (``admin.cap_sizing``), orders
    start and end. That changes how much work may still come (``surplus.reserve_again`` bounds it again), not what
    the archived work is owed. Two things may: a write the registry refuses for a collector-rail task
    (``task_registry``: its rail, the rail's first period, what it pays under, a higher period ceiling); and a cap
    raised over an archive that was held to the lower one (``anomalies``: the ledger's)."""
    if not after.present:
        return "the task registry is not in the bucket"
    held = {str(a.get("task_id")) for a in anomalies if a.get("kind") == "over_period_budget"}
    for task, first in sorted(before.collector_from.items()):
        if after.collector_from.get(task) != first:
            return f"task {task} is no longer on the collector rail from period {first}"
        if (after.ceilings.get(task) != before.ceilings.get(task)
                or (task in after.contract_tasks) != (task in before.contract_tasks)):
            return f"what task {task} pays under changed"
        if _rose(before.period_ceilings.get(task), after.period_ceilings.get(task)):
            return f"the most a period of task {task} may pay rose"
        if task in held and _rose(before.pay_ceilings.get(task), after.pay_ceilings.get(task)):
            return f"the cap an archive of task {task} was held to rose"
    return None


def _rose(was: float | None, now: float | None) -> bool:
    """Whether a ceiling lets through more than it did; none at all lets through anything."""
    return was is not None and (now is None or now > was)


def contract_tasks_of(refs: Iterable[ArchiveRef], registered: Iterable[str] = ()) -> set[str]:
    """Tasks priced by contract: ``registered`` (the registry's) and those whose archives say so or carry debts."""
    from reliquary.ledger.report import OUTSTANDING_DEBTS, SETTLEMENT_DEBTS

    out = {str(task) for task in registered}
    out.update(str(ref.task_id) for ref in refs if ref.document.get("pricing") == "contract"
               or SETTLEMENT_DEBTS in ref.document or OUTSTANDING_DEBTS in ref.document)
    return out


def closing_late(contract: Iterable[str], *, retired: Iterable[str], read: ClosingsRead) -> tuple[str, ...]:
    """Contract tasks retired in the registry with no closing document yet (listed, never held: what is due by
    the time a later closing is written was announceable before it, so it could never be offset)."""
    seen = set(read.found) | set(read.unreadable)
    return tuple(sorted((set(map(str, contract)) & set(map(str, retired))) - seen))


def _capped_at_zero(cap) -> bool:
    """A cap that reads as 0; one absent or that does not read as a number is not."""
    if isinstance(cap, bool) or not isinstance(cap, (int, float)):
        return False
    return float(cap) == 0.0


def registry_ceilings(declared: Mapping) -> RegistryView:
    """The ``RegistryView`` of the registry's entries. A contract task is valued as an auction (each lease its own
    price)."""
    from reliquary.corpus.token_auction import PRICING_CONTRACT
    from reliquary.shared.task_registry import PAYOUT_RAIL_COLLECTOR, payout_rail, payout_rail_from

    ceilings: dict[str, list[Ceiling]] = {}
    pay_ceilings: dict[str, float] = {}
    period_ceilings: dict[str, float] = {}
    floored: list[str] = []
    collector: list[str] = []
    contracts: list[str] = []
    retired: list[str] = []
    ended: list[str] = []
    retired_jobs: dict[str, str | None] = {}
    collector_from: dict[str, int] = {}
    for task_id, entry in (declared or {}).items():
        params = getattr(entry, "params", None)
        if not isinstance(params, Mapping) or not cp.is_period_task(entry):
            continue
        if params.get("pricing") == PRICING_CONTRACT:
            contracts.append(str(task_id))
        if getattr(entry, "status", None) == "retired":
            retired.append(str(task_id))
            ended.append(str(task_id))
            job = getattr(entry, "job_id", None)
            retired_jobs[str(task_id)] = None if job is None else str(job)
        elif _capped_at_zero(params.get("cap")):
            ended.append(str(task_id))
        view = cp.price_view(params)
        if view is not None and view.get("miner_alpha_per_period") is not None:
            priced = params.get("pricing") in (PRICING_AUCTION, PRICING_CONTRACT)
            pricing = PRICING_AUCTION if priced else PRICING_FIXED
            ceilings[str(task_id)] = [Ceiling.from_view(view, pricing=pricing)]
        bound = cp.pay_ceiling(params)
        if bound is not None:
            pay_ceilings[str(task_id)] = bound
        # A requested cap that does not read as a number bounds nothing: the task is left without one.
        most = cp.period_ceiling(params)
        if most is not None:
            period_ceilings[str(task_id)] = most
        if float(params.get("min_incentive_share") or 0.0) > 0:
            floored.append(str(task_id))
        if payout_rail(params) == PAYOUT_RAIL_COLLECTOR:
            collector.append(str(task_id))
            collector_from[str(task_id)] = int(payout_rail_from(params))
    return RegistryView(ceilings=ceilings, pay_ceilings=pay_ceilings, floored=sorted(floored),
                        collector_tasks=sorted(collector), collector_from=collector_from,
                        present=bool(declared), contract_tasks=tuple(sorted(contracts)),
                        retired_tasks=tuple(sorted(retired)), ended_tasks=tuple(sorted(ended)),
                        retired_jobs=dict(sorted(retired_jobs.items())), period_ceilings=period_ceilings)


async def read_registry_ceilings(**client_kwargs) -> RegistryView:
    """``registry_ceilings`` of the registry in the bucket (read, never written)."""
    from reliquary.infrastructure.task_registry_store import read_registry

    declared, _ = await read_registry(strict=False, **client_kwargs)
    return registry_ceilings(declared)


def http_json(url: str, *, timeout: float = HTTP_TIMEOUT_SECONDS):
    """GET a JSON document; None on 404."""
    if urllib.parse.urlparse(url).scheme not in ("https", "http"):
        raise ValueError(f"not an http(s) URL: {url!r}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - scheme checked above
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def api_ceilings(api: str, job_ids: Iterable[str], *, pricing: Mapping[str, str] | None = None,
                 fetch=http_json) -> dict[str, list[Ceiling]]:
    """Each job's price ceiling from its public status (``pay.price_ceiling``),
    keyed by job id (an order's task id is its job id). ``pricing``: what the
    public order list says of each job (``auction``), when known."""
    out: dict[str, list[Ceiling]] = {}
    for job_id in sorted(set(job_ids)):
        status = fetch(f"{api.rstrip('/')}/corpus/jobs/{urllib.parse.quote(job_id, safe='')}/status")
        view = ((status or {}).get("pay") or {}).get("price_ceiling")
        if view and view.get("miner_alpha_per_period") is not None:
            out[job_id] = [Ceiling.from_view(view, pricing=(pricing or {}).get(job_id))]
    return out


def job_drain(api: str, job_id: str | None, *, fetch=http_json) -> tuple[bool, str, int | None]:
    """Whether a job's public status (``/corpus/jobs/<job>/status``) reads drained, and what was read: its
    ``state``, or why none was. The validator writes ``drained`` once its own drain check passed (every
    submission audited, no record pending, every verdict settled, no settlement window open:
    ``corpus_job_status.stored_job_counts``), and keeps that final status before it unwires the job. Anything
    else is not drained: a job still ``retired``, no status, a status that cannot be read. The third
    result is the settled verdict count from a complete status for this job, for checking its archives."""
    if job_id is None:
        return False, "no job named in the registry", None
    try:
        status = fetch(f"{api.rstrip('/')}/corpus/jobs/{urllib.parse.quote(job_id, safe='')}/status")
    except Exception as exc:  # noqa: BLE001 - unread is not drained
        return False, f"status unreadable: {type(exc).__name__}: {exc}"[:300], None
    if not isinstance(status, Mapping):
        return False, "no status", None
    if status.get("job_id", job_id) != job_id:
        return False, "status names another job", None
    state = status.get("state")
    count = status.get("settled")
    complete = (state == "drained" and status.get("job_id") == job_id and status.get("counts_complete") is True
                and type(count) is int and count >= 0)
    return state == "drained", f"state {state!r}", count if complete else None


def job_drained(api: str, job_id: str | None, *, fetch=http_json) -> tuple[bool, str]:
    drained, detail, _ = job_drain(api, job_id, fetch=fetch)
    return drained, detail


def api_pending(api: str, *, now: float, settled: Iterable[tuple[str, int]] = (), fetch=http_json,
                first_seen: Mapping[str, float] | None = None) -> tuple[list[PendingWork], dict[str, str]]:
    """Work awaiting audit, from the public routes: each served job's unsettled
    periods and oldest undecided arrival (``/corpus/pay``), and each order whose
    accepted submissions are not all audited (``/corpus/jobs``, its status).
    Also each order's pricing, as the order list gives it. ``settled``: the
    (task, work period) already archived (a later part is still pending).
    ``first_seen``: when a job's unaudited work was first seen, by job id."""
    base = api.rstrip("/")
    settled = {(str(task), int(work)) for task, work in settled}
    board = fetch(f"{base}/corpus/pay") or {}
    pending: list[PendingWork] = []
    for job in board.get("jobs") or []:
        job_id, task_id = str(job["job_id"]), str(job.get("task_id") or job["job_id"])
        price = job.get("max_price_alpha_per_mtoken")
        for row in job.get("unsettled_periods") or []:
            work, tokens = int(row["work_period"]), int(row.get("verified_tokens") or 0)
            pending.append(PendingWork(
                job_id=job_id, task_id=task_id, work_period=work, since=cp.period_end(work),
                verified_tokens=tokens, reason="settled_in_part" if (task_id, work) in settled else "unsettled",
                ceiling_alpha=None if price is None else _ceiling_alpha(tokens, float(price), job, board)))
        lag = job.get("settlement_lag_seconds")
        if lag:
            oldest = float(now) - float(lag)
            held = cp.period_of(oldest)
            if cp.period_end(held) <= now:
                # The oldest undecided arrival holds its period, and every later one, from closing.
                pending.append(PendingWork(job_id=job_id, task_id=task_id, work_period=held, since=oldest,
                                           reason="undecided"))
    pricing: dict[str, str] = {}
    listed = fetch(f"{base}/corpus/jobs") or {}
    for order in listed.get("orders") or []:
        job_id = str(order["job_id"])
        if order.get("pricing") == PRICING_AUCTION:
            pricing[job_id] = PRICING_AUCTION
        status = fetch(f"{base}/corpus/jobs/{urllib.parse.quote(job_id, safe='')}/status") or {}
        accepted, audited = status.get("submissions_accepted"), status.get("audited")
        if accepted is None or audited is None or int(accepted) <= int(audited):
            continue
        pending.append(PendingWork(job_id=job_id, task_id=job_id, reason="awaiting_audit",
                                   submissions_awaiting=int(accepted) - int(audited),
                                   since=(first_seen or {}).get(job_id), held=status.get("held")))
    return pending, pricing


def _ceiling_alpha(tokens: int, alpha_per_mtoken: float, job: Mapping, board: Mapping) -> float:
    """At most what ``tokens`` pay at the ceiling, never past the job's cap in alpha."""
    alpha = tokens * alpha_per_mtoken / 1e6
    cap, emission = job.get("cap"), board.get("miner_alpha_per_period")
    if cap is not None and emission is not None:
        alpha = min(alpha, float(cap) * float(emission))
    return alpha


# -- the chain ---------------------------------------------------------------------------------------------------


def epoch_pay_from_info(info, block: int, at: float) -> EpochPay:
    """One epoch's miner incentive from a metagraph read at its block.

    A hotkey without dividends (a miner) received its ``emission``. One with
    dividends also validates: its miner part is its incentive at the miners'
    rate of the epoch (their emission over their incentive). Every hotkey of
    the owner's coldkey, and the owner hotkey, counts as the owner: the chain
    keeps what they are given (burned or recycled), so it is ``burned``, never
    pay."""
    hotkeys = [str(h) for h in info.hotkeys]
    coldkeys = [str(c) for c in (info.coldkeys or [None] * len(hotkeys))]
    emission = [float(e) for e in info.emission]
    dividends = [float(d) for d in info.dividends]
    incentives = [float(i) for i in info.incentives]
    owner = {uid for uid, coldkey in enumerate(coldkeys)
             if info.owner_coldkey is not None and coldkey == str(info.owner_coldkey)}
    if info.owner_hotkey in hotkeys:
        owner.add(hotkeys.index(info.owner_hotkey))
    miners = [uid for uid in range(len(hotkeys)) if dividends[uid] == 0 and uid not in owner]
    miner_incentive = sum(incentives[uid] for uid in miners)
    rate = sum(emission[uid] for uid in miners) / miner_incentive if miner_incentive > 0 else None
    pay: dict[str, float] = {}
    for uid, hotkey in enumerate(hotkeys):
        if uid in owner:
            continue
        alpha = emission[uid] if dividends[uid] == 0 else (incentives[uid] * rate if rate is not None else 0.0)
        if alpha > 0:
            pay[hotkey] = pay.get(hotkey, 0.0) + alpha
    burned = sum(incentives[uid] for uid in owner) * rate if rate is not None else 0.0
    pot = burned + sum(pay.values()) if rate is not None else None
    return EpochPay(block=int(block), at=float(at), pay=pay, burned=burned, pot=pot)


async def read_epoch_pays(subtensor, netuid: int, *, start: float, end: float, head: int | None = None,
                          progress=None) -> tuple[list[EpochPay], dict]:
    """Every epoch of ``netuid`` whose block time is in [start, end), newest
    first walked back from ``head`` (the chain head by default), and what the
    walk read of the subnet (tempo, commit-reveal). Needs an archive node for
    blocks past the pruning horizon of a light one. ``progress(epochs, block)``
    is told every 20 epochs read."""
    from bittensor.core.chain_data.metagraph_info import SelectiveMetagraphIndex

    fields = [getattr(SelectiveMetagraphIndex, name) for name in EPOCH_FIELDS]

    async def info_at(block: int):
        return await _retried(lambda: subtensor.get_metagraph_info(netuid, selected_indices=fields, block=block),
                              f"metagraph of {netuid} at block {block}")

    async def time_at(block: int) -> float:
        stamp = await _retried(lambda: subtensor.get_timestamp(block=block), f"time of block {block}")
        return float(stamp.timestamp())

    if head is None:
        head = int(await _retried(subtensor.get_current_block, "the chain head"))
    subnet = await _retried(lambda: subtensor.get_metagraph_info(netuid, block=head),
                            f"metagraph of {netuid} at block {head}")
    meta = {"head": head, "tempo": int(subnet.tempo),
            "commit_reveal": bool(subnet.commit_reveal_weights_enabled),
            "commit_reveal_period": int(subnet.commit_reveal_period or 0)}
    step = int(subnet.last_step)
    current = await info_at(step)
    epochs: list[EpochPay] = []
    while step > 0:
        at = await time_at(step)
        if at < start:
            break
        if at < end:
            epochs.append(epoch_pay_from_info(current, step, at))
            if progress is not None and len(epochs) % 20 == 0:
                progress(len(epochs), step)
        guess = step - int(current.tempo)
        probe = await info_at(guess)
        if int(probe.last_step) != guess:
            # The tempo changed, or an epoch was skipped: ask the block before this epoch.
            guess = int((await info_at(step - 1)).last_step)
            probe = await info_at(guess)
        if guess >= step:
            raise RuntimeError(f"epoch walk did not move back from block {step}")
        step, current = guess, probe
    return sorted(epochs, key=lambda e: e.block), meta


async def _retried(read, what: str, *, attempts: int = CHAIN_READ_ATTEMPTS,
                   backoff: float = CHAIN_READ_BACKOFF_SECONDS):
    """One chain read, retried: a public archive node answers an occasional
    request with an internal error or a timeout that the next one does not."""
    for attempt in range(1, attempts + 1):
        try:
            return await asyncio.wait_for(read(), timeout=CHAIN_READ_TIMEOUT_SECONDS)
        except Exception as exc:  # noqa: BLE001 - every chain fault is retried the same way
            if attempt == attempts:
                raise RuntimeError(f"chain read failed {attempts} times: {what}: {exc!r}") from exc
            logger.warning("ledger: %s failed (%r); retry %d of %d", what, exc, attempt, attempts - 1)
            await asyncio.sleep(backoff * attempt)


async def read_collector_status(subtensor, netuid: int, *, collector_hotkey: str,
                                collector_coldkey: str | None = None) -> dict:
    """What the chain says now of the subnet's burn and its collector,
    read-only: ``MinerBurned`` (the share of the miners' incentive the owner's
    hotkeys kept at the last tempo), whether stake transfers are open, the
    commit-reveal setting and the immunity period, and the collector hotkey's
    UID, coldkey, registration block, incentive and emission at the last
    epoch, with its stake when its coldkey is given. ``held_by_owner`` names
    why the chain would keep the collector's incentive: its coldkey is the
    subnet owner's, or it is the subnet owner hotkey."""
    from bittensor.core.chain_data.metagraph_info import SelectiveMetagraphIndex as S

    head = int(await _retried(subtensor.get_current_block, "the chain head"))
    burned = await _retried(lambda: subtensor.query_subtensor("MinerBurned", params=[netuid], block=head),
                            "MinerBurned")
    value = getattr(burned, "value", burned)
    bits = int(value["bits"]) if isinstance(value, Mapping) else int(value)
    toggle = await _retried(lambda: subtensor.query_subtensor("TransferToggle", params=[netuid], block=head),
                            "TransferToggle")
    fields = [S.Hotkeys, S.Coldkeys, S.Incentives, S.Emission, S.OwnerHotkey, S.OwnerColdkey, S.LastStep, S.Tempo,
              S.ImmunityPeriod, S.CommitRevealWeightsEnabled, S.CommitRevealPeriod, S.BlockAtRegistration]
    info = await _retried(lambda: subtensor.get_metagraph_info(netuid, selected_indices=fields, block=head),
                          f"metagraph of {netuid} at block {head}")
    hotkeys = [str(h) for h in info.hotkeys]
    uid = hotkeys.index(collector_hotkey) if collector_hotkey in hotkeys else None
    coldkey = None if uid is None else str(info.coldkeys[uid])
    owner_coldkey, owner_hotkey = str(info.owner_coldkey), str(info.owner_hotkey)
    held = []
    if coldkey is not None and coldkey == owner_coldkey:
        held.append("its coldkey is the subnet owner's")
    if collector_hotkey == owner_hotkey:
        held.append("it is the subnet owner hotkey")
    stake = None
    if collector_coldkey:
        stake = int((await _retried(lambda: subtensor.get_stake(collector_coldkey, collector_hotkey, netuid,
                                                                block=head), "the collector's stake")).rao)
    return {"block": head, "netuid": int(netuid), "last_step": int(info.last_step), "tempo": int(info.tempo),
            "miner_burned": bits / 2**32, "transfer_toggle": bool(getattr(toggle, "value", toggle)),
            "commit_reveal": bool(info.commit_reveal_weights_enabled),
            "commit_reveal_period": int(info.commit_reveal_period), "immunity_period": int(info.immunity_period),
            "collector_hotkey": collector_hotkey, "uid": uid, "coldkey": coldkey,
            "registered_at": None if uid is None else int(info.block_at_registration[uid]),
            "held_by_owner": held or None,
            "incentive": None if uid is None else float(info.incentives[uid]),
            "emission_alpha": None if uid is None else float(info.emission[uid]),
            "stake_rao": stake, "owner_hotkey": owner_hotkey, "owner_coldkey": owner_coldkey}


def tier_check(before: float, fraction: float, now: float, *, from_fraction: float = 0.0,
               collector_incentive: float | None = None, tolerance: float = 0.005) -> dict:
    """Whether a tier release moving the collector's fraction from
    ``from_fraction`` to ``fraction`` landed, from ``MinerBurned`` read
    ``before`` it and ``now`` (all from 0 to 1).

    ``MinerBurned`` is about U x (1 - f) for an unpaid share U, so it should be
    near ``before x (1 - fraction) / (1 - from_fraction)``, within
    ``tolerance``; demand moves U, so this drifts. With the collector's
    incentive, the drift-free check: the collector's part of what is unpaid,
    ``incentive / (incentive + MinerBurned)``, should be near ``fraction``."""
    for name, value in (("before", before), ("now", now), ("fraction", fraction), ("from_fraction", from_fraction)):
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} is a share from 0 to 1, got {value!r}")
    if from_fraction >= 1.0:
        raise ValueError("from a fraction of 1 nothing burns: MinerBurned cannot tell a tier")
    expected = before * (1.0 - fraction) / (1.0 - from_fraction)
    within = abs(now - expected) <= tolerance
    ratio = ratio_within = None
    if collector_incentive is not None and collector_incentive + now > 0:
        ratio = collector_incentive / (collector_incentive + now)
        ratio_within = abs(ratio - fraction) <= max(0.002, 0.1 * fraction)
    return {"before": before, "fraction": fraction, "from_fraction": from_fraction, "expected": expected,
            "now": now, "within": within, "tolerance": tolerance, "collector_share": ratio,
            "collector_share_within": ratio_within,
            "landed": ratio_within if ratio_within is not None else within}


async def chain_alpha_per_period(subtensor, netuid: int) -> float:
    """The miners' alpha per period now (``chain.miner_alpha_per_block`` x the
    blocks in a period), the rate of ``RatePolicy(mode="chain")``."""
    from reliquary.infrastructure.chain import miner_alpha_per_block
    from reliquary.validator.corpus_pay import BLOCK_SECONDS

    read = await miner_alpha_per_block(subtensor, netuid)
    return float(read["miner_alpha_per_block"]) * cp.PERIOD_SECONDS / BLOCK_SECONDS


__all__ = [
    "BucketArchives",
    "ClosingsRead",
    "DEFAULT_API",
    "DirectoryArchives",
    "RegistryView",
    "api_ceilings",
    "api_pending",
    "chain_alpha_per_period",
    "closing_late",
    "closing_of",
    "contract_tasks_of",
    "epoch_pay_from_info",
    "http_json",
    "job_drained",
    "list_bucket_archives",
    "read_collector_status",
    "read_epoch_pays",
    "read_registry_ceilings",
    "registry_ceilings",
    "terms_changed",
    "tier_check",
    "selected",
]
