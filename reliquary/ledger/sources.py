"""What the payout ledger reads, and only reads.

- period archives: the bucket's ``reliquary/corpus-periods/`` prefix
  (``corpus_period_store``), listed once with each object's time (when it was
  settled), or a local directory laid out the same way;
- the debt documents of contract tasks: the bucket's
  ``reliquary/corpus-closings/`` prefix (``corpus_closing_store``), listed once
  with each object's time (when it was written), or ``<root>/closings/``;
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
    """The period archives in the bucket, read-only."""

    def __init__(self, *, concurrency: int = ARCHIVE_READ_CONCURRENCY, **client_kwargs) -> None:
        self._concurrency = concurrency
        self._client_kwargs = client_kwargs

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

        async def one(task, work, entry, modified):
            async with gate:
                doc = await read_period_archive(task, work, entry)
            if doc is None:
                raise RuntimeError(f"period archive {task} {work}-{entry} listed but unreadable")
            return ArchiveRef(task_id=task, work_period=work, entry_period=entry, document=doc,
                              settled_at=modified)

        return list(await asyncio.gather(*(one(*row) for row in listed)))

    async def closings(self, tasks: Iterable[str], *, as_of: float) -> ClosingsRead:
        """The debt documents of ``tasks`` written by ``as_of``: one listing of the prefix, then one read of each
        listed document of a task asked for (a task with no document is never read)."""
        from reliquary.infrastructure import storage
        from reliquary.infrastructure.corpus_closing_store import CLOSINGS_PREFIX

        wanted = {str(task) for task in tasks}
        bucket = self._client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")
        listed: list[tuple[str, str, str, float]] = []
        async with storage.get_s3_client(**self._client_kwargs) as client:
            paginator = client.get_paginator("list_objects_v2")
            async for page in paginator.paginate(Bucket=bucket, Prefix=CLOSINGS_PREFIX):
                for obj in page.get("Contents", []) or []:
                    key = obj["Key"]
                    rest = key[len(CLOSINGS_PREFIX):] if key.startswith(CLOSINGS_PREFIX) else ""
                    named = _closing_name(rest)
                    if named is None:
                        _log_ignored("closing key", key, rest.partition("/")[0] in wanted)
                        continue
                    if named[0] not in wanted:
                        continue
                    if obj.get("LastModified") is None:
                        raise RuntimeError(f"closing {key} listed without a time")
                    closed_at = float(obj["LastModified"].timestamp())
                    if closed_at <= as_of:
                        listed.append((key, *named, closed_at))
            gate = asyncio.Semaphore(self._concurrency)

            async def one(key: str, task: str, doc_id: str, closed_at: float):
                from botocore.exceptions import ClientError

                from reliquary.infrastructure.corpus_closing_store import _is_missing

                async with gate:
                    try:
                        resp = await client.get_object(Bucket=bucket, Key=key)
                    except ClientError as exc:
                        if _is_missing(exc):
                            logger.info("closing %s listed, then gone: skipped", key)
                            return None
                        raise
                    raw = await storage._read_object_body(resp)
                return task, doc_id, closed_at, raw

            read = [row for row in await asyncio.gather(*(one(*row) for row in listed)) if row is not None]
        return _closings_read(read)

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

    async def closings(self, tasks: Iterable[str], *, as_of: float) -> ClosingsRead:
        """The debt documents of ``tasks`` in ``<root>/closings/<task>/<doc>.json`` written by ``as_of``, each at
        the time in its sidecar ``<doc>.json.closed_at`` when present, else its modification time."""
        wanted = {str(task) for task in tasks}
        read = []
        for path in sorted((self._root / "closings").glob("*/*.json")):
            named = _closing_name(f"{path.parent.name}/{path.name}")
            if named is None:
                _log_ignored("closing file", path, path.parent.name in wanted)
                continue
            if named[0] not in wanted:
                continue
            sidecar = path.with_name(path.name + ".closed_at")
            if sidecar.exists():
                try:
                    closed_at = float(sidecar.read_text().strip())
                except ValueError as exc:
                    raise ValueError(f"closing sidecar {sidecar} is not a time in seconds") from exc
            else:
                closed_at = path.stat().st_mtime
            if closed_at <= as_of:
                read.append((*named, float(closed_at), path.read_bytes()))
        return _closings_read(read)


@dataclass(frozen=True, slots=True)
class ClosingsRead:
    """The debt documents read: those the ledger takes, by task, in (``closed_at``, ``doc_id``) order; and, by
    task, the time of each document there that cannot be parsed (bad JSON, schema, task, document id or residual
    map). Those take no offset; the payer holds what they could have taken (``obligations.unreadable_holds``).
    ``unreadable_end``: the tasks whose unreadable documents include the end one."""

    found: dict[str, tuple[Closing, ...]]
    unreadable: dict[str, tuple[float, ...]] = field(default_factory=dict)
    unreadable_end: frozenset[str] = frozenset()

    def ended(self) -> set[str]:
        """The tasks with an end document, readable or not."""
        from reliquary.infrastructure.corpus_closing_store import END_DOC_ID

        return {task for task, docs in self.found.items() if any(c.doc_id == END_DOC_ID for c in docs)} | set(
            self.unreadable_end)


def _log_ignored(what: str, name, wanted: bool) -> None:
    """An object under a wanted task's prefix that is not a ``<doc>.json`` may be a debt we would miss: a warning."""
    (logger.warning if wanted else logger.info)("%s %s ignored: not <task>/<doc>.json", what, name)


def _closing_name(rest: str) -> tuple[str, str] | None:
    """(task, doc id) of ``<task>/<doc>.json`` under the closings prefix; None for anything else."""
    from reliquary.infrastructure.corpus_closing_store import doc_id_of

    task, _, name = rest.partition("/")
    if not task or "/" in name or not name.endswith(".json"):
        return None
    try:
        return task, doc_id_of(name[:-len(".json")])
    except ValueError:
        return None


def _closings_read(read: Iterable[tuple[str, str, float, bytes]]) -> ClosingsRead:
    from reliquary.infrastructure.corpus_closing_store import END_DOC_ID

    found: dict[str, list[Closing]] = {}
    unreadable: dict[str, list[float]] = {}
    unreadable_end: set[str] = set()
    for task, doc_id, closed_at, raw in read:
        try:
            document = json.loads(raw)
        except ValueError as exc:       # not JSON (UnicodeDecodeError is one)
            logger.warning("closing %s/%s skipped: %s", task, doc_id, exc)
            document = None
        closing = None if document is None else closing_of(task, doc_id, document, closed_at)
        if closing is None:
            unreadable.setdefault(task, []).append(closed_at)
            if doc_id == END_DOC_ID:
                unreadable_end.add(task)
        else:
            found.setdefault(task, []).append(closing)
    return ClosingsRead(
        found={task: tuple(sorted(docs, key=lambda c: (c.closed_at, c.doc_id)))
               for task, docs in sorted(found.items())},
        unreadable={task: tuple(sorted(times)) for task, times in sorted(unreadable.items())},
        unreadable_end=frozenset(unreadable_end))


def closing_of(task: str, doc_id: str, document, closed_at: float) -> Closing | None:
    """A debt document as the ledger takes it; None (logged) when its schema, task, document id or residual map
    is not what the order control writes. ``closed_at`` is the object's time, never the body's."""
    from reliquary.infrastructure.corpus_closing_store import CLOSING_SCHEMA

    if not isinstance(document, Mapping) or document.get("schema") != CLOSING_SCHEMA:
        logger.warning("closing of %s skipped: schema is not %s", task, CLOSING_SCHEMA)
        return None
    if document.get("task_id") not in (None, task):
        logger.warning("closing of %s skipped: it names task %r", task, document.get("task_id"))
        return None
    if document.get("doc_id") not in (None, doc_id):
        logger.warning("closing %s/%s skipped: it names document %r", task, doc_id, document.get("doc_id"))
        return None
    raw = document.get("residual_debts_by_hotkey")
    if not isinstance(raw, Mapping) or not all(
            isinstance(hotkey, str) and hotkey and not isinstance(share, bool) and isinstance(share, (int, float))
            and math.isfinite(share) and share >= 0 for hotkey, share in raw.items()):
        logger.warning("closing of %s skipped: residual_debts_by_hotkey is not a map of finite shares >= 0", task)
        return None
    return Closing(task_id=task, doc_id=doc_id, closed_at=float(closed_at),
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


def contract_tasks_of(refs: Iterable[ArchiveRef], registered: Iterable[str] = ()) -> set[str]:
    """Tasks priced by contract: ``registered`` (the registry's) and those whose archives say so or carry debts."""
    from reliquary.ledger.report import OUTSTANDING_DEBTS, SETTLEMENT_DEBTS

    out = {str(task) for task in registered}
    out.update(str(ref.task_id) for ref in refs if ref.document.get("pricing") == "contract"
               or SETTLEMENT_DEBTS in ref.document or OUTSTANDING_DEBTS in ref.document)
    return out


def closing_late(contract: Iterable[str], *, retired: Iterable[str], read: ClosingsRead) -> tuple[str, ...]:
    """Contract tasks retired in the registry with no end document yet, readable or not; claim notices alone do
    not close a task (listed, never held: what is due by the time a later end document is written was
    announceable before it, so it could never be offset)."""
    return tuple(sorted((set(map(str, contract)) & set(map(str, retired))) - read.ended()))


def registry_ceilings(declared: Mapping) -> RegistryView:
    """The ``RegistryView`` of the registry's entries. A contract task is valued as an auction (each lease its own
    price)."""
    from reliquary.corpus.token_auction import PRICING_CONTRACT
    from reliquary.shared.task_registry import PAYOUT_RAIL_COLLECTOR, payout_rail, payout_rail_from

    ceilings: dict[str, list[Ceiling]] = {}
    pay_ceilings: dict[str, float] = {}
    floored: list[str] = []
    collector: list[str] = []
    contracts: list[str] = []
    retired: list[str] = []
    collector_from: dict[str, int] = {}
    for task_id, entry in (declared or {}).items():
        params = getattr(entry, "params", None)
        if not isinstance(params, Mapping) or not cp.is_period_task(entry):
            continue
        if params.get("pricing") == PRICING_CONTRACT:
            contracts.append(str(task_id))
        if getattr(entry, "status", None) == "retired":
            retired.append(str(task_id))
        view = cp.price_view(params)
        if view is not None and view.get("miner_alpha_per_period") is not None:
            priced = params.get("pricing") in (PRICING_AUCTION, PRICING_CONTRACT)
            pricing = PRICING_AUCTION if priced else PRICING_FIXED
            ceilings[str(task_id)] = [Ceiling.from_view(view, pricing=pricing)]
        bound = cp.pay_ceiling(params)
        if bound is not None:
            pay_ceilings[str(task_id)] = bound
        if float(params.get("min_incentive_share") or 0.0) > 0:
            floored.append(str(task_id))
        if payout_rail(params) == PAYOUT_RAIL_COLLECTOR:
            collector.append(str(task_id))
            collector_from[str(task_id)] = int(payout_rail_from(params))
    return RegistryView(ceilings=ceilings, pay_ceilings=pay_ceilings, floored=sorted(floored),
                        collector_tasks=sorted(collector), collector_from=collector_from,
                        present=bool(declared), contract_tasks=tuple(sorted(contracts)),
                        retired_tasks=tuple(sorted(retired)))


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
    "list_bucket_archives",
    "read_collector_status",
    "read_epoch_pays",
    "read_registry_ceilings",
    "registry_ceilings",
    "tier_check",
    "selected",
]
