"""Read-modify-write on one hotkey's slot inside the job's ``miners.json``
CAS object, retrying a conflict by re-reading rather than ever writing a
stale document over a concurrent writer's (Task 4, spec §5)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import replace
import logging
import math
import re
import time

from reliquary.corpus.audit_policy import MinerState
from reliquary.infrastructure.corpus_job_store import CorpusStoreConflict

try:
    from botocore.exceptions import BotoCoreError, ClientError
except ImportError:  # pragma: no cover - botocore ships with the store
    BotoCoreError = ClientError = OSError

logger = logging.getLogger(__name__)

# Throttled (R2 allows about one write per second to a key), 5xx, reset or
# timeout: the same transport errors the corpus route answers 503 for.
_TRANSIENT_ERRORS = (ClientError, BotoCoreError, OSError, asyncio.TimeoutError)
_BACKOFF_SECONDS = 0.5
_MAX_BACKOFF_SECONDS = 8.0

# Bounds for the fields a stored entry may carry, keyed by the MinerState
# field name; checked only when the field is present, so a fresh/default
# entry ({}) never trips these.
_NONNEGATIVE_INT_FIELDS = ("audited_passed",)
_FINITE_NUMBER_LIST_FIELDS = ("confirmed_failures", "mant_mean_history")
_FINITE_NUMBER_OR_NONE_FIELDS = ("suspect_until", "banned_until", "forfeit_before")
_SUBMISSION_ID = re.compile(r"[0-9a-f]{64}")


def _is_finite_number(value: object) -> bool:
    # bool is an int subclass in Python; excluded so a stray `true`/`false`
    # in the JSON is caught rather than silently read as 0/1.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_document(document: object, job_id: str) -> Mapping:
    # This object enforces bans: a document that hand-editing turned into a
    # list or string must fail loudly here, not read back as "no miners yet".
    if not isinstance(document, Mapping):
        raise ValueError(f"miners.json for job {job_id!r} is not an object, got {document!r}")
    return document


def _validate_entry(entry: object, job_id: str, hotkey: str) -> Mapping:
    """The stored shape for one hotkey, checked before it reaches
    ``MinerState.from_dict`` — which would otherwise turn a non-mapping or a
    field of the wrong type into a silently fresh (probation, unbanned)
    state, or a ``MinerState`` whose bad field fails far from here."""
    if not isinstance(entry, Mapping):
        raise ValueError(
            f"miners.json entry for hotkey {hotkey!r} in job {job_id!r} is not an object, got {entry!r}"
        )
    for field in _NONNEGATIVE_INT_FIELDS:
        if field not in entry:
            continue
        value = entry[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                f"{field} for hotkey {hotkey!r} in job {job_id!r} must be a non-negative int, "
                f"got {value!r}"
            )
    for field in _FINITE_NUMBER_LIST_FIELDS:
        if field not in entry:
            continue
        value = entry[field]
        if not isinstance(value, list) or not all(_is_finite_number(v) for v in value):
            raise ValueError(
                f"{field} for hotkey {hotkey!r} in job {job_id!r} must be a list of finite numbers, "
                f"got {value!r}"
            )
    for field in _FINITE_NUMBER_OR_NONE_FIELDS:
        if field not in entry:
            continue
        value = entry[field]
        if value is not None and not _is_finite_number(value):
            raise ValueError(
                f"{field} for hotkey {hotkey!r} in job {job_id!r} must be a finite number or null, "
                f"got {value!r}"
            )
    for field in ("failure_ids", "pass_ids"):
        if field not in entry:
            continue
        value = entry[field]
        if not isinstance(value, list) or not all(
            isinstance(v, str) and _SUBMISSION_ID.fullmatch(v) for v in value
        ):
            raise ValueError(
                f"{field} for hotkey {hotkey!r} in job {job_id!r} must be a list of "
                f"64-lowercase-hex submission ids, got {value!r}"
            )
    return entry


# A hotkey's probation progress, shared by the jobs that name one trust document:
# a new order does not put a trusted hotkey back in probation, and a confirmed
# failure anywhere resets it everywhere. Suspicion and bans stay per job: the draw
# check still refuses some honest samples at T < 1 (2026-11-07), and a ban carried
# to every order would cost an honest miner a week.
TRUST_FIELDS = ("audited_passed",)
# A base market also shares the forfeit (its orders draw on one hotkey's whole flow, `base_market.audit`): a
# confirmed failure on one order forfeits that hotkey's unpaid work on all of them. Not a ban: at most a hold's work.
BASE_TRUST_FIELDS = ("audited_passed", "forfeit_before")


def _standing(state: MinerState, cap: int | None, fields=TRUST_FIELDS) -> dict:
    """The trust document's entry: the standing alone, its pass count capped at
    the probation it decides (past it, a pass changes nothing there)."""
    entry = {field: getattr(state, field) for field in fields}
    if cap is not None:
        entry["audited_passed"] = min(entry["audited_passed"], cap)
    return entry


def _shared(state: MinerState, standing: MinerState, fields) -> MinerState:
    """``state`` with the trust document's fields; a forfeit keeps the later of the two."""
    values = {field: getattr(standing, field) for field in fields}
    if "forfeit_before" in values:
        values["forfeit_before"] = max((t for t in (state.forfeit_before, standing.forfeit_before) if t is not None),
                                       default=None)
    return replace(state, **values)


class MinerStates:
    """The per-job miners document, addressed one hotkey at a time; with a
    ``trust_id``, each hotkey's probation progress (``TRUST_FIELDS``) comes from
    and goes to that shared document instead."""

    __slots__ = ("_records", "_job_id", "_sleep", "_clock", "_mirror", "_mirror_lock", "_trust", "_trust_cap",
                 "_trust_fields")

    def __init__(self, records, job_id: str, *, sleep=asyncio.sleep, clock=time.time,
                 trust_id: str | None = None, trust_cap: int | None = None,
                 trust_fields: tuple[str, ...] = TRUST_FIELDS) -> None:
        self._records = records
        self._job_id = job_id
        self._sleep = sleep
        self._clock = clock
        self._trust = MinerStates(records, trust_id, sleep=sleep, clock=clock) if trust_id else None
        self._trust_cap = trust_cap
        self._trust_fields = tuple(trust_fields)
        # The last document read or written, and when: the miner status route
        # answers from it instead of reading the store per request.
        self._mirror: tuple[Mapping, float] | None = None
        self._mirror_lock: asyncio.Lock | None = None

    async def _read_document(self) -> tuple[Mapping, str | None]:
        document, etag = await self._records.read_miners(self._job_id)
        document = _validate_document(document, self._job_id)
        self._mirror = (document, self._clock())
        return document, etag

    def _own(self, document: Mapping, hotkey: str) -> MinerState:
        return MinerState.from_dict(_validate_entry(document.get(hotkey, {}), self._job_id, hotkey))

    def _entry(self, document: Mapping, hotkey: str, trust: Mapping | None = None) -> MinerState:
        state = self._own(document, hotkey)
        if self._trust is None:
            return state
        if trust is None:
            trust = (self._trust.mirror() or ({}, 0.0))[0]
        standing = self._trust._own(trust, hotkey)
        return _shared(state, standing, self._trust_fields)

    def mirror(self) -> tuple[Mapping, float] | None:
        """The last document seen and when, or None before any read."""
        return self._mirror

    def forget_mirror(self) -> None:
        """Another process wrote the document: the next ``state_at_most`` reads it."""
        self._mirror = None

    async def state_at_most(self, hotkey: str, max_age: float) -> tuple[MinerState, float]:
        """``hotkey``'s state from a document at most ``max_age`` seconds old,
        read only when the mirror is older; one read at a time."""
        if self._mirror_lock is None:
            self._mirror_lock = asyncio.Lock()
        async with self._mirror_lock:
            if self._mirror is None or self._clock() - self._mirror[1] > max_age:
                await self._read_document()
        document, at = self._mirror
        if self._trust is not None:
            _, trusted_at = await self._trust.state_at_most(hotkey, max_age)
            at = min(at, trusted_at)
        return self._entry(document, hotkey), at

    def state_within(self, hotkey: str, max_age: float) -> MinerState | None:
        """``hotkey``'s state from the documents last read, without waiting; None if one is older than ``max_age``."""
        for states in (self, self._trust):
            if states is not None and (states._mirror is None or self._clock() - states._mirror[1] > max_age):
                return None
        return self._entry(self._mirror[0], hotkey)

    async def _read_trust(self) -> Mapping | None:
        return None if self._trust is None else (await self._trust._read_document())[0]

    async def get(self, hotkey: str) -> MinerState:
        document, _ = await self._read_document()
        return self._entry(document, hotkey, await self._read_trust())

    async def get_many(self, hotkeys) -> dict[str, MinerState]:
        """Several hotkeys' states from one read of the document (and of the trust one)."""
        document, _ = await self._read_document()
        trust = await self._read_trust()
        return {hotkey: self._entry(document, hotkey, trust) for hotkey in hotkeys}

    async def hotkeys(self) -> list[str]:
        document, _ = await self._read_document()
        return sorted(document)

    async def update(
        self, hotkey: str, change: Callable[[MinerState], MinerState], attempts: int = 6
    ) -> MinerState:
        return (await self.update_many({hotkey: change}, attempts))[hotkey]

    async def update_many(
        self, changes: Mapping[str, Callable[[MinerState], MinerState]], attempts: int = 6
    ) -> dict[str, MinerState]:
        """Apply each hotkey's ``change`` to its current state and write them
        all back in one compare-and-swap. On a conflict, re-read the whole
        document (another writer may have landed) and re-apply every change
        to the fresh state, so a ban set by an earlier update is never
        clobbered by a write built from a stale read. A transport error
        (throttling above all) backs off and retries, within ``attempts``."""
        for attempt in range(attempts):
            try:
                document, etag = await self._read_document()
                trust = trust_etag = None
                if self._trust is not None:
                    trust, trust_etag = await self._trust._read_document()
                updated = {hotkey: change(self._entry(document, hotkey, trust))
                           for hotkey, change in changes.items()}
                if self._trust is not None:
                    # The standing first: a crash before the order's own write then re-applies
                    # the change, which counts a pass again (up to the cap) or resets again.
                    fields = self._trust_fields
                    standings = {hotkey: _standing(state, self._trust_cap, fields)
                                 for hotkey, state in updated.items()}
                    moved = {hotkey: entry for hotkey, entry in standings.items()
                             if entry != _standing(self._trust._own(trust, hotkey), self._trust_cap, fields)}
                    if moved:
                        shared = {**trust, **moved}
                        await self._records.write_miners(self._trust._job_id, shared, trust_etag)
                        self._trust._mirror = (shared, self._clock())
                written = {**document,
                           **{hotkey: state.to_dict() for hotkey, state in updated.items()}}
                await self._records.write_miners(self._job_id, written, etag)
                # What this process wrote is the latest: a ban decided here is seen by the next check at once.
                self._mirror = (written, self._clock())
            except CorpusStoreConflict:
                continue
            except _TRANSIENT_ERRORS:
                if attempt + 1 >= attempts:
                    raise
                delay = min(_MAX_BACKOFF_SECONDS, _BACKOFF_SECONDS * 2**attempt)
                logger.warning("miners.json of job %s unavailable; retrying in %.1f s",
                               self._job_id, delay, exc_info=True)
                await self._sleep(delay)
                continue
            self._mirror = (written, self._clock())
            return updated
        raise CorpusStoreConflict(
            f"could not update hotkeys {sorted(changes)!r} in job {self._job_id!r} "
            f"after {attempts} attempts"
        )
