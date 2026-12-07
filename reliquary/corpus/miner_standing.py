"""Per-coldkey standing shared by orders and RL: reliability, capacity, standing offers, audit share q_i.

One JSON file per validator host (``<RELIQUARY_AUCTION_STATE_DIR>/standing.json``), written under an
``fcntl.flock`` so the corpus and RL validator processes see each other's writes. In memory without a path.
"""
from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from reliquary.corpus.token_auction import STATE_DIR_ENV, state_path_in

logger = logging.getLogger(__name__)

R_PRIOR_DELIVERED = 8_000_000
R_PRIOR_COMMITTED = 10_000_000
STANDING_HALF_LIFE_SECONDS = 7 * 86400
FREE_ABANDON_SECONDS = 7 * 86400
Q_MIN = 0.02
Q_T0 = 5_000_000
Q_LAMBDA = 1.0
NEW_COLDKEY_SLOTS = 16
CAP_FACTOR = 1.5
# A slot is one sample in flight, one sequence of the miner's batch. A new coldkey on a single-turn market of a model
# of size N (billions of parameters) may take about half a GPU's batch: FLOOR_PARAMS_B / N slots, between 16 and
# FLOOR_MAX_SLOTS (9B: 128, 27B: 43). Markets without a known size (episodes, RL, unnamed) keep NEW_COLDKEY_SLOTS.
FLOOR_PARAMS_B = 1152
FLOOR_MAX_SLOTS = 128
# The cap proven on another single-turn market carries over at this share, scaled by the models' sizes.
TRANSFER_SHARE = 0.5
_SIZE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)[bB](?![a-zA-Z])")

STALE_ASK = "stale_ask"
# A reservation its contract has not refreshed for this long belongs to a task no process runs any more: dropped.
RESERVATION_TTL_SECONDS = 3600
RESERVATION_TOUCH_SECONDS = 300
# A stale reservation whose task's state file says it is still running is kept (its process restarts and refreshes
# it), unless that file was not written for this long either.
TASK_STATE_ALIVE_SECONDS = 86400
# Consecutive no-show disappearances of a hotkey on a market after which its standing offer is withdrawn.
NO_SHOW_WITHDRAW = 3

_DAY = 86400.0
_PEAK_WINDOW = 7 * _DAY


def operator_id(hotkey: str, coldkey_of: Callable[[str], str | None] | None) -> str:
    """``coldkey:<ss58>`` when the coldkey is known, else ``hotkey:<ss58>`` (as ``CorpusAuditor._operator``)."""
    coldkey = None
    if coldkey_of is not None:
        try:
            coldkey = coldkey_of(hotkey)
        except Exception:
            logger.warning("coldkey of %s unavailable; standing kept by hotkey", hotkey[:12], exc_info=True)
    return f"coldkey:{coldkey}" if isinstance(coldkey, str) and coldkey else f"hotkey:{hotkey}"


def market_size_b(market: str) -> float | None:
    """A single-turn market's model size in billions of parameters (``Qwen/Qwen3.5-9B|turn`` -> 9.0), from the
    first ``<n>B`` of the repo's name; None for any other market or a name without one."""
    repo, sep, kind = str(market).rpartition("|")
    if not sep or kind != "turn":
        return None
    found = _SIZE.search(repo.rsplit("/", 1)[-1])
    size = float(found.group(1)) if found else 0.0
    return size if size > 0 else None


def floor_slots(market: str) -> int:
    """A new coldkey's slots on ``market``: about half a GPU's batch for a sized single-turn market, else 16."""
    size = market_size_b(market)
    if size is None:
        return NEW_COLDKEY_SLOTS
    return max(NEW_COLDKEY_SLOTS, min(FLOOR_MAX_SLOTS, round(FLOOR_PARAMS_B / size)))


def _empty() -> dict:
    return {"ops": {}, "peaks": {}, "reserved": {}, "offers": {}, "posted": {}, "seen": {}, "busy": {},
            "no_shows": {}, "short": {}, "free_abandons": {}}


class Standing:
    def __init__(self, path: Path | None, *, clock: Callable[[], float] = time.time):
        self._path = Path(path) if path else None
        self._clock = clock
        self._mutex = threading.RLock()
        self._data = _empty()
        self._mtime: float | None = None

    # -- storage --
    def _load(self, strict: bool = False) -> None:
        if self._path is None:
            return
        try:
            mtime = self._path.stat().st_mtime_ns
        except FileNotFoundError:
            self._data, self._mtime = _empty(), None
            return
        if mtime == self._mtime:
            return
        try:
            data = json.loads(self._path.read_text())
        except (OSError, ValueError):
            if strict:
                raise
            logger.exception("standing: %s unreadable; keeping the last copy", self._path)
            return
        self._data = {**_empty(), **data}
        self._mtime = mtime

    @contextmanager
    def _write(self):
        """Reload under the file lock, yield the data to mutate, then write it back atomically."""
        with self._mutex:
            if self._path is None:
                yield self._data
                return
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path.with_name(self._path.name + ".lock"), "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    self._mtime = None
                    self._load(strict=True)  # a failed reload aborts: never overwrite what we could not read
                    yield self._data
                    tmp = self._path.with_name(self._path.name + ".tmp")
                    tmp.write_text(json.dumps(self._data))
                    os.replace(tmp, self._path)
                    self._mtime = self._path.stat().st_mtime_ns
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)

    def _read(self) -> dict:
        with self._mutex:
            self._load()
            return self._data

    # -- counters --
    def _decayed(self, rec: dict | None, now: float) -> dict:
        rec = dict(rec or {"c": 0.0, "d": 0.0, "clean": 0.0, "t": now})
        f = 0.5 ** (max(0.0, now - rec["t"]) / STANDING_HALF_LIFE_SECONDS)
        rec["c"] *= f
        rec["d"] *= f
        rec["t"] = now
        return rec

    def _bump(self, op: str, **add: float) -> None:
        now = self._clock()
        with self._write() as data:
            rec = self._decayed(data["ops"].get(op), now)
            for key, value in add.items():
                rec[key] += value
            data["ops"][op] = rec

    def reliability(self, op: str) -> float:
        rec = self._decayed(self._read()["ops"].get(op), self._clock())
        return min(1.0, (rec["d"] + R_PRIOR_DELIVERED) / (rec["c"] + R_PRIOR_COMMITTED))

    def committed(self, op: str, tokens: float) -> None:
        self._bump(op, c=float(tokens))

    def delivered(self, op: str, tokens: float) -> None:
        self._bump(op, d=float(tokens))

    def audited(self, op: str, tokens: float, clean: bool) -> None:
        now = self._clock()
        with self._write() as data:
            rec = self._decayed(data["ops"].get(op), now)
            rec["clean"] = rec["clean"] + float(tokens) if clean else 0.0
            data["ops"][op] = rec

    def clean_tokens(self, op: str) -> float:
        """``op``'s clean audited tokens (the trust behind q; a dirty audit resets them)."""
        return float(self._read()["ops"].get(op, {}).get("clean", 0.0))

    def q(self, op: str, order_q: float, *, record_value: float | None = None, held: float | None = None) -> float:
        if order_q >= 1.0:
            return 1.0
        clean = self._read()["ops"].get(op, {}).get("clean", 0.0)
        trust = Q_MIN + (1.0 - Q_MIN) * math.exp(-clean / Q_T0)
        if held is None:
            third = order_q
        elif held > 0 and record_value is not None:
            third = Q_LAMBDA * record_value / held
        else:
            third = 0.0
        return min(1.0, max(Q_MIN, trust, third))

    # -- capacity --
    def note_busy(self, op: str, market: str, slots: int, *, contract_id: str | None = None) -> None:
        """``op``'s busy slots on ``market`` today. With ``contract_id``, ``slots`` are that contract's held leases
        and the day's peak is their sum over every live contract of ``op`` on the market (all hotkeys, all tasks)."""
        now = self._clock()
        day = math.floor(now / _DAY) * _DAY
        key = f"{op}|{market}"
        with self._write() as data:
            if contract_id is not None:
                busy = data.setdefault("busy", {})
                if contract_id in data["reserved"]:
                    busy[contract_id] = int(slots)
                slots = sum(int(busy.get(cid, 0)) for cid, row in data["reserved"].items()
                            if row[0] == op and row[1] == market)
            days = [d for d in data["peaks"].get(key, []) if d[0] > now - _PEAK_WINDOW]
            for d in days:
                if d[0] == day:
                    d[1] = max(d[1], int(slots))
                    break
            else:
                days.append([day, int(slots)])
            data["peaks"][key] = days

    def cap_slots(self, op: str, market: str) -> int:
        """``op``'s cap on ``market``: the largest of the market's floor, 1.5 x its 7-day peak there, and, for a sized
        single-turn market, ``TRANSFER_SHARE`` of the cap it proved on another such market, scaled by the sizes."""
        now = self._clock()
        peaks = self._read()["peaks"]

        def proven(key: str) -> int:
            peak = max((s for t, s in peaks.get(key, []) if t > now - _PEAK_WINDOW), default=0)
            return math.ceil(CAP_FACTOR * peak)

        cap = max(floor_slots(market), proven(f"{op}|{market}"))
        size = market_size_b(market)
        if size is not None:
            for key in peaks:
                owner, _, other = key.partition("|")
                other_size = market_size_b(other)
                if owner == op and other != market and other_size is not None:
                    cap = max(cap, math.floor(TRANSFER_SHARE * proven(key) * other_size / size))
        return cap

    def reserve(self, op: str, market: str, contract_id: str, slots: int, *, hotkey: str | None = None) -> None:
        with self._write() as data:
            data["reserved"][contract_id] = [op, market, int(slots)] + ([hotkey] if hotkey else [])
            data.setdefault("seen", {})[contract_id] = self._clock()

    def release(self, contract_id: str) -> None:
        if contract_id not in self._read()["reserved"]:
            return
        with self._write() as data:
            self._drop(data, contract_id)

    @staticmethod
    def _drop(data: dict, contract_id: str) -> None:
        data["reserved"].pop(contract_id, None)
        data.setdefault("seen", {}).pop(contract_id, None)
        data.setdefault("busy", {}).pop(contract_id, None)

    def _expired(self, data: dict, now: float) -> list[str]:
        seen = data.get("seen") or {}
        return [cid for cid in data["reserved"]
                if cid in seen and float(seen[cid]) < now - RESERVATION_TTL_SECONDS and not self._task_alive(cid)]

    def _task_alive(self, contract_id: str) -> bool:
        """The contract's task state, beside this file, says it still runs (written within
        ``TASK_STATE_ALIVE_SECONDS``): a process down for a while restores and refreshes its reservations, so no sweep
        from another process (or before its own restore) drops them."""
        if self._path is None:
            return False
        state = state_path_in(self._path.parent, contract_id.rsplit(":", 2)[0])
        try:
            if time.time() - state.stat().st_mtime > TASK_STATE_ALIVE_SECONDS:
                return False
            saved = json.loads(state.read_text())
        except (OSError, ValueError):
            return False
        return saved.get("phase") != "ended" and any(
            row.get("contract_id") == contract_id and row.get("state") in ("active", "releasing", "exiting")
            for row in saved.get("contracts") or [] if isinstance(row, dict))

    def sweep(self) -> int:
        """Drop the reservations no live contract refreshed for ``RESERVATION_TTL_SECONDS`` (a task that ended
        without ``end``, a process gone); a row never refreshed is given the TTL from now. The number dropped."""
        now = self._clock()
        data = self._read()
        if not self._expired(data, now) and all(cid in (data.get("seen") or {}) for cid in data["reserved"]):
            return 0
        with self._write() as data:
            seen = data.setdefault("seen", {})
            for cid in data["reserved"]:
                seen.setdefault(cid, now)
            expired = self._expired(data, now)
            for cid in expired:
                self._drop(data, cid)
        if expired:
            logger.info("standing: %d stale reservation(s) dropped", len(expired))
        return len(expired)

    def keep_reserved(self, live: list[tuple[str, str, str, int, str]], idle: set[str] = frozenset()) -> None:
        """Each ``(contract_id, op, market, slots, hotkey)`` of a task's live contracts holds its reservation
        (written again if a sweep or a fresh standing lost it, refreshed every ``RESERVATION_TOUCH_SECONDS``),
        except ``idle`` ones (nothing to lease for now), which give it back. Then ``sweep``."""
        now = self._clock()
        data = self._read()
        seen = data.get("seen") or {}

        def due(cid, op, market, slots, hotkey) -> bool:
            if cid in idle:
                return cid in data["reserved"]
            return (data["reserved"].get(cid) != [op, market, int(slots), hotkey]
                    or float(seen.get(cid, -math.inf)) < now - RESERVATION_TOUCH_SECONDS)

        if any(due(*row) for row in live):
            with self._write() as data:
                for cid, op, market, slots, hotkey in live:
                    if cid in idle:
                        self._drop(data, cid)
                    else:
                        data["reserved"][cid] = [op, market, int(slots), hotkey]
                        data.setdefault("seen", {})[cid] = now
        self.sweep()

    def free_slots(self, op: str, market: str, declared: int) -> int:
        return max(0, int(declared) - self.held(market, op=op))

    def held(self, market: str, *, op: str | None = None, hotkey: str | None = None) -> int:
        """Slots reserved on ``market`` by live contracts, of ``op`` and/or ``hotkey`` when given."""
        return sum(row[2] for row in self._read()["reserved"].values()
                   if row[1] == market and (op is None or row[0] == op)
                   and (hotkey is None or (len(row) > 3 and row[3] == hotkey)))

    def held_by_hotkey(self, hotkey: str) -> int:
        """Slots reserved by ``hotkey``'s live contracts over every market."""
        return sum(row[2] for row in self._read()["reserved"].values() if len(row) > 3 and row[3] == hotkey)

    def take_free_abandon(self, op: str, at: float, claim_id: str | None = None) -> bool:
        """True, and the claim recorded, when ``op`` has no waived abandon in the ``FREE_ABANDON_SECONDS`` before
        ``at``. True again for ``claim_id`` already recorded: the same claim resolved again is the abandon waived.
        Records are ``[at, claim_id]``; an older bare time reads as one with no claim."""
        with self._write() as data:
            book = data.setdefault("free_abandons", {})
            rows = [[float(r[0]), r[1]] if isinstance(r, list) else [float(r), None] for r in book.get(op, [])]
            recent = [r for r in rows if at - r[0] < FREE_ABANDON_SECONDS]
            if claim_id is not None and any(r[1] == claim_id for r in recent):
                return True
            if recent:
                book[op] = recent
                return False
            book[op] = [[float(at), claim_id]]
            return True

    # -- contracts first --
    def mark_short(self, op: str, until: float, *, contract_id: str = "") -> None:
        """``op`` is short on ``contract_id`` (a live contract delivering under its rate) until ``until``; an
        ``until`` already past clears that mark. ``op`` stays short while any of its marks runs."""
        now = self._clock()
        if until <= now and contract_id not in (self._read().get("short") or {}).get(op, {}):
            return
        with self._write() as data:
            book = data.setdefault("short", {})
            marks = {cid: t for cid, t in book.get(op, {}).items() if float(t) > now and cid != contract_id}
            if until > now:
                marks[contract_id] = float(until)
            if marks:
                book[op] = marks
            else:
                book.pop(op, None)

    def short(self, op: str, now: float | None = None) -> bool:
        """A live contract of ``op`` delivers under its rate (a mark not expired)."""
        now = self._clock() if now is None else now
        return any(float(t) > now for t in ((self._read().get("short") or {}).get(op) or {}).values())

    # -- standing offers --
    def post_standing(self, hotkey: str, op: str, market: str, price: float, capacity: int, *,
                      issued_at: float | None = None) -> str | None:
        """Post (capacity 0: withdraw) ``hotkey``'s standing offer. With ``issued_at``, a post not strictly newer
        than the last one kept for (hotkey, market) is refused ``STALE_ASK``: a replayed or late older post never
        revives a withdrawn offer."""
        with self._write() as data:
            if issued_at is not None:
                posted = data.setdefault("posted", {}).setdefault(market, {})
                last = posted.get(hotkey)
                if last is not None and float(issued_at) <= float(last):
                    return STALE_ASK
                posted[hotkey] = float(issued_at)
            book = data["offers"].setdefault(market, {})
            if capacity <= 0:
                book.pop(hotkey, None)
            else:
                book[hotkey] = [float(price), int(capacity), op]
        return None

    def note_no_show(self, hotkey: str, market: str) -> bool:
        """A contract of ``hotkey`` on ``market`` ended as a no-show. At ``NO_SHOW_WITHDRAW`` in a row its standing
        offer there is withdrawn (True): it keeps bidding a market it never shows up on."""
        key = f"{market}|{hotkey}"
        with self._write() as data:
            shows = data.setdefault("no_shows", {})
            shows[key] = int(shows.get(key, 0)) + 1
            if shows[key] < NO_SHOW_WITHDRAW:
                return False
            shows.pop(key, None)
            return data["offers"].get(market, {}).pop(hotkey, None) is not None

    def showed_up(self, hotkey: str, market: str) -> None:
        """``hotkey`` delivered on ``market``: its no-shows are no longer in a row."""
        key = f"{market}|{hotkey}"
        if key not in (self._read().get("no_shows") or {}):
            return
        with self._write() as data:
            data.setdefault("no_shows", {}).pop(key, None)

    def standing_offers(self, market: str) -> dict[str, tuple[float, int]]:
        return {hk: (p, c) for hk, (p, c, _op) in self._read()["offers"].get(market, {}).items()}

    def declared_capacity(self, hotkey: str) -> int | None:
        """The largest capacity of ``hotkey``'s standing offers over every market; None without one."""
        caps = [int(book[hotkey][1]) for book in self._read()["offers"].values() if hotkey in book]
        return max(caps) if caps else None


_shared: dict[str, Standing] = {}


def shared_standing(clock: Callable[[], float] = time.time) -> Standing:
    """The process's Standing on ``<RELIQUARY_AUCTION_STATE_DIR>/standing.json`` (in memory if unset)."""
    root = os.environ.get(STATE_DIR_ENV) or ""
    if root not in _shared:
        _shared[root] = Standing(Path(root) / "standing.json" if root else None, clock=clock)
    return _shared[root]
