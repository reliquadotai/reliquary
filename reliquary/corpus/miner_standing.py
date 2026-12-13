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
STALE_ASK = "stale_ask"
# A reservation its contract has not refreshed for this long belongs to a task no process runs any more: dropped.
RESERVATION_TTL_SECONDS = 3600
RESERVATION_TOUCH_SECONDS = 300
# A stale reservation whose task's state file says it is still running is kept (its process restarts and refreshes
# it), unless that file was not written for this long either.
TASK_STATE_ALIVE_SECONDS = 86400
# Consecutive no-show disappearances of a hotkey on a market after which its standing offer is withdrawn.
NO_SHOW_WITHDRAW = 3
# After a no-show a hotkey takes at most half the slots it had signed on that market. The cap doubles each time the
# hotkey holds NO_SHOW_CAP_FILL of it, and is lifted NO_SHOW_CAP_SECONDS after the no-show.
NO_SHOW_CAP_FACTOR = 0.5
NO_SHOW_CAP_FILL = 0.9
NO_SHOW_CAP_SECONDS = 7 * 86400
# Arrival: how fast a coldkey's hotkeys take their first lease under a new order contract, as a share of the delay
# they were allowed (0 at once, 1 at its end or a no-show), averaged with weights halving every
# STANDING_HALF_LIFE_SECONDS. A new coldkey starts at ARRIVAL_NEUTRAL, with ARRIVAL_PRIOR_WEIGHT contracts' weight.
ARRIVAL_NEUTRAL = 0.5
ARRIVAL_PRIOR_WEIGHT = 1.0
ARRIVAL_SAMPLES = 20                   # a model's last observed delays (signature to first lease) kept
ARRIVAL_SAMPLE_SECONDS = 7 * 86400     # ...and no older than this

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


def single_turn(market: str | None) -> bool:
    """A single-turn market (``<model>|turn``): its leases' times follow their lengths, so the working share
    (``order_contracts.working_share``) bounds each hotkey and no operator cap applies."""
    return str(market or "").endswith("|turn")


def _empty() -> dict:
    return {"ops": {}, "peaks": {}, "reserved": {}, "offers": {}, "posted": {}, "seen": {}, "busy": {},
            "no_shows": {}, "short": {}, "free_abandons": {}, "arrival": {}, "arrival_delays": {},
            "lease_caps": {}}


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

    def cap_slots(self, op: str, market: str) -> int | None:
        """``op``'s cap on ``market``: None (no cap) on a single-turn market, where each hotkey is bounded by the
        batch it really runs (its working share); elsewhere (episodes, RL) the larger of ``NEW_COLDKEY_SLOTS`` and
        1.5 x its 7-day peak there."""
        if single_turn(market):
            return None
        now = self._clock()
        peak = max((s for t, s in self._read()["peaks"].get(f"{op}|{market}", []) if t > now - _PEAK_WINDOW),
                   default=0)
        return max(NEW_COLDKEY_SLOTS, math.ceil(CAP_FACTOR * peak))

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

    def note_no_show(self, hotkey: str, market: str, slots: int | None = None) -> bool:
        """A contract of ``hotkey`` on ``market`` ended as a no-show. With ``slots`` (what it had signed), the
        hotkey's lease cap there becomes half of it, or of its current cap if lower. At ``NO_SHOW_WITHDRAW`` in a
        row its standing offer there is withdrawn (True): it keeps bidding a market it never shows up on."""
        key = f"{market}|{hotkey}"
        now = self._clock()
        with self._write() as data:
            if slots is not None and slots > 0:
                caps = {k: row for k, row in data.setdefault("lease_caps", {}).items()
                        if now - float(row[1]) < NO_SHOW_CAP_SECONDS}
                base = min(int(slots), int(caps[key][0])) if key in caps else int(slots)
                caps[key] = [max(1, int(base * NO_SHOW_CAP_FACTOR)), now]
                data["lease_caps"] = caps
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

    def lease_cap(self, hotkey: str, market: str) -> int | None:
        """The most slots ``hotkey`` may take on ``market`` after a recent no-show there; None without one."""
        row = (self._read().get("lease_caps") or {}).get(f"{market}|{hotkey}")
        if not row or self._clock() - float(row[1]) >= NO_SHOW_CAP_SECONDS:
            return None
        return int(row[0])

    def grow_lease_cap(self, hotkey: str, market: str, held: int) -> None:
        """``hotkey`` holds ``held`` leases on ``market``: at ``NO_SHOW_CAP_FILL`` of its lease cap, the cap doubles."""
        cap = self.lease_cap(hotkey, market)
        if cap is None or held < math.ceil(NO_SHOW_CAP_FILL * cap):
            return
        key = f"{market}|{hotkey}"
        with self._write() as data:
            row = (data.get("lease_caps") or {}).get(key)
            if row and int(row[0]) == cap:
                row[0] = 2 * cap

    # -- arrival --
    def note_arrival(self, op: str, share: float, *, model: str | None = None, delay: float | None = None) -> None:
        """A contract of ``op`` arrived after ``share`` of its allowed delay (1: a no-show); ``delay`` seconds after
        its signature on ``model``, one of that model's observed delays."""
        now = self._clock()
        share = min(1.0, max(0.0, float(share)))
        with self._write() as data:
            book = data.setdefault("arrival", {})
            rec = book.get(op) or {"s": 0.0, "w": 0.0, "t": now}
            f = 0.5 ** (max(0.0, now - rec["t"]) / STANDING_HALF_LIFE_SECONDS)
            book[op] = {"s": rec["s"] * f + share, "w": rec["w"] * f + 1.0, "t": now}
            if model and delay is not None and delay >= 0:
                kept = [row for row in data.setdefault("arrival_delays", {}).get(model, [])
                        if row[0] > now - ARRIVAL_SAMPLE_SECONDS]
                data["arrival_delays"][model] = (kept + [[now, float(delay)]])[-ARRIVAL_SAMPLES:]

    def arrival(self, op: str) -> float:
        """``op``'s arrival share in [0, 1]: its decayed mean, pulled to ``ARRIVAL_NEUTRAL`` by the prior."""
        rec = self._read().get("arrival", {}).get(op)
        if not rec:
            return ARRIVAL_NEUTRAL
        f = 0.5 ** (max(0.0, self._clock() - rec["t"]) / STANDING_HALF_LIFE_SECONDS)
        return ((rec["s"] * f + ARRIVAL_NEUTRAL * ARRIVAL_PRIOR_WEIGHT)
                / (rec["w"] * f + ARRIVAL_PRIOR_WEIGHT))

    def arrival_delays(self, model: str) -> list[float]:
        """``model``'s observed delays (signature to first lease), the last ``ARRIVAL_SAMPLES`` of the week."""
        cutoff = self._clock() - ARRIVAL_SAMPLE_SECONDS
        return [float(d) for t, d in self._read().get("arrival_delays", {}).get(model, []) if t > cutoff]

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
