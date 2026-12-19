"""Prefix continuation of the gateway's turns: a multi-turn RL episode samples each turn as a plain gateway job, and
turn k+1's prompt starts with turn k's prompt and completion (then the tool output). Each delivered sequence of a
gateway job is recorded (order, length, prefix hash, sha256, miner, adapter); a new gateway job whose prompt extends
the longest such sequence of its order and adapter is that sequence's next turn: it waits for the same miner
(``schedule.AFFINITY_S``) and that miner pays as input only the tokens past the recorded length
(``work.input_to_compute``). Another adapter never matches (the miner's cache is stale).

Lookup is one vectorised pass over the new prompt (a polynomial prefix hash), probed at each recorded length and
confirmed by the entry's sha256. Entries live ``CONTINUATION_TTL_S`` and at most ``MAX_PER_ORDER`` per order. In
memory only: a restart forgets them, and a turn after it pays its whole context."""
from __future__ import annotations

import hashlib
import time
from array import array
from collections import Counter, OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

CONTINUATION_TTL_S = 600.0     # longer than a turn's tools take; an older context is gone from the miner's cache
MAX_PER_ORDER = 16384          # entries per order, oldest dropped (one per delivered sequence)
_BASE = 1_000_003              # prefix hash mod 2**64; a hit is confirmed by sha256, a collision only misses


@dataclass
class Continuation:
    miner: str
    length: int
    turn: int
    digest: bytes
    at: float


def _pack(tokens: Sequence[int]) -> bytes | None:
    try:
        return array("q", tokens).tobytes()
    except (OverflowError, TypeError):
        return None


_POW = np.ones(1, dtype=np.uint64)


def _powers(n: int) -> np.ndarray:
    """_BASE**i mod 2**64 for i < n (cached)."""
    global _POW
    if len(_POW) < n:
        grown = np.full(max(n, 2 * len(_POW)), _BASE, dtype=np.uint64)
        grown[0] = 1
        _POW = np.cumprod(grown, dtype=np.uint64)
    return _POW[:n]


def _terms(packed: bytes, start: int) -> np.ndarray:
    """Each token's term of the prefix hash, the first at position ``start``: (t + 1) * _BASE**i mod 2**64."""
    t = np.frombuffer(packed, dtype=np.int64).astype(np.uint64) + np.uint64(1)
    return t * _powers(start + len(t))[start:]


class Continuations:
    def __init__(self, *, ttl_s: float = CONTINUATION_TTL_S, max_per_order: int = MAX_PER_ORDER,
                 clock: Callable[[], float] = time.time) -> None:
        self.ttl_s, self.max_per_order, self.clock = ttl_s, max_per_order, clock
        self._orders: dict[str, OrderedDict[tuple, Continuation]] = {}   # key (length, hash, adapter), oldest first
        self._lengths: dict[str, Counter] = {}

    def _pop_oldest(self, order: str) -> None:
        key, _ = self._orders[order].popitem(last=False)
        lengths = self._lengths[order]
        lengths[key[0]] -= 1
        if not lengths[key[0]]:
            del lengths[key[0]]

    def _prune(self, now: float) -> None:
        for order in list(self._orders):
            entries = self._orders[order]
            while entries and (now - next(iter(entries.values())).at >= self.ttl_s
                               or len(entries) > self.max_per_order):
                self._pop_oldest(order)
            if not entries:
                del self._orders[order], self._lengths[order]

    def record(self, order: str, prompt: Sequence[int], completions: Sequence[Sequence[int]], *, miner: str,
               adapter: str | None, turn: int) -> None:
        """A delivered job: one entry per sequence (prompt + its completion)."""
        packed = _pack(prompt)
        if packed is None:
            return
        now = self.clock()
        head, sha = int(_terms(packed, 0).sum(dtype=np.uint64)), hashlib.sha256(packed)
        entries = self._orders.setdefault(order, OrderedDict())
        lengths = self._lengths.setdefault(order, Counter())
        for completion in completions:
            tail = _pack(completion)
            if tail is None:
                continue
            digest = sha.copy()
            digest.update(tail)
            n = len(prompt) + len(completion)
            key = (n, (head + int(_terms(tail, len(prompt)).sum(dtype=np.uint64))) % (1 << 64), adapter)
            if entries.pop(key, None) is None:
                lengths[n] += 1
            entries[key] = Continuation(miner, n, turn, digest.digest(), now)
        self._prune(now)

    def match(self, order: str, prompt: Sequence[int], *, adapter: str | None) -> Continuation | None:
        """The longest live entry of ``order`` and ``adapter`` whose sequence is a strict prefix of ``prompt``."""
        now = self.clock()
        self._prune(now)
        entries = self._orders.get(order)
        if not entries:
            return None
        candidates = sorted((n for n in self._lengths[order] if 0 < n < len(prompt)), reverse=True)
        if not candidates:
            return None
        packed = _pack(prompt)
        if packed is None:
            return None
        prefix = np.cumsum(_terms(packed[:8 * candidates[0]], 0), dtype=np.uint64)     # prefix[n-1]: tokens[:n]
        for n in candidates:
            hit = entries.get((n, int(prefix[n - 1]), adapter))
            if hit is not None and hashlib.sha256(packed[:8 * n]).digest() == hit.digest:
                return hit
        return None
