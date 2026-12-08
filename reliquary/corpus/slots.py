"""How many completions a prompt still accepts.

Sparse on purpose: a generated source declares up to ``1 << 31`` prompts, so
only the prompts actually consumed may cost memory.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Mapping
from dataclasses import dataclass


# An eval job reopens a prompt's slot when a submission fails its audit, up to
# this many attempts per prompt in all (as a multiple of its slots).
ATTEMPTS_PER_SLOT = 3


# How `GET .../open` writes `SlotLedger.open_bitmap`: base64 of the bytes, row
# `prompt_start + i` at byte `i >> 3`, mask `0x80 >> (i & 7)`.
OPEN_ENCODING = "bitmap-msb0-base64"


@dataclass(frozen=True)
class OpenMap:
    """A job's open prompts as the validator answered them (``parse_open_map``)."""

    prompt_start: int
    prompt_count: int
    open_count: int
    bitmap: bytes

    def is_open(self, index: int) -> bool:
        """Whether SOURCE row ``index`` still had a slot; False outside the job."""
        offset = int(index) - self.prompt_start
        if not 0 <= offset < self.prompt_count:
            return False
        return bool(self.bitmap[offset >> 3] & (0x80 >> (offset & 7)))

    def indices(self) -> list[int]:
        return [self.prompt_start + offset for offset in range(self.prompt_count)
                if self.bitmap[offset >> 3] & (0x80 >> (offset & 7))]


def parse_open_map(body) -> OpenMap:
    """Read a `GET .../open` answer, or raise ``ValueError`` on one this
    reader cannot trust (another encoding, a bitmap shorter than its count)."""
    if not isinstance(body, Mapping):
        raise ValueError("the open map is not an object")
    if body.get("encoding") != OPEN_ENCODING:
        raise ValueError(f"unknown open map encoding {body.get('encoding')!r}")
    numbers = []
    for name in ("prompt_start", "prompt_count", "open_count"):
        value = body.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"open map {name} is not a count: {value!r}")
        numbers.append(value)
    start, count, opened = numbers
    if count <= 0 or opened > count:
        raise ValueError(f"open map counts {opened} open of {count}")
    try:
        bitmap = base64.b64decode(body.get("open"), validate=True)
    except (binascii.Error, TypeError, ValueError) as exc:
        raise ValueError(f"open map bitmap is not base64: {exc}") from exc
    if len(bitmap) != -(-count // 8):
        raise ValueError(f"open map bitmap is {len(bitmap)} bytes for {count} prompts")
    return OpenMap(start, count, opened, bitmap)


# A ``failed`` entry written by ``exhaust_slot``: no submission behind it, so it neither consumed nor reopened a slot.
UNSERVABLE_ID = "unserv"


def _unservable(entry: str) -> bool:
    return entry.startswith(UNSERVABLE_ID)


def _failure_id(entry: str) -> str:
    """The submission id prefix of a ``failed`` entry (``<id12>`` or ``<id12>@<slot>@<hotkey>``)."""
    return entry.split("@", 1)[0]


class SlotExhausted(Exception):
    """This prompt has no slot left; it is finished for the life of the job."""


class SlotLedger:
    """V slots per prompt, consumed permanently. There is no timer.

    Keyed by SOURCE index, over [prompt_start, prompt_start + prompt_count), so
    a snapshot of a job that starts at 0 is the same whether or not the job
    could have started elsewhere.

    ``failed`` (eval jobs only) names, per prompt, the submissions that failed
    their audit (the first 12 hex of each id, so recording one is idempotent);
    each reopens a slot, up to ``ATTEMPTS_PER_SLOT × V`` slots for the prompt
    in all. A job that never records a failure is exactly V slots.

    A forced-draw job also records the failed draw slot and hotkey
    (``<id12>@<slot>@<hotkey>``): the same slot reopens with the same draw, up
    to ``ATTEMPTS_PER_SLOT`` attempts per slot; the failure that uses a slot's
    last attempt reopens nothing.
    """

    __slots__ = (
        "_prompt_start", "_prompt_count", "_slots_per_prompt", "_consumed", "_filled",
        "_failed",
    )

    def __init__(
        self, prompt_count: int, slots_per_prompt: int, *, prompt_start: int = 0
    ) -> None:
        if prompt_count <= 0:
            raise ValueError(f"prompt_count must be positive, got {prompt_count}")
        if slots_per_prompt <= 0:
            raise ValueError(f"slots_per_prompt must be positive, got {slots_per_prompt}")
        if prompt_start < 0:
            raise ValueError(f"prompt_start must not be negative, got {prompt_start}")
        self._prompt_start = int(prompt_start)
        self._prompt_count = int(prompt_count)
        self._slots_per_prompt = int(slots_per_prompt)
        self._consumed: dict[int, int] = {}
        self._filled = 0
        self._failed: dict[int, list[str]] = {}

    def _check(self, index: int) -> int:
        position = int(index)
        if not self._owns(position):
            raise IndexError(
                f"prompt index {position} is outside {self._range()}"
            )
        return position

    def _owns(self, position: int) -> bool:
        return self._prompt_start <= position < self._prompt_start + self._prompt_count

    def _range(self) -> str:
        if self._prompt_start == 0:
            return f"a source of {self._prompt_count}"
        end = self._prompt_start + self._prompt_count
        return f"the job's rows [{self._prompt_start}, {end})"

    @property
    def attempt_limit(self) -> int:
        return ATTEMPTS_PER_SLOT * self._slots_per_prompt

    def _reopened(self, position: int) -> int:
        """Failures that reopened a slot: every slotless one (as before slots were recorded), and per draw slot
        all but the one that used its last attempt (that slot never fills again)."""
        legacy, per_slot = 0, {}
        for entry in self._failed.get(position, ()):
            if _unservable(entry):
                continue
            parts = entry.split("@", 2)
            if len(parts) == 3:
                per_slot[parts[1]] = per_slot.get(parts[1], 0) + 1
            else:
                legacy += 1
        return legacy + sum(min(n, ATTEMPTS_PER_SLOT - 1) for n in per_slot.values())

    def capacity(self, index: int) -> int:
        """The slots this prompt has: V, plus one per failure that reopened a slot, bounded."""
        position = self._check(index)
        return min(self._slots_per_prompt + self._reopened(position), self.attempt_limit)

    def remaining(self, index: int) -> int:
        position = self._check(index)
        return self.capacity(position) - self._consumed.get(position, 0)

    def record_failure(self, index: int, submission_id: str, *, slot: int | None = None,
                       hotkey: str | None = None) -> bool | None:
        """A submission for this prompt failed: True when that reopened a slot,
        False when the prompt had used every attempt (exhausted), None when it
        was already recorded. ``slot`` and ``hotkey``: the failed draw slot and
        who failed it (forced-draw jobs)."""
        position = self._check(index)
        key = str(submission_id)[:12]
        failed = self._failed.setdefault(position, [])
        if any(_failure_id(entry) == key for entry in failed):
            return None
        before = self.capacity(position)
        failed.append(key if slot is None else f"{key}@{int(slot)}@{hotkey or ''}")
        return self.capacity(position) > before

    def _slot_failures(self, index: int, slot: int) -> list[str]:
        """The hotkeys that failed this draw slot, one per failure."""
        position = self._check(index)
        found = []
        for entry in self._failed.get(position, ()):
            parts = entry.split("@", 2)
            if len(parts) == 3 and parts[1] == str(int(slot)):
                found.append(parts[2])
        return found

    def slot_attempt(self, index: int, slot: int) -> int:
        """The attempt a draw slot is at: how many times it failed."""
        return len(self._slot_failures(index, slot))

    def draw_cursors(self, index: int, slots_per_prompt: int) -> int:
        """How many draw slots this prompt takes cursors for: its logical slots, plus one per failure recorded
        without its slot (a ledger from before slots were recorded, when a failure opened the next slot)."""
        position = self._check(index)
        legacy = sum(1 for entry in self._failed.get(position, ()) if "@" not in entry)
        return min(int(slots_per_prompt) + legacy, self.attempt_limit)

    def slot_exhausted(self, index: int, slot: int) -> bool:
        return self.slot_attempt(index, slot) >= ATTEMPTS_PER_SLOT

    def exhaust_slot(self, index: int, slot: int) -> bool:
        """Use up a draw slot's attempts without a submission: a prompt no miner can serve (a base prompt past
        every miner's context) is exhausted, so its job can complete. True when it changed the ledger."""
        position = self._check(index)
        if self.slot_exhausted(position, slot):
            return False
        failed = self._failed.setdefault(position, [])
        used = {_failure_id(entry) for entry in failed}
        n = 0
        while not self.slot_exhausted(position, slot):
            while f"{UNSERVABLE_ID}{n}" in used:
                n += 1
            failed.append(f"{UNSERVABLE_ID}{n}@{int(slot)}@")
            used.add(f"{UNSERVABLE_ID}{n}")
        return True

    def _unservable_slots(self, position: int) -> int:
        """Draw slots ``exhaust_slot`` used up: never filled, so out of the job's total."""
        return len({entry.split("@", 2)[1] for entry in self._failed.get(position, ())
                    if _unservable(entry) and entry.count("@") == 2})

    def _exhausted_slots(self, position: int) -> int:
        slots = set()
        for entry in self._failed.get(position, ()):
            parts = entry.split("@", 2)
            if len(parts) == 3:
                slots.add(parts[1])
        return sum(1 for slot in slots if self.slot_exhausted(position, int(slot)))

    def passing(self, index: int) -> int:
        """Slots holding work not known to have failed (passed or pending)."""
        position = self._check(index)
        return self._consumed.get(position, 0) - sum(1 for entry in self._failed.get(position, ())
                                                     if not _unservable(entry))

    def prompt_state(self, index: int) -> str:
        """``complete`` (V slots of work not failed), ``exhausted`` (every
        attempt used, fewer than V not failed) or ``open``."""
        position = self._check(index)
        passing = self.passing(position)
        if passing >= self._slots_per_prompt:
            return "complete"
        if self._consumed.get(position, 0) >= self.attempt_limit:
            return "exhausted"
        # A draw slot out of attempts never fills: the prompt cannot complete once its other slots are taken.
        if passing + self._exhausted_slots(position) >= self._slots_per_prompt:
            return "exhausted"
        return "open"

    def prompt_counts(self) -> dict[str, int]:
        """How many of the job's prompts are complete, exhausted, open."""
        counts = {"complete": 0, "exhausted": 0, "open": 0}
        for offset in range(self._prompt_count):
            counts[self.prompt_state(self._prompt_start + offset)] += 1
        return counts

    def open_bitmap(self) -> tuple[bytes, int]:
        """Which prompts still have a slot, one bit per row, and how many do.

        Bit ``i`` is row ``prompt_start + i``: byte ``i >> 3``, mask
        ``0x80 >> (i & 7)``, set while ``remaining`` is positive; the last byte
        is padded with zeros. Costs ``prompt_count`` bytes of scratch, so the
        caller bounds the count (a generated source declares up to 1 << 31).
        """
        count, start, slots = self._prompt_count, self._prompt_start, self._slots_per_prompt
        flags = bytearray(b"1") * count
        failed = self._failed
        for position, taken in self._consumed.items():
            # No failure recorded (every job but an eval one): capacity is V.
            if taken >= slots and (not failed or taken >= self.capacity(position)):
                flags[position - start] = 48  # "0"
        opened = flags.count(b"1")
        padded = -(-count // 8) * 8
        flags.extend(b"0" * (padded - count))
        return int(flags, 2).to_bytes(padded // 8, "big"), opened

    def failed_snapshot(self) -> dict[int, list[str]]:
        return {index: sorted(ids) for index, ids in self._failed.items() if ids}

    def is_full(self, index: int) -> bool:
        return self.remaining(index) == 0

    def consume(self, index: int) -> int:
        """Take one slot and report what is left, or refuse if there is none."""
        position = self._check(index)
        taken = self._consumed.get(position, 0)
        capacity = self.capacity(position)
        if taken >= capacity:
            raise SlotExhausted(f"prompt {position} has no slot left")
        self._consumed[position] = taken + 1
        self._filled += 1
        return capacity - (taken + 1)

    @property
    def filled(self) -> int:
        return self._filled

    @property
    def total(self) -> int:
        extra = sum(min(self._reopened(position), self.attempt_limit - self._slots_per_prompt)
                    - self._unservable_slots(position) for position in self._failed)
        return self._prompt_count * self._slots_per_prompt + extra

    @property
    def is_complete(self) -> bool:
        return self._filled >= self.total

    def snapshot(self) -> dict[int, int]:
        """Only the prompts that were touched, so an archive stays small."""
        return dict(self._consumed)

    @classmethod
    def from_snapshot(
        cls,
        prompt_count: int,
        slots_per_prompt: int,
        snapshot: Mapping[int, int],
        *,
        prompt_start: int = 0,
        failed: Mapping[int, list[str]] | None = None,
    ) -> "SlotLedger":
        ledger = cls(prompt_count, slots_per_prompt, prompt_start=prompt_start)
        for index, ids in (failed or {}).items():
            position = int(index)
            if (not ledger._owns(position) or not isinstance(ids, list) or not ids
                    or len(set(ids)) != len(ids)
                    or not all(isinstance(i, str) and i for i in ids)):
                raise ValueError(f"failed names prompt {position} with {ids!r}")
            ledger._failed[position] = list(ids)
        filled = 0
        for index, taken in snapshot.items():
            position = int(index)
            if not ledger._owns(position):
                raise ValueError(
                    f"snapshot names prompt {position}, outside {ledger._range()}"
                )
            count = int(taken)
            if count <= 0 or count > ledger.capacity(position):
                raise ValueError(
                    f"snapshot gives prompt {position} {count} consumed slots, "
                    f"outside 1..{ledger.capacity(position)}"
                )
            ledger._consumed[position] = count
            filled += count
        ledger._filled = filled
        return ledger
