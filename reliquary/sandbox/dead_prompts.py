"""A signed episode order's prompts no miner can complete: exhausted, so the order completes without them.

2026-12-13: an eval waited hours on one task whose box failed at every grading (127 times, 2 hotkeys), another on 20
prompts too long for the model's context (517 withdrawals, 3 hotkeys), until the platform's run deadline delivered
it incomplete. Miners spent that time on work nobody could finish.

A prompt is dead when its sessions in the issuer's book ended unpaid ``DEAD_FAILURES`` times, from at least
``DEAD_HOTKEYS`` distinct hotkeys, and none was submitted or is graded awaiting its submission. Unpaid: closed
without a submission (withdrawn, box failed, failed open, expired), aborted or lapsed; a voided session (its machine
drained) or one still live says nothing. A dead prompt's draw slots are exhausted in the ledger
(``validator.corpus_service.exhaust_draw_slots``), as a base prompt every miner hands back is: the job completes and
its report names the prompt among the exhausted ones.
"""

from __future__ import annotations

import collections
import logging
from collections.abc import Iterable
from typing import Any

from reliquary.corpus.eval_draw import slot_count
# The session states (``sandbox_store``, which ``sandbox.sessions`` re-exports): read without the sandbox client.
from reliquary.infrastructure.sandbox_store import (
    SESSION_ABORTED as ABORTED,
    SESSION_CLOSED as CLOSED,
    SESSION_CLOSED_GRADED as CLOSED_GRADED,
    SESSION_LAPSED as LAPSED,
    SESSION_SUBMITTED as SUBMITTED,
)
from reliquary.validator.corpus_service import exhaust_draw_slots

logger = logging.getLogger(__name__)

DEAD_FAILURES = 6
DEAD_HOTKEYS = 2
_ALIVE = frozenset({SUBMITTED, CLOSED_GRADED})
_FAILED = frozenset({CLOSED, ABORTED, LAPSED})


def dead_prompts(records: Iterable[Any], job_id: str) -> set[int]:
    """The prompts of ``job_id`` whose sessions show no miner can complete them."""
    failures: dict[int, int] = collections.Counter()
    hotkeys: dict[int, set[str]] = collections.defaultdict(set)
    alive: set[int] = set()
    for record in records:
        prompt = getattr(record, "prompt_index", None)
        if getattr(record, "job_id", None) != job_id or not isinstance(prompt, int):
            continue
        if record.state in _ALIVE:
            alive.add(prompt)
        elif record.state in _FAILED:
            failures[prompt] += 1
            hotkeys[prompt].add(str(record.hotkey))
    return {prompt for prompt, n in failures.items()
            if prompt not in alive and n >= DEAD_FAILURES and len(hotkeys[prompt]) >= DEAD_HOTKEYS}


async def exhaust_dead_prompts(store: Any, job: Any, records: Iterable[Any], done: set[int]) -> list[int]:
    """Exhaust the dead prompts of ``job`` not in ``done`` (added once written); the ones written now. A failed
    write is logged and retried at the next call."""
    found = sorted(dead_prompts(records, str(job.job_id)) - done)
    if not found:
        return []
    slots = slot_count(job)
    try:
        await exhaust_draw_slots(store, job, [(prompt, slot) for prompt in found for slot in range(slots)])
    except Exception:
        logger.exception("order %s: dead prompts %s not exhausted; retried next pass", job.job_id, found[:8])
        return []
    done.update(found)
    logger.warning("order %s: %d dead prompt(s) exhausted (unpaid sessions from %d+ hotkeys, none submitted): %s",
                   job.job_id, len(found), DEAD_HOTKEYS, found[:16])
    return found


__all__ = ["DEAD_FAILURES", "DEAD_HOTKEYS", "dead_prompts", "exhaust_dead_prompts"]
