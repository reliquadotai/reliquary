"""One verdict for one submission, from state passed in explicitly.

The order of the checks is the order of their cost: identity and bookkeeping
first, then the cheap content checks, and a slot is only consumed once the
submission has earned it.
"""

from __future__ import annotations

from collections.abc import Sequence, Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any

from reliquary.corpus.checks import (
    REASON_PROMPT_NOT_FULL,
    CheckResult,
    check_completion_count,
    check_proof_shape,
    check_duplicates,
    check_termination,
    check_token_budget,
)
from reliquary.corpus.slots import ATTEMPTS_PER_SLOT
from reliquary.corpus.eval_draw import (
    REASON_BAD_CURSOR, REASON_DRAW_SLOT_TAKEN, has_draw, slot_count, slot_key,
)
from reliquary.corpus.job import PROMPT_ORDER_MINER_WALK, JobSpec
from reliquary.corpus.signed_reasons import REASON_SANDBOX_SESSION_REUSED
from reliquary.corpus.slots import SlotLedger
from reliquary.corpus.walk import CursorLedger, job_walk_index


@dataclass(frozen=True, slots=True)
class Verdict:
    accepted: bool
    reason: str
    slots_remaining: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)


def admit(
    job: JobSpec,
    *,
    hotkey: str,
    cursor: int,
    prompt_index: int,
    checkpoint_sha256: str,
    token_counts: Sequence[int],
    last_token_ids: Sequence[int],
    digests: Sequence[str],
    slots: SlotLedger,
    cursors: CursorLedger,
    seen: AbstractSet[str],
    proof_counts: Sequence[int] | None = None,
    proof_chunk_tokens: int | None = None,
    episode_checked: bool = False,
    session_key: str | None = None,
) -> Verdict:
    """Decide one submission, consuming a slot and a cursor step when earned.

    REQUIRED of the caller: ``token_counts``, ``last_token_ids`` and
    ``digests`` must be derived by the validator from the submitted token
    arrays, never copied from what the miner declared. Pass declared digests
    and the duplicate check is decorative.

    These are facts about the tokens, never a label ABOUT them: there is no
    ``terminations`` parameter, so "the caller forwarded the miner's declared
    termination" is unrepresentable rather than merely tested for.
    ``check_termination`` derives the label from ``last_token_ids`` and the
    job's ``eos_token_id``. ``proof_counts`` must likewise be the lengths of the
    received proof lists, counted by the validator.

    An episode job's trajectory is checked by the caller (``checks.check_turn_*``,
    the intake's parse) before admission; ``episode_checked`` says so, and the
    single-completion checks do not apply to it.

    ``session_key`` (signed-sandbox trajectories): the session's seen key
    (``signed_reasons.session_seen_key``). The caller adds it to the turn's digests,
    so an accept records it in the same compare-and-swap that consumes the slot;
    here a key already seen is refused, so a session pays once.
    """
    # The three sequences describe the same completions, so a disagreement in
    # length means some completion would be paid for without ever being checked.
    lengths = {
        "token_counts": len(token_counts),
        "digests": len(digests),
        "last_token_ids": len(last_token_ids),
    }
    if len(set(lengths.values())) != 1:
        return Verdict(False, "malformed_submission", detail=lengths)

    if proof_chunk_tokens is not None and proof_counts is None:
        return Verdict(False, "malformed_submission", detail={"proof_counts": None})

    if slots.is_complete:
        return Verdict(False, "job_complete")

    if checkpoint_sha256 != job.checkpoint_sha256:
        return Verdict(
            False,
            "checkpoint_mismatch",
            detail={"expected": job.checkpoint_sha256, "got": checkpoint_sha256},
        )

    if job.prompt_order == PROMPT_ORDER_MINER_WALK:
        refused = _walk_position_refusal(job, cursors, hotkey, cursor, prompt_index)
        if refused is not None:
            return refused
    elif not job.owns(prompt_index):
        return Verdict(False, "prompt_mismatch", detail=out_of_range_detail(job, prompt_index))

    if has_draw(job):
        # The cursor is the sample's draw slot, filled once per attempt; a failed one reopens for other hotkeys.
        cursors_open = slots.draw_cursors(prompt_index, slot_count(job))
        if cursors_open <= cursor < ATTEMPTS_PER_SLOT * slot_count(job):
            # A cursor of the former attempt range: taken, so a miner on the previous image marks it and moves on.
            return Verdict(False, REASON_DRAW_SLOT_TAKEN, detail={"draw_slot": cursor, "retired": True})
        if not 0 <= cursor < cursors_open:
            return Verdict(False, REASON_BAD_CURSOR,
                           detail={"why": "the cursor is the draw slot", "slots": cursors_open})
        if slots.slot_exhausted(prompt_index, cursor):
            return Verdict(False, REASON_DRAW_SLOT_TAKEN, detail={"draw_slot": cursor, "exhausted": True})
        if slot_key(prompt_index, cursor, slots.slot_attempt(prompt_index, cursor)) in seen:
            return Verdict(False, REASON_DRAW_SLOT_TAKEN, detail={"draw_slot": cursor})

    if job.episode is not None:
        if not episode_checked:
            # The per-turn checks live in the intake; admitting without them
            # would pay a trajectory nothing has looked at.
            return Verdict(False, "malformed_submission", detail={"episode_checked": False})
        if session_key is not None and session_key in seen:
            return Verdict(False, REASON_SANDBOX_SESSION_REUSED,
                           detail={"why": "this sandbox session was already paid"})
        checks = (lambda: check_duplicates(digests, seen),)
    else:
        checks = _completion_checks(job, token_counts, last_token_ids, digests, seen, proof_counts,
                                    proof_chunk_tokens)
    # Callables, not results: a junk submission is refused on its first failing
    # check rather than walked once per check.
    for check in checks:
        result = check()
        if not result.ok:
            detail = dict(result.detail)
            if _repeats_itself(job, result.reason, detail, seen):
                # A prompt the model answers one way only can never take n
                # distinct completions, so it never fills and no skip may cross
                # it: holding the cursor here would lock the walk for good. The
                # miner did answer the prompt its walk named, so it steps on
                # unpaid, exactly as on a full prompt.
                _advance(job, cursors, hotkey)
                detail["within_submission"] = True
            return Verdict(False, result.reason or "", detail=detail)

    # Past this point the miner really did answer the prompt its walk named,
    # so the cursor moves whether or not a slot was still free. This prices a
    # step at n * min_new_tokens tokens of work rather than making it free; it
    # does NOT make skipping cost what answering costs, because a miner can
    # always emit exactly the minimum. What closes the gap is the audit tier:
    # junk completions fail token authenticity. See the spec's threat model.
    if slots.is_full(prompt_index):
        _advance(job, cursors, hotkey)
        return Verdict(
            False,
            "prompt_full",
            slots_remaining=0,
            detail={"prompt_index": prompt_index},
        )

    remaining = slots.consume(prompt_index)
    _advance(job, cursors, hotkey)
    return Verdict(True, "accepted", slots_remaining=remaining)


def _completion_checks(job, token_counts, last_token_ids, digests, seen, proof_counts, proof_chunk_tokens):
    return (
        lambda: check_completion_count(len(token_counts), job.sampling),
        lambda: check_token_budget(token_counts, job.sampling),
        lambda: check_termination(
            token_counts,
            last_token_ids,
            sampling=job.sampling,
            eos_token_id=job.eos_token_id,
        ),
        lambda: check_duplicates(digests, seen),
        lambda: (
            check_proof_shape(token_counts, proof_counts, proof_chunk_tokens)
            if proof_chunk_tokens is not None
            else CheckResult(ok=True)
        ),
    )


def admit_twin(
    job: JobSpec,
    *,
    cursor: int,
    prompt_index: int,
    checkpoint_sha256: str,
    token_counts: Sequence[int],
    last_token_ids: Sequence[int],
    digests: Sequence[str],
    slots: SlotLedger,
    proof_counts: Sequence[int] | None = None,
    proof_chunk_tokens: int | None = None,
) -> Verdict:
    """A contract order's tail twin (``draw_leases.grant_twin``) on a draw slot the other twin already took: the
    checks ``admit`` runs on a single-turn submission, consuming nothing. Accepted, it is paid, never delivered.
    Its samples are the same draw as the other twin's, so only duplicates within it are refused."""
    lengths = {"token_counts": len(token_counts), "digests": len(digests), "last_token_ids": len(last_token_ids)}
    if len(set(lengths.values())) != 1:
        return Verdict(False, "malformed_submission", detail=lengths)
    if proof_chunk_tokens is not None and proof_counts is None:
        return Verdict(False, "malformed_submission", detail={"proof_counts": None})
    if job.episode is not None or not has_draw(job):
        return Verdict(False, "malformed_submission", detail={"tail_twin": "single-turn draw jobs only"})
    if checkpoint_sha256 != job.checkpoint_sha256:
        return Verdict(False, "checkpoint_mismatch",
                       detail={"expected": job.checkpoint_sha256, "got": checkpoint_sha256})
    if not job.owns(prompt_index):
        return Verdict(False, "prompt_mismatch", detail=out_of_range_detail(job, prompt_index))
    cursors_open = slots.draw_cursors(prompt_index, slot_count(job))
    if not 0 <= cursor < cursors_open:
        return Verdict(False, REASON_BAD_CURSOR, detail={"why": "the cursor is the draw slot", "slots": cursors_open})
    for check in _completion_checks(job, token_counts, last_token_ids, digests, frozenset(), proof_counts,
                                    proof_chunk_tokens):
        result = check()
        if not result.ok:
            return Verdict(False, result.reason or "", detail=dict(result.detail))
    return Verdict(True, "accepted", slots_remaining=slots.remaining(prompt_index), detail={"tail_twin": True})


# The most walk steps one skip may cover, and how far `skip_target` looks.
# Bounds the validator's work per skip; a longer run of full prompts is
# crossed in several skips.
MAX_SKIP_STEPS = 256


def skip_target(job: JobSpec, hotkey: str, cursor: int, slots: SlotLedger) -> int:
    """The first cursor after ``cursor`` whose walk position has a free slot,
    looking at most ``MAX_SKIP_STEPS`` ahead; ``cursor + MAX_SKIP_STEPS`` if
    every one of those is full."""
    for step in range(cursor + 1, cursor + MAX_SKIP_STEPS):
        if not slots.is_full(job_walk_index(job, hotkey, step)):
            return step
    return cursor + MAX_SKIP_STEPS


def skip_refusal(
    job: JobSpec,
    *,
    hotkey: str,
    cursor: int,
    prompt_index: int,
    to_cursor: int,
    slots: SlotLedger,
    cursors: CursorLedger,
) -> Verdict | None:
    """Why this skip may not happen, or None. Reads the ledgers, never moves
    them, so it can be asked of a shared cached state."""
    if slots.is_complete:
        return Verdict(False, "job_complete")
    if job.prompt_order != PROMPT_ORDER_MINER_WALK:
        # A free job's cursor never moves, so there is no step to give up.
        return Verdict(False, "malformed_submission", detail={"prompt_order": job.prompt_order})
    refused = _walk_position_refusal(job, cursors, hotkey, cursor, prompt_index)
    if refused is not None:
        return refused
    if not 1 <= to_cursor - cursor <= MAX_SKIP_STEPS:
        return Verdict(
            False,
            "malformed_submission",
            detail={"cursor": cursor, "to_cursor": to_cursor, "max_skip_steps": MAX_SKIP_STEPS},
        )
    # EVERY position crossed must be full: a skip never steps over a prompt
    # the miner could have answered.
    for step in range(cursor, to_cursor):
        index = job_walk_index(job, hotkey, step)
        remaining = slots.remaining(index)
        if remaining:
            return Verdict(
                False,
                REASON_PROMPT_NOT_FULL,
                slots_remaining=remaining,
                detail={"cursor": step, "prompt_index": index, "slots_remaining": remaining},
            )
    return None


def skip(
    job: JobSpec,
    *,
    hotkey: str,
    cursor: int,
    prompt_index: int,
    to_cursor: int,
    slots: SlotLedger,
    cursors: CursorLedger,
) -> Verdict:
    """Step over the full walk positions [cursor, to_cursor), landing on
    ``to_cursor``: what that many ``prompt_full`` refusals do, one ``_advance``
    per position, without the generations they used to cost. No slot is
    consumed and no digest is seen."""
    refused = skip_refusal(
        job, hotkey=hotkey, cursor=cursor, prompt_index=prompt_index,
        to_cursor=to_cursor, slots=slots, cursors=cursors,
    )
    if refused is not None:
        return refused
    for _ in range(cursor, to_cursor):
        _advance(job, cursors, hotkey)
    return Verdict(True, "accepted", slots_remaining=0)


def _walk_position_refusal(
    job: JobSpec, cursors: CursorLedger, hotkey: str, cursor: int, prompt_index: int
) -> Verdict | None:
    """The walk's own rule, shared by ``admit`` and ``skip``: the cursor is the
    ledger's, and the index is the one the walk names there."""
    expected_cursor = cursors.expected(hotkey)
    if cursor != expected_cursor:
        return Verdict(
            False,
            "bad_cursor",
            detail={"expected": expected_cursor, "got": cursor},
        )
    expected_index = job_walk_index(job, hotkey, cursor)
    if prompt_index != expected_index:
        return Verdict(
            False,
            "prompt_mismatch",
            detail={"expected": expected_index, "got": prompt_index},
        )
    return None


def out_of_range_detail(job: JobSpec, prompt_index: int) -> dict[str, int]:
    """What a ``prompt_mismatch`` for an index outside the job names. The start
    appears only when it is set, so a job at 0 answers exactly as before."""
    detail = {"prompt_count": job.prompt_count, "got": prompt_index}
    if job.prompt_start:
        detail = {"prompt_start": job.prompt_start, **detail}
    return detail


def _repeats_itself(
    job: JobSpec, reason: str | None, detail: dict[str, Any], seen: AbstractSet[str]
) -> bool:
    """A single-completion walk submission refused only because two of its own
    completions are the same text, not because it copies earlier work."""
    return (
        reason == "hash_duplicate"
        and job.prompt_order == PROMPT_ORDER_MINER_WALK
        and job.episode is None
        and detail.get("digest") not in seen
    )


def _advance(job: JobSpec, cursors: CursorLedger, hotkey: str) -> None:
    if job.prompt_order == PROMPT_ORDER_MINER_WALK:
        cursors.advance(hotkey)
