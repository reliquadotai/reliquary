"""The intake of one agentic trajectory (spec §5 N3): every check a
submission passes before it may consume a slot. Synchronous and CPU-bound
(a parse of up to 60k tokens through the renderer): the route runs it in a
thread, never on the event loop."""

from __future__ import annotations

from reliquary.corpus.eval_draw import has_draw

import functools
import threading
import time
from dataclasses import dataclass, field

from reliquary.corpus.checks import (
    REASON_TRAJECTORY_TOO_LARGE,
    check_short_turns,
    check_turn_budget,
    check_turn_proof_shape,
    check_turn_spans,
    check_turn_termination,
    completion_digest,
)
from reliquary.corpus.trajectory_parse import TrajectoryRefused, parse_trajectory
from reliquary.protocol.toploc import MIN_CHUNK_TOKENS
from reliquary.validator.corpus_grade_protocol import grade_item_bounds_refusal
from reliquary.validator.corpus_text import REASON_PROMPT_MISMATCH, REASON_TOKEN_OUT_OF_VOCAB


@dataclass(frozen=True)
class IntakeFacts:
    """What the route derives from an accepted trajectory, never declared by the miner."""

    prompt_ids: tuple[int, ...]
    token_count: int
    digest: str
    last_token_id: int
    # A suite episode only: what the intake's replay concluded.
    task_id: str | None = None
    reward: float | None = None
    success: bool | None = None


@dataclass(frozen=True)
class IntakeRefusal:
    reason: str
    detail: dict = field(default_factory=dict)
    # Set on a transient refusal (the route answers 503 with this Retry-After); the
    # replay intake never sets it.
    retry_after: int | None = None


class ReplayUnavailable(RuntimeError):
    """The validator could not replay the trajectory just now (its replay
    pool is down or saturated): nothing is known against it, so it is never a
    refusal. The route answers 503 and the miner resubmits; a grader retries."""


class EpisodeIntake:
    def __init__(self, *, job, source, renderer, tokenizer, vocab_size: int | None,
                 chunk_tokens: int, min_chunk_tokens: int = MIN_CHUNK_TOKENS) -> None:
        self._job = job
        self._source = source
        self._renderer = renderer
        self._tokenizer = tokenizer
        self._vocab_size = vocab_size
        self._chunk_tokens = chunk_tokens
        self._min_chunk = min_chunk_tokens
        # Intake runs on several threads; a HF tokenizer is not thread-safe
        # (ruling P6). The renderer guards itself (QwenTurnRenderer's RLock).
        self._tokenizer_lock = threading.Lock()
        self.initial_ids = functools.lru_cache(maxsize=4096)(self._initial_ids)
        # The route reads this when a submission arrives (`check(received=)`).
        self.clock = time.time

    @property
    def renderer(self):
        return self._renderer

    @property
    def source(self):
        return self._source

    def _initial_ids(self, prompt_index: int) -> tuple[int, ...]:
        return tuple(self._renderer.initial_ids(self._source.prompt(prompt_index)))

    def check(self, request, received: float | None = None) -> IntakeFacts | IntakeRefusal:
        """`received` (when the route received it) is unused by a replay job."""
        trajectory = request.trajectory
        if trajectory is None or request.completions:
            return IntakeRefusal("malformed_submission", {
                "why": "an episode job takes one trajectory, not completions",
                "trajectory": trajectory is not None, "completions": len(request.completions)})
        if trajectory.transcript is not None:
            # A replay job never stores a transcript: its record would otherwise read as
            # a signed one wherever the record alone decides (plan 3 final review, C1).
            return IntakeRefusal("malformed_submission", {
                "transcript": "a replay job takes no sandbox transcript"})
        if not self._job.owns(request.prompt_index):
            return IntakeRefusal("prompt_mismatch", {"got": request.prompt_index})
        prompt_ids, refusal = self._prompt_refusal(request)
        if refusal is not None:
            return refusal
        tokens = trajectory.tokens
        spans = [(turn.start, turn.end) for turn in trajectory.turns]
        episode = self._job.episode
        refusal = check_turn_spans(spans, len(tokens), episode.max_turns)
        if not refusal.ok:
            return IntakeRefusal(refusal.reason or "", dict(refusal.detail))
        try:
            parsed = parse_trajectory(self._renderer, prompt_ids=prompt_ids, tokens=tokens,
                                      spans=spans, stop=trajectory.stop, max_turns=episode.max_turns)
        except TrajectoryRefused as refused:
            return IntakeRefusal(refused.reason, refused.detail)
        # What no grade lease can carry would never be judged (ruling P23 d).
        too_large = grade_item_bounds_refusal(parsed.actions, trajectory.final_diff)
        if too_large is not None:
            return IntakeRefusal(REASON_TRAJECTORY_TOO_LARGE, too_large)
        refusal = self._shape_refusal(trajectory, spans, prompt_ids)
        if refusal is not None:
            return refusal
        return self._facts(request, spans, prompt_ids)

    def _prompt_refusal(self, request, renderer=None) -> tuple[tuple[int, ...], IntakeRefusal | None]:
        """The validator's own render of the prompt, and its fidelity and vocabulary checks. ``renderer``: a
        native episode's own (built from its record 0), whose prompt is that record's first message."""
        if renderer is not None:
            from reliquary.environment.agentic_swe import episode_prompt_ids

            prompt_ids = tuple(episode_prompt_ids(renderer, None))
        else:
            prompt_ids = self.initial_ids(request.prompt_index)
        with self._tokenizer_lock:
            expected = self._tokenizer.decode(list(prompt_ids), skip_special_tokens=False,
                                              clean_up_tokenization_spaces=False)
        if expected != request.rendered_prompt:
            return prompt_ids, IntakeRefusal(REASON_PROMPT_MISMATCH, {
                "prompt_index": request.prompt_index, "expected_chars": len(expected),
                "rendered_chars": len(request.rendered_prompt)})
        tokens = request.trajectory.tokens
        if self._vocab_size is not None and max(tokens) >= self._vocab_size:
            return prompt_ids, IntakeRefusal(REASON_TOKEN_OUT_OF_VOCAB, {"vocab_size": self._vocab_size})
        return prompt_ids, None

    def _shape_refusal(self, trajectory, spans, prompt_ids) -> IntakeRefusal | None:
        """Only after the spans are known sound: termination indexes them."""
        tokens = trajectory.tokens
        episode = self._job.episode
        checks = (
            lambda: check_turn_budget(spans, prompt_len=len(prompt_ids), length=len(tokens),
                                      max_tokens_per_turn=episode.max_tokens_per_turn,
                                      max_total_tokens=episode.max_total_tokens),
            lambda: check_turn_termination(tokens, spans, prompt_len=len(prompt_ids),
                                           terminator_id=self._renderer.terminator_id,
                                           stop_ids=self._renderer.stop_ids,
                                           max_tokens_per_turn=episode.max_tokens_per_turn,
                                           max_total_tokens=episode.max_total_tokens),
        )
        if not has_draw(self._job):
            # A turn too short to prove, and the proofs' shape. A draw job's turns carry no proof: the draw
            # checks every model token, however short its turn.
            checks = (lambda: check_short_turns(spans, self._min_chunk), *checks,
                      lambda: check_turn_proof_shape(spans, [len(turn.proofs) for turn in trajectory.turns],
                                                     self._chunk_tokens))
        for check in checks:
            result = check()
            if not result.ok:
                return IntakeRefusal(result.reason or "", dict(result.detail))
        return None

    def _facts(self, request, spans, prompt_ids) -> IntakeFacts:
        tokens = request.trajectory.tokens
        return IntakeFacts(prompt_ids=prompt_ids, token_count=sum(e - s for s, e in spans),
                           digest=completion_digest(request.prompt_index, tokens),
                           last_token_id=int(tokens[-1]))


def build_episode_intake(job, *, checkpoint_dir: str, tokenizer, vocab_size: int | None,
                         chunk_tokens: int) -> EpisodeIntake:
    """The intake a validator serves an episode job with; refuses to start on
    a pin this binary does not have installed."""
    from reliquary.environment import agentic_swe

    refusal = agentic_swe.episode_support_refusal(job.episode, need_verifiers=False)
    if refusal:
        # A ValueError: permanent until a restart (a hot job set refuses it once).
        raise ValueError(f"job {job.job_id!r}: {refusal}")
    return EpisodeIntake(job=job, source=agentic_swe.load_swe_source(job.episode.env.num_images),
                         renderer=agentic_swe.load_turn_renderer(checkpoint_dir),
                         tokenizer=tokenizer, vocab_size=vocab_size, chunk_tokens=chunk_tokens)


def build_grade_renderer(job, *, checkpoint_dir: str):
    """A turn renderer for the job's grader, separate from the intake's: its
    own tokenizer and lock, so a grading burst never queues intake parsing."""
    from reliquary.environment import agentic_swe

    return agentic_swe.load_turn_renderer(checkpoint_dir)


__all__ = ["EpisodeIntake", "IntakeFacts", "IntakeRefusal", "ReplayUnavailable", "build_episode_intake",
           "build_grade_renderer"]
