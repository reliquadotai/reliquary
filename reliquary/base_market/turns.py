"""A market-backed ``generate`` for ``agentic.runner.EpisodeRunner``: each turn of an episode is one ``SampleJob`` on
the base's board, awaited through ``BaseMarket.submit_and_wait``.

* Turn 0 is ``elastic``; a later turn is ``pressed`` and names the previous turn's miner and context length (turn
  affinity, the turn's input rule).
* The draw continues across turns: one nonce and sample slot for the episode, ``draw_offset`` = the completion
  tokens of the earlier turns.
* ``max_tokens`` is what is left of the episode's total at the turn's start (its prompt length), at most
  ``max_tokens_per_turn``. A prompt with no room left, or over the base's context, raises the harness's
  ``OverlongPrompt`` (the episode stops on ``context_length``).
* A prompt that shows images (an image env, a family that reads them) carries them on its job: the episode renderer's
  images so far, in prompt order (each one run of image placeholders in the ids). The validator played the episode,
  so they are its own, never a miner's; ``images`` keeps the last recorded turn's, for the audit.
* ``pending`` is the turn job being awaited, kept when its wait is cancelled while a miner holds it (the episode
  settles it: ``EpisodeSource``); ``on_change`` is told before each turn job is queued and after each is recorded.
"""
from __future__ import annotations

import hashlib
from array import array
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

from reliquary.agentic.runner import turn_from_tokens
from reliquary.tinker_market.jobs import Adapter, SampleJob


class TurnFailed(RuntimeError):
    """A turn job failed (all attempts spent, the order closed, or the wait timed out): the episode ends in error."""


class TurnRecord(NamedTuple):
    job_id: str
    miner: str
    prompt_len: int
    completion_len: int
    draw_offset: int
    context_sha: str = ""          # ``token_digest`` of the turn's prompt and completion


def token_digest(ids: Sequence[int]) -> str:
    return hashlib.sha256(array("I", ids).tobytes()).hexdigest()


def prompt_images(renderer) -> list[str]:
    """The images the renderer's current prompt shows (none for a renderer that shows no images)."""
    if not getattr(renderer, "_images", False):
        return []
    return [str(uri) for uri in getattr(renderer, "images", None) or ()]


def _overlong(message: str) -> Exception:
    from reliquary_harness.engine import OverlongPrompt

    return OverlongPrompt(message)


class MarketGenerate:
    """``await generate(prompt_ids, bridged_from) -> Turn`` for one episode; ``turns`` holds each turn's job."""

    def __init__(self, market, *, order_id: str, renderer, episode_id: str, prompt_index: int, slot: int,
                 nonce: str, draw: dict, max_tokens_per_turn: int, max_total_tokens: int,
                 adapter: Adapter | None, timeout_s: float, refused: frozenset[str] = frozenset()) -> None:
        self.market = market
        self.order_id, self.renderer, self.episode_id = order_id, renderer, episode_id
        self.prompt_index, self.slot, self.nonce = int(prompt_index), int(slot), nonce
        self.draw = dict(draw)
        self.max_tokens_per_turn, self.max_total_tokens = int(max_tokens_per_turn), int(max_total_tokens)
        self.adapter, self.timeout_s = adapter, float(timeout_s)
        self.refused = frozenset(refused)          # miners refused for this slot's jobs
        self.turns: list[TurnRecord] = []
        self.sequence: list[int] = []              # the last turn's prompt and completion
        self.images: list[str] = []                # the images ``sequence`` shows (data URIs, prompt order)
        self.image_pad = getattr(renderer, "image_pad_id", None)   # each image's placeholder id in the ids
        self.pending: SampleJob | None = None      # the turn job awaited, not recorded yet
        self.on_change: Callable[[], None] | None = None

    def _job(self, prompt_ids: list[int]) -> SampleJob:
        n = len(prompt_ids)
        room = self.max_total_tokens - n
        context = getattr(self.market, "max_context", None)
        if context is not None:
            room = min(room, int(context) - n)
        if room < 1:
            raise _overlong(f"prompt of {n} tokens: no room under the episode's {self.max_total_tokens}"
                            + ("" if context is None else f" or the base's {context}"))
        turn = len(self.turns)
        prev = self.turns[-1] if self.turns else None
        return SampleJob(
            job_id=f"{self.order_id}:ep:{self.episode_id}:{turn}", prompt_tokens=tuple(int(t) for t in prompt_ids),
            num_samples=1, max_tokens=min(self.max_tokens_per_turn, room), temperature=float(self.draw["t"]),
            stop=tuple(sorted(int(t) for t in self.renderer.stop_ids)), adapter=self.adapter, nonce=self.nonce,
            order_id=self.order_id, job_class="elastic" if prev is None else "pressed", episode_id=self.episode_id,
            turn=turn, prev_miner=None if prev is None else prev.miner,
            prev_context_len=0 if prev is None else prev.prompt_len + prev.completion_len,
            draw=dict(self.draw), draw_offset=sum(t.completion_len for t in self.turns), rollout_start=self.slot,
            refused_by=set(self.refused), images=tuple(prompt_images(self.renderer)))

    async def __call__(self, prompt_ids, bridged_from: int | None = None) -> Any:
        del bridged_from                       # a turn job carries its whole prompt
        prompt_ids = list(prompt_ids)
        job = self._job(prompt_ids)
        self.pending = job
        self._changed()                        # before it is queued: a restart knows to settle it
        out = await self.market.submit_and_wait(self.order_id, job, self.timeout_s)
        if isinstance(out, str):
            self.pending = None
            raise TurnFailed(f"turn {job.turn} ({job.job_id}): {out}")
        completion, stop = self.record(job, out)
        self._changed()
        return turn_from_tokens(self.renderer, prompt_ids, completion, stop)

    def record(self, job: SampleJob, out) -> tuple[list[int], Any]:
        """A delivered turn job (``out``: its ``JobResult``) recorded as the episode's next turn."""
        [seq] = out.sequences
        completion = [int(t) for t in seq["tokens"]]
        prompt_ids = [int(t) for t in job.prompt_tokens]
        self.sequence = prompt_ids + completion
        self.images = list(job.images)
        self.turns.append(TurnRecord(job.job_id, out.miner, len(prompt_ids), len(completion), job.draw_offset,
                                     token_digest(self.sequence)))
        self.pending = None
        return completion, seq.get("stop_reason")

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()


__all__ = ["MarketGenerate", "TurnFailed", "TurnRecord", "prompt_images", "token_digest"]
