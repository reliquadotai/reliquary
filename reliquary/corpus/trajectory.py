"""A `CorpusTrajectory` from the generate endpoint's session log (spec §5 N2).

Pure. Each turn's prompt must extend the previous prompt and completion:
verifiers' train client bridges history token for token, and a turn it had to
re-render from messages instead (a rewritten history) is not one sequence the
audit could prefill, so it is refused here, before anything is signed.
Stop condition and final-span consistency are checked at intake (parse_trajectory),
not here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from reliquary.corpus.job import EPISODE_STOPS
from reliquary.protocol.profiles import TOPLOC_DEPLOYED_DEFAULTS
from reliquary.protocol.toploc import span_chunk_count


@dataclass(frozen=True)
class GeneratedTurn:
    prompt_ids: tuple[int, ...]
    completion_ids: tuple[int, ...]
    proofs: tuple[str, ...]


@dataclass(frozen=True)
class BuiltTrajectory:
    prompt_ids: tuple[int, ...]
    tokens: tuple[int, ...]
    spans: tuple[tuple[int, int], ...]
    proofs: tuple[tuple[str, ...], ...]
    final_diff: str
    stop: str
    transcript: dict | None = field(default=None, repr=False)

    def wire(self) -> dict:
        out = {"tokens": list(self.tokens),
               "turns": [{"start": start, "end": end, "proofs": list(proofs)}
                         for (start, end), proofs in zip(self.spans, self.proofs)],
               "final_diff": self.final_diff, "stop": self.stop}
        if self.transcript is not None:
            out["transcript"] = self.transcript
        return out


class TrajectoryUnbuildable(ValueError):
    """The session cannot be one trajectory: nothing is submitted for it."""


def episode_input_tokens(prompt_length: int, spans: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """``(input, cached)``: every turn's prompt length summed (the context re-sent each turn), and the
    part of it each turn after the first shares with the previous turn's prompt and completion.
    ``spans`` are the turns' ``(start, end)`` in trajectory coordinates (0 = after the first prompt)."""
    if type(prompt_length) is not int or prompt_length < 0:
        raise ValueError("prompt length must be a non-negative int")
    total = cached = 0
    previous_end = None
    for start, end in spans:
        if (type(start) is not int or type(end) is not int or not 0 <= start < end
                or (previous_end is not None and start <= previous_end)):
            raise ValueError("turn spans must be increasing and non-empty")
        total += prompt_length + start
        if previous_end is not None:
            cached += prompt_length + previous_end
        previous_end = end
    return total, cached


def build_trajectory(turns: Sequence[GeneratedTurn], *, final_diff: str, stop: str,
                     chunk_tokens: int = TOPLOC_DEPLOYED_DEFAULTS.chunk_tokens,
                     closed: bool = False, drawn: bool = False) -> BuiltTrajectory:
    """``closed``: the episode's machine closed it on a model budget its profile scores
    (`corpus.job.model_closed`), so its stop ``episode_closed`` is submittable too.
    ``drawn``: a forced-draw job's turns, which carry no proof (the draw is their check)."""
    stops = (*EPISODE_STOPS, "episode_closed") if closed else EPISODE_STOPS
    if stop not in stops:
        raise TrajectoryUnbuildable(f"stop {stop!r} is not one of {stops}")
    if not turns:
        raise TrajectoryUnbuildable("the session has no turn")
    first = list(turns[0].prompt_ids)
    sequence = list(first)
    spans: list[tuple[int, int]] = []
    proofs: list[tuple[str, ...]] = []
    for k, turn in enumerate(turns):
        prompt = list(turn.prompt_ids)
        if not turn.completion_ids:
            raise TrajectoryUnbuildable(f"turn {k} has no completion")
        if prompt[:len(sequence)] != sequence:
            raise TrajectoryUnbuildable(f"turn {k}'s prompt does not extend the previous turn")
        if k and len(prompt) == len(sequence):
            raise TrajectoryUnbuildable(f"turn {k} follows turn {k - 1} with no observation between")
        start = len(prompt) - len(first)
        end = start + len(turn.completion_ids)
        span_length = end - start
        expected_proof_count = 0 if drawn else span_chunk_count(span_length, chunk_tokens)
        if len(turn.proofs) != expected_proof_count:
            raise TrajectoryUnbuildable(
                f"turn {k} has {len(turn.proofs)} proofs but {span_length} tokens require {expected_proof_count}")
        spans.append((start, end))
        proofs.append(tuple(turn.proofs))
        sequence = prompt + list(turn.completion_ids)
    return BuiltTrajectory(prompt_ids=tuple(first), tokens=tuple(sequence[len(first):]),
                           spans=tuple(spans), proofs=tuple(proofs), final_diff=final_diff,
                           stop=stop)
