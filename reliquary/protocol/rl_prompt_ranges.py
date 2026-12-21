"""The rows of each environment's train split that RL may draw prompts from.

A service task's window offers miners one contiguous ``[start, end)`` slice per
environment; the validator publishes it in its miner state and refuses any
prompt outside it. Without an entry the whole train split is offered.

The ranges are the environment catalog's RL rows (``reliquary.env_catalog``).
An entry exists where the train split is shared with something RL must not
repeat: rows a distillation corpus already consumed (the policy was trained on
their answers), or rows an evaluation set holds out. Each one records the split
length it was cut against, so a repinned environment of another length fails
closed instead of offering a shifted slice.

A signed-episode env of an async task declares its rows in its own block instead
(``rl_async_episodes``: ``rows = {start, end, exclude}``): ``PromptRows``, a slice
minus excluded rows and intervals, which the validator enforces at lease time and
the miner draws from.
"""

from __future__ import annotations

import bisect
import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RlPromptRange:
    start: int
    # None: to the end of the split.
    end: int | None
    source_length: int
    why: str


def _catalog_ranges() -> dict[str, RlPromptRange]:
    """The single-turn and suite environments whose RL rows are part of their train split
    (``reliquary.env_catalog``: one RL range, cut against the pinned train length)."""
    from reliquary.env_catalog import CATALOG

    out: dict[str, RlPromptRange] = {}
    for env in CATALOG.values():
        if env.kind == "episode":
            continue
        rl = env.rows_of("rl", "train")
        if not rl or any(r.covers_split() for r in rl):
            continue
        if len(rl) != 1 or "train" not in env.lengths:
            raise ValueError(f"{env.name}: RL rows of train are one range cut against a pinned length")
        (rows,) = rl
        out[env.name] = RlPromptRange(rows.start, rows.end, env.lengths["train"], rows.what)
    return out


RL_PROMPT_RANGES: dict[str, RlPromptRange] = _catalog_ranges()


# Environments whose RL rows knowingly include corpus rows, each with why. The
# science corpus jobs distilled the whole train split, so no row of it is left
# that the policy has not seen answered; it is offered whole until a decision
# reserves part of it or drops the environment from the run.
RL_REUSES_CORPUS_ROWS: dict[str, str] = {
    "reliquary_science_v1": (
        "Both science corpus jobs took the whole train split [0, 10871)."),
}


MAX_EXCLUDED_ENTRIES = 4096


@dataclass(frozen=True)
class PromptRows:
    """The rows RL may draw from: ``[start, end)`` minus ``exclude`` (sorted, disjoint ``[a, b)`` inside it)."""
    start: int
    end: int
    exclude: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end:
            raise ValueError("prompt rows must be a non-empty [start, end)")
        floor = self.start
        for a, b in self.exclude:
            if not floor <= a < b <= self.end:
                raise ValueError("excluded rows must be sorted, disjoint intervals inside [start, end)")
            floor = b
        if len(self) == 0:
            raise ValueError("every row of [start, end) is excluded")

    @classmethod
    def of(cls, value: PromptRows | tuple[int, int]) -> PromptRows:
        """A ``PromptRows``, or a plain ``(start, end)`` slice."""
        return value if isinstance(value, PromptRows) else cls(int(value[0]), int(value[1]))

    def __contains__(self, row: object) -> bool:
        if type(row) is not int or not self.start <= row < self.end:
            return False
        i = bisect.bisect_right(self.exclude, (row, math.inf)) - 1
        return i < 0 or not self.exclude[i][0] <= row < self.exclude[i][1]

    def __len__(self) -> int:
        return self.end - self.start - sum(b - a for a, b in self.exclude)


def parse_prompt_rows(value: Any, where: str) -> PromptRows:
    """``{"start", "end", "exclude"?}``: ``exclude`` lists rows (an int) and ``[a, b)`` intervals, which may come in
    any order but never overlap. ValueError otherwise."""
    def integer(v: Any, label: str) -> int:
        if type(v) is not int or v < 0:
            raise ValueError(f"{where}.{label} must be a non-negative integer")
        return v

    if not isinstance(value, Mapping) or not {"start", "end"} <= set(value) <= {"start", "end", "exclude"}:
        raise ValueError(f"{where} is {{start, end, exclude?}}")
    start, end = integer(value["start"], "start"), integer(value["end"], "end")
    raw = value.get("exclude", [])
    if not isinstance(raw, list) or len(raw) > MAX_EXCLUDED_ENTRIES:
        raise ValueError(f"{where}.exclude must be a list of at most {MAX_EXCLUDED_ENTRIES} rows or [a, b) intervals")
    spans = []
    for item in raw:
        if isinstance(item, list):
            if len(item) != 2:
                raise ValueError(f"{where}.exclude: an interval is [a, b)")
            a, b = integer(item[0], "exclude"), integer(item[1], "exclude")
        else:
            a = integer(item, "exclude")
            b = a + 1
        if not start <= a < b <= end:
            raise ValueError(f"{where}.exclude: {item} is empty or outside [{start}, {end})")
        spans.append((a, b))
    spans.sort()
    for (_, b), (a, _) in itertools.pairwise(spans):
        if a < b:
            raise ValueError(f"{where}.exclude: overlapping entries at row {a}")
    try:
        return PromptRows(start, end, tuple(spans))
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from None


# Worlds of a world-split environment whose RL rows RL never draws, each with why. The rows stay in the RL range
# (every index keeps naming its scenario); ``rl_prompt_rows`` excludes them from the loaded environment, so the
# miner skips them and the validator refuses a lease of one. A stronger policy can be measured on them later.
RL_EXCLUDED_WORLDS: dict[str, tuple[frozenset[str], str]] = {
    "envscaler_tools_v2": (
        frozenset({"env_147_rl", "env_153_rl", "env_161_rl", "env_163_rl",
                   "env_169_rl", "env_173_rl", "env_181_rl", "env_187_rl"}),
        "Measured on 2026-10-21 on the RL starting policy (teutonic-i-sft-v3, RL sampling, ~8 scenarios x 8 "
        "rollouts per world, 1,741 episodes): these eight RL worlds won none of their episodes, so every group of "
        "theirs is too hard and only costs leases."),
}


__all__ = ["MAX_EXCLUDED_ENTRIES", "RL_EXCLUDED_WORLDS", "RL_PROMPT_RANGES", "RL_REUSES_CORPUS_ROWS", "PromptRows",
    "RlPromptRange", "parse_prompt_rows"]
