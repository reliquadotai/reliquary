"""Work units of the per-base market: output tokens x f(band of the final length) + input tokens to compute x g."""
from __future__ import annotations

from bisect import bisect_left

from reliquary.models.spec import MarketFactors


def band_factor(t: MarketFactors, final_len: int) -> float:
    return t.f[bisect_left(t.edges, final_len)]


def input_to_compute(prompt_len: int, *, turn: int, prev_miner: str | None, miner: str, prev_context_len: int) -> int:
    """First turn: the whole prompt. A later turn with the same miner: only the new tokens; with another: all."""
    if turn > 0 and prev_miner is not None and prev_miner == miner:
        return max(0, prompt_len - prev_context_len)
    return prompt_len


def sequence_units(t: MarketFactors, prompt_len: int, output_len: int) -> float:
    return output_len * band_factor(t, prompt_len + output_len)


def job_units(t: MarketFactors, prompt_len: int, output_lens: list[int], input_tokens: int) -> list[float]:
    """Per-sequence units; the input is counted once per job, on sequence 0."""
    units = [sequence_units(t, prompt_len, n) for n in output_lens]
    if units:
        units[0] += input_tokens * t.g
    return units


def expected_units(t: MarketFactors, prompt_len: int, max_tokens: int, num_samples: int, input_tokens: int) -> float:
    """The job's units if every sequence runs to max_tokens."""
    return num_samples * sequence_units(t, prompt_len, max_tokens) + input_tokens * t.g


def effort(t: MarketFactors | None, input_tokens: int, output_tokens: float) -> float:
    """What a job costs an engine, in output tokens: units without the length bands, which are a price, not a time."""
    return output_tokens + input_tokens * prompt_share(t)


def prompt_share(t: MarketFactors | None) -> float:
    return t.g if t is not None else 0.0
