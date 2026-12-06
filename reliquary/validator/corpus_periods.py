"""Corpus tasks paid on their own clock (design 2026-10-03-sft-period-clock).

A task declared with ``params["settlement"] == "period-ema-v1"`` is paid by
period of drand time, not by RL window:

- a token belongs to the period its submission was received in;
- a period is settled once nothing received in it is still undecided, and its
  pay enters the weights from the first period after its settlement with room
  for it (its entry period): at most ``CATCHUP_ENTRIES`` archives enter in one
  period, so a backlog settled at once is paid back within a few periods
  instead of queueing one per period behind every later one;
- the weights replay an EMA that decays every period, a period with no pay
  counting as zero, so each hotkey is paid in total what its tokens earned and
  a finished task stops paying on its own.

Everything here is pure: the clock is passed in.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

SETTLEMENT_PERIOD_EMA = "period-ema-v1"
# Where period 0 starts: drand quicknet's genesis. A protocol constant rather
# than a fetched value, so the settler and every weight setter count the same
# periods with no network (any fixed origin would do; it must only be shared).
PERIOD_EPOCH = 1692803367.0
# One Bittensor epoch: the rate weights are set at.
PERIOD_SECONDS = 4320
PERIOD_EMA_N = 6
PERIOD_ALPHA = 2.0 / (PERIOD_EMA_N + 1)
# Periods replayed back from the current one: (1 - alpha)^24 ~ 0.03 % never paid.
REPLAY_DEPTH = 24
# Archives that may enter in one period. One per period is the steady state;
# more is a backlog being paid back. The weight setter bounds a task's replay at
# this many caps (each archive holding at most one cap), so it must not change
# without every weight setter first.
CATCHUP_ENTRIES = 4


# The highest cap a period task was paid at, written to its entry's params when
# its cap is lowered (``task_registry.set_cap``). Its archives keep paying up
# to that bound after the cap falls, so a cap only governs work still to come.
TAIL_CAP_PARAM = "tail_cap"


def pay_ceiling(params) -> float | None:
    """The most one of a period task's archives may pay: its cap, or the
    highest cap it was paid at if that is higher. None without a cap."""
    if not isinstance(params, Mapping) or params.get("cap") is None:
        return None
    ceiling = float(params["cap"])
    tail = params.get(TAIL_CAP_PARAM)
    if tail is not None:
        ceiling = max(ceiling, float(tail))
    return ceiling


# The cap an order asked for, kept beside its sized cap (``admin.cap_sizing``): the most a resize may give it.
CAP_MAX_PARAM = "cap_max"


def period_ceiling(params) -> float | None:
    """The most one work period of a capped period task may ever pay, in pool share: its pay ceiling
    (``pay_ceiling``), or the cap its order asked for (``CAP_MAX_PARAM``) when that is higher. A sized cap moves
    up to it, and the settler pays a period with the cap the task holds when the period settles: a late part of
    an old period may be paid at a cap the task did not hold yet when the period was worked. None without a cap,
    or with a requested cap that does not read as a number: nothing bounds the task."""
    bound = pay_ceiling(params)
    if bound is None:
        return None
    asked = params.get(CAP_MAX_PARAM)
    if asked is None:
        return bound
    if isinstance(asked, bool) or not isinstance(asked, (int, float)) or not math.isfinite(asked):
        return None
    return max(bound, float(asked))


# A period task's price ceiling (``task_registry.set_cap(token_price=...)``):
# a period pays min(cap, price x its verified tokens), the rest burns. The
# settler reads only the pool-share price; the alpha price it came from, the
# miner emission per period used to convert it and when, are kept to audit it.
MAX_PRICE_PARAM = "max_price_per_token"
MAX_PRICE_ALPHA_PARAM = "max_price_alpha_per_mtoken"
MAX_PRICE_EMISSION_PARAM = "max_price_miner_alpha_per_period"
MAX_PRICE_SET_AT_PARAM = "max_price_set_at"
MAX_PRICE_PARAMS = (MAX_PRICE_PARAM, MAX_PRICE_ALPHA_PARAM, MAX_PRICE_EMISSION_PARAM,
                    MAX_PRICE_SET_AT_PARAM)
# Optional, beside the ceiling above (which then prices output tokens only):
# what one prompt token may pay, in pool share and in the alpha it came from,
# converted at the same miner emission. Written together or not at all.
MAX_PRICE_INPUT_PARAM = "max_price_input_per_token"
MAX_PRICE_INPUT_ALPHA_PARAM = "max_price_input_alpha_per_mtoken"
MAX_PRICE_INPUT_PARAMS = (MAX_PRICE_INPUT_PARAM, MAX_PRICE_INPUT_ALPHA_PARAM)
# Optional, audit only: the USD prices an API order gave and the rates that
# turned them into alpha (USD per alpha, USD per TAO). Together or not at all.
MAX_PRICE_USD_INPUT_PARAM = "max_price_usd_per_mtoken_input"
MAX_PRICE_USD_OUTPUT_PARAM = "max_price_usd_per_mtoken_output"
MAX_PRICE_ALPHA_USD_PARAM = "max_price_alpha_usd"
MAX_PRICE_TAO_USD_PARAM = "max_price_tao_usd"
MAX_PRICE_USD_PARAMS = (MAX_PRICE_USD_INPUT_PARAM, MAX_PRICE_USD_OUTPUT_PARAM,
                        MAX_PRICE_ALPHA_USD_PARAM, MAX_PRICE_TAO_USD_PARAM)
# Every key a ceiling may write: ``set_cap`` clears them all before setting one.
ALL_PRICE_PARAMS = MAX_PRICE_PARAMS + MAX_PRICE_INPUT_PARAMS + MAX_PRICE_USD_PARAMS


def price_params(alpha_per_mtoken: float, miner_alpha_per_period: float,
                 set_at: float, *, input_alpha_per_mtoken: float | None = None) -> dict[str, float]:
    """The registry params of a ceiling of ``alpha_per_mtoken`` alpha per
    million verified tokens: a share of the pool is a share of the miners'
    emission, so one token may pay ``alpha / 1e6 / miner_alpha_per_period``
    (an archive's share is paid out in full over its EMA tail).
    ``input_alpha_per_mtoken`` also prices prompt tokens (None or 0: not)."""
    alpha, emission = float(alpha_per_mtoken), float(miner_alpha_per_period)
    if not (math.isfinite(alpha) and alpha > 0):
        raise ValueError(f"the price must be a positive number of alpha, got {alpha_per_mtoken!r}")
    if not (math.isfinite(emission) and emission > 0):
        raise ValueError(f"the miner emission must be positive, got {miner_alpha_per_period!r}")
    params = {MAX_PRICE_PARAM: alpha / 1e6 / emission, MAX_PRICE_ALPHA_PARAM: alpha,
              MAX_PRICE_EMISSION_PARAM: emission, MAX_PRICE_SET_AT_PARAM: float(set_at)}
    if input_alpha_per_mtoken is not None:
        given = float(input_alpha_per_mtoken)
        if not (math.isfinite(given) and given >= 0):
            raise ValueError(f"the input price must be a non-negative number of alpha, "
                             f"got {input_alpha_per_mtoken!r}")
        if given > 0:
            params.update({MAX_PRICE_INPUT_PARAM: given / 1e6 / emission,
                           MAX_PRICE_INPUT_ALPHA_PARAM: given})
    return params


def usd_price_params(*, usd_per_mtoken_input: float, usd_per_mtoken_output: float,
                     alpha_usd: float, tao_usd: float, miner_alpha_per_period: float,
                     set_at: float) -> dict[str, float]:
    """A ceiling given in USD per million tokens, converted to alpha at
    ``alpha_usd`` (USD per alpha); the USD prices and rates kept to audit it."""
    rates = {"usd_per_mtoken_input": usd_per_mtoken_input,
             "usd_per_mtoken_output": usd_per_mtoken_output,
             "alpha_usd": alpha_usd, "tao_usd": tao_usd}
    for name, value in rates.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number, got {value!r}")
    if usd_per_mtoken_input < 0 or usd_per_mtoken_output <= 0 or alpha_usd <= 0 or tao_usd <= 0:
        raise ValueError("the USD prices and rates must be positive (the input price may be 0)")
    params = price_params(usd_per_mtoken_output / alpha_usd, miner_alpha_per_period, set_at,
                          input_alpha_per_mtoken=usd_per_mtoken_input / alpha_usd)
    params.update({MAX_PRICE_USD_INPUT_PARAM: float(usd_per_mtoken_input),
                   MAX_PRICE_USD_OUTPUT_PARAM: float(usd_per_mtoken_output),
                   MAX_PRICE_ALPHA_USD_PARAM: float(alpha_usd),
                   MAX_PRICE_TAO_USD_PARAM: float(tao_usd)})
    return params


def max_price(params) -> float | None:
    """The most one verified token may pay, in pool share; None: no ceiling."""
    if not isinstance(params, Mapping) or params.get(MAX_PRICE_PARAM) is None:
        return None
    return float(params[MAX_PRICE_PARAM])


def max_input_price(params) -> float | None:
    """The most one prompt token may pay, in pool share; None: not priced."""
    if max_price(params) is None or params.get(MAX_PRICE_INPUT_PARAM) is None:
        return None
    return float(params[MAX_PRICE_INPUT_PARAM])


def work_value(verdict: Mapping, price: float, input_price: float) -> float:
    """What a verdict's work may pay under an input-priced ceiling: its output
    tokens at ``price`` plus its prompt tokens (0 when unknown) at ``input_price``."""
    return (float(price) * int(verdict.get("token_count") or 0)
            + float(input_price) * int(verdict.get("prompt_token_count") or 0))


def period_budget(cap: float, price: float | None, tokens: int) -> float:
    """What a period of ``tokens`` verified tokens may pay in all."""
    if price is None:
        return float(cap)
    return min(float(cap), float(price) * int(tokens))


def price_view(params) -> dict | None:
    """The ceiling as the public job status shows it; None without one."""
    if max_price(params) is None:
        return None
    view = {"max_price_alpha_per_mtoken": params.get(MAX_PRICE_ALPHA_PARAM),
            "max_price_pool_share_per_token": float(params[MAX_PRICE_PARAM]),
            "miner_alpha_per_period": params.get(MAX_PRICE_EMISSION_PARAM),
            "set_at": params.get(MAX_PRICE_SET_AT_PARAM)}
    if max_input_price(params) is not None:
        view.update(max_price_input_alpha_per_mtoken=params.get(MAX_PRICE_INPUT_ALPHA_PARAM),
                    max_price_input_pool_share_per_token=max_input_price(params))
    if params.get(MAX_PRICE_USD_OUTPUT_PARAM) is not None:
        view["usd"] = {"input_per_mtoken": params.get(MAX_PRICE_USD_INPUT_PARAM),
                       "output_per_mtoken": params.get(MAX_PRICE_USD_OUTPUT_PARAM),
                       "alpha_usd": params.get(MAX_PRICE_ALPHA_USD_PARAM),
                       "tao_usd": params.get(MAX_PRICE_TAO_USD_PARAM)}
    return view


def archive_bound(recorded, ceiling: float | None) -> float | None:
    """What one archive may pay: the cap it was settled under (``recorded``,
    absent from archives written before it was kept), never past the task's
    ``pay_ceiling``."""
    if recorded is None:
        return ceiling
    if ceiling is None:
        return float(recorded)
    return min(float(recorded), ceiling)


def is_period_task(entry) -> bool:
    params = getattr(entry, "params", None)
    return isinstance(params, Mapping) and params.get("settlement") == SETTLEMENT_PERIOD_EMA


def period_of(t: float, genesis: float = PERIOD_EPOCH) -> int:
    """The period holding instant ``t`` (seconds), counted from drand genesis."""
    return math.floor((float(t) - float(genesis)) / PERIOD_SECONDS)


def period_end(period: int, genesis: float = PERIOD_EPOCH) -> float:
    return float(genesis) + (int(period) + 1) * PERIOD_SECONDS


def closed_through(*, now: float, oldest_pending: float | None, genesis: float,
                   slack: float) -> int:
    """The last period nothing can still be added to.

    A period is closed when it ended before the oldest submission still
    undecided was received, and long enough ago (``slack``) that a submission
    received at its very end has reached the store."""
    bound = float(now) - float(slack)
    if oldest_pending is not None:
        bound = min(bound, float(oldest_pending))
    # The period holding `bound` may still gain work; the one before cannot.
    return period_of(bound, genesis) - 1


def entry_for(due: int, entered: Iterable[int], *, used: Iterable[int] = (),
              per_period: int = CATCHUP_ENTRIES) -> int:
    """The entry period of a new archive: the first from ``due`` on that holds
    fewer than ``per_period`` of the task's archives (``entered``, the entry
    periods already taken) and is not in ``used`` (its own work period's
    entries: one archive per work and entry period)."""
    taken: dict[int, int] = {}
    for entry in entered:
        if int(entry) >= due:
            taken[int(entry)] = taken.get(int(entry), 0) + 1
    used = {int(entry) for entry in used}
    entry = int(due)
    while taken.get(entry, 0) >= per_period or entry in used:
        entry += 1
    return entry


def replay(archives: Iterable[Mapping], current_period: int, *,
           alpha: float = PERIOD_ALPHA, depth: int = REPLAY_DEPTH) -> dict[str, float]:
    """One task's weights at ``current_period``: every archive's rewards, from
    its entry period on, decayed once per period whether or not anything was paid
    since. Archives that have not entered yet, or entered more than ``depth``
    periods ago, add nothing."""
    weights: dict[str, float] = {}
    for archive in archives:
        age = int(current_period) - int(archive["entry_period"])
        if age < 0 or age > depth:
            continue
        factor = alpha * (1.0 - alpha) ** age
        for hotkey, reward in (archive.get("rewards_by_hotkey") or {}).items():
            weights[hotkey] = weights.get(hotkey, 0.0) + factor * float(reward)
    return {hk: v for hk, v in weights.items() if v > 1e-9}


__all__ = [
    "ALL_PRICE_PARAMS",
    "CATCHUP_ENTRIES",
    "MAX_PRICE_INPUT_ALPHA_PARAM",
    "MAX_PRICE_INPUT_PARAM",
    "CAP_MAX_PARAM",
    "MAX_PRICE_INPUT_PARAMS",
    "MAX_PRICE_USD_PARAMS",
    "MAX_PRICE_ALPHA_PARAM",
    "MAX_PRICE_EMISSION_PARAM",
    "MAX_PRICE_PARAM",
    "MAX_PRICE_PARAMS",
    "MAX_PRICE_SET_AT_PARAM",
    "PERIOD_ALPHA",
    "PERIOD_EPOCH",
    "PERIOD_EMA_N",
    "PERIOD_SECONDS",
    "REPLAY_DEPTH",
    "SETTLEMENT_PERIOD_EMA",
    "TAIL_CAP_PARAM",
    "archive_bound",
    "closed_through",
    "entry_for",
    "is_period_task",
    "max_input_price",
    "max_price",
    "pay_ceiling",
    "period_budget",
    "period_ceiling",
    "period_end",
    "period_of",
    "price_params",
    "price_view",
    "replay",
    "usd_price_params",
    "work_value",
]
