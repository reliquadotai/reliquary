"""The one rule for what tasks may exist and what they may cost.

Kept free of I/O so the sum invariant is testable without R2, the same way
``task_id`` keeps the id rule in one dependency-light place.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, replace
from typing import Any

# Imported from `release_contract`, whose imports are stdlib only, so this
# module stays free of `reliquary.environment.abi` and the I/O behind it.
from reliquary.corpus.audit_policy import validate_audit_params
from reliquary.protocol.release_contract import canonical_sha256
from reliquary.shared.task_id import DEFAULT_TASK_ID, normalise_task_id

REGISTRY_VERSION = 1
MECHANISM_RL_DISCOVERED_PRICE = "rl-discovered-price"
# Corpus generation on a frozen checkpoint: paid per verified token, with the
# price pinned by declaring floor == cap.
MECHANISM_CORPUS_GENERATION = "corpus-generation"
MECHANISM_SERVICE_RL = "rl-service-policy/v1"
KNOWN_MECHANISMS = frozenset(
    {MECHANISM_RL_DISCOVERED_PRICE, MECHANISM_CORPUS_GENERATION, MECHANISM_SERVICE_RL}
)
# What a task may pin as the way its rollouts are verified. Declaring one makes every validator
# run the same path whatever its card; declaring none lets each derive it, which is the default.
KNOWN_VERIFICATION = frozenset({"resident", "streamed"})

# Every field the REGISTRY declares per task. A missing one is refused rather
# than defaulted: a half-specified controller is not a controller.
#
# Deliberately NOT every field ``PriceParams`` has: ``breaker_timeouts`` (how
# many consecutive unfilled windows before an environment's price stops
# escalating) is a controller-tuning knob versioned in the image alongside
# ``PRODUCTION_PRICE_PARAMS``, not a per-task economic declaration, and
# ``PriceParams`` carries its own default for it. Completing this tuple to
# match ``PriceParams`` field-for-field would make every registry entry
# written before ``breaker_timeouts`` existed suddenly "missing price
# parameters" -- and an invalid registry makes the validator refuse to start
# and the weight submitter abstain.
PRICE_PARAM_FIELDS = (
    "start", "decay", "rounds_per_step", "deadband",
    "snap", "floor", "cap", "median_rounds", "last_good_fills",
)

# Optional per-task minimum-incentive floor: a hotkey's share is measured within
# its own task, and absent keys fall back to the protocol-wide floor.
INCENTIVE_FLOOR_FIELDS = ("min_incentive_share", "min_incentive_ramp_start")

# How a corpus task is paid (``validator.corpus_periods``, which names the same
# value): by its own drand periods. The only settlement a corpus task has.
SETTLEMENT_PERIOD_EMA = "period-ema-v1"
# A period task's highest cap paid, kept when its cap is lowered so the pay it
# already earned is not cut (``validator.corpus_periods.pay_ceiling``).
TAIL_CAP_PARAM = "tail_cap"
# A period task's price ceiling, written together or not at all
# (``validator.corpus_periods.price_params``, which names the same keys): the
# pool share one verified token may pay, the alpha per million tokens it was
# converted from, the miner alpha per period used, and when.
MAX_PRICE_PARAM = "max_price_per_token"
MAX_PRICE_PARAMS = (MAX_PRICE_PARAM, "max_price_alpha_per_mtoken",
                    "max_price_miner_alpha_per_period", "max_price_set_at")
# Optional with the ceiling: the price of one prompt token, in pool share and
# the alpha it came from (the ceiling above then prices output tokens only).
MAX_PRICE_INPUT_PARAMS = ("max_price_input_per_token", "max_price_input_alpha_per_mtoken")
# Optional with the ceiling, audit only: the USD prices it was given in and the
# USD per alpha and per TAO used to convert them.
MAX_PRICE_USD_PARAMS = ("max_price_usd_per_mtoken_input", "max_price_usd_per_mtoken_output",
                        "max_price_alpha_usd", "max_price_tao_usd")
# Omitted from ``set_cap``: the price ceiling is kept as it is.
KEEP = object()
# An async RL task's starting budget (``validator.rl_async_service``): what its
# starting prices pay a period at the target mix; the cap stays the most a
# period pays. Absent: the cap.
RL_START_POOL_PARAM = "rl_start_pool"
# A training order's block (``admin.training``).
TRAINING_ORDER_PARAM = "training_order"
# How a task's miners are paid, chosen when the task is added and never changed
# after (``require_payout_rail_unchanged``, which the registry store applies to
# every write): ``native`` (also when absent) by the weights; ``collector``:
# from ``PAYOUT_RAIL_FROM_PARAM`` (a work period, the task's first) on, the
# weight setter gives the task's archives no weight and the payer
# (``reliquary.ledger.payout``) pays their settled obligations from the
# collector's stake at J+2. Only a task settled by period can be paid by the
# collector (the payer pays period archives), and only at a frozen rate: a corpus
# task, or an async RL task priced by auction with its full price ceiling.
#
# What such an order pays under is named when it is declared and no write changes it after
# (``order_terms``, ``require_order_terms_unchanged``): its price ceiling as converted (the pool
# share one token may pay, the alpha it came from, the miner alpha per period used, when), its
# input price, the USD prices kept beside them, and how it is priced. The payer values an archive
# at the rate of the ceiling its price was set with, and reads that ceiling in the registry: with
# one set of terms per order, the registry read on any later day holds the terms of the day the
# work was done. Another price, mode or rate is another order. The cap stays the operator's,
# below one bound: no write raises the most one of the order's periods may pay
# (``corpus_periods.period_ceiling``, ``require_rail_ceiling_not_raised``). The collector's surplus is
# burned keeping each period at that ceiling, so a later raise would pay a late part of a period more
# than was kept for it. A higher ceiling is another order.
PAYOUT_RAIL_PARAM = "payout_rail"
PAYOUT_RAIL_FROM_PARAM = "payout_rail_from"
PAYOUT_RAIL_NATIVE = "native"
PAYOUT_RAIL_COLLECTOR = "collector"
PAYOUT_RAILS = (PAYOUT_RAIL_NATIVE, PAYOUT_RAIL_COLLECTOR)

# Float addition of exact decimals is not exact; 1.0 must not fail by 1e-16.
_SUM_TOLERANCE = 1e-9


class RegistryError(ValueError):
    """The registry, or a change to it, breaks the rule."""


@dataclass(frozen=True, slots=True)
class TaskEntry:
    task_id: str
    profile_id: str
    profile_sha256: str
    mechanism: str
    params: Mapping[str, float]
    status: str
    retired_at: int | None
    # How the task's cap divides between its environments, e.g.
    # {"math": 0.6, "code": 0.4}. None means "not declared".
    env_split: Mapping[str, float] | None = None
    # The generation contract this task runs, carried in full. None means the
    # legacy form, where the binary holds the contract and the entry pins its
    # hash in `profile_sha256`.
    contract: Mapping[str, Any] | None = None
    # Which replica the task's validators verify with, when the task pins one.
    # None means "not declared": each validator derives it from its own card.
    verification: str | None = None
    # The corpus job this task generates for. Beside the contract, never inside
    # it: the contract says how generation happens, the job says which work to
    # do, and putting it inside would move every RL contract's digest.
    job_id: str | None = None
    # Only on the explicit service mechanism; old readers refuse that mechanism.
    # Absent fields never alter historical registry bytes or generation hashes.
    service_contract: Mapping[str, Any] | None = None
    # Admission is reversible; retirement and the economic controller remain separate.
    admission: str = "open"


def _number(value: Any, field: str) -> float:
    """The one guarded coercion every numeric field goes through.

    Non-finite values are refused here rather than by the range checks below:
    every comparison against NaN is False, so ``floor > cap`` would wave a NaN
    floor straight through. Infinity is refused for the same reason and
    because ``json.dumps`` would then write a literal only Python can read.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RegistryError(f"{field} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise RegistryError(f"{field} is too large to be a weight: {value!r}") from exc
    if not math.isfinite(number):
        raise RegistryError(f"{field} must be a finite number, got {value!r}")
    return number


def _validate_incentive_floor(params: Mapping[str, Any]) -> None:
    share = params.get("min_incentive_share")
    start = params.get("min_incentive_ramp_start")
    for field, value in (("min_incentive_share", share), ("min_incentive_ramp_start", start)):
        if value is not None and not 0.0 <= _number(value, field) < 1.0:
            raise RegistryError(f"{field} must be in [0.0, 1.0), got {value}")
    if start is not None and share is None:
        # A ramp start with no share of its own would silently borrow the
        # protocol's, which is not what the declaration says.
        raise RegistryError("min_incentive_ramp_start needs min_incentive_share")
    if start is not None and float(start) > float(share):
        raise RegistryError(
            f"min_incentive_ramp_start {start} exceeds min_incentive_share {share}"
        )


def _validate_token_price(entry: TaskEntry) -> None:
    declared = [f for f in MAX_PRICE_PARAMS if f in entry.params]
    if not declared:
        extra = [f for f in MAX_PRICE_INPUT_PARAMS + MAX_PRICE_USD_PARAMS if f in entry.params]
        if extra:
            raise RegistryError(f"task {entry.task_id!r}: {', '.join(extra)} need the "
                                "output price ceiling")
        return
    if len(declared) != len(MAX_PRICE_PARAMS):
        missing = sorted(set(MAX_PRICE_PARAMS) - set(declared))
        raise RegistryError(f"task {entry.task_id!r} price ceiling misses {', '.join(missing)}")
    # An async RL task takes a ceiling only as its auction's (``rl_auction``): its price multiplier has its own.
    rl_auction = (entry.mechanism in (MECHANISM_RL_DISCOVERED_PRICE, MECHANISM_SERVICE_RL)
                  and _pricing_mode_or_none(entry.params) is not None)
    if (not (entry.mechanism == MECHANISM_CORPUS_GENERATION or rl_auction)
            or entry.params.get("settlement") != SETTLEMENT_PERIOD_EMA):
        raise RegistryError(f"task {entry.task_id!r}: a price ceiling applies to a corpus task, or an async RL "
                            f"task priced by auction, settled by period ({SETTLEMENT_PERIOD_EMA})")
    if rl_auction and any(f in entry.params for f in MAX_PRICE_INPUT_PARAMS):
        raise RegistryError(f"task {entry.task_id!r}: an RL auction prices matched completion tokens only")
    price, alpha, emission, _ = (_number(entry.params[f], f) for f in MAX_PRICE_PARAMS)
    if price <= 0 or alpha <= 0 or emission <= 0:
        raise RegistryError(f"task {entry.task_id!r} price ceiling must be positive; "
                            "remove it to pay the cap alone")
    if not math.isclose(price, alpha / 1e6 / emission, rel_tol=1e-9):
        raise RegistryError(f"task {entry.task_id!r} price {price} is not {alpha} alpha per "
                            f"million tokens at {emission} miner alpha per period")
    inputs = [f for f in MAX_PRICE_INPUT_PARAMS if f in entry.params]
    if inputs:
        if len(inputs) != len(MAX_PRICE_INPUT_PARAMS):
            raise RegistryError(f"task {entry.task_id!r} input price misses "
                                f"{', '.join(sorted(set(MAX_PRICE_INPUT_PARAMS) - set(inputs)))}")
        in_price, in_alpha = (_number(entry.params[f], f) for f in MAX_PRICE_INPUT_PARAMS)
        if in_price <= 0 or in_alpha <= 0:
            raise RegistryError(f"task {entry.task_id!r} input price must be positive; "
                                "remove it to price output tokens alone")
        if not math.isclose(in_price, in_alpha / 1e6 / emission, rel_tol=1e-9):
            raise RegistryError(f"task {entry.task_id!r} input price {in_price} is not {in_alpha} "
                                f"alpha per million tokens at {emission} miner alpha per period")
    usd = [f for f in MAX_PRICE_USD_PARAMS if f in entry.params]
    if usd:
        if len(usd) != len(MAX_PRICE_USD_PARAMS):
            raise RegistryError(f"task {entry.task_id!r} USD price misses "
                                f"{', '.join(sorted(set(MAX_PRICE_USD_PARAMS) - set(usd)))}")
        usd_in, usd_out, alpha_usd, tao_usd = (_number(entry.params[f], f)
                                               for f in MAX_PRICE_USD_PARAMS)
        if usd_in < 0 or usd_out <= 0 or alpha_usd <= 0 or tao_usd <= 0:
            raise RegistryError(f"task {entry.task_id!r} USD prices and rates must be positive")
        if not math.isclose(alpha, usd_out / alpha_usd, rel_tol=1e-9):
            raise RegistryError(f"task {entry.task_id!r} output price {alpha} alpha is not "
                                f"{usd_out} USD at {alpha_usd} USD per alpha")
        if usd_in > 0 and not (inputs and math.isclose(in_alpha, usd_in / alpha_usd, rel_tol=1e-9)):
            raise RegistryError(f"task {entry.task_id!r} input price is not {usd_in} USD "
                                f"at {alpha_usd} USD per alpha")
        if usd_in == 0 and inputs:
            raise RegistryError(f"task {entry.task_id!r} prices input tokens at 0 USD")


def _pricing_mode_or_none(params) -> str | None:
    from reliquary.corpus.token_auction import pricing_mode

    try:
        return pricing_mode(params)
    except ValueError:
        return None


def _validate_pricing(entry: TaskEntry) -> None:
    """A job priced by auction or contract (``corpus.token_auction``): a corpus or async RL task settled by period,
    with a price ceiling (an RL task: ``rl_auction``, one auction per env); or a base order (``_validate_base``)."""
    from reliquary.corpus.token_auction import (
        AUCTION_PARAMS, CONTRACT_PARAMS, PRICING_BASE, PRICING_PARAM, audit_cost_share, auction_params,
        contract_window_seconds,
    )
    from reliquary.validator.rl_auction import LAG_TARGET_PARAM, lag_target

    declared = [f for f in (*AUCTION_PARAMS, *CONTRACT_PARAMS, LAG_TARGET_PARAM) if f in entry.params]
    if not declared:
        return
    if PRICING_PARAM not in entry.params:
        raise RegistryError(f"task {entry.task_id!r}: {', '.join(declared)} need {PRICING_PARAM}")
    if _pricing_mode_or_none(entry.params) == PRICING_BASE:
        _validate_base(entry)
        return
    rl = entry.mechanism in (MECHANISM_RL_DISCOVERED_PRICE, MECHANISM_SERVICE_RL)
    if (not (rl or entry.mechanism == MECHANISM_CORPUS_GENERATION)
            or entry.params.get("settlement") != SETTLEMENT_PERIOD_EMA):
        raise RegistryError(f"task {entry.task_id!r}: an auction prices a corpus or async RL task settled by "
                            f"period ({SETTLEMENT_PERIOD_EMA})")
    if LAG_TARGET_PARAM in entry.params and not rl:
        raise RegistryError(f"task {entry.task_id!r}: {LAG_TARGET_PARAM} applies to an RL task")
    try:
        declared_auction = auction_params(entry.params)
        contract_window_seconds(entry.params)
        audit_cost_share(entry.params, declared_auction)
        if rl:
            lag_target(entry.params)
    except (TypeError, ValueError) as exc:
        raise RegistryError(f"task {entry.task_id!r}: {exc}") from exc


def _validate_base(entry: TaskEntry) -> None:
    """A base order (``corpus.base_order``): a corpus task settled by period, at cap 0, with no price of its own."""
    from reliquary.corpus.base_order import base_params
    from reliquary.corpus.token_auction import CONTRACT_PARAMS
    from reliquary.validator.rl_auction import LAG_TARGET_PARAM

    if (entry.mechanism != MECHANISM_CORPUS_GENERATION
            or entry.params.get("settlement") != SETTLEMENT_PERIOD_EMA):
        raise RegistryError(f"task {entry.task_id!r}: pricing base applies to a corpus task settled by period "
                            f"({SETTLEMENT_PERIOD_EMA})")
    if _number(entry.params.get("cap"), "cap") != 0.0:
        raise RegistryError(f"task {entry.task_id!r}: a base order runs at cap 0")
    priced = [f for f in (*MAX_PRICE_PARAMS, *MAX_PRICE_INPUT_PARAMS, *MAX_PRICE_USD_PARAMS, *CONTRACT_PARAMS,
                          LAG_TARGET_PARAM) if f in entry.params]
    if priced:
        raise RegistryError(f"task {entry.task_id!r}: a base order has no price ({', '.join(priced)})")
    # A base order pays nothing: the collector would have no rate to pay it at.
    if entry.params.get(PAYOUT_RAIL_PARAM) == PAYOUT_RAIL_COLLECTOR:
        raise RegistryError(f"task {entry.task_id!r}: a base order pays nothing, so it cannot be on the "
                            f"{PAYOUT_RAIL_COLLECTOR} rail")
    try:
        base_params(entry.params)
    except (TypeError, ValueError) as exc:
        raise RegistryError(f"task {entry.task_id!r}: {exc}") from exc
    _base_audit(entry)


def _base_audit(entry: TaskEntry) -> None:
    """A base task samples at its leases' q (ruling R11): ``audit_q`` and ``audit_hold_seconds`` default to
    ``BASE_AUDIT_Q`` and ``BASE_AUDIT_HOLD_SECONDS``; ``audit_q >= 1``, or a zero hold, is refused."""
    from reliquary.corpus.base_order import BASE_AUDIT_HOLD_SECONDS, BASE_AUDIT_Q

    defaults = {"audit_q": BASE_AUDIT_Q, "audit_hold_seconds": BASE_AUDIT_HOLD_SECONDS}
    missing = {k: v for k, v in defaults.items() if k not in entry.params}
    if missing:
        if not isinstance(entry.params, MutableMapping):
            raise RegistryError(f"task {entry.task_id!r}: a base order declares {', '.join(missing)}")
        entry.params.update(missing)
    try:
        validate_audit_params(entry.params)
    except ValueError as exc:
        raise RegistryError(f"task {entry.task_id!r}: {exc}") from exc
    # A zero hold under q < 1 is refused there.
    if entry.params["audit_q"] >= 1.0:
        raise RegistryError(f"task {entry.task_id!r}: a base order samples its audit (audit_q < 1)")


def payout_rail(params) -> str:
    """How a task's miners are paid (``PAYOUT_RAIL_PARAM``): ``native`` unless it
    declares the collector."""
    if isinstance(params, Mapping) and params.get(PAYOUT_RAIL_PARAM) == PAYOUT_RAIL_COLLECTOR:
        return PAYOUT_RAIL_COLLECTOR
    return PAYOUT_RAIL_NATIVE


def require_contract_order_on_collector_rail(entry: TaskEntry) -> None:
    """Refuse contract pricing on an order the weights pay, as the admin prices orders: a contract's debts are
    taken from its J+2 pay, which only the collector rail has. An RL task is not an order."""
    if entry.mechanism == MECHANISM_CORPUS_GENERATION and payout_rail(entry.params) != PAYOUT_RAIL_COLLECTOR:
        raise RegistryError(f"task {entry.task_id!r} is paid by the weights: contract pricing needs the collector "
                            "rail; price it by auction")


def payout_rail_from(params) -> int | None:
    """The first work period a collector-rail task's archives are the
    collector's to pay (and get no weight); None for a native task. A
    collector-rail task without a valid one (the registry refuses it, so only
    a hand-edited object) starts at 0: the weight setter and the payer read it
    alike, and never both pay a period."""
    if payout_rail(params) != PAYOUT_RAIL_COLLECTOR:
        return None
    start = params.get(PAYOUT_RAIL_FROM_PARAM)
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        return 0
    return start


def _validate_payout_rail(entry: TaskEntry) -> None:
    rail = entry.params.get(PAYOUT_RAIL_PARAM)
    start = entry.params.get(PAYOUT_RAIL_FROM_PARAM)
    if rail is None and start is None:
        return
    if rail not in PAYOUT_RAILS:
        raise RegistryError(f"task {entry.task_id!r}: {PAYOUT_RAIL_PARAM} must be one of "
                            f"{', '.join(PAYOUT_RAILS)}, got {rail!r}")
    if rail == PAYOUT_RAIL_COLLECTOR:
        if entry.params.get("settlement") != SETTLEMENT_PERIOD_EMA:
            raise RegistryError(f"task {entry.task_id!r}: only a task settled by period "
                                f"({SETTLEMENT_PERIOD_EMA}) can be paid by the collector")
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise RegistryError(f"task {entry.task_id!r}: the collector rail needs {PAYOUT_RAIL_FROM_PARAM}, "
                                f"the first work period it pays, got {start!r}")
        # The payer pays only at the rate frozen in a price ceiling: a corpus task's, or an async RL
        # task's priced by auction or by contract (a contract's pay is held until its closing takes its
        # debts). A service RL task would only ever be held.
        if entry.mechanism == MECHANISM_RL_DISCOVERED_PRICE:
            from reliquary.corpus.token_auction import PRICING_AUCTION, PRICING_CONTRACT

            if _pricing_mode_or_none(entry.params) not in (PRICING_AUCTION, PRICING_CONTRACT):
                raise RegistryError(f"task {entry.task_id!r}: an RL task is paid by the collector only when "
                                    f"priced by auction or by contract (pricing: {PRICING_AUCTION} or "
                                    f"{PRICING_CONTRACT})")
            missing = [f for f in MAX_PRICE_PARAMS if f not in entry.params]
            if missing:
                raise RegistryError(f"task {entry.task_id!r}: an RL task on the collector rail needs its full "
                                    f"price ceiling, missing {', '.join(missing)}")
        elif entry.mechanism != MECHANISM_CORPUS_GENERATION:
            raise RegistryError(f"task {entry.task_id!r}: only a corpus task ({MECHANISM_CORPUS_GENERATION}) or a "
                                f"priced RL task ({MECHANISM_RL_DISCOVERED_PRICE}) can be paid by the collector: "
                                "the payer pays the rate frozen in its price ceiling")
    elif start is not None:
        raise RegistryError(f"task {entry.task_id!r}: {PAYOUT_RAIL_FROM_PARAM} goes with the collector rail only")


def require_payout_rail_unchanged(before: Mapping[str, TaskEntry], after: Mapping[str, TaskEntry]) -> None:
    """Refuse a registry write that changes the payout rail, or its first work
    period, of a task that already exists: moving a task between rails would
    pay its past work twice (by the weights, then by the collector) or not at
    all. The rail is chosen when the task is added, and only then."""
    for task_id, old in before.items():
        new = after.get(task_id)
        if new is None:
            if old.params.get("settlement") == SETTLEMENT_PERIOD_EMA:
                raise RegistryError(f"task {task_id!r}: retire the period task to preserve its payout rail")
            continue
        for key in (PAYOUT_RAIL_PARAM, PAYOUT_RAIL_FROM_PARAM):
            if old.params.get(key) != new.params.get(key):
                raise RegistryError(f"task {task_id!r}: {key} cannot change once the task exists "
                                    f"({old.params.get(key)!r} -> {new.params.get(key)!r})")


def order_terms(params) -> dict:
    """What an order pays under, as the registry holds it: each of its price ceiling's values
    (``MAX_PRICE_PARAMS``), its input price, the USD prices and rates kept to audit them, and how
    it is priced (``corpus.token_auction``: the mode, the auction's and the contract's own
    parameters). Only the names the params hold."""
    from reliquary.corpus.token_auction import AUCTION_PARAMS, CONTRACT_PARAMS

    if not isinstance(params, Mapping):
        return {}
    names = (*MAX_PRICE_PARAMS, *MAX_PRICE_INPUT_PARAMS, *MAX_PRICE_USD_PARAMS, *AUCTION_PARAMS, *CONTRACT_PARAMS)
    return {name: params[name] for name in names if name in params}


def require_order_terms_unchanged(before: Mapping[str, TaskEntry], after: Mapping[str, TaskEntry]) -> None:
    """Refuse a registry write that changes what an order on the collector rail pays under
    (``order_terms``): the payer values each archive at the rate of the ceiling its price was set
    with, read in the registry when it pays, days after the work. A ceiling replaced in between
    would leave that work with no rate, or with another's.

    The values are compared as the registry holds them, each one: the same alpha per million
    tokens converted again at another emission, or at the same one on another day, is another
    ceiling. A term added or removed is a change too. The cap is not a term: it bounds what the
    periods still to be worked may pay."""
    for task_id, old in before.items():
        new = after.get(task_id)
        if new is None or payout_rail(old.params) != PAYOUT_RAIL_COLLECTOR:
            continue
        was, now = order_terms(old.params), order_terms(new.params)
        changed = sorted(name for name in was.keys() | now.keys()
                         if name not in was or name not in now or was[name] != now[name])
        if changed:
            raise RegistryError(
                f"task {task_id!r} is paid by the collector: what it pays under ({', '.join(changed)}) cannot "
                f"change once it is declared. The payer values its past work at the rate of the ceiling in "
                f"the registry. Declare another order for another price, mode or rate; the cap can change.")


def require_rail_ceiling_not_raised(before: Mapping[str, TaskEntry], after: Mapping[str, TaskEntry]) -> None:
    """Refuse a registry write that raises the most one work period of a task on the collector rail may pay
    (``corpus_periods.period_ceiling``: its cap, the highest cap it was paid at, or the cap its order asked
    for), or that leaves it with none.

    The collector's surplus is burned keeping, for each period of the rail still awaiting its audit, that
    ceiling at the order's frozen rate (``ledger.surplus.unsettled_by_task``), and its periods to come never
    past it (``ledger.surplus.rail_bounds``). A period that settles later is paid at the cap the task holds
    then: a ceiling raised after a burn would pay it more than the burn kept, from a stake the burn has already
    reduced. So the ceiling only goes down, or stays: a sized
    cap still moves up to the cap the order asked for, and any cap may be lowered. A task whose ceiling did not
    read before the write is not held (no burn runs while one is unbounded). A higher ceiling is another order,
    whose periods start with it and enter the next burn's bound."""
    from reliquary.validator.corpus_periods import period_ceiling

    for task_id, old in before.items():
        new = after.get(task_id)
        if new is None or payout_rail(old.params) != PAYOUT_RAIL_COLLECTOR:
            continue
        was = period_ceiling(old.params)
        if was is None:
            continue
        now = period_ceiling(new.params)
        if now is None or now > was:
            raise RegistryError(
                f"task {task_id!r} is paid by the collector: the most one of its work periods may pay (its cap, "
                f"the highest cap it was paid at, or the cap its order asked for) cannot rise once declared "
                f"({was!r} -> {'none' if now is None else repr(now)}). The collector's surplus was burned keeping "
                f"each of its periods at that ceiling, and a late part of a period is paid at the cap the task "
                f"holds when it settles. Lower the cap, or move it up to the cap the order asked for; declare "
                f"another order for a higher ceiling.")


def require_collector_order_names_its_price(entry: TaskEntry) -> None:
    """Refuse to declare an order on the collector rail with no price ceiling: the payer pays at
    the rate frozen with it, and no write adds one after (``require_order_terms_unchanged``), so
    the order's work would never be paid. A precondition of the declaration, not an invariant of
    the object: a registry that already holds such an order still reads."""
    if payout_rail(entry.params) != PAYOUT_RAIL_COLLECTOR or all(f in entry.params for f in MAX_PRICE_PARAMS):
        return
    raise RegistryError(
        f"refusing to declare {entry.task_id!r} on the collector rail with no price ceiling: the payer pays "
        f"at the rate frozen with the ceiling, and none can be added once the order exists. Declare the "
        f"order with its ceiling.")


def require_fleet_knows_payout_rail(entry: TaskEntry, *, acknowledged: bool) -> None:
    """Refuse to declare a collector-rail task unless the operator confirms
    that every validator with a permit runs a weight setter that gives it no
    weight. One that does not still pays the task through the weights, while
    the collector pays it too: its work would be paid twice. Like
    ``require_fleet_knows_corpus_generation``, a deployment precondition the
    CLI states, not an invariant of the object."""
    if payout_rail(entry.params) != PAYOUT_RAIL_COLLECTOR or acknowledged:
        return
    raise RegistryError(
        f"refusing to declare {entry.task_id!r} on the collector rail: a validator whose weight setter "
        f"predates the rail still pays the task through the weights, and the collector would pay it again. "
        f"Confirm every validator with a permit runs a binary that knows the rail, then declare the task "
        f"again with the acknowledgement flag.")


def _validate_rl_start_pool(entry: TaskEntry, cap: float) -> None:
    if RL_START_POOL_PARAM not in entry.params:
        return
    if (entry.mechanism != MECHANISM_RL_DISCOVERED_PRICE
            or entry.params.get("settlement") != SETTLEMENT_PERIOD_EMA):
        raise RegistryError(f"task {entry.task_id!r}: {RL_START_POOL_PARAM} applies to an async RL "
                            f"task settled by period ({SETTLEMENT_PERIOD_EMA})")
    pool = _number(entry.params[RL_START_POOL_PARAM], RL_START_POOL_PARAM)
    if not 0.0 < pool <= cap:
        raise RegistryError(f"task {entry.task_id!r}: {RL_START_POOL_PARAM} {pool} must be "
                            f"positive and at most the cap {cap}")


def validate_entry(entry: TaskEntry) -> None:
    """Everything checkable about one entry without reading the image or R2."""
    try:
        canonical = normalise_task_id(entry.task_id)
    except ValueError as exc:
        raise RegistryError(str(exc)) from exc
    # `parse_registry` builds every entry with task_id=<the file's key>, so
    # this is also the check on the key itself. Refuse rather than rewrite:
    # " default" and "" both normalise to "default" while staying keyed under
    # the raw string, producing a registry that validates but that
    # `resolve_task_config` can never look up.
    if canonical != entry.task_id:
        raise RegistryError(
            f"task id {entry.task_id!r} is not canonical; write it as {canonical!r}"
        )
    if entry.mechanism not in KNOWN_MECHANISMS:
        raise RegistryError(f"unknown incentive mechanism {entry.mechanism!r}")
    if entry.mechanism == MECHANISM_SERVICE_RL:
        from reliquary.protocol.service_contract import ServiceContract, ServiceContractError
        if entry.service_contract is None or not isinstance(entry.contract, Mapping):
            raise RegistryError("service tasks carry both generation and service contracts")
        try:
            contract = ServiceContract.from_dict(entry.service_contract)
        except ServiceContractError as exc:
            raise RegistryError(f"invalid service contract: {exc}") from exc
        if contract.version != 2:
            raise RegistryError("RL service tasks need service-contract/v2")
        service = contract.to_dict()
        if entry.env_split is not None:
            raise RegistryError("service tasks take env shares from their schedule, not env_split")
        if entry.params.get("min_incentive_share") != 0 or entry.params.get("min_incentive_ramp_start") != 0:
            raise RegistryError("service payouts require explicit zero incentive floor to preserve absolute group entitlements")
        if service["service_kind"] != "adaptive_training" or service["generation_contract_sha256"] != entry.profile_sha256:
            raise RegistryError("service must bind this adaptive generation contract")
        declared = set(entry.contract.get("environments", {}))
        missing = sorted(set(service["environments"]) - declared)
        if missing:
            raise RegistryError(f"service environment absent from generation contract: {missing}")
        if (service["checkpoint"]["repo"] != entry.contract.get("model_id") or
            service["checkpoint"]["revision"] != entry.contract.get("model_revision")):
            raise RegistryError("service checkpoint does not match generation model")
    elif entry.service_contract is not None:
        raise RegistryError("service contract requires the explicit service mechanism")
    if entry.verification is not None and entry.verification not in KNOWN_VERIFICATION:
        raise RegistryError(
            f"unknown verification replica {entry.verification!r}; "
            f"declare one of {', '.join(sorted(KNOWN_VERIFICATION))}, or nothing to derive it"
        )
    if entry.status not in {"active", "retired"}:
        raise RegistryError(f"unknown status {entry.status!r}")
    if entry.admission not in {"open", "paused"}:
        raise RegistryError(f"unknown admission state {entry.admission!r}")
    if entry.admission == "paused" and entry.mechanism != MECHANISM_CORPUS_GENERATION:
        raise RegistryError("reversible admission applies to corpus tasks")
    missing = [f for f in PRICE_PARAM_FIELDS if f not in entry.params]
    if missing:
        raise RegistryError(f"missing price parameters: {', '.join(missing)}")
    # Every controller parameter must be a number here: a string that survives
    # to live arithmetic fails a window instead of refusing a start.
    for field in PRICE_PARAM_FIELDS:
        _number(entry.params[field], field)
    for field in ("rounds_per_step", "median_rounds", "last_good_fills"):
        value = entry.params[field]
        if isinstance(value, bool) or not isinstance(value, int):
            raise RegistryError(
                f"{field} must be a whole number of rounds, got {value!r}"
            )
    if entry.retired_at is not None and (
        isinstance(entry.retired_at, bool) or not isinstance(entry.retired_at, int)
    ):
        raise RegistryError(
            f"retired_at must be an integer round or null, got {entry.retired_at!r}"
        )
    _validate_incentive_floor(entry.params)
    try:
        validate_audit_params(entry.params)
    except ValueError as exc:
        raise RegistryError(str(exc)) from exc
    cap = _number(entry.params["cap"], "cap")
    if not 0.0 <= cap <= 1.0:
        raise RegistryError(f"cap must be between 0.0 and 1.0, got {cap}")
    if TAIL_CAP_PARAM in entry.params:
        tail = _number(entry.params[TAIL_CAP_PARAM], TAIL_CAP_PARAM)
        if not 0.0 <= tail <= 1.0:
            raise RegistryError(f"{TAIL_CAP_PARAM} must be between 0.0 and 1.0, got {tail}")
    _validate_token_price(entry)
    _validate_pricing(entry)
    _validate_payout_rail(entry)
    _validate_rl_start_pool(entry, cap)
    floor = _number(entry.params["floor"], "floor")
    if floor > cap:
        raise RegistryError(f"floor {floor} exceeds cap {cap}")
    if entry.mechanism == MECHANISM_CORPUS_GENERATION:
        # V0 has no price discovery: an unpinned floor would animate advance()
        # with nothing driving it.
        if floor != cap:
            raise RegistryError(
                f"corpus task {entry.task_id!r} must pin its price: "
                f"floor {floor} must equal cap {cap}"
            )
        if not entry.job_id:
            raise RegistryError(f"corpus task {entry.task_id!r} names no job")
    elif entry.job_id is not None:
        raise RegistryError(
            f"task {entry.task_id!r} names a job but its mechanism is "
            f"{entry.mechanism!r}, which does not run one"
        )
    if entry.env_split is not None:
        if not isinstance(entry.env_split, Mapping) or not entry.env_split:
            raise RegistryError("env_split must be a non-empty object")
        total = 0.0
        for environment, share in entry.env_split.items():
            value = _number(share, f"env_split[{environment}]")
            if not 0.0 <= value <= 1.0:
                raise RegistryError(
                    f"env_split[{environment}] must be between 0.0 and 1.0"
                )
            total += value
        if abs(total - 1.0) > _SUM_TOLERANCE:
            raise RegistryError(
                f"env_split shares total {total:.4f}, which is not 1.0"
            )
    if entry.contract is not None:
        if not isinstance(entry.contract, Mapping):
            raise RegistryError(
                f"task {entry.task_id!r} carries a contract that is not an object"
            )
        # `profile_sha256` means the digest of the contract this task runs, so
        # an entry pinning one contract and carrying another attests work
        # nobody signed for. Every startup refusal downstream assumes this.
        try:
            digest = canonical_sha256(entry.contract)
        except (TypeError, ValueError) as exc:
            raise RegistryError(
                f"task {entry.task_id!r} carries a contract that cannot be "
                f"hashed: {exc}"
            ) from exc
        if digest != entry.profile_sha256:
            raise RegistryError(
                f"task {entry.task_id!r} carries a contract digesting to "
                f"{digest[:12]}… but pins profile_sha256 "
                f"{entry.profile_sha256[:12]}…"
            )


def total_cap(entries: Mapping[str, TaskEntry]) -> float:
    """Every entry counts, retired included: a retired task keeps paying while
    its EMA decays, so its budget is not free yet."""
    return sum(_number(e.params.get("cap"), "cap") for e in entries.values())


def validate_registry(entries: Mapping[str, TaskEntry]) -> None:
    for entry in entries.values():
        validate_entry(entry)
    total = total_cap(entries)
    if total > 1.0 + _SUM_TOLERANCE:
        raise RegistryError(
            f"declared caps total {total:.4f}, above the single available pool "
            f"of 1.0; retire a task or lower a cap first"
        )
    # The other money invariant, and it lives here for the same reason: one
    # entry cannot see it. Two tasks naming one job would each pay their own
    # share for the SAME submissions.
    #
    # Retired entries are excluded: they accept no submission, so they cannot
    # double-pay for one, and counting them would make a cancelled job
    # undeclarable forever. Their cap stays guarded by the sum above.
    claimed: dict[str, str] = {}
    for task_id, entry in sorted(entries.items()):
        if not entry.job_id or entry.status != "active":
            continue
        if entry.job_id in claimed:
            raise RegistryError(
                f"tasks {claimed[entry.job_id]!r} and {task_id!r} both name "
                f"job {entry.job_id!r}; one job is paid for by one task"
            )
        claimed[entry.job_id] = task_id


def add_task(
    entries: Mapping[str, TaskEntry], entry: TaskEntry
) -> dict[str, TaskEntry]:
    validate_entry(entry)
    if entry.task_id in entries:
        raise RegistryError(f"task {entry.task_id!r} already exists")
    merged = {**entries, entry.task_id: entry}
    validate_registry(merged)
    return merged


def require_default_declared_first(
    entries: Mapping[str, TaskEntry], entry: TaskEntry
) -> None:
    """Refuse to make ``default`` the task nobody declared.

    Every validator running today is the legacy ``default`` task, and both
    legacy fallbacks are armed by an EMPTY registry (see
    ``reliquary.validator.task_config.legacy_registry_fallback``). Writing any
    other task first therefore un-arms them fleet-wide: trainers exit 4 on
    their next restart and submitters abstain, with no registry entry for the
    task actually running. Deliberately NOT part of ``add_task``: this is the
    bootstrap ordering of a live subnet, not an invariant of the object.
    """
    if DEFAULT_TASK_ID in entries or entry.task_id == DEFAULT_TASK_ID:
        return
    raise RegistryError(
        f"refusing to declare {entry.task_id!r} while {DEFAULT_TASK_ID!r} is "
        f"absent from the registry: that would stop every validator running "
        f"today. Declare {DEFAULT_TASK_ID!r} first, then add this task."
    )


def require_fleet_knows_corpus_generation(
    entry: TaskEntry, *, acknowledged: bool
) -> None:
    """Refuse to make the registry unreadable to validators that predate the
    corpus mechanism.

    ``validate_registry`` runs ``validate_entry`` over EVERY entry, and a
    binary whose ``KNOWN_MECHANISMS`` lacks ``corpus-generation`` refuses the
    whole registry -- so the first corpus entry stops every validator still on
    an older image, not just the corpus task. No CLI can read the fleet's
    version, so the operator states it. Deliberately NOT part of ``add_task``,
    for the same reason as ``require_default_declared_first``: this is a
    deployment precondition of a live subnet, not an invariant of the object.
    """
    if entry.mechanism != MECHANISM_CORPUS_GENERATION or acknowledged:
        return
    raise RegistryError(
        f"refusing to declare {entry.task_id!r}: a {MECHANISM_CORPUS_GENERATION!r} "
        f"entry makes the WHOLE registry unreadable to any validator whose "
        f"binary does not know that mechanism, and those validators refuse to "
        f"start. Confirm every validator already runs a binary that knows it, "
        f"then declare the task again with the acknowledgement flag."
    )


def retire_task(
    entries: Mapping[str, TaskEntry], task_id: str, retired_at: int
) -> dict[str, TaskEntry]:
    if task_id not in entries:
        raise RegistryError(f"task {task_id!r} is not in the registry")
    try:
        stamp = int(retired_at)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RegistryError(
            f"retired_at must be an integer round, got {retired_at!r}"
        ) from exc
    retired = replace(entries[task_id], status="retired", retired_at=stamp)
    return {**entries, task_id: retired}


def release_cap(entries: Mapping[str, TaskEntry], task_id: str) -> dict[str, TaskEntry]:
    """A retired period task with nothing left to settle, its cap set to 0: nothing is left for it to work, and
    the tail it earned is still paid up to the highest cap it had (``TAIL_CAP_PARAM``, as when an active task's
    cap is lowered). Its budget no longer counts toward the pool, so new tasks can be declared. A corpus task or
    an async RL training order (``training_order``: paid by period archives only, no window archives); the
    caller checks every period is settled (a drained job, a training order's final bill). A cap already 0 is
    left as it is."""
    if task_id not in entries:
        raise RegistryError(f"task {task_id!r} is not in the registry")
    entry = entries[task_id]
    if entry.status != "retired":
        raise RegistryError(f"task {task_id!r} is {entry.status}; only a retired task's cap is released")
    if (entry.params.get("settlement") != SETTLEMENT_PERIOD_EMA
            or not (entry.mechanism == MECHANISM_CORPUS_GENERATION or TRAINING_ORDER_PARAM in entry.params)):
        raise RegistryError(f"task {task_id!r} is not paid by period; its cap is reserved while its EMA decays")
    old_cap = _number(entry.params.get("cap"), "cap")
    if old_cap == 0.0:
        return dict(entries)
    params = {**entry.params, "cap": 0.0, "floor": 0.0,
              TAIL_CAP_PARAM: max(old_cap, _number(entry.params.get(TAIL_CAP_PARAM, 0.0), TAIL_CAP_PARAM))}
    params.pop(RL_START_POOL_PARAM, None)              # at most the cap: at 0 nothing starts
    return {**entries, task_id: replace(entry, params=params)}


def set_cap(
    entries: Mapping[str, TaskEntry],
    task_id: str,
    cap: float | None,
    floor: float | None = None,
    min_incentive_share: float | None = None,
    audit_q: float | None = None,
    audit_probation_submissions: int | None = None,
    audit_hold_seconds: float | None = None,
    audit_suspect_seconds: float | None = None,
    audit_ban_after_failures: int | None = None,
    audit_ban_window_seconds: float | None = None,
    audit_ban_seconds: float | None = None,
    *,
    token_price: Mapping[str, float] | None | object = KEEP,
    pricing: Mapping[str, Any] | None | object = KEEP,
) -> dict[str, TaskEntry]:
    """Change one live entry's cap (and optionally floor), nothing else.

    ``cap`` None keeps the cap. ``token_price`` (``corpus_periods.price_params``)
    sets a period task's price ceiling, None removes it, omitted keeps it.
    ``pricing`` (``corpus.token_auction``: ``{"pricing": "auction" | "contract", ...}``) prices it by auction or contract, None removes the
    auction, omitted keeps it. A serving validator reads it when it wires the job.
    Neither changes anything on an order paid by the collector (``require_order_terms_unchanged``):
    its cap alone can change.

    The contract and its digest stay as they are: a cap is what the task may
    pay, not how it generates. A corpus task's price follows its cap unless a
    floor is named, and a named floor that breaks the pin is refused below.

    Every ``audit_*`` argument is optional and independent: an omitted one
    (``None``) leaves that entry's existing value untouched, so an operator
    can raise the ban window without also having to restate the hold.
    """
    if task_id not in entries:
        raise RegistryError(f"task {task_id!r} is not in the registry")
    entry = entries[task_id]
    if cap is None:
        cap = _number(entry.params.get("cap"), "cap")
    if entry.status != "active":
        # A retired cap is reserved while its EMA decays; changing it would
        # hand out budget that is still being paid.
        raise RegistryError(f"task {task_id!r} is {entry.status}; its cap cannot change")
    params = {**entry.params, "cap": float(cap)}
    old_cap = _number(entry.params.get("cap"), "cap")
    if (entry.mechanism == MECHANISM_CORPUS_GENERATION
            and entry.params.get("settlement") == SETTLEMENT_PERIOD_EMA
            and float(cap) < old_cap):
        # Its archives were paid under the old cap and still owe their tail:
        # the weight setter keeps paying them up to the highest cap the task
        # had (``corpus_periods.pay_ceiling``). The new cap prices only the
        # periods still to be worked; at 0, none.
        params[TAIL_CAP_PARAM] = max(
            old_cap, _number(entry.params.get(TAIL_CAP_PARAM, 0.0), TAIL_CAP_PARAM))
    if RL_START_POOL_PARAM in params and float(cap) < _number(params[RL_START_POOL_PARAM], RL_START_POOL_PARAM):
        # A lowered cap bounds the starting budget too (at 0 nothing is paid: dropped).
        if float(cap) > 0:
            params[RL_START_POOL_PARAM] = float(cap)
        else:
            params.pop(RL_START_POOL_PARAM)
    if floor is not None:
        params["floor"] = float(floor)
    elif entry.mechanism == MECHANISM_CORPUS_GENERATION:
        params["floor"] = float(cap)
    if min_incentive_share is not None:
        params["min_incentive_share"] = float(min_incentive_share)
        if float(params.get("min_incentive_ramp_start", 0.0)) > float(min_incentive_share):
            params["min_incentive_ramp_start"] = float(min_incentive_share)
    if audit_q is not None:
        params["audit_q"] = float(audit_q)
    if audit_probation_submissions is not None:
        params["audit_probation_submissions"] = int(audit_probation_submissions)
    if audit_hold_seconds is not None:
        params["audit_hold_seconds"] = float(audit_hold_seconds)
    if audit_suspect_seconds is not None:
        params["audit_suspect_seconds"] = float(audit_suspect_seconds)
    if audit_ban_after_failures is not None:
        params["audit_ban_after_failures"] = int(audit_ban_after_failures)
    if audit_ban_window_seconds is not None:
        params["audit_ban_window_seconds"] = float(audit_ban_window_seconds)
    if audit_ban_seconds is not None:
        params["audit_ban_seconds"] = float(audit_ban_seconds)
    if token_price is not KEEP:
        optional = MAX_PRICE_INPUT_PARAMS + MAX_PRICE_USD_PARAMS
        for field in MAX_PRICE_PARAMS + optional:
            params.pop(field, None)
        if token_price is not None:
            params.update({f: float(token_price[f]) for f in MAX_PRICE_PARAMS})
            params.update({f: float(token_price[f]) for f in optional if f in token_price})
    if pricing is not KEEP:
        from reliquary.corpus.token_auction import AUCTION_PARAMS, CONTRACT_PARAMS

        for field in (*AUCTION_PARAMS, *CONTRACT_PARAMS):
            params.pop(field, None)
        if pricing is not None:
            params.update({f: pricing[f] for f in (*AUCTION_PARAMS, *CONTRACT_PARAMS) if f in pricing})
    updated = {**entries, task_id: replace(entry, params=params)}
    require_order_terms_unchanged(entries, updated)
    require_rail_ceiling_not_raised(entries, updated)
    validate_registry(updated)
    return updated


def set_admission(entries: Mapping[str, TaskEntry], task_id: str, admission: str) -> dict[str, TaskEntry]:
    if admission not in {"open", "paused"}:
        raise RegistryError("admission must be open or paused")
    entry = entries.get(task_id)
    if entry is None:
        raise RegistryError(f"task {task_id!r} is not in the registry")
    if entry.status != "active":
        raise RegistryError(f"task {task_id!r} is retired; admission cannot reopen")
    if entry.mechanism != MECHANISM_CORPUS_GENERATION:
        raise RegistryError("reversible admission applies to corpus tasks")
    updated = {**entries, task_id: replace(entry, admission=admission)}
    validate_registry(updated)
    return updated


def _verification_of(task_id: str, body: Mapping[str, Any]) -> str | None:
    """Read the declared replica, refusing a block this reader does not understand."""
    declared = body.get("verification")
    if declared is None:
        return None
    if not isinstance(declared, Mapping):
        raise RegistryError(f"task {task_id!r} verification must be an object")
    unknown = set(declared) - {"replica"}
    if unknown:
        raise RegistryError(
            f"task {task_id!r} verification declares {', '.join(sorted(unknown))}, "
            "which this validator does not know how to honour"
        )
    replica = declared.get("replica")
    if replica is not None and not isinstance(replica, str):
        raise RegistryError(f"task {task_id!r} verification replica must be a string")
    return replica


def _job_id_of(task_id: str, body: Mapping[str, Any]) -> str | None:
    """Read the declared job, refusing a value that is not a name.

    The id is interpolated into a bucket key by the job store, so a number or
    an object must be refused here rather than reach that interpolation.
    """
    declared = body.get("job_id")
    if declared is not None and not isinstance(declared, str):
        raise RegistryError(
            f"task {task_id!r} job_id must be a string or null, got {declared!r}"
        )
    return declared


def parse_registry(raw: bytes, *, strict: bool = True) -> dict[str, TaskEntry]:
    try:
        document = json.loads(raw)
    except ValueError as exc:
        raise RegistryError(f"registry is not JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise RegistryError("registry must be an object")
    tasks = document.get("tasks", {})
    if not isinstance(tasks, dict):
        raise RegistryError("registry 'tasks' must be an object")
    entries: dict[str, TaskEntry] = {}
    for task_id, body in tasks.items():
        if not isinstance(body, dict):
            raise RegistryError(f"task {task_id!r} is not an object")
        incentive = body.get("incentive")
        if not isinstance(incentive, dict):
            raise RegistryError(f"task {task_id!r} has no incentive block")
        params = incentive.get("params")
        if not isinstance(params, dict):
            raise RegistryError(f"task {task_id!r} has no incentive parameters")
        contract = body.get("contract")
        entries[task_id] = TaskEntry(
            task_id=task_id,
            profile_id=str(body.get("profile_id", "")),
            profile_sha256=str(body.get("profile_sha256", "")),
            mechanism=str(incentive.get("mechanism", "")),
            params=dict(params),
            status=str(body.get("status", "active")),
            retired_at=body.get("retired_at"),
            env_split=body.get("env_split"),
            # Copied on ingestion: the entry must own the mapping its digest
            # was checked against, or validate-then-mutate reopens the gap.
            contract=(
                dict(contract) if isinstance(contract, Mapping) else contract
            ),
            verification=_verification_of(task_id, body),
            job_id=_job_id_of(task_id, body),
            service_contract=(None if body.get("service_contract") is None else
                              json.loads(json.dumps(body["service_contract"]))),
            admission=body.get("admission", "open"),
        )
    if strict:
        validate_registry(entries)
    else:
        for entry in entries.values():
            validate_entry(entry)
    return entries


def render_registry(entries: Mapping[str, TaskEntry]) -> bytes:
    """Canonical bytes: sorted keys, so two writers produce the same object."""
    def _body(entry: TaskEntry) -> dict[str, Any]:
        body = {
            "profile_id": entry.profile_id,
            "profile_sha256": entry.profile_sha256,
            "incentive": {
                "mechanism": entry.mechanism,
                "params": dict(entry.params),
            },
            "status": entry.status,
            "retired_at": entry.retired_at,
            "env_split": (
                None if entry.env_split is None else dict(entry.env_split)
            ),
            # Always written, null when undeclared, like `env_split`. `contract`
            # below is the one field that is omitted instead — see its comment.
            "verification": (
                None if entry.verification is None
                else {"replica": entry.verification}
            ),
            # Always written, null when undeclared, like `verification`: one
            # convention for the fields that sit beside the contract.
            "job_id": entry.job_id,
        }
        # Omitted rather than written as null, so a registry holding only legacy
        # entries renders exactly as it did before contracts existed.
        if entry.contract is not None:
            body["contract"] = dict(entry.contract)
        if entry.service_contract is not None:
            body["service_contract"] = dict(entry.service_contract)
        # Keep the historical bytes when admission is open.
        if entry.admission != "open":
            body["admission"] = entry.admission
        return body

    document = {
        "registry_version": REGISTRY_VERSION,
        "tasks": {
            task_id: _body(entry) for task_id, entry in sorted(entries.items())
        },
    }
    # allow_nan=False: the Python default emits bare NaN/Infinity literals that
    # no other JSON reader accepts, so an unreadable object would reach R2.
    return json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
