"""A ``tinker:<base>`` market's task in the registry: a corpus-generation task, as an order's.

The registry already knows how to pay verified tokens per period (``corpus-generation``, ``period-ema-v1``): cap,
price ceiling, audit parameters, admission and retirement all read as for any corpus task. What marks it as a
Tinker market's is its job id, ``<admin task prefix>tinker-<id>`` (``is_tinker_job_id``): the corpus control
screens it out as it does order jobs (its market serves it, two would pay its records twice), and the market serves
only such a task. Its contract names the base model the miners load and the adapters they accept, nothing else: no
environment, no prompt source.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

TINKER_CONTRACT_SCHEMA = "reliquary/tinker-market/v1"


def build_tinker_task_entry(*, task_id: str, job_id: str, model_id: str, model_revision: str, cap: float,
                            max_lora_rank: int = 32, overrides: Mapping | None = None,
                            audit_params: Mapping | None = None):
    """The registry entry of a Tinker market (``add_task`` / ``task_registry_store`` declare it)."""
    from reliquary.cli.main import _registry_price_params
    from reliquary.environment.abi import canonical_sha256
    from reliquary.eval.prompt_source import is_tinker_job_id
    from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION, SETTLEMENT_PERIOD_EMA, TaskEntry

    if not is_tinker_job_id(job_id):
        raise ValueError(f"job {job_id!r} is not a Tinker market job id")
    contract = {"schema": TINKER_CONTRACT_SCHEMA, "model_id": model_id, "model_revision": model_revision,
                "max_lora_rank": int(max_lora_rank)}
    params = _registry_price_params() | dict(overrides or {})
    params.update({"cap": float(cap), "floor": float(cap), "settlement": SETTLEMENT_PERIOD_EMA,
                   "min_incentive_share": 0.0, "min_incentive_ramp_start": 0.0})
    params.update(audit_params or {})
    return TaskEntry(task_id=task_id, profile_id=task_id, profile_sha256=canonical_sha256(contract),
                     mechanism=MECHANISM_CORPUS_GENERATION, params=params, status="active", retired_at=None,
                     contract=contract, job_id=job_id)


@dataclass(frozen=True)
class TinkerTask:
    """What the market reads of its entry, at each registry refresh."""
    task_id: str
    job_id: str
    model_id: str
    model_revision: str
    cap: float
    max_price: float | None
    audit_params: Mapping
    open: bool                       # active and admitting


def tinker_task(entry) -> TinkerTask:
    """The market's view of its registry entry; ``ValueError`` when the entry is not a Tinker market's."""
    from reliquary.corpus.audit_policy import AUDIT_PARAM_KEYS
    from reliquary.eval.prompt_source import is_tinker_job_id
    from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION
    from reliquary.validator import corpus_periods as cp

    if entry.mechanism != MECHANISM_CORPUS_GENERATION or not cp.is_period_task(entry):
        raise ValueError(f"task {entry.task_id!r} is not a corpus task settled by period")
    if not is_tinker_job_id(entry.job_id):
        raise ValueError(f"task {entry.task_id!r} names job {entry.job_id!r}, not a Tinker market job")
    contract = entry.contract or {}
    if contract.get("schema") != TINKER_CONTRACT_SCHEMA:
        raise ValueError(f"task {entry.task_id!r} carries no Tinker market contract")
    return TinkerTask(task_id=entry.task_id, job_id=entry.job_id, model_id=contract["model_id"],
                      model_revision=contract["model_revision"], cap=float(entry.params["cap"]),
                      max_price=cp.max_price(entry.params),
                      audit_params={k: v for k, v in entry.params.items() if k in AUDIT_PARAM_KEYS},
                      open=entry.status == "active" and entry.admission == "open")
