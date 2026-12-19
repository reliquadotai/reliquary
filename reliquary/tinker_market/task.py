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
from dataclasses import dataclass, field

from reliquary.models.registry import FAMILIES

TINKER_CONTRACT_SCHEMA = "reliquary/tinker-market/v1"
# The base models a Tinker gateway serves (HF model -> the Miles model type its gateway runs, LoRA on every linear),
# read from the model registry: every family whose Tinker RL is not closed.
TINKER_MODEL_TYPES = {b.repo: b.miles_model_type for f in FAMILIES if f.tasks["rl_lora"] != "closed"
                      for b in f.bases}
TINKER_BASE_MODELS = frozenset(TINKER_MODEL_TYPES)


def build_tinker_task_entry(*, task_id: str, job_id: str, model_id: str, model_revision: str, cap: float,
                            eos_token_id: int | None = None, max_lora_rank: int = 32,
                            overrides: Mapping | None = None, audit_params: Mapping | None = None):
    """The registry entry of a Tinker market (``add_task`` / ``task_registry_store`` declare it)."""
    from reliquary.cli.main import _registry_price_params
    from reliquary.environment.abi import canonical_sha256
    from reliquary.eval.prompt_source import is_tinker_job_id
    from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION, SETTLEMENT_PERIOD_EMA, TaskEntry

    if not is_tinker_job_id(job_id):
        raise ValueError(f"job {job_id!r} is not a Tinker market job id")
    contract = {"schema": TINKER_CONTRACT_SCHEMA, "model_id": model_id, "model_revision": model_revision,
                "max_lora_rank": int(max_lora_rank)}
    if eos_token_id is not None:
        contract["eos_token_id"] = int(eos_token_id)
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
    active: bool                     # not retired
    admitting: bool                  # admission open (a pause is not a stop)
    emission: float | None = None    # the miner alpha per period its ceiling was declared at
    max_lora_rank: int = 32
    eos_token_id: int | None = None
    deadline_at: float | None = None
    max_tokens: int | None = None
    params: Mapping = field(default_factory=dict)   # the entry's params (its pricing: pricing.build_pricing)

    @property
    def open(self) -> bool:
        return self.active and self.admitting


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
    order = entry.params.get("training_order") or {}
    emission = entry.params.get(cp.MAX_PRICE_EMISSION_PARAM)
    return TinkerTask(task_id=entry.task_id, job_id=entry.job_id, model_id=contract["model_id"],
                      model_revision=contract["model_revision"], cap=float(entry.params["cap"]),
                      max_price=cp.max_price(entry.params),
                      audit_params={k: v for k, v in entry.params.items() if k in AUDIT_PARAM_KEYS},
                      active=entry.status == "active", admitting=entry.admission == "open",
                      emission=None if emission is None else float(emission),
                      deadline_at=order.get("deadline_at"), max_tokens=order.get("max_tokens"),
                      params=dict(entry.params),
                      max_lora_rank=int(contract.get("max_lora_rank", 32)), eos_token_id=contract.get("eos_token_id"))


def is_tinker_entry(entry) -> bool:
    """Whether a registry entry is a Tinker market's (its job id and contract)."""
    from reliquary.eval.prompt_source import is_tinker_job_id

    contract = getattr(entry, "contract", None)
    return (entry is not None and is_tinker_job_id(getattr(entry, "job_id", None))
            and isinstance(contract, Mapping) and contract.get("schema") == TINKER_CONTRACT_SCHEMA)


def tinker_model(entry) -> dict | None:
    """The base model a Tinker market's miners load (``{"id", "revision"}``, the RL front's task map), else None."""
    if not is_tinker_entry(entry):
        return None
    return {"id": str(entry.contract["model_id"]), "revision": str(entry.contract["model_revision"])}


WALLET_OPTIONS = ("--network", "--netuid", "--wallet-name", "--hotkey", "--wallet-path")


def market_command(controller_command: list[str], *, task_id: str, port: int, state_dir) -> list[str]:
    """The RL supervisor's command for a Tinker order: its market on loopback ``port``, with the wallet options of
    the controller command it replaces (``reliquary validate ...``)."""
    import sys

    wallet: list[str] = []
    for i, arg in enumerate(controller_command):
        if arg in WALLET_OPTIONS and i + 1 < len(controller_command):
            wallet += [arg, controller_command[i + 1]]
    return [sys.executable, "-m", "reliquary.tinker_market", "serve", "--task-id", task_id, "--host", "127.0.0.1",
            "--port", str(port), "--state-dir", str(state_dir), *wallet]


def base_market_command(controller_command: list[str], *, model_id: str, revision: str, port: int,
                        state_dir) -> list[str]:
    """The RL supervisor's command for a base's market (every Tinker order of ``model_id@revision``)."""
    import sys

    wallet: list[str] = []
    for i, arg in enumerate(controller_command):
        if arg in WALLET_OPTIONS and i + 1 < len(controller_command):
            wallet += [arg, controller_command[i + 1]]
    return [sys.executable, "-m", "reliquary.base_market", "serve", "--model-id", model_id, "--revision", revision,
            "--host", "127.0.0.1", "--port", str(port), "--state-dir", str(state_dir), *wallet]
