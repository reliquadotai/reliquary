"""One registry of model families, read by every task type."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from reliquary.constants import MOE_ARCHITECTURES, SUPPORTED_ARCHITECTURES, architecture_of

from reliquary.models.spec import (  # noqa: F401
    SCHEMA, STACKS, TASKS, Base, Family, LoraSpec, MarketFactors, MoeAudit, RlFit, Shape, State, Task,
)


def validate(families: Sequence[Family]) -> None:
    seen_ids: set[str] = set()
    seen_shapes: dict[tuple[str, int, int], str] = {}
    seen_repos: dict[str, str] = {}
    for f in families:
        if f.id in seen_ids:
            raise ValueError(f"{f.id}: duplicate id")
        seen_ids.add(f.id)
        key = (f.architecture, f.shape.hidden_size, f.shape.num_layers)
        if key in seen_shapes:
            raise ValueError(f"{f.id}: shape {key} already used by {seen_shapes[key]}")
        seen_shapes[key] = f.id
        if f.architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(f"{f.id}: architecture {f.architecture} not in SUPPORTED_ARCHITECTURES")
        for b in f.bases:
            if b.repo in seen_repos and seen_repos[b.repo] != f.id:
                raise ValueError(f"{f.id}: repo {b.repo} already listed by {seen_repos[b.repo]}")
            seen_repos[b.repo] = f.id
        for task, state in f.tasks.items():
            if task not in TASKS:
                raise ValueError(f"{f.id}: unknown task {task}")
            if state not in ("open", "early_access", "closed"):
                raise ValueError(f"{f.id}: invalid state {state!r} for {task}")
        for task in TASKS:
            if task not in f.tasks:
                raise ValueError(f"{f.id}: no state for task {task}")
        st = f.tasks
        if f.stack not in STACKS:
            raise ValueError(f"{f.id}: unknown stack {f.stack!r}")
        moe = f.architecture in MOE_ARCHITECTURES
        audit = f.moe_audit
        if audit is not None:
            if not moe:
                raise ValueError(f"{f.id}: moe_audit on a non-MoE architecture")
            if audit.replay and f.stack == "v1":
                raise ValueError(f"{f.id}: routing replay needs a stack whose miners return their routing")
            if not 0 < audit.draw_floor <= 1 or not 0 <= audit.group_threshold < 1 or audit.group_size < 1:
                raise ValueError(f"{f.id}: moe_audit out of bounds")
            bands, thresholds = audit.group_bands, audit.group_thresholds
            if (len(thresholds) != (len(bands) + 1 if bands else 0) or any(b < 1 for b in bands)
                    or any(a >= b for a, b in zip(bands, bands[1:])) or any(not 0 <= t < 1 for t in thresholds)):
                raise ValueError(f"{f.id}: moe_audit group bands out of bounds")
            if audit.group_min_rows < 0 or not (audit.group_early_factor == 0 or audit.group_early_factor >= 1):
                raise ValueError(f"{f.id}: moe_audit group_min_rows or group_early_factor out of bounds")
            if not 1 <= audit.top_k <= f.shape.experts:
                raise ValueError(f"{f.id}: moe_audit top_k out of bounds")
        elif moe and f.stack != "v1" and any(s != "closed" for s in st.values()):
            raise ValueError(f"{f.id}: a MoE family on stack {f.stack} with a task not closed needs moe_audit")
        mf = f.market_factors
        if mf is not None and (len(mf.f) != len(mf.edges) + 1 or list(mf.edges) != sorted(set(mf.edges))
                               or min(mf.edges, default=1) <= 0 or min(mf.f) <= 0 or mf.g <= 0):
            raise ValueError(f"{f.id}: market_factors needs increasing edges, one more f than edges, all > 0")
        if f.shape.experts and f.architecture not in MOE_ARCHITECTURES and any(
            s != "closed" for s in st.values()
        ):
            raise ValueError(f"{f.id}: experts on a non-MoE architecture with a task not closed")
        if st["agentic"] != "closed" and not f.renderer:
            raise ValueError(f"{f.id}: agentic not closed without renderer")
        if st["rl_lora"] != "closed" and f.lora is None:
            raise ValueError(f"{f.id}: rl_lora not closed without lora block")
        if st["rl_full"] != "closed" and not f.rl_fit:
            raise ValueError(f"{f.id}: rl_full not closed without rl_fit")
        if any(st[t] != "closed" for t in ("rl_lora", "rl_full")) and any(
            b.miles_model_type is None for b in f.bases
        ):
            raise ValueError(f"{f.id}: rl task not closed with a base lacking miles_model_type")


def _load() -> tuple[Family, ...]:
    from reliquary.models.families import FAMILIES as raw

    validate(raw)
    return tuple(raw)


FAMILIES: tuple[Family, ...] = _load()


def family_by_id(id: str) -> Family | None:
    return next((f for f in FAMILIES if f.id == id), None)


def family_for_shape(architecture: str, hidden_size: int, num_layers: int) -> Family | None:
    return next(
        (
            f
            for f in FAMILIES
            if (f.architecture, f.shape.hidden_size, f.shape.num_layers)
            == (architecture, hidden_size, num_layers)
        ),
        None,
    )


def family_for_repo(repo: str) -> Family | None:
    return next((f for f in FAMILIES if any(b.repo == repo for b in f.bases)), None)


def shape_of(config: Mapping) -> tuple[str, int, int] | None:
    arch = architecture_of(dict(config))
    text = config.get("text_config") or {}
    hidden = text.get("hidden_size", config.get("hidden_size"))
    layers = text.get("num_hidden_layers", config.get("num_hidden_layers"))
    if arch is None or hidden is None or layers is None:
        return None
    return arch, int(hidden), int(layers)


def to_document() -> dict:
    return {
        "schema": SCHEMA,
        "families": [
            {
                "id": f.id,
                "label": f.label,
                "architecture": f.architecture,
                "shape": {
                    "hidden_size": f.shape.hidden_size,
                    "num_layers": f.shape.num_layers,
                    "experts": f.shape.experts,
                },
                "params_b": {"total": f.params_b_total, "active": f.params_b_active},
                "bases": [
                    {"repo": b.repo, "revision": b.revision, "miles_model_type": b.miles_model_type}
                    for b in f.bases
                ],
                "tasks": dict(f.tasks),
                "renderer": f.renderer,
                "rl_fit": [
                    {
                        "gpu": r.gpu,
                        "gpu_count": r.gpu_count,
                        "tp": r.tp,
                        "max_context": r.max_context,
                        "tokens_per_hour": r.tokens_per_hour,
                        "measured": r.measured,
                    }
                    for r in f.rl_fit
                ],
                "stack": f.stack,
                "moe_audit": None
                if f.moe_audit is None
                else {
                    "replay": f.moe_audit.replay,
                    "draw_floor": f.moe_audit.draw_floor,
                    "inv_epsilon": f.moe_audit.inv_epsilon,
                    "group_size": f.moe_audit.group_size,
                    "group_threshold": f.moe_audit.group_threshold,
                    "group_bands": list(f.moe_audit.group_bands),
                    "group_thresholds": list(f.moe_audit.group_thresholds),
                    "group_min_rows": f.moe_audit.group_min_rows,
                    "group_early_factor": f.moe_audit.group_early_factor,
                    "top_k": f.moe_audit.top_k,
                    "reveal_deadline_s": f.moe_audit.reveal_deadline_s,
                    "commitment_ttl_s": f.moe_audit.commitment_ttl_s,
                },
                "lora": None
                if f.lora is None
                else {
                    "gpu_families": list(f.lora.gpu_families),
                    "tp": f.lora.tp,
                    "ep": f.lora.ep,
                    "gpus": f.lora.gpus,
                    "max_lora_rank": f.lora.max_lora_rank,
                    "renderer_thinking": f.lora.renderer_thinking,
                    "renderer_no_thinking": f.lora.renderer_no_thinking,
                },
            }
            for f in FAMILIES
        ],
    }
