"""Turn renderers of agentic episodes, picked in one place: by the base's family (models registry) and the
episode's harness pin. The renderer classes stay in ``environment.agentic_swe`` (part of the signed-bash harness
digest, so never moved); they are re-exported here, lazily (that module needs the harness installed).

A new family's turn renderer is one entry: its family's ``renderer`` in the models registry and, for a native
harness, its family in ``reliquary_harness.families``; ``turn_renderer_refusal`` and the builders below follow.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

_FROM_AGENTIC_SWE = ("job_turn_renderer", "episode_renderer", "load_turn_renderer", "NativeRenderers")


def __getattr__(name: str) -> Any:
    if name in _FROM_AGENTIC_SWE:
        from reliquary.environment import agentic_swe

        return getattr(agentic_swe, name)
    raise AttributeError(name)


def native_env_spec(body):
    """Record 0's env spec, checked (`check_env_spec`): what a native episode's renderer and router read."""
    from reliquary_sandbox.env_spec import check_env_spec

    return check_env_spec(body["env_spec"])


def base_turn_renderer_refusal(model: str) -> str | None:
    """Why ``model`` cannot play agentic turns at all (its family names no turn renderer), or None."""
    from reliquary.models.registry import family_for_repo

    family = family_for_repo(model)
    if family is None or not family.renderer:
        return f"{model} has no turn renderer: agentic envs cannot play on it"
    return None


def turn_renderer_refusal(model: str, pin) -> str | None:
    """Why ``model`` cannot play turns under harness ``pin`` (a policy's or a job's), or None: a native pin must be
    of its family; any other harness renders with the qwen38 template, which its family must name."""
    if (refusal := base_turn_renderer_refusal(model)) is not None:
        return refusal
    from reliquary.environment.agentic_swe import _native_family, is_native_pin
    from reliquary.models.registry import family_for_repo

    if is_native_pin(pin):
        from reliquary_harness.families import family_for_model

        own = family_for_model(model)
        if own is None or own.name != _native_family(pin).name:
            return f"its native harness is not {model}'s family"
        return None
    renderer = family_for_repo(model).renderer
    if not renderer.startswith("renderers:qwen38@"):
        return f"{model}'s turn renderer {renderer} is not the harness's qwen38 template"
    return None


def base_job_turn_renderer(job, checkpoint_dir: str, *, model: str):
    """A signed job's turn renderer on base ``model`` (``agentic_swe.job_turn_renderer``); ValueError when the
    base's family cannot play the job's harness."""
    refusal = turn_renderer_refusal(model, getattr(job.episode, "harness_spec", None))
    if refusal is not None:
        raise ValueError(f"job {job.job_id}: {refusal}")
    from reliquary.environment.agentic_swe import job_turn_renderer

    return job_turn_renderer(job, checkpoint_dir)


def renderer_for_checkpoint(checkpoint: str) -> Callable[[Any], Any]:
    """The turn renderer of the run's tokenizer over a policy's harness, tools and surface variant (one per
    combination; variant 0 and no harness: the window validator's). A native harness's is
    ``agentic_swe.NativeRenderers`` of its pin (each episode renders its record 0)."""
    renderers: dict[tuple, Any] = {}

    def renderer_for(policy, variant: int = 0, spec=None):
        """``spec``: one harness of the policy's mix (default: its first, the only one without a mix)."""
        from reliquary.environment.agentic_swe import (
            NativeRenderers, load_turn_renderer, policy_default_harness, policy_pin,
        )

        tools, spec = tuple(policy.tools), spec or policy_default_harness(policy)
        if spec.native:
            pin = policy_pin(policy, spec)
            key = (tools, spec.key, pin["digest"])
            if key not in renderers:
                renderers[key] = NativeRenderers(pin, str(checkpoint))
            return renderers[key]
        key = (tools, spec.key, int(variant))
        if key not in renderers:
            renderers[key] = load_turn_renderer(str(checkpoint), tools=tools, spec=spec, variant=int(variant))
        return renderers[key]

    return renderer_for


__all__ = ["base_job_turn_renderer", "base_turn_renderer_refusal", "native_env_spec", "renderer_for_checkpoint",
           "turn_renderer_refusal", *_FROM_AGENTIC_SWE]
