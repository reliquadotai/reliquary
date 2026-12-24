"""Turn renderers of agentic episodes, picked in one place: by the base's family (models registry) and the
episode's harness pin. The renderer classes stay in ``environment.agentic_swe`` (part of the signed-bash harness
digest, so never moved); they are re-exported here, lazily (that module needs the harness installed).

A new family's turn renderer is one entry: its family's ``renderer`` in the models registry and, for a native
harness, its family in ``reliquary_harness.families``; ``turn_renderer_refusal`` and the builders below follow.

A family the harness renders with its own module (qwen4: ``reliquary-harness:qwen4@1``, not a ``renderers``
template) plays native@1 only. ``agentic_swe``'s bytes are sealed (``eval.protocol.harness_sha256``), so its digest
and renderer are served from here: ``extend_agentic_swe`` runs at every import of that module (the hook
``reliquary/__init__.py`` installs).
"""
from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import sys
import threading
from collections.abc import Callable, Mapping
from typing import Any

MODULE_FAMILY_DIGESTS = {"qwen4": "1aace6946605d905dacdd028737ffbc996fa4807fd8beb4df0e1fc68541b9f4e"}
"""native@1 digests of the families the harness renders with its own module, served beside
``agentic_swe.NATIVE_DIGESTS`` (reliquary-sandbox-client 492a0b3: qwen4 reads images)."""
PREVIOUS_MODULE_FAMILY_DIGESTS = {"qwen4": ("d0b85bac02d4c8efa2df06d9cd3f42515b0648e1dc46658f73f9ef9e4bd9f45b",)}
"""Earlier native@1 digests still served, newest first: 60488cf's qwen4 (text only). A text episode renders the same
ids under both (only image parts changed), and no image env was ever served on qwen4, so a job pinned there keeps
running."""
_AGENTIC_SWE = "reliquary.environment.agentic_swe"


def extend_agentic_swe(module) -> None:
    """Serve ``MODULE_FAMILY_DIGESTS`` and their renderers from ``agentic_swe`` (idempotent). A harness install
    that predates a family leaves it out: its pins are refused, the other families are served as before."""
    from reliquary_harness.families import FAMILIES

    for family, digest in MODULE_FAMILY_DIGESTS.items():
        if family in FAMILIES:
            module.NATIVE_DIGESTS.setdefault(family, digest)
    if getattr(module._native_base, "module_families", False):
        return
    legacy = module._native_base
    served = module._served_digests

    def served_digests(key: str):
        out = served(key)
        if out is None or key != module.NATIVE_V1.key:
            return out
        previous = tuple(d for family, ds in PREVIOUS_MODULE_FAMILY_DIGESTS.items() if family in module.NATIVE_DIGESTS
                         for d in ds)
        return (*out, *(d for d in previous if d not in out))

    module._served_digests = served_digests
    pinned = module._pinned_family

    @functools.lru_cache(maxsize=64)
    def pinned_family(harness_id: str, version: str, digest: str):
        # A previous digest names its family as the current one does: the installed harness knows only the latter.
        if f"{harness_id}@{version}" == module.NATIVE_V1.key:
            for family, digests in PREVIOUS_MODULE_FAMILY_DIGESTS.items():
                if digest in digests and family in module.NATIVE_DIGESTS:
                    digest = module.NATIVE_DIGESTS[family]
        return pinned(harness_id, version, digest)

    module._pinned_family = pinned_family

    @functools.lru_cache(maxsize=8)
    def native_base(checkpoint_dir: str, family: str):
        if family not in MODULE_FAMILY_DIGESTS:
            return legacy(checkpoint_dir, family)
        from reliquary_harness.families import get_family
        from reliquary_harness.family_renderers import build_family_renderer

        return build_family_renderer(checkpoint_dir, get_family(family)), threading.RLock()

    native_base.module_families = True
    module._native_base = native_base


class _ExtendingLoader(importlib.abc.Loader):
    def __init__(self, loader) -> None:
        self._loader = loader

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module) -> None:
        self._loader.exec_module(module)
        extend_agentic_swe(module)


class _AgenticSweFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _AGENTIC_SWE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = _ExtendingLoader(spec.loader)
        return spec


def install_agentic_swe_hook() -> None:
    """Run ``extend_agentic_swe`` at the import of ``agentic_swe`` (now, when it is already imported)."""
    if not any(isinstance(f, _AgenticSweFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _AgenticSweFinder())
    if _AGENTIC_SWE in sys.modules:
        extend_agentic_swe(sys.modules[_AGENTIC_SWE])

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


def _is_module_family(family) -> bool:
    return not family.renderer.startswith("renderers:")


def episode_renderer_id(pin) -> str:
    """``episode.renderer`` of an episode under harness ``pin`` (None: the compatibility harness): a native pin's
    family's renderer, else the legacy harnesses' qwen38 template."""
    from reliquary.environment.agentic_swe import SUPPORTED_RENDERER, _native_family, is_native_pin

    return _native_family(pin).renderer if is_native_pin(pin) else SUPPORTED_RENDERER


def episode_pin_refusal(renderer: str | None, pin) -> str | None:
    """Why an order's ``episode.renderer`` cannot go with its harness ``pin``, or None: a renderer the harness
    renders itself plays only native@1 at its family's digest (a ``renderers`` template keeps
    ``agentic_swe.episode_support_refusal``'s rules, checked where episodes run)."""
    if not str(renderer or "").startswith("reliquary-harness:"):
        return None
    from reliquary.environment.agentic_swe import harness_pin_refusal, is_native_pin

    if pin is None or harness_pin_refusal(pin, variants=False) is not None or not is_native_pin(pin):
        return f"episode_renderer_needs_native: {renderer} plays only under native@1 at its family's digest"
    if episode_renderer_id(pin) != renderer:
        return f"episode_renderer_mismatch: the native pin renders {episode_renderer_id(pin)}, not {renderer}"
    return None


def family_episode(family) -> dict | None:
    """What an agentic order on a models-registry ``family`` plays (``GET /admin/v1/models``, ``episode``): None
    without a turn renderer; else ``native`` (``renderer`` and ``harness_spec`` of native@1 in its harness family,
    None when it has none), ``legacy`` (``renderer`` of the compatibility harnesses, None when only native@1
    renders it) and ``native_enabled`` (the fleet's switch)."""
    if family is None or not family.renderer:
        return None
    from reliquary_harness.families import family_for_model
    from reliquary_harness.native import NATIVE_V1

    from reliquary.customer_env.frozen import native_enabled
    from reliquary.environment.agentic_swe import NATIVE_DIGESTS, SUPPORTED_RENDERER

    own = next((f for f in map(family_for_model, (b.repo for b in family.bases)) if f is not None), None)
    native = None
    if own is not None and own.name in NATIVE_DIGESTS:
        native = {"renderer": own.renderer,
                  "harness_spec": {"id": NATIVE_V1.id, "version": NATIVE_V1.version,
                                   "digest": NATIVE_DIGESTS[own.name]}}
    legacy = None if own is not None and _is_module_family(own) else {"renderer": SUPPORTED_RENDERER}
    return {"native": native, "legacy": legacy, "native_enabled": native_enabled()}


def with_episode_entries(document: Mapping[str, Any]) -> dict:
    """The models registry document with each family's ``episode`` (``family_episode``)."""
    from reliquary.models.registry import family_by_id

    return {**document, "families": [{**f, "episode": family_episode(family_by_id(f["id"]))}
                                     for f in document["families"]]}


__all__ = ["MODULE_FAMILY_DIGESTS", "PREVIOUS_MODULE_FAMILY_DIGESTS", "episode_pin_refusal", "episode_renderer_id", "extend_agentic_swe",
           "family_episode", "install_agentic_swe_hook", "with_episode_entries", "base_job_turn_renderer", "base_turn_renderer_refusal", "native_env_spec", "renderer_for_checkpoint",
           "turn_renderer_refusal", *_FROM_AGENTIC_SWE]
