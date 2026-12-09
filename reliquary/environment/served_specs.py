"""Grader specs as registry versions pin them (``customer_env.snapshot``): a spec as JSON and back, and the specs
a served catalog document (``RELIQUARY_ENV_CATALOG_FILE``) gives.

Kept out of ``environment.registry``: that file is part of ``eval.protocol.grader_sha256``, which the sealed
catalog sets are sealed with, so it changes only with grading itself.
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from reliquary.environment import pinned_packages
from reliquary.environment.pinned_packages import PACKAGES_KEY, installed_specs
from reliquary.environment.registry import ENVIRONMENT_SPECS, EnvironmentSpec

# The specs installed in this image (``environment.registry.ENVIRONMENT_SPECS`` before a served catalog's pinned
# packages are applied to it: ``environment.pinned_packages``).
INSTALLED_SPECS: Mapping[str, EnvironmentSpec] = MappingProxyType(dict(installed_specs(ENVIRONMENT_SPECS)))


def spec_document(spec: EnvironmentSpec) -> dict[str, Any]:
    """``spec`` as JSON: what a registry version's grader pin names."""
    return {f: (list(getattr(spec, f)) if f == "attainable_rewards" else getattr(spec, f))
            for f in EnvironmentSpec.__dataclass_fields__}


def spec_from_document(document: Mapping[str, Any]) -> EnvironmentSpec:
    """The spec ``spec_document`` wrote, or ValueError (unknown or missing fields, or a spec its own checks
    refuse)."""
    return pinned_packages.spec_from_document(document, EnvironmentSpec)


def served_specs(document: Mapping[str, Any],
                 installed: Mapping[str, EnvironmentSpec] = INSTALLED_SPECS) -> dict[str, EnvironmentSpec]:
    """The specs a served catalog document gives: the installed ones, and every served env's pinned spec. A pinned
    spec of an installed env must be the installed one (its code is this image's), unless the document backs it
    with a pinned package directory (``packages``: the version's own commit, installed on this host), which wins;
    an env no spec is installed for must be an external package (its code is never in this image). ValueError
    otherwise."""
    out = dict(installed)
    packages = document.get(PACKAGES_KEY) or {}
    for env in document["environments"]:
        pin = (env.get("grader") or {}).get("spec")
        if pin is None:
            continue
        spec = spec_from_document(pin)
        if spec.name != env["name"]:
            raise ValueError(f"{env['name']}: its grader spec is named {spec.name!r}")
        backed = packages.get(env["name"])
        if backed is not None:
            if spec.external_distribution is None or backed.get("distribution") != spec.external_distribution \
                    or backed.get("manifest_sha256") != spec.environment_manifest_sha256:
                raise ValueError(f"{env['name']}: its pinned package is not the one its grader spec names")
            out[spec.name] = spec
            continue
        if env["name"] in installed:
            if installed[env["name"]] != spec:
                raise ValueError(f"{env['name']}: its grader spec is not the installed one")
            continue
        if spec.external_distribution is None:
            raise ValueError(f"{env['name']}: an env not installed here is an external package")
        out[spec.name] = spec
    return out


def _load() -> Mapping[str, EnvironmentSpec]:
    path = os.environ.get("RELIQUARY_ENV_CATALOG_FILE")          # env_catalog.CATALOG_FILE_ENV
    if not path:
        return INSTALLED_SPECS
    try:
        with open(path, encoding="utf-8") as f:
            return MappingProxyType(served_specs(json.load(f)))
    except (OSError, ValueError, KeyError, TypeError) as exc:    # fail closed
        raise RuntimeError(f"RELIQUARY_ENV_CATALOG_FILE={path}: {exc}") from exc


# The installed specs and, when RELIQUARY_ENV_CATALOG_FILE serves the registry snapshot in force, the external envs
# its versions pin. Read by what composes contracts for served envs; grading an env not installed here goes through
# its pinned grader image.
SERVED_SPECS: Mapping[str, EnvironmentSpec] = _load()

__all__ = ["INSTALLED_SPECS", "SERVED_SPECS", "served_specs", "spec_document", "spec_from_document"]
