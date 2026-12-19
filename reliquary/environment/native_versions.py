"""Our catalog envs as the env registry serves them: native versions (``customer:reliquary/<name>@<sha256>``).

A host that runs ``reliquary registry sync`` points ``RELIQUARY_ENV_CATALOG_FILE`` at the served catalog document
(``customer_env.snapshot.served_catalog`` of the signed snapshot in force): one entry per catalog env, naming its
native version and pinning its grader (spec, package). Read from it:

* ``native_version(name)`` / ``native_name(version)``: a catalog env name and its native version, both ways;
* ``single_turn_environment(name)``: a single-turn env graded by its served spec (a pinned package directory wins
  over the image's), never by a spec the registry does not serve.

The registry is mandatory on the hosts that read this (the admin's managed LoRA mixes, the managed loops): no file,
an unreadable one, or an env it does not serve is refused (``RegistryUnavailable``, ``NotInRegistry``), never graded
by the image's code. Kept out of ``environment.registry`` (part of ``eval.protocol.grader_sha256``).
"""
from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

CATALOG_FILE_ENV = "RELIQUARY_ENV_CATALOG_FILE"        # env_catalog.CATALOG_FILE_ENV
_ENV = object()


class RegistryUnavailable(RuntimeError):
    """This host serves no readable registry catalog."""

    code = "registry_unavailable"


class NotInRegistry(ValueError):
    """The served registry has no version of this env."""

    code = "environment_not_in_registry"


def served_document(path: str | None = None) -> dict:
    """The served catalog document. RegistryUnavailable when the host serves none, or a file that cannot be read
    or is not a catalog: never a fallback to the code's registry."""
    path = path or os.environ.get(CATALOG_FILE_ENV)
    if not path:
        raise RegistryUnavailable(f"{CATALOG_FILE_ENV} is not set: run `reliquary registry sync` and point it at "
                                  "the served catalog")
    try:
        with open(path, encoding="utf-8") as f:
            document = json.load(f)
    except (OSError, ValueError) as exc:
        raise RegistryUnavailable(f"{CATALOG_FILE_ENV}={path} is unreadable ({type(exc).__name__})") from exc
    if not isinstance(document, dict) or not isinstance(document.get("environments"), list):
        raise RegistryUnavailable(f"{CATALOG_FILE_ENV}={path} is not a served catalog")
    return document


def _document(document: Any) -> dict:
    return served_document() if document is _ENV else document


def registry_entry(name: str, document: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Catalog env ``name``'s entry in a served catalog document, or None."""
    return next((e for e in document["environments"] if e.get("name") == name), None)


def native_version(name: str, document: Any = _ENV) -> str | None:
    """The native version the registry serves for catalog env ``name``, or None (an env it does not serve)."""
    entry = registry_entry(name, _document(document))
    return None if entry is None else entry.get("version")


def native_name(version: str, document: Any = _ENV) -> str | None:
    """The catalog env native version ``version`` stands for, or None (not a version the registry serves)."""
    return next((e["name"] for e in _document(document)["environments"] if e.get("version") == version), None)


def single_turn_environment(name: str, version: str | None = None, document: Any = _ENV):
    """Catalog env ``name``'s single-turn environment, graded by the registry's served spec; ``version``: the native
    version an order pinned (a different one served now is logged and the served one is used). RegistryUnavailable
    without a served registry, NotInRegistry when it does not serve ``name``, ValueError when its spec is not
    single-turn."""
    from reliquary.environment.served_specs import served_specs

    document = _document(document)
    entry = registry_entry(name, document)
    if entry is None:
        raise NotInRegistry(f"{name}: the served registry has no version of it")
    if version is not None and entry.get("version") != version:
        logger.warning("%s: the order pinned %s, the registry now serves %s; graded by the served one", name,
                       version, entry.get("version"))
    spec = served_specs(document).get(name)
    if spec is None or spec.interaction_mode != "single_turn":
        raise ValueError(f"{name}: the served registry pins no single-turn grader for it")
    return spec.create()


__all__ = ["NotInRegistry", "RegistryUnavailable", "native_name", "native_version", "registry_entry", "served_document",
           "single_turn_environment"]
