"""The RL supervisor's watch on the registry snapshot (``customer_env.snapshot``).

``RELIQUARY_REGISTRY_SIGNER`` (the ss58 address that signs snapshots) turns it on; unset, nothing changes.

* ``shadow`` (the default): every ``every_s`` it verifies the head snapshot, lists where it disagrees with the
  catalog in code and writes that to ``registry-shadow.json`` in the state directory (a divergence is logged as a
  warning). Nothing served changes.
* ``serve`` (``RELIQUARY_REGISTRY_MODE=serve``): it also writes the catalog of the snapshot in force at the chain's
  block to ``env-catalog.json``, which the controllers load (``env_catalog.CATALOG_FILE_ENV``). When the snapshot
  in force changes, the file is rewritten and ``tick`` answers True: the supervisor restarts its controllers so
  they serve it. Before a first catalog is written, ``ready`` is False and no controller starts; a snapshot that
  cannot be verified or read leaves the last good file in place.
* with a packages directory (``RELIQUARY_REGISTRY_PACKAGES_DIR``, ``reliquary registry sync --packages``), serving
  first makes every grader package the snapshot pins ready on this host (``environment.pinned_packages.ensure``:
  installed from its pinned commit when the image's is not that one, its manifest checked, its dependencies already
  in the image) and records them in the file (``packages``), so the processes that load it grade with the pinned
  code. A package that cannot be made ready leaves the last good file in place. The shadow report says, per pinned
  external package, whether this host has it (``packages``).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from reliquary.customer_env import snapshot as snap

logger = logging.getLogger(__name__)

SIGNER_ENV = "RELIQUARY_REGISTRY_SIGNER"
MODE_ENV = "RELIQUARY_REGISTRY_MODE"
PACKAGES_ENV = "RELIQUARY_REGISTRY_PACKAGES_DIR"
MODES = ("shadow", "serve")
EVERY_S = 600.0
SHADOW_FILE = "registry-shadow.json"
CATALOG_FILE = "env-catalog.json"


def _write_atomic(path: Path, body: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, path)


class RegistryWatch:
    """``store``: the subnet bucket (async ``get_bytes``). ``block_of()``: the chain's current block (serve only)."""

    def __init__(self, store: Any, signer_ss58: str, *, state_dir: Path, mode: str = "shadow",
                 block_of: Callable[[], int] | None = None, every_s: float = EVERY_S,
                 clock: Callable[[], float] = time.time, packages_dir: Path | None = None,
                 install: Callable[[str, Path], None] | None = None) -> None:
        if mode not in MODES:
            raise ValueError(f"{MODE_ENV} is one of {', '.join(MODES)}, not {mode!r}")
        if mode == "serve" and block_of is None:
            raise ValueError("serving needs the chain's block")
        self._store, self._signer, self._mode = store, signer_ss58, mode
        self._block_of, self._every_s, self._clock = block_of, every_s, clock
        self._state_dir = Path(state_dir)
        self._packages_dir = None if packages_dir is None else Path(packages_dir)
        self._install = install
        self._due = 0.0
        self.catalog_path = self._state_dir / CATALOG_FILE
        self._served = self._read_served()

    @property
    def serving(self) -> bool:
        return self._mode == "serve"

    @property
    def ready(self) -> bool:
        """Controllers may start: shadow mode, or a served catalog is written."""
        return not self.serving or self._served is not None

    def child_env(self) -> dict[str, str]:
        from reliquary.env_catalog import CATALOG_FILE_ENV

        return {CATALOG_FILE_ENV: str(self.catalog_path)} if self.serving else {}

    def _read_served(self) -> str | None:
        try:
            return self.catalog_path.read_text(encoding="utf-8") if self.serving else None
        except OSError:
            return None

    def tick(self) -> bool:
        """Check when due. True when the served catalog changed (restart the controllers)."""
        now = self._clock()
        if now < self._due:
            return False
        self._due = now + self._every_s
        self._shadow(now)
        return self._serve() if self.serving else False

    def _shadow(self, now: float) -> None:
        try:
            report = asyncio.run(snap.shadow_check(self._store, self._signer))
        except Exception as exc:
            report = {"snapshot": None, "divergences": [f"unreadable: {type(exc).__name__}: {exc}"]}
        report = {**report, "checked_at": now, "mode": self._mode}
        try:
            report["packages"] = self._package_status()
        except Exception as exc:
            report["packages"] = {"unreadable": f"{type(exc).__name__}: {exc}"}
        if report["divergences"]:
            logger.warning("registry snapshot %s disagrees with the code: %s", report.get("snapshot"),
                           "; ".join(report["divergences"][:10]))
        try:
            _write_atomic(self._state_dir / SHADOW_FILE, json.dumps(report, indent=1, sort_keys=True))
        except OSError as exc:
            logger.warning("registry shadow report not written (%r)", exc)

    def _package_status(self) -> dict[str, str]:
        """Per pinned external grader package of the catalog last served (else none): whether this host grades with
        it: ``image`` (the image's is the pinned one), ``pinned dir`` (installed next to it), or what differs."""
        from reliquary.environment import pinned_packages as pins

        if not self._served:
            return {}
        document = json.loads(self._served)
        backed = document.get(pins.PACKAGES_KEY) or {}
        held = pins.image_held_distributions(document)
        status = {}
        for env in document["environments"]:
            spec = (env.get("grader") or {}).get("spec") or {}
            if not spec.get("external_distribution"):
                continue
            want = spec.get("environment_manifest_sha256")
            dist, resource = spec["external_distribution"], spec["external_artifact_resource"]
            if env["name"] in backed:
                got = pins.artifact_digest(dist, resource, backed[env["name"]]["path"])
                status[env["name"]] = "pinned dir" if got == want else f"pinned dir differs: {got}"
            else:
                got = pins.artifact_digest(dist, resource)
                holder = held.get(dist)
                status[env["name"]] = ("image" if got == want else f"image's {dist} is {holder}'s: left out"
                                       if holder not in (None, env["name"]) else f"image differs: {got}")
        return status

    def _serve(self) -> bool:
        from reliquary.env_catalog import from_document
        from reliquary.environment.served_specs import served_specs
        from reliquary.protocol import environment_catalog

        try:
            block = int(self._block_of())
            body = asyncio.run(snap.active_at(self._store, self._signer, block))
            if body is None:
                logger.warning("no registry snapshot is in force at block %d; nothing served from it", block)
                return False
            document = snap.served_catalog(body, read_tasks=asyncio.run(snap.read_versions(self._store, body)))
            if self._packages_dir is not None:
                from reliquary.environment import pinned_packages as pins

                kwargs = {} if self._install is None else {"install": self._install}
                document = {**document, pins.PACKAGES_KEY: pins.ensure(document, self._packages_dir, **kwargs)}
            from_document(document)                     # what the controllers will load must load
            environment_catalog.from_document(document)
            served_specs(document)
        except Exception as exc:
            logger.error("registry snapshot not served (%s: %s); keeping the last served catalog",
                         type(exc).__name__, exc)
            return False
        text = json.dumps(document, indent=1, sort_keys=True)
        if text == self._served:
            return False
        _write_atomic(self.catalog_path, text)
        first = self._served is None
        self._served = text
        logger.info("serving registry snapshot %d (block %d)%s", body["number"], block,
                    "" if first else ": restarting the controllers")
        return not first


def sync(watch: RegistryWatch, *, on_change: Callable[[], None] | None = None, once: bool = False,
         sleep: Callable[[float], None] = time.sleep, poll_s: float = 30.0) -> bool:
    """Keep a host's catalog file current for services that are not the RL supervisor's controllers (admin, eval
    host, corpus, validator): they point ``RELIQUARY_ENV_CATALOG_FILE`` at ``watch.catalog_path`` and
    ``on_change`` restarts them whenever the file is (re)written, the first write included. An ``on_change`` that
    fails is logged and the watch goes on. ``once``: one check, then True when the host may serve (shadow mode,
    or a catalog file is written)."""
    while True:
        before = _text(watch.catalog_path) if watch.serving else None
        watch.tick()
        if watch.serving and on_change is not None and _text(watch.catalog_path) != before:
            try:
                on_change()
            except Exception as exc:
                logger.error("registry catalog changed but the restart failed (%s: %s)", type(exc).__name__, exc)
        if once:
            return watch.ready
        sleep(poll_s)


def _text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def from_environment(state_dir: Path, network: str, every_s: float = EVERY_S,
                     packages_dir: Path | None = None) -> RegistryWatch | None:
    """The watch the environment asks for, or None (``RELIQUARY_REGISTRY_SIGNER`` unset)."""
    signer = os.getenv(SIGNER_ENV, "").strip()
    if not signer:
        return None
    from reliquary.eval.storage import SubnetEvalStore

    mode = os.getenv(MODE_ENV, "shadow").strip() or "shadow"
    if packages_dir is None and os.getenv(PACKAGES_ENV, "").strip():
        packages_dir = Path(os.environ[PACKAGES_ENV].strip())
    subtensor: list[Any] = []

    def block_of() -> int:
        if not subtensor:
            import bittensor as bt

            subtensor.append(bt.Subtensor(network=network))
        return int(subtensor[0].get_current_block())

    return RegistryWatch(SubnetEvalStore(), signer, state_dir=state_dir, mode=mode, block_of=block_of,
                         every_s=every_s, packages_dir=packages_dir)


__all__ = ["CATALOG_FILE", "MODE_ENV", "PACKAGES_ENV", "SHADOW_FILE", "SIGNER_ENV", "RegistryWatch", "from_environment", "sync"]
