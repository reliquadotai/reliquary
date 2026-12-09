"""The grader packages a served registry snapshot pins, installed on this host and used in process.

A subnet env's registry version pins its grader (``customer_env.snapshot``: ``grader.spec`` and ``grader.source``,
a commit of ``reliquary-environments``). When the image's installed package is not that one, the host that writes
the served catalog file (``registry_watch``, serve mode, with a packages directory) installs the pinned source
next to the image, ``pip install --no-deps --target <dir>/<env>/<commit>``, checks that its artifact has the
manifest digest the spec pins and that the image already has every dependency it declares (a new dependency is an
image release, by design), and records the directory in the catalog file (``packages``). Only then is the file
written: a package that cannot be made ready leaves the last good file in place.

A process started with ``RELIQUARY_ENV_CATALOG_FILE`` puts those directories first on ``sys.path`` as
``reliquary`` is imported (``activate``), so ``importlib.metadata`` and ``import`` find the pinned package, and the
moment ``environment.registry`` is imported, its spec table takes the pinned specs (``apply_specs``): every
validator grades with the same commit, the same manifest, the same code. Kept out of the files
``eval.protocol.grader_sha256`` hashes.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

logger = logging.getLogger(__name__)

CATALOG_FILE_ENV = "RELIQUARY_ENV_CATALOG_FILE"        # env_catalog.CATALOG_FILE_ENV
PACKAGES_KEY = "packages"
ALLOWED_REPOS = ("https://github.com/reliquadotai/reliquary-environments.git",)
_COMMIT = re.compile(r"[0-9a-f]{40}")


class PinnedPackageError(Exception):
    """A pinned grader package cannot be made ready on this host."""


# ---- digests ------------------------------------------------------------------------------------------------------

def canonical_digest(value: Any) -> str:
    """sha256 of canonical JSON, as ``agentic.external.verify_external_artifact`` digests an artifact."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _distribution(name: str, path: str | None) -> importlib.metadata.Distribution | None:
    if path is None:
        try:
            return importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            return None
    return next(iter(importlib.metadata.distributions(name=name, path=[path])), None)


def artifact_digest(distribution: str, resource: str, path: str | None = None) -> str | None:
    """The manifest digest of ``distribution``'s artifact ``resource`` (found on ``path``, else on ``sys.path``), or
    None when it is not installed there or has no such artifact. Nothing of the package is imported."""
    dist = _distribution(distribution, path)
    if dist is None:
        return None
    rel = PurePosixPath(resource)
    if rel.is_absolute() or ".." in rel.parts or len(rel.parts) < 2:
        raise PinnedPackageError(f"{distribution}: the artifact resource {resource!r} is not package-relative")
    file = Path(dist.locate_file(str(rel)))
    if not file.is_file():
        return None
    return canonical_digest(json.loads(file.read_text(encoding="utf-8")))


def tree_digest(root: Path) -> str:
    """sha256 over every file under ``root`` (relative path and content), bytecode left out."""
    h = hashlib.sha256()
    for file in sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        h.update(file.relative_to(root).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(file.read_bytes()).hexdigest().encode() + b"\n")
    return h.hexdigest()


# ---- dependencies -------------------------------------------------------------------------------------------------

def missing_requirements(distribution: str, path: str) -> list[str]:
    """The runtime requirements ``distribution`` (installed under ``path``) declares that this environment does not
    satisfy: absent, or at a version outside the specifier. Extras are not counted."""
    from packaging.requirements import Requirement

    dist = _distribution(distribution, path)
    if dist is None:
        return [f"{distribution} itself"]
    missing = []
    for raw in dist.requires or ():
        req = Requirement(raw)
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            continue
        try:
            version = importlib.metadata.version(req.name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(f"{req} (not installed)")
            continue
        if req.specifier and not req.specifier.contains(version, prereleases=True):
            missing.append(f"{req} (installed {version})")
    return missing


# ---- install ------------------------------------------------------------------------------------------------------

def _pip_install(url: str, target: Path) -> None:
    out = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--no-compile",
                          "--disable-pip-version-check", "--target", str(target), url],
                         capture_output=True, text=True, timeout=900)
    if out.returncode != 0:
        raise PinnedPackageError(f"pip could not install {url}: {out.stderr.strip()[-400:]}")


def _check_source(env: str, source: Mapping[str, Any]) -> tuple[str, str, str]:
    repo, commit, sub = source.get("repo"), source.get("commit"), source.get("subdirectory")
    if repo not in ALLOWED_REPOS:
        raise PinnedPackageError(f"{env}: its grader source {repo!r} is not an allowed repository")
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        raise PinnedPackageError(f"{env}: its grader source pins no full commit")
    parts = PurePosixPath(sub or "").parts
    if not parts or ".." in parts or PurePosixPath(sub).is_absolute():
        raise PinnedPackageError(f"{env}: its grader source names no safe subdirectory")
    return repo, commit, sub


def image_held_distributions(document: Mapping[str, Any]) -> dict[str, str]:
    """``{distribution: env}`` for the served envs whose pinned package is the image's own: a pinned directory of
    that distribution for another env would shadow it in every process that loads the file."""
    held: dict[str, str] = {}
    for env in document["environments"]:
        spec = (env.get("grader") or {}).get("spec") or {}
        dist = spec.get("external_distribution")
        if dist and spec.get("environment_manifest_sha256") and \
                artifact_digest(dist, spec["external_artifact_resource"]) == spec["environment_manifest_sha256"]:
            held.setdefault(dist, env["name"])
    return held


def ensure(document: Mapping[str, Any], packages_dir: Path,
           install: Callable[[str, Path], None] = _pip_install) -> dict[str, dict]:
    """Every pinned grader package of ``document`` (a served catalog) ready on this host: ``{env: {distribution,
    commit, path, manifest_sha256, tree_sha256}}`` for the envs whose pinned package is not the one installed in the
    image (``path`` to put first on ``sys.path``). An env this image knows, pinned to the same distribution, which
    the image does not have at all, is left out: this host does not grade it, as without a served file. So is one
    whose distribution the image's copy serves for another env (``image_held_distributions``): it is graded as
    without a served file. PinnedPackageError when one cannot
    be made ready: its source does not install, its manifest is not the pinned one, or it needs a dependency this
    environment lacks."""
    from reliquary.environment.registry import ENVIRONMENT_SPECS

    known = installed_specs(ENVIRONMENT_SPECS)
    packages_dir = Path(packages_dir)
    out: dict[str, dict] = {}
    held = image_held_distributions(document)
    for env in document["environments"]:
        grader = env.get("grader") or {}
        spec, source = grader.get("spec"), grader.get("source")
        if not spec or not spec.get("external_distribution"):
            continue
        name, dist, resource = env["name"], spec["external_distribution"], spec["external_artifact_resource"]
        want = spec.get("environment_manifest_sha256")
        if not want:
            raise PinnedPackageError(f"{name}: its grader spec pins no manifest digest")
        installed = artifact_digest(dist, resource)
        if installed == want:
            continue                                             # the image already has the pinned package
        mine = known.get(name)
        if installed is None and mine is not None and mine.external_distribution == dist \
                and _distribution(dist, None) is None:
            continue                                             # this host never grades it (as without a file)
        holder = held.get(dist)
        if holder is not None and holder != name:
            # One sys.path per process: the pinned copy would replace the image's for `holder` too.
            logger.warning("%s: its pinned %s would shadow the image's, which %s grades with; left out",
                           name, dist, holder)
            continue
        if not source:
            raise PinnedPackageError(f"{name}: the installed {dist} is not the pinned one and no source is pinned")
        repo, commit, sub = _check_source(name, source)
        target = packages_dir / name / commit
        if not (target.is_dir() and artifact_digest(dist, resource, str(target)) == want):
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix=f".{commit[:12]}-", dir=target.parent))
            try:
                install(f"git+{repo}@{commit}#subdirectory={sub}", tmp)
                got = artifact_digest(dist, resource, str(tmp))
                if got != want:
                    raise PinnedPackageError(f"{name}: {dist}@{commit[:12]} has manifest {got}, its spec pins {want}")
                if target.exists():
                    shutil.rmtree(target)
                os.replace(tmp, target)
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
        missing = missing_requirements(dist, str(target))
        if missing:
            raise PinnedPackageError(f"{name}: {dist}@{commit[:12]} needs what this image lacks: "
                                     + "; ".join(missing))
        out[name] = {"distribution": dist, "commit": commit, "path": str(target), "manifest_sha256": want,
                     "tree_sha256": tree_digest(target)}
    return out


# ---- in a process that serves the file -----------------------------------------------------------------------------

_INSTALLED_SPECS: dict | None = None                 # environment.registry's own table, before apply_specs


def _document(path: str | None = None) -> dict | None:
    path = path or os.environ.get(CATALOG_FILE_ENV)
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def activate(document: Mapping[str, Any]) -> list[str]:
    """Put the catalog's pinned package directories first on ``sys.path``; the directories added."""
    added = []
    for entry in sorted((document.get(PACKAGES_KEY) or {}).values(), key=lambda e: e["path"], reverse=True):
        path = entry["path"]
        if path not in sys.path:
            sys.path.insert(0, path)
            added.append(path)
    if added:
        importlib.invalidate_caches()
    return added


def spec_from_document(document: Mapping[str, Any], spec_class) -> Any:
    """The ``spec_class`` (``registry.EnvironmentSpec``) a grader pin's ``spec`` names, or ValueError."""
    fields = set(spec_class.__dataclass_fields__)
    if not isinstance(document, Mapping) or set(document) != fields:
        raise ValueError("a grader spec names exactly the EnvironmentSpec fields")
    return spec_class(**{**document, "attainable_rewards": tuple(document["attainable_rewards"])})


def pinned_specs(document: Mapping[str, Any], installed: Mapping[str, Any], spec_class) -> dict:
    """The specs the served catalog's pins give over ``installed``: an env backed by a pinned package directory, or
    an external env not installed here, takes its pinned spec."""
    packages = document.get(PACKAGES_KEY) or {}
    out = {}
    for env in document["environments"]:
        pin = (env.get("grader") or {}).get("spec")
        if not pin:
            continue
        spec = spec_from_document(pin, spec_class)
        if env["name"] in packages or (env["name"] not in installed and spec.external_distribution):
            out[env["name"]] = spec
    return out


def apply_specs(registry_module, document: Mapping[str, Any]) -> None:
    """``environment.registry.ENVIRONMENT_SPECS`` takes the catalog's pinned specs, in place (the table is a
    read-only view every importer already holds; its dict is updated under it). The table as installed stays
    readable (``installed_specs``)."""
    global _INSTALLED_SPECS
    import gc

    table = registry_module.ENVIRONMENT_SPECS
    if _INSTALLED_SPECS is None:
        _INSTALLED_SPECS = dict(table)
    pins = pinned_specs(document, _INSTALLED_SPECS, registry_module.EnvironmentSpec)
    if not pins:
        return
    backing = next(r for r in gc.get_referents(table) if isinstance(r, dict))
    backing.update(pins)


def installed_specs(table: Mapping[str, Any]) -> Mapping[str, Any]:
    """The image's own spec table: ``table`` as it was before the served pins were applied."""
    return _INSTALLED_SPECS if _INSTALLED_SPECS is not None else table


class _AfterRegistry(importlib.abc.MetaPathFinder):
    """Applies the served pins the moment ``reliquary.environment.registry`` has executed."""

    NAME = "reliquary.environment.registry"

    def __init__(self, document: Mapping[str, Any]) -> None:
        self.document = document

    def find_spec(self, fullname, path, target=None):
        if fullname != self.NAME:
            return None
        sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return spec
        loader, document = spec.loader, self.document

        class _Loader(importlib.abc.Loader):
            def create_module(self, s):
                return loader.create_module(s)

            def exec_module(self, module):
                loader.exec_module(module)
                apply_specs(module, document)

        spec.loader = _Loader()
        return spec


def bootstrap() -> None:
    """Called as ``reliquary`` is imported, when ``RELIQUARY_ENV_CATALOG_FILE`` is set: the pinned directories go
    first on ``sys.path`` and the registry's spec table takes the pins once imported. A file that cannot be read
    is left to the catalog loaders, which refuse it (fail closed)."""
    try:
        document = _document()
    except (OSError, ValueError):
        return
    if not isinstance(document, dict) or not isinstance(document.get("environments"), list):
        return
    activate(document)
    module = sys.modules.get(_AfterRegistry.NAME)
    if module is not None:
        apply_specs(module, document)
    else:
        sys.meta_path.insert(0, _AfterRegistry(document))


__all__ = ["PACKAGES_KEY", "PinnedPackageError", "activate", "apply_specs", "artifact_digest", "bootstrap",
           "canonical_digest", "ensure", "installed_specs", "missing_requirements", "pinned_specs", "spec_from_document",
           "tree_digest"]
