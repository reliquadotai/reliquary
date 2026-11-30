"""Importing a Harbor dataset (task directories: `task.toml`, `instruction.md`, `environment/`, `tests/`,
`solution/`) as a customer version (docs/design/2026-11-29-agentic-customer-envs.md, Harbor versions).

A Harbor task is files, not code: nothing here runs any of it. ``read_task`` reads one task directory into what
its gateway serves (reliquary-sandbox ``reliquary_sandbox_verifiers.customer_harbor``): its instruction, its
limits, its artifacts and collect commands, its `tests/` as a gzipped tar, and where its image comes from (a
published ``[environment].docker_image``, or its ``environment/`` directory to build, by content hash). Its
``solution/solve.sh`` is the reference qualification plays.

Grading runs in a fresh box of the task's image, its tests staged. A ``separate`` task (Harbor's verifier in a
fresh copy of the environment) gets the agent's collected artifacts (and ``/logs/artifacts``) there, as Harbor
does. A ``shared`` task's tests read the agent's box as it was left: its declaration says ``verifier_mode:
"shared"`` and its gateway carries the agent's whole filesystem into the grading box (reliquary-sandbox
``customer_harbor``); a process the agent left running does not travel, so such a task fails qualification.

A task that asks for the internet (``[environment].network_mode`` ``public`` / ``allowlist``, the deprecated
``allow_internet``, or a phase's ``network_mode``) gets the egress profile ``HARBOR_EGRESS_PROFILE`` (the gateway's
proxy with its host allowlist, never the open internet) in the phases that ask for it; a task whose reference
solution needs more fails qualification.

Refused (``NotServed``, with the reason): a GPU, a verifier image of its own (``[verifier].environment`` or a
``tests/Dockerfile``: not served yet), a health check, an environment that is a compose file, environment
variables that are templates (no secret reaches a box), tests over the declaration's cap.

``declaration(task, image)`` is the frozen line, once its image is in our registry; ``harbor_record`` the
version's record (``format: "harbor"``).
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import re
import tarfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HARBOR_IMAGE_PREFIX = "registry.reliqua.ai/harbor/"
HARBOR_EGRESS_PROFILE = "packages"
MAX_TESTS_BYTES = 16 * 1024 * 1024
MAX_INSTRUCTION_CHARS = 200_000
_SIZE = re.compile(r"\A(\d+(?:\.\d+)?)\s*([KMGT]?)i?B?\Z", re.I)
_UNITS_MB = {"": 1 / 1024 / 1024, "K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 * 1024}


class NotServed(ValueError):
    """The task cannot be a Harbor task of a customer version; the message says why."""


@dataclass(frozen=True)
class ImageSource:
    """Where a task's image comes from: a published ``ref`` (mirrored by digest), or ``build`` (the
    ``environment/`` directory, its content hash naming the image so identical environments build once)."""

    ref: str | None = None
    build: str | None = None
    context_sha256: str | None = None


@dataclass(frozen=True)
class HarborTask:
    key: str
    name: str
    instruction: str
    image: ImageSource
    workdir: str | None
    resources: dict
    timeout: dict
    artifacts: list[dict]
    env: dict
    verifier_env: dict
    collect: list[str]
    tests_tgz: bytes = field(repr=False)
    solution: str | None = field(default=None, repr=False)
    network: dict | None = None
    shared: bool = False
    """Harbor's ``shared`` verifier mode: the tests read the agent's whole box."""
    """``{"profile", "agent", "grading"}`` (reliquary-sandbox ``TaskNetwork``) when a phase is online, else None."""


def _mb(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    match = _SIZE.match(str(value).strip())
    if not match:
        raise NotServed(f"a size of {value!r} does not read")
    return float(match[1]) * _UNITS_MB[match[2].upper()]


def deterministic_tgz(directory: Path) -> bytes:
    """``directory`` as a reproducible gzipped tar: sorted, no times, no owners, regular files and dirs only."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(directory.rglob("*")):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise NotServed(f"{path.relative_to(directory)} is not a regular file or directory")
            info = tar.gettarinfo(str(path), arcname=path.relative_to(directory).as_posix())
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            info.mode = 0o755 if path.is_dir() or path.stat().st_mode & 0o111 else 0o644
            if path.is_file():
                with path.open("rb") as handle:
                    tar.addfile(info, handle)
            else:
                tar.addfile(info)
    return gzip.compress(raw.getvalue(), mtime=0)


def tree_sha256(directory: Path) -> str:
    """The content hash of a directory (paths and bytes): an environment's identity."""
    outer = hashlib.sha256()
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        outer.update(hashlib.sha256(path.relative_to(directory).as_posix().encode() + b"\0"
                                    + path.read_bytes()).digest())
    return outer.hexdigest()


def _literal(values, where: str) -> dict:
    values = values or {}
    if not isinstance(values, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in values.items()):
        raise NotServed(f"{where} is a table of strings")
    if any("${" in v for v in values.values()):
        raise NotServed(f"{where} holds a template: no secret reaches a box")
    return dict(values)


def _online(mode, where: str) -> bool | None:
    if mode is None:
        return None
    if mode == "no-network":
        return False
    if mode in ("public", "allowlist"):
        return True
    raise NotServed(f"{where}.network_mode {mode!r} is not one Harbor defines")


def task_network(environment: dict, agent: dict, verifier: dict) -> dict | None:
    """Harbor's network plan (``harbor.trial.network_policy``) on our one egress profile: the environment's
    baseline (``network_mode``, else the deprecated ``allow_internet``), each phase's ``network_mode`` overriding
    it. Grading runs in a fresh copy of the environment, so its baseline is the environment's too."""
    baseline = _online(environment.get("network_mode"), "[environment]")
    if baseline is None:
        baseline = environment.get("allow_internet") is True
    legacy = (agent.get("network") or {}).get("mode")
    agent_online = _online(agent.get("network_mode"), "[agent]")
    if agent_online is None and legacy is not None:
        agent_online = _online(legacy, "[agent].network")
    agent_online = baseline if agent_online is None else agent_online
    grading = _online(verifier.get("network_mode"), "[verifier]")
    grading = baseline if grading is None else grading
    if not (agent_online or grading):
        return None
    return {"profile": HARBOR_EGRESS_PROFILE, "agent": agent_online, "grading": grading}


def read_task(task_dir: Path) -> HarborTask:
    """One task directory, or NotServed."""
    try:
        config = tomllib.loads((task_dir / "task.toml").read_text())
        instruction = (task_dir / "instruction.md").read_text().strip()
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise NotServed(f"task.toml or instruction.md does not read: {exc}") from None
    if not instruction or len(instruction) > MAX_INSTRUCTION_CHARS:
        raise NotServed("the instruction is empty or too long")
    environment = config.get("environment") or {}
    verifier = config.get("verifier") or {}
    agent = config.get("agent") or {}
    if (environment.get("gpus") or 0) not in (0, "0"):
        raise NotServed("GPU tasks are not served")
    mode = verifier.get("environment_mode") or ("separate" if verifier.get("environment") else "shared")
    if mode not in ("shared", "separate"):
        raise NotServed(f"[verifier].environment_mode {mode!r} is not one Harbor defines")
    if verifier.get("environment") or (task_dir / "tests" / "Dockerfile").exists():
        raise NotServed("a verifier image of its own is not served yet")
    if environment.get("healthcheck"):
        raise NotServed("a health check is not served")
    network = task_network(environment, agent, verifier)
    env_dir = task_dir / "environment"
    if any((env_dir / name).exists() for name in ("docker-compose.yaml", "docker-compose.yml", "compose.yaml")):
        raise NotServed("an environment that is a compose file is not served")
    tests_dir = task_dir / "tests"
    if not (tests_dir / "test.sh").is_file():
        raise NotServed("the task has no tests/test.sh")
    tests = deterministic_tgz(tests_dir)
    if len(tests) > MAX_TESTS_BYTES:
        raise NotServed(f"its tests are over {MAX_TESTS_BYTES} bytes packed")
    ref = environment.get("docker_image")
    if ref:
        image = ImageSource(ref=str(ref))
    elif (env_dir / "Dockerfile").is_file():
        image = ImageSource(build=str(env_dir), context_sha256=tree_sha256(env_dir))
    else:
        raise NotServed("the task names no image and has no environment/Dockerfile")
    memory = _mb(environment.get("memory_mb") or environment.get("memory"))
    disk = _mb(environment.get("storage_mb") or environment.get("storage"))
    cpus = environment.get("cpus")
    artifacts = config.get("artifacts") or []
    if not isinstance(artifacts, list) or not all(isinstance(a, str) and a.startswith("/") for a in artifacts):
        raise NotServed("artifacts are absolute paths")
    collect = [c.get("command") for c in (verifier.get("collect") or []) if isinstance(c, dict)]
    if not all(isinstance(c, str) and c for c in collect):
        raise NotServed("a collect block names no command")
    solution = task_dir / "solution" / "solve.sh"
    name = ((config.get("task") or {}).get("name") or task_dir.name)
    return HarborTask(
        key=task_dir.name, name=str(name), instruction=instruction, image=image,
        workdir=environment.get("workdir"),
        resources={"cpu": float(cpus) if cpus else None, "memory": memory / 1024 if memory else None,
                   "gpu": None, "disk": disk / 1024 if disk else None},
        timeout={"setup": None, "agent": float(agent["timeout_sec"]) if agent.get("timeout_sec") else None,
                 "finalize": None,
                 "scoring": float(verifier["timeout_sec"]) if verifier.get("timeout_sec") else None},
        artifacts=[{"source": a, "exclude": [], "required": False} for a in artifacts],
        env=_literal(environment.get("env"), "[environment].env"),
        verifier_env=_literal(verifier.get("env"), "[verifier].env"),
        collect=collect, tests_tgz=tests,
        solution=solution.read_text() if solution.is_file() else None, network=network,
        shared=mode == "shared")


def task_dirs(root: Path) -> list[Path]:
    """Every task directory under a dataset (a `task.toml` beside an `instruction.md`), in order."""
    return [p.parent for p in sorted(root.rglob("task.toml")) if (p.parent / "instruction.md").is_file()]


def read_dataset(root: Path) -> tuple[list[HarborTask], list[dict]]:
    tasks, refused = [], []
    for directory in task_dirs(root):
        try:
            tasks.append(read_task(directory))
        except NotServed as exc:
            refused.append({"key": directory.name, "reason": str(exc)[:300]})
    return tasks, refused


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def declaration(task: HarborTask, index: int, image: str) -> dict:
    """The frozen line the gateway serves, the task's image now ours (pinned by digest)."""
    if not image.startswith(HARBOR_IMAGE_PREFIX) or not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", image):
        raise ValueError(f"{image!r} is not one of our mirrored task images")
    turns = [{"role": "user", "content": task.instruction}]
    body = {"format": "harbor", "key": task.key, "index": index, "name": task.name, "messages": turns,
            "prompt_sha256": hashlib.sha256(_canonical(turns)).hexdigest(), "image": image,
            "workdir": task.workdir, "resources": task.resources, "timeout": task.timeout,
            "artifacts": task.artifacts, "env": task.env, "verifier_env": task.verifier_env,
            "collect": task.collect, "tests_tgz_b64": base64.b64encode(task.tests_tgz).decode(),
            **({"network": task.network} if task.network else {}),
            **({"verifier_mode": "shared"} if task.shared else {})}
    return {**body, "content_sha256": hashlib.sha256(_canonical(body)).hexdigest()}


def tasks_body(declarations: list[dict]) -> bytes:
    return b"".join(json.dumps(d, sort_keys=True, separators=(",", ":")).encode() + b"\n" for d in declarations)


def image_name(dataset: str, task: HarborTask) -> str:
    """Our repository for a task's image: one per published ref, one per environment content hash."""
    slug = re.sub(r"[^a-z0-9]+", "-", dataset.lower()).strip("-")[:80] or "dataset"
    if task.image.ref:
        tail = re.sub(r"[^a-z0-9._-]+", "-", task.image.ref.lower().split("@", 1)[0].replace(":", "-"))[:120]
        return f"{HARBOR_IMAGE_PREFIX}{slug}/{tail}"
    return f"{HARBOR_IMAGE_PREFIX}{slug}/env-{task.image.context_sha256[:16]}"


__all__ = ["HARBOR_IMAGE_PREFIX", "HarborTask", "ImageSource", "NotServed", "declaration", "deterministic_tgz",
           "image_name", "read_dataset", "read_task", "task_dirs", "tasks_body", "tree_sha256"]
