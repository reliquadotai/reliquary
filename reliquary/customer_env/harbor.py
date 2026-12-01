"""Importing a Harbor dataset (task directories: `task.toml`, `instruction.md`, `environment/`, `tests/`,
`solution/`) as a customer version (docs/design/2026-11-29-agentic-customer-envs.md, Harbor versions).

A Harbor task is files, not code: nothing here runs any of it. ``read_task`` reads one task directory into what
its gateway serves (reliquary-sandbox ``reliquary_sandbox_verifiers.customer_harbor``): its instruction, its
limits, its artifacts and collect commands, its `tests/` as a gzipped tar, and where its image comes from (a
published ``[environment].docker_image``, or its ``environment/`` directory to build, by content hash). Its
``solution/`` (with its ``solve.sh``) is the reference qualification plays, as Harbor's oracle agent does: the
directory at ``/solution``, ``solve.sh`` run from the image's working directory with ``[solution].env``.

Grading runs in a fresh box of the task's image, its tests staged. A ``separate`` task (Harbor's verifier in a
fresh copy of the environment) gets the agent's collected artifacts (and ``/logs/artifacts``) there, as Harbor
does. A ``shared`` task's tests read the agent's box as it was left: its declaration says ``verifier_mode:
"shared"`` and its gateway carries the agent's whole filesystem into the grading box (reliquary-sandbox
``customer_harbor``); a process the agent left running does not travel, so such a task fails qualification.

A task that asks for the internet (``[environment].network_mode`` ``public`` / ``allowlist``, the deprecated
``allow_internet``, or a phase's ``network_mode``; Harbor's default when none is set is public) gets the egress profile ``HARBOR_EGRESS_PROFILE`` (the gateway's
proxy with its host allowlist, never the open internet) in the phases that ask for it; a task whose reference
solution needs more fails qualification.

A ``separate`` task whose verifier is an image of its own (Harbor's precedence: ``[verifier.environment]``'s
``docker_image``, else ``tests/Dockerfile`` built from ``tests/``) grades in a box of that image, mirrored or built
into our registry like the task's own (``verifier_image``).

A health check (``[environment.healthcheck]``, Harbor's readiness command, which datasets use as the task's setup)
is declared and run in the agent's box before the agent, as Harbor runs it (reliquary-sandbox ``customer_harbor``).

No secret reaches a box: a variable whose whole value is a template (``${HF_TOKEN}``) is left unset, or set to its
literal default (``${X:-value}``); its task qualifies only if it works without it (public data). A template inside a
longer value is refused.

A compose environment that is only an egress guard (``_egress_guard``: the one service ``main`` sending hosts to
nowhere) is served with the egress profile ``packages-guarded`` (``packages`` less PyPI and GitHub) when that
profile reaches none of the guarded hosts, else offline.

Refused (``NotServed``, with the reason): a GPU, an environment (or a verifier's) that is another compose file or has a
health check of its own, tests over the declaration's cap.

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
import shlex
import tarfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HARBOR_IMAGE_PREFIX = "registry.reliqua.ai/harbor/"
HARBOR_EGRESS_PROFILE = "packages"
MAX_SCORING_S = 810.0
"""A gateway's verification window for one grading step (reliquary-sandbox ``MAX_GRADING_TIMEOUT_S``). A Harbor
``[verifier].timeout_sec`` above it is cut to it, as reliquary-environments' Terminal-Bench task does: the declared
value bounds the tests' worst case, qualification's reference run measures the real one."""
MAX_TESTS_BYTES = 16 * 1024 * 1024
SOLUTION_ENV_FILE = ".reliquary-solution-env"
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
    """``solution/`` as a base64 gzipped tar (``[solution].env`` added as ``SOLUTION_ENV_FILE``), None without a
    ``solve.sh``."""
    verifier_image: ImageSource | None = None
    """A separate verifier's own image, None when it grades in a fresh copy of the task's."""
    verifier_workdir: str | None = None
    network: dict | None = None
    healthcheck: dict | None = None
    """Harbor's ``[environment.healthcheck]`` with its defaults, run before the agent."""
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


def deterministic_tgz(directory: Path, *, extra: dict[str, bytes] | None = None) -> bytes:
    """``directory`` as a reproducible gzipped tar: sorted, no times, no owners, regular files and dirs only;
    ``extra`` files (name: bytes) first."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, body in sorted((extra or {}).items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(body), 0o644
            tar.addfile(info, io.BytesIO(body))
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


_TEMPLATE = re.compile(r"\A\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}$]*))?\}\Z")


def _literal(values, where: str) -> dict:
    """A table of literal strings. A whole-value template (``${NAME}``, ``${NAME:-default}``) asks for the runner's
    environment, which a box never sees: it is dropped, or replaced by its literal default."""
    values = values or {}
    if not isinstance(values, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in values.items()):
        raise NotServed(f"{where} is a table of strings")
    out = {}
    for key, value in values.items():
        template = _TEMPLATE.match(value)
        if template:
            if template.group(2) is not None:
                out[key] = template.group(2)
            continue
        if "${" in value:
            raise NotServed(f"{where} holds a template inside a value: no secret reaches a box")
        out[key] = value
    return out


_HEALTHCHECK_DEFAULTS = {"interval_sec": 5.0, "timeout_sec": 30.0, "start_period_sec": 0.0,
                         "start_interval_sec": 5.0, "retries": 3}


_SINK = {"0.0.0.0", "127.0.0.1", "::", "::1"}


HARBOR_GUARDED_PROFILE = "packages-guarded"
GUARDED_PROFILE_HOSTS = (
    "archive.ubuntu.com", "security.ubuntu.com", "ports.ubuntu.com", "snapshot.ubuntu.com", "deb.debian.org",
    "security.debian.org", "snapshot.debian.org", "dl-cdn.alpinelinux.org", "registry.npmjs.org", "astral.sh",
    "releases.astral.sh", "static.rust-lang.org", "index.crates.io", "static.crates.io", "proxy.golang.org",
    "sum.golang.org", "repo.anaconda.com", "conda.anaconda.org", "huggingface.co", "*.huggingface.co", "*.hf.co")
"""What the gateway's ``packages-guarded`` profile reaches (reliquary-sandbox ``scripts/egress-host-setup.sh``):
``packages`` less PyPI and GitHub."""


def _reaches(host: str, allowed) -> bool:
    host = host.lower().rstrip(".")
    return any(host == a or (a.startswith("*.") and host.endswith(a[1:])) for a in allowed)


def _egress_guard(compose: Path) -> list[str] | None:
    """The hosts a compose file blocks when it is only an egress guard: the one service ``main`` (the task's own
    image) whose only setting is ``extra_hosts`` sending hosts to nowhere (Repo2RLEnv blackholes the hosts serving
    a repo's published fix); None for any other compose file."""
    import yaml

    try:
        doc = yaml.safe_load(compose.read_text())
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    services = (doc or {}).get("services") if isinstance(doc, dict) else None
    if set(doc or {}) - {"services"} or not isinstance(services, dict) or set(services) != {"main"}:
        return None
    main = services["main"]
    if not isinstance(main, dict) or set(main) != {"extra_hosts"} or not isinstance(main["extra_hosts"], list):
        return None
    # "host:ip" (the ip may itself hold colons: "host:::1")
    if not all(isinstance(e, str) and ":" in e and e.split(":", 1)[1] in _SINK for e in main["extra_hosts"]):
        return None
    return [e.split(":", 1)[0] for e in main["extra_hosts"]]


def _healthcheck(value) -> dict | None:
    """Harbor's ``HealthcheckConfig`` with its defaults, numbers bounded as the gateway checks them."""
    if value is None:
        return None
    if not isinstance(value, dict) or not isinstance(value.get("command"), str) or not value["command"].strip():
        raise NotServed("[environment.healthcheck] needs a command")
    unknown = set(value) - {"command", *_HEALTHCHECK_DEFAULTS}
    if unknown:
        raise NotServed(f"[environment.healthcheck] has unknown fields {sorted(unknown)}")
    check = {"command": value["command"], **{k: value.get(k, d) for k, d in _HEALTHCHECK_DEFAULTS.items()}}
    numbers = [check[k] for k in _HEALTHCHECK_DEFAULTS]
    if not all(isinstance(n, (int, float)) and not isinstance(n, bool) and 0 <= n <= 3600 for n in numbers) \
            or not 0 <= check["retries"] <= 1000 or check["timeout_sec"] < 1:
        raise NotServed("[environment.healthcheck] numbers are out of range")
    check["retries"] = int(check["retries"])
    return check


def _online(mode, where: str) -> bool | None:
    if mode is None:
        return None
    if mode == "no-network":
        return False
    if mode in ("public", "allowlist"):
        return True
    raise NotServed(f"{where}.network_mode {mode!r} is not one Harbor defines")


def _baseline(environment: dict, where: str) -> bool:
    """Harbor's environment baseline: ``network_mode``, else the deprecated ``allow_internet``, else public."""
    online = _online(environment.get("network_mode"), where)
    if online is not None:
        return online
    allow = environment.get("allow_internet")
    return allow if isinstance(allow, bool) else True


def task_network(environment: dict, agent: dict, verifier: dict) -> dict | None:
    """Harbor's network plan (``harbor.trial.network_policy``) on our one egress profile: the environment's
    baseline (``network_mode``, else the deprecated ``allow_internet``), each phase's ``network_mode`` overriding
    it. Grading's baseline is the verifier's own environment when it declares one, else the task's."""
    baseline = _baseline(environment, "[environment]")
    legacy = (agent.get("network") or {}).get("mode")
    agent_online = _online(agent.get("network_mode"), "[agent]")
    if agent_online is None and legacy is not None:
        agent_online = _online(legacy, "[agent].network")
    agent_online = baseline if agent_online is None else agent_online
    own = verifier.get("environment")
    grading = _online(verifier.get("network_mode"), "[verifier]")
    if grading is None:
        grading = _baseline(own, "[verifier.environment]") if isinstance(own, dict) else baseline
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
    own = verifier.get("environment")
    if own is not None and not isinstance(own, dict):
        raise NotServed("[verifier.environment] is a table")
    if own is not None and mode == "shared":
        raise NotServed("a shared verifier cannot have an environment of its own")
    if own and ((own.get("gpus") or 0) not in (0, "0") or own.get("healthcheck")):
        raise NotServed("a verifier environment with a GPU or a health check is not served")
    healthcheck = _healthcheck(environment.get("healthcheck"))
    network = task_network(environment, agent, verifier)
    env_dir = task_dir / "environment"
    composes = [env_dir / n for n in ("docker-compose.yaml", "docker-compose.yml", "compose.yaml") if (env_dir / n).exists()]
    if composes:
        guarded = _egress_guard(composes[0])
        if guarded is None:
            raise NotServed("an environment that is a compose file is not served")
        # The guard's hosts must stay out of reach: the guarded profile when it reaches none of them, else offline.
        if network is not None and not any(_reaches(h, GUARDED_PROFILE_HOSTS) for h in guarded):
            network = {**network, "profile": HARBOR_GUARDED_PROFILE}
        else:
            network = None
    tests_dir = task_dir / "tests"
    if not (tests_dir / "test.sh").is_file():
        raise NotServed("the task has no tests/test.sh")
    verifier_image = None
    if mode == "separate":
        if own and own.get("docker_image"):
            verifier_image = ImageSource(ref=str(own["docker_image"]))
        elif (tests_dir / "Dockerfile").is_file():
            verifier_image = ImageSource(build=str(tests_dir), context_sha256=tree_sha256(tests_dir))
        elif any((tests_dir / name).exists() for name in ("docker-compose.yaml", "docker-compose.yml")):
            raise NotServed("a verifier environment that is a compose file is not served")
    verifier_workdir = (own or {}).get("workdir") if verifier_image else None
    if verifier_workdir is not None and not (isinstance(verifier_workdir, str) and verifier_workdir.startswith("/")):
        raise NotServed("[verifier.environment].workdir is an absolute path")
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
    if not isinstance(artifacts, list):
        raise NotServed("artifacts are a list")
    if any(isinstance(a, dict) and a.get("service") not in (None, "main") for a in artifacts):
        raise NotServed("an artifact of a compose service is not served")
    if any(isinstance(a, dict) and (a.get("destination") or a.get("exclude")) for a in artifacts):
        raise NotServed("an artifact with a destination or exclude patterns is not served")
    artifacts = [a.get("source") if isinstance(a, dict) else a for a in artifacts]
    if not all(isinstance(a, str) and a.startswith("/") for a in artifacts):
        raise NotServed("artifacts are absolute paths")
    collect = [c.get("command") for c in (verifier.get("collect") or []) if isinstance(c, dict)]
    if not all(isinstance(c, str) and c for c in collect):
        raise NotServed("a collect block names no command")
    solution = None
    if (task_dir / "solution" / "solve.sh").is_file():
        solution_env = _literal((config.get("solution") or {}).get("env"), "[solution].env")
        packed = deterministic_tgz(task_dir / "solution", extra={SOLUTION_ENV_FILE: "".join(
            f"export {k}={shlex.quote(v)}\n" for k, v in sorted(solution_env.items())).encode()})
        solution = base64.b64encode(packed).decode() if len(packed) <= MAX_TESTS_BYTES else None
    name = ((config.get("task") or {}).get("name") or task_dir.name)
    return HarborTask(
        key=task_dir.name, name=str(name), instruction=instruction, image=image,
        workdir=environment.get("workdir"),
        resources={"cpu": float(cpus) if cpus else None, "memory": memory / 1024 if memory else None,
                   "gpu": None, "disk": disk / 1024 if disk else None},
        timeout={"setup": None, "agent": float(agent["timeout_sec"]) if agent.get("timeout_sec") else None,
                 "finalize": None,
                 "scoring": min(float(verifier["timeout_sec"]), MAX_SCORING_S) if verifier.get("timeout_sec") else None},
        artifacts=[{"source": a, "exclude": [], "required": False} for a in artifacts],
        env=_literal(environment.get("env"), "[environment].env"),
        verifier_env=_literal(verifier.get("env"), "[verifier].env"),
        collect=collect, tests_tgz=tests,
        solution=solution, network=network,
        verifier_image=verifier_image, verifier_workdir=verifier_workdir, healthcheck=healthcheck,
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


def _ours(image: str) -> str:
    if not image.startswith(HARBOR_IMAGE_PREFIX) or not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", image):
        raise ValueError(f"{image!r} is not one of our mirrored task images")
    return image


def declaration(task: HarborTask, index: int, image: str, verifier_image: str | None = None, *,
                image_workdir: str | None = None, verifier_image_workdir: str | None = None) -> dict:
    """The frozen line the gateway serves, the task's images now ours (pinned by digest). A task that names no
    working directory runs in its image's ``WORKDIR`` (``image_workdir``), as Harbor runs it; likewise its
    verifier's."""
    _ours(image)
    if (task.verifier_image is None) != (verifier_image is None):
        raise ValueError("a task with a verifier image of its own declares it, and only such a task")
    workdir = task.workdir or _absolute(image_workdir)
    verifier_workdir = (task.verifier_workdir or _absolute(verifier_image_workdir)) if verifier_image else None
    turns = [{"role": "user", "content": task.instruction}]
    body = {"format": "harbor", "key": task.key, "index": index, "name": task.name, "messages": turns,
            "prompt_sha256": hashlib.sha256(_canonical(turns)).hexdigest(), "image": image,
            "workdir": workdir, "resources": task.resources, "timeout": task.timeout,
            "artifacts": task.artifacts, "env": task.env, "verifier_env": task.verifier_env,
            "collect": task.collect, "tests_tgz_b64": base64.b64encode(task.tests_tgz).decode(),
            **({"network": task.network} if task.network else {}),
            **({"verifier_mode": "shared"} if task.shared else {}),
            **({"healthcheck": task.healthcheck} if task.healthcheck else {}),
            **({"verifier_image": _ours(verifier_image)} if verifier_image else {}),
            **({"verifier_workdir": verifier_workdir} if verifier_workdir else {})}
    return {**body, "content_sha256": hashlib.sha256(_canonical(body)).hexdigest()}


def _absolute(path: str | None) -> str | None:
    return path if isinstance(path, str) and path.startswith("/") else None


def tasks_body(declarations: list[dict]) -> bytes:
    return b"".join(json.dumps(d, sort_keys=True, separators=(",", ":")).encode() + b"\n" for d in declarations)


def image_name(dataset: str, task: HarborTask, source: ImageSource | None = None) -> str:
    """Our repository for one of a task's images (its own by default): one per published ref, one per build
    context content hash (``env-`` for an environment, ``verifier-`` for a verifier's ``tests/``)."""
    source = source or task.image
    slug = re.sub(r"[^a-z0-9]+", "-", dataset.lower()).strip("-")[:80] or "dataset"
    if source.ref:
        tail = re.sub(r"[^a-z0-9._-]+", "-", source.ref.lower().split("@", 1)[0].replace(":", "-"))[:120]
        return f"{HARBOR_IMAGE_PREFIX}{slug}/{tail}"
    kind = "verifier" if source is task.verifier_image else "env"
    return f"{HARBOR_IMAGE_PREFIX}{slug}/{kind}-{source.context_sha256[:16]}"


__all__ = ["HARBOR_IMAGE_PREFIX", "HarborTask", "ImageSource", "NotServed", "declaration", "deterministic_tgz",
           "image_name", "read_dataset", "read_task", "task_dirs", "tasks_body", "tree_sha256"]
