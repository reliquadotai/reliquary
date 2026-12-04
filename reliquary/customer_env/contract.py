"""The envelope of an environment version: what evals, RL, generation and the gateways know about it.

Whatever its source format (Harbor, verifiers, OpenEnv, our own), a version is an envelope: its frozen tasks
(``tasks.jsonl``, pinned by sha256), its images (pinned by digest, in our registry), what it needs to run (machine
tier, network, GPU, duration), its licence and source, and whether a reference solution was verified. An adapter
per format writes it; nothing downstream reads the source format.

An env that runs as a server speaks the OpenEnv protocol (openenv-core 0.3): ``reset``, ``step`` and ``close`` over
the server's ``/ws`` session. Its HTTP ``/reset`` and ``/step`` build and close a new env on every call, so they
cannot hold an episode; a gateway always plays through ``/ws``. Its ``/schema`` gives the action and observation
JSON schemas the envelope pins.

The versions registered before the envelope (``reliquary/customer-env/v1`` records: 28 Harbor catalog versions)
are read as they are by ``from_record``: their record and tasks never change.

A ``native`` version (the env hub's reference to a subnet env or sealed set) holds references, not tasks: its images
are pinned by what it references, an image lock (``image_locks``, the sha256 of a package's lock) or the package
identity its tasks hash.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import re
import tarfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from reliquary.customer_env import USES, parse_env_id

ENVELOPE_VERSION = "reliquary/env-envelope/v1"
RECORD_CONTRACT = "reliquary/customer-env/v1"

FORMATS = ("harbor", "verifiers", "openenv", "native")
# The machine an episode needs, in the order the gateways offer them.
TIERS = ("none", "terminal", "env-server", "compose", "browser", "desktop", "gpu")
INTERACTIONS = ("single-turn", "terminal", "tools", "browser", "desktop")
GRADERS = ("tests", "python", "server", "llm-judge", "visual-judge")
# Egress profiles the gateways serve (reliquary-sandbox-client TaskNetwork.profile); none is offline.
NETWORK_PROFILES = ("packages", "packages-guarded")
IMAGE_PREFIXES = ("registry.reliqua.ai/harbor/", "registry.reliqua.ai/customer-envs/", "registry.reliqua.ai/envs/")
LICENSE_UNKNOWN = "unknown"

# Hosts of LLM APIs a grader may call: a version graded through one needs that API (a key, its egress, its cost).
LLM_API_HOSTS = ("api.openai.com", "api.anthropic.com", "router.huggingface.co", "api-inference.huggingface.co",
                 "openrouter.ai", "generativelanguage.googleapis.com", "api.together.xyz", "api.fireworks.ai",
                 "api.mistral.ai", "api.groq.com", "api.deepseek.com")
_JUDGE_NAME = re.compile(r"(?:^|_)(?:JUDGE|GRADER_MODEL|EVAL_MODEL)(?:_|$)")
_URL_HOST = re.compile(r"https?://([a-z0-9.-]+)", re.I)
_MAX_SCANNED_BYTES = 4 * 1024 * 1024
_DIGEST = re.compile(r"\A[a-z0-9][a-z0-9./:_-]{0,254}@sha256:[0-9a-f]{64}\Z")
_SHA256 = re.compile(r"\A[0-9a-f]{64}\Z")


class EnvelopeInvalid(ValueError):
    """The envelope breaks the contract; the reason is the message."""


@dataclass(frozen=True)
class Requirements:
    """The most any of the version's tasks needs: the gateway that plays it must offer all of it."""

    tier: str
    network: tuple[str, ...] = ()
    """The egress profiles a task uses (empty: every task is offline)."""
    agent_online: bool = False
    """A task's agent box is online (else only its grading box is)."""
    cpus: float | None = None
    memory_gb: float | None = None
    gpus: int = 0
    max_duration_s: float | None = None
    """The longest episode: agent time plus grading time."""
    services: int = 0
    """Sidecar containers next to the agent's box (compose)."""
    external_apis: tuple[str, ...] = ()
    """Hosts of external APIs the grader calls (an LLM judge): a key and its egress, billed per use."""


@dataclass(frozen=True)
class OpenEnvProtocol:
    """How a gateway plays an env server: openenv-core's ``/ws`` session, the schemas its ``/schema`` gave."""

    image: str
    port: int = 8000
    path: str = "/ws"
    spec_version: int = 1
    action_schema: Mapping[str, Any] = field(default_factory=dict)
    observation_schema: Mapping[str, Any] = field(default_factory=dict)
    messages: tuple[str, ...] = ("reset", "step", "state", "close")


@dataclass(frozen=True)
class Envelope:
    env_id: str
    format: str
    tasks_sha256: str
    task_count: int
    images: tuple[str, ...]
    requirements: Requirements
    interaction: str
    grader: str
    license: str
    source: Mapping[str, Any] | None
    verified: bool
    uses: tuple[str, ...]
    excluded: int = 0
    protocol: OpenEnvProtocol | None = None
    version: str = ENVELOPE_VERSION
    image_locks: tuple[str, ...] = ()
    """A native version's image locks (sha256), in place of image digests."""

    def to_json(self) -> dict:
        out = asdict(self)
        if not out["image_locks"]:
            out.pop("image_locks")  # an envelope without locks keeps the sha256 it had before them
        return out

    def sha256(self) -> str:
        return hashlib.sha256(canonical(self.to_json())).hexdigest()


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def validate(envelope: Envelope) -> Envelope:
    """The envelope, or EnvelopeInvalid naming the first rule it breaks."""
    def need(ok: bool, why: str) -> None:
        if not ok:
            raise EnvelopeInvalid(f"{envelope.env_id}: {why}")

    try:
        env = parse_env_id(envelope.env_id)
    except ValueError as exc:
        raise EnvelopeInvalid(str(exc)) from None
    need(envelope.version == ENVELOPE_VERSION, f"envelope version {envelope.version!r}")
    need(envelope.format in FORMATS, f"format {envelope.format!r} is not one of {FORMATS}")
    need(bool(_SHA256.fullmatch(envelope.tasks_sha256)) and envelope.tasks_sha256 == env.sha256,
         "the version's id names its tasks' sha256")
    need(envelope.task_count > 0, "a version holds at least one task")
    need(0 <= envelope.excluded, "excluded tasks are counted")
    need(all(_DIGEST.fullmatch(i) and i.startswith(IMAGE_PREFIXES) for i in envelope.images),
         "every image is in our registry, pinned by digest")
    req = envelope.requirements
    need(req.tier in TIERS, f"tier {req.tier!r} is not one of {TIERS}")
    need(req.tier == "none" or bool(envelope.images) or envelope.format == "native",
         "a version that needs a machine names its images")
    need(not envelope.image_locks or envelope.format == "native", "only a native version pins image locks")
    need(all(_SHA256.fullmatch(lock) for lock in envelope.image_locks), "an image lock is a sha256")
    need(all(p in NETWORK_PROFILES for p in req.network), f"network profiles are among {NETWORK_PROFILES}")
    need(not req.agent_online or bool(req.network), "an online agent box names its egress profile")
    need((req.gpus > 0) == (req.tier == "gpu"), "a GPU tier, and only it, asks for GPUs")
    need((req.services > 0) <= (req.tier in ("compose", "browser", "desktop", "gpu")),
         "sidecars need the compose tier or above")
    need(envelope.interaction in INTERACTIONS, f"interaction {envelope.interaction!r}")
    need(envelope.grader in GRADERS, f"grader {envelope.grader!r}")
    need(bool(envelope.license), "a licence is declared (or 'unknown')")
    need(all(u in USES for u in envelope.uses), f"uses are among {USES}")
    need(("eval" in envelope.uses) <= envelope.verified, "only a verified version is sold for evals")
    need((envelope.protocol is not None) == (envelope.format == "openenv" or req.tier == "env-server"),
         "an env server, and only it, carries its OpenEnv protocol")
    if envelope.protocol is not None:
        need(envelope.protocol.image in envelope.images, "the env server's image is one of the version's")
        need(envelope.protocol.path == "/ws", "an episode is a /ws session (HTTP reset/step hold no state)")
    return envelope


def _hosts(text: str) -> set[str]:
    return {h.lower() for h in _URL_HOST.findall(text) if h.lower() in LLM_API_HOSTS} | {
        h for h in LLM_API_HOSTS if h in text}


def _tests_text(task: dict) -> str:
    """The text of a Harbor task's tests (its ``tests_tgz_b64``), bounded; empty when unreadable."""
    try:
        raw = base64.b64decode(task.get("tests_tgz_b64") or "", validate=True)
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            parts, left = [], _MAX_SCANNED_BYTES
            for member in tar.getmembers():
                if member.isfile() and left > 0:
                    data = tar.extractfile(member).read(left)
                    left -= len(data)
                    parts.append(data.decode("utf-8", "replace"))
            return "\n".join(parts)
    except (binascii.Error, tarfile.TarError, OSError, ValueError):
        return ""


def judge_apis(task: dict) -> tuple[bool, set[str]]:
    """Whether a Harbor task is graded by an LLM judge, and the API hosts its grading names: a judge setting in its
    environment (``GA_JUDGE_URL``, ``JUDGE_MODEL``...) or an LLM API host its tests or environment call."""
    env = {**(task.get("env") or {}), **(task.get("verifier_env") or {})}
    named = any(_JUDGE_NAME.search(str(k).upper()) for k in env)
    hosts = _hosts(" ".join(str(v) for v in env.values())) | _hosts(_tests_text(task))
    return named or bool(hosts), hosts


def _max(values: Iterable[float | None]) -> float | None:
    known = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return max(known) if known else None


def harbor_grader(tasks: list[dict]) -> str:
    """``llm-judge`` when any task is graded by an LLM judge, else ``tests``."""
    return "llm-judge" if any(judge_apis(t)[0] for t in tasks) else "tests"


def harbor_requirements(tasks: list[dict]) -> Requirements:
    """What a version of Harbor declarations (``tasks.jsonl``) needs, from its tasks' own fields."""
    resources = [t.get("resources") or {} for t in tasks]
    networks = [t.get("network") for t in tasks if t.get("network")]
    durations = [((t.get("timeout") or {}).get("agent") or 0) + ((t.get("timeout") or {}).get("scoring") or 0)
                 for t in tasks]
    gpus = int(_max(r.get("gpu") for r in resources) or 0)
    return Requirements(
        tier="gpu" if gpus else "terminal",
        network=tuple(sorted({n["profile"] for n in networks})),
        agent_online=any(n.get("agent") for n in networks),
        cpus=_max(r.get("cpu") for r in resources), memory_gb=_max(r.get("memory") for r in resources),
        gpus=gpus, max_duration_s=_max(durations) or None,
        external_apis=tuple(sorted(set().union(*(judge_apis(t)[1] for t in tasks)))))


def openenv_requirements(tasks: list[dict]) -> Requirements:
    """What a version of OpenEnv declarations needs: an env server per episode, with its tasks' declared limits."""
    limits = [t.get("limits") or {} for t in tasks]
    memory = _max(m.get("memory_bytes") for m in limits)
    return Requirements(tier="env-server", cpus=_max(m.get("cpus") for m in limits),
                        memory_gb=memory / 1024**3 if memory else None,
                        max_duration_s=_max(m.get("wall_s") for m in limits))


def _images(tasks: list[dict], record: Mapping[str, Any]) -> tuple[str, ...]:
    images = {t[k] for t in tasks for k in ("image", "verifier_image") if t.get(k)}
    if record.get("image_digest"):
        images.add(record["image_digest"])
    return tuple(sorted(images))


def _native(record: Mapping[str, Any], lines: list[dict]) -> tuple[Requirements, str, tuple[str, ...]]:
    """A native version's requirements, interaction and image locks, from its reference lines: a signed-sandbox
    episode needs a terminal box, a replayed suite or a single-turn set none."""
    sandboxed = any(line.get("kind") == "episode" or (line.get("source_policy") or {}).get("execution")
                    == "signed_sandbox" for line in lines)
    locks = tuple(sorted({line["image_lock_sha256"] for line in lines if line.get("image_lock_sha256")}))
    if sandboxed:
        return Requirements(tier="terminal"), "terminal", locks
    return Requirements(tier="none"), "tools" if record.get("kind") == "agentic" else "single-turn", locks


def from_record(record: Mapping[str, Any], tasks_body: bytes) -> Envelope:
    """The envelope of a version registered by its record (``registry.Record.view()``, as ``record.json`` in the
    subnet bucket) and its frozen ``tasks.jsonl``: how the versions registered before the envelope are read.
    EnvelopeInvalid when the tasks are not the qualified ones."""
    env_id = record.get("env_id", "")
    prompt_set = record.get("prompt_set") or {}
    tasks_sha256 = hashlib.sha256(tasks_body).hexdigest()
    if record.get("status") != "qualified":
        raise EnvelopeInvalid(f"{env_id}: not a qualified version")
    if tasks_sha256 != prompt_set.get("sha256"):
        raise EnvelopeInvalid(f"{env_id}: {prompt_set.get('file', 'its tasks')} is not the qualified one")
    tasks = [json.loads(line) for line in tasks_body.splitlines() if line.strip()]
    agentic = record.get("kind") == "agentic"
    harbor = record.get("format") == "harbor"
    openenv = record.get("format") == "openenv"
    native = record.get("format") == "native"
    protocol, locks, interaction = None, (), None
    if native:
        (requirements, interaction, locks), grader = _native(record, tasks), "python"
    elif openenv:
        requirements, grader = openenv_requirements(tasks), "server"
        first = tasks[0] if tasks else {}
        protocol = OpenEnvProtocol(image=str(first.get("image", "")), port=int(first.get("port") or 8000),
                                   action_schema=first.get("action_schema") or {})
    elif harbor:
        requirements, grader = harbor_requirements(tasks), harbor_grader(tasks)
    elif agentic:
        requirements, grader = Requirements(tier="terminal"), "python"
    else:
        requirements, grader = Requirements(tier="none"), "python"
    excluded = prompt_set.get("excluded")
    return validate(Envelope(
        env_id=env_id, format="native" if native else "openenv" if openenv else "harbor" if harbor else "verifiers",
        tasks_sha256=tasks_sha256,
        task_count=len(tasks), images=_images(tasks, record),
        requirements=requirements,
        interaction=interaction or ("tools" if openenv else "terminal" if agentic else "single-turn"), grader=grader,
        license=record.get("license") or LICENSE_UNKNOWN, source=record.get("source"),
        verified=bool(prompt_set.get("verified", "eval" in (record.get("uses") or ()))),
        uses=tuple(record.get("uses") or ()),
        excluded=len(excluded) if isinstance(excluded, (list, dict)) else int(excluded or 0), protocol=protocol,
        image_locks=locks))


__all__ = ["ENVELOPE_VERSION", "FORMATS", "GRADERS", "IMAGE_PREFIXES", "INTERACTIONS", "LLM_API_HOSTS", "NETWORK_PROFILES",
           "RECORD_CONTRACT", "TIERS", "Envelope", "EnvelopeInvalid", "OpenEnvProtocol", "Requirements",
           "canonical", "from_record", "harbor_grader", "harbor_requirements", "judge_apis", "openenv_requirements",
           "validate"]
