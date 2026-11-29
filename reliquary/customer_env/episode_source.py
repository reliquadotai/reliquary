"""A qualified agentic customer version as the task source of signed episodes (docs/design/2026-11-29-agentic-
customer-envs.md), read from its frozen files: nothing here imports the customer's package.

``CustomerEpisodeSource`` answers what ``bridged_episode.BridgedEpisodeSource`` answers (``__len__``, ``prompt``,
``instance_id``, ``resolve``, ``task_image``, ``prepare_timeout_s``, ``identity``, ``manifest_sha256``) from the
version's ``tasks.jsonl``, checked against its qualified ``record.json``. A task's index is its position in
``tasks.jsonl``, as on the gateway (``reliquary_sandbox_verifiers.customer``), which serves every version as the
env ``CUSTOMER_GATEWAY_ENV`` at the split ``<account>/<name>@<sha256>``.

Only ``resolve`` (image, limits, prepare timeout of a session token) needs ``reliquary-sandbox[verifiers]``: it
builds the task with the gateway's own ``task_from_declaration``. A miner needs ``prompt``, ``instance_id`` and
``len`` only.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from reliquary.customer_env import parse_env_id
from reliquary.customer_env.registry import subnet_key
from reliquary.sandbox.tasks import ResolvedTask, SweTaskResolver

CUSTOMER_GATEWAY_ENV = "customer"
CUSTOMER_IMAGE_PREFIX = "registry.reliqua.ai/customer-envs/"
HARBOR_IMAGE_PREFIX = "registry.reliqua.ai/harbor/"
GATEWAY_ENTRY = "reliquary_sandbox_verifiers.customer:sandbox_task"


def gateway_split(env_id: str) -> str:
    env = parse_env_id(env_id)
    return f"{env.account}/{env.name}@{env.sha256}"


def gateway_env_package() -> str:
    """The ``env_package`` a gateway serving customer versions writes into record 0 (its entry's distribution,
    computed by reliquary-sandbox's own registry over the installed files), or ``RELIQUARY_CUSTOMER_ENV_PACKAGE``
    where reliquary-sandbox is not installed (the admin host: it pins the gateways' value)."""
    import os

    pinned = os.environ.get("RELIQUARY_CUSTOMER_ENV_PACKAGE")
    if pinned:
        return pinned
    from reliquary_sandbox_service.episodes.registry import env_package_of

    return env_package_of(GATEWAY_ENTRY)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


class CustomerEpisodeSource:
    """``EpisodeTaskSource`` of one qualified agentic customer version. Thread-safe."""

    def __init__(self, env_id: str, record: dict, tasks_body: bytes, *, env_package: str,
                 cache_size: int = 8192) -> None:
        env = parse_env_id(env_id)
        if record.get("env_id") != env_id or record.get("status") != "qualified" or record.get("kind") != "agentic":
            raise ValueError(f"{env_id} is not a qualified agentic customer version")
        tasks_sha256 = hashlib.sha256(tasks_body).hexdigest()
        if tasks_sha256 != (record.get("prompt_set") or {}).get("sha256"):
            raise ValueError(f"{env_id}: tasks.jsonl is not the qualified one")
        self._tasks = [json.loads(line) for line in tasks_body.splitlines() if line.strip()]
        self.harbor = record.get("format") == "harbor"
        if self.harbor:  # each task names its own image (customer_env.harbor)
            image = None
            if not all(str(t.get("image", "")).startswith(HARBOR_IMAGE_PREFIX) and "@sha256:" in t["image"]
                       for t in self._tasks):
                raise ValueError(f"{env_id}: a task's image is not one of our mirrored task images")
        else:
            image = record.get("image_digest")
            if not isinstance(image, str) or not image.startswith(CUSTOMER_IMAGE_PREFIX) or "@sha256:" not in image:
                raise ValueError(f"{env_id}: its image is not one of our customer images")
        self.env_id, self.split = env_id, f"{env.account}/{env.name}@{env.sha256}"
        self.environment = CUSTOMER_GATEWAY_ENV
        self.image, self.tasks_sha256 = image, tasks_sha256
        self.identity = env_package
        self.options_sha256 = None
        self.lock_sha256 = None
        self.lock_images = frozenset(t["image"] for t in self._tasks) if self.harbor else frozenset({image})
        self.module_name = None
        self._resolver = SweTaskResolver(self.split, self._sandbox_task, cache_size=cache_size)

    def __len__(self) -> int:
        return len(self._tasks)

    def _declared(self, index: int) -> dict:
        index = int(index)
        if not 0 <= index < len(self._tasks):
            raise IndexError(f"{self.env_id} has no task {index}")
        return self._tasks[index]

    def prompt(self, index: int) -> str:
        turns = self._declared(index).get("messages")
        if (not isinstance(turns, list) or len(turns) != 1 or turns[0].get("role") != "user"
                or not isinstance(turns[0].get("content"), str)):
            raise TypeError(f"{self.env_id}: task {index}'s prompt is not one user turn")
        return turns[0]["content"]

    def instance_id(self, index: int) -> str:
        return str(self._declared(index)["key"])

    def _sandbox_task(self, split: str, index: int):
        if split != self.split:
            raise ValueError(f"{self.env_id} is served at {self.split}, not {split}")
        if self.harbor:
            from reliquary_sandbox_verifiers.customer_harbor import task_from_harbor

            return task_from_harbor(self._declared(index))
        from reliquary_sandbox_verifiers.customer import task_from_declaration

        return task_from_declaration(self._declared(index), image=self.image)

    async def resolve(self, index: int) -> ResolvedTask:
        return await self._resolver.resolve(int(index))

    def task_image(self, index: int) -> str:
        declared = self._declared(index)
        return declared["image"] if self.harbor else self.image

    def prepare_timeout_s(self, index: int) -> float | None:
        return self._resolver._cached(int(index)).prepare_timeout_s

    def installed_identity(self) -> str:
        return self.identity

    def manifest_sha256(self) -> str:
        return hashlib.sha256(_canonical({"env_id": self.env_id, "identity": self.identity, "image": self.image,
                                          "tasks_sha256": self.tasks_sha256, "rows": len(self)})).hexdigest()


def _bucket_get(key: str) -> bytes | None:
    from reliquary.customer_env.rl import _bucket_get as get

    return get(key)


_SOURCES: dict[tuple[str, str], CustomerEpisodeSource] = {}


def open_source(env_id: str, *, env_package: str | None = None, read=_bucket_get) -> CustomerEpisodeSource:
    """The version's source from the subnet bucket (one per version and identity, per process)."""
    identity = env_package or gateway_env_package()
    key = (env_id, identity)
    if key in _SOURCES:
        return _SOURCES[key]
    env = parse_env_id(env_id)
    record_body, tasks_body = read(subnet_key(env, "record.json")), read(subnet_key(env, "tasks.jsonl"))
    if record_body is None or tasks_body is None:
        raise ValueError(f"{env_id}: its frozen tasks are not in the subnet bucket")
    source = CustomerEpisodeSource(env_id, json.loads(record_body), tasks_body, env_package=identity)
    _SOURCES[key] = source
    return source


__all__ = ["CUSTOMER_GATEWAY_ENV", "CustomerEpisodeSource", "GATEWAY_ENTRY", "gateway_env_package",
           "gateway_split", "open_source"]
