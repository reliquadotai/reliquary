"""A version's frozen agentic tasks as miners and validators read them, with none of the version's code.

``tasks.jsonl`` (one declaration per line, the version's sha256) is in the subnet bucket; a miner, which has no
bucket access, gets it from its task's controller (``GET /rl/customer-envs/tasks?env=``), checked against the
sha256 the controller sends and the version's own id (an eval job's: from the order control serving it,
``GET /corpus/jobs/{job_id}/customer-tasks``, ``job_tasks_reader``). ``FrozenTaskSource`` gives what an agentic
episode needs before the gateway serves it: the task's prompt, key and image, the tools its format offers and the
harness that plays them. The gateway (reliquary-sandbox ``customer*``) serves each task from the same file.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from reliquary.customer_env import parse_env_id
from reliquary.customer_env.registry import subnet_key

TASKS_HEADER = "X-Tasks-Sha256"
RL_TASKS_PATH = "/rl/customer-envs/tasks"
EVAL_TASKS_PATH = "/customer-tasks"
"""Under an eval job's routes (``/corpus/jobs/{job_id}``): its customer version's frozen tasks."""
EPISODE_PROMPTS_PATH = "/episode-prompts"
"""Under an eval job's routes: a bridged env job's task prompts by source row, rendered by the order control."""
EVAL_CONTROL_URL_ENV = "RELIQUARY_CUSTOMER_EVAL_CONTROL_URL"
"""The order control a miner reads its eval jobs' version tasks from (set by the process that plays them)."""
TOOLS = {"harbor": ("bash", "edit"), "verifiers": ("bash", "edit"), "openenv": ("step",)}
"""A format's tools for a model without a native family."""
HARNESS = {"openenv": ("openenv-step", "1")}
"""The harness a format's episodes are played with by a model without a native family (absent: the bash
compatibility harness, bash-vf-b2e4e81@1)."""
NATIVE = ("native", "1")
FUNCTIONS_TOOLS = ("functions",)
NATIVE_FORMATS = frozenset({"openenv"})
"""Formats a model with a native family plays under ``native@1``, offered the env's own functions. Harbor and
verifiers tasks keep bash and edit under the compatibility harness, except on a native-only family."""
NATIVE_ONLY_FORMATS = frozenset(TOOLS)
"""Formats a native-only family (``native_only``: one the harness renders with its own module, e.g. qwen4) plays
under ``native@1``: every one, since no compatibility harness renders its turns."""
IMAGE_SAMPLE = 8
"""The first tasks whose prompts tell an image env (a screenshot in a prompt), as the env hub reads them."""
NATIVE_SWITCH = "RELIQUARY_NATIVE_HARNESS"
""""1": the fleet (validators, miners, gateways) runs native@1, so an order may pick it; off by default (the legacy
harness choice). The env hub's admin reads the same switch."""


def native_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Whether ``NATIVE_SWITCH`` is on ("1")."""
    import os

    return (os.environ if env is None else env).get(NATIVE_SWITCH, "").strip() == "1"


def _harness_family(model: str | None):
    if not model:
        return None
    from reliquary_harness.families import family_for_model

    return family_for_model(model)


def native_only(family) -> bool:
    """Whether a harness family is rendered by the harness's own module, not a ``renderers`` template: no
    compatibility harness renders its turns."""
    return family is not None and not family.renderer.startswith("renderers:")


def native_family(fmt: str, model: str | None):
    """The model's native family when a ``fmt`` version plays under ``native@1``, else None (``model``: the order's
    base model, never a fine-tuned checkpoint's repo; always None with ``NATIVE_SWITCH`` off)."""
    if fmt not in NATIVE_FORMATS | NATIVE_ONLY_FORMATS or not native_enabled():
        return None
    family = _harness_family(model)
    if fmt in NATIVE_FORMATS or native_only(family):
        return family
    return None


def legacy_refusal(model: str | None) -> str | None:
    """Why ``model`` cannot play a version under a compatibility harness (bash, step), or None: a native-only
    family plays native@1 or nothing, never another family's template."""
    family = _harness_family(model)
    if native_only(family):
        return (f"model_plays_native_only: {model} plays agentic episodes under native@1 only "
                f"({'its tasks must each build an env spec' if native_enabled() else 'the native switch is off'})")
    return None


def native_unbuildable(source) -> str | None:
    """Why the gateway would build no env spec for one of the version's tasks (``reliquary_sandbox.env_spec_build``,
    the gateway's own build; the env hub's rule), or None when every task has one. A ``FrozenTaskSource`` answers
    once (``FrozenTaskSource.native_unbuildable``)."""
    own = getattr(source, "native_unbuildable", None)
    if callable(own):
        return own()
    return _unbuildable(source)


def _unbuildable(source) -> str | None:
    from reliquary_sandbox import env_spec_build

    build_env_spec_explained = env_spec_build.build_env_spec_explained
    lines = getattr(source, "task_lines", None)
    if lines is None:
        return "its tasks' frozen lines are not readable here"
    for i, line in enumerate(lines()):
        built, reason = build_env_spec_explained(line)
        if built is None:
            return f"task {i}: {reason}"
    return None


def episode_tools(fmt: str, model: str | None = None) -> tuple[str, ...]:
    """The tools a ``fmt`` version's episode offers ``model`` (the order's base model)."""
    return FUNCTIONS_TOOLS if native_family(fmt, model) is not None else TOOLS[fmt]


def episode_harness(fmt: str, model: str | None = None, *, images: bool = False) -> tuple[str, str] | None:
    """``(id, version)`` of the harness a ``fmt`` version plays for ``model``; legacy env servers whose prompts
    hold screenshots play the vision variant (``openenv-step-vl``)."""
    if native_family(fmt, model) is not None:
        return NATIVE
    harness = HARNESS.get(fmt)
    if harness is not None and images:
        return (harness[0] + "-vl", harness[1])
    return harness


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def customer_manifest_sha256(*, env_id: str, identity: str, image: str | None, tasks_sha256: str, rows: int) -> str:
    """The manifest digest of a version's episode env, as every side computes it (the order pins it): the
    version, the gateway entry's identity, the version's image (None: each task names its own) and its tasks."""
    return hashlib.sha256(_canonical({"env_id": env_id, "identity": identity, "image": image,
                                      "tasks_sha256": tasks_sha256, "rows": int(rows)})).hexdigest()


class FrozenTasksUnavailable(RuntimeError):
    """The version's frozen tasks cannot be read, or are not the version's."""


def _checked(env_id: str, body: bytes, sha256: str | None = None) -> bytes:
    actual = hashlib.sha256(body).hexdigest()
    if actual != parse_env_id(env_id).sha256 or (sha256 is not None and sha256 != actual):
        raise FrozenTasksUnavailable(f"{env_id}: the tasks served are not the version's")
    return body


def read_tasks(env_id: str, read) -> bytes:
    """The version's ``tasks.jsonl`` from the subnet bucket (``read(key) -> bytes | None``), checked."""
    body = read(subnet_key(parse_env_id(env_id), "tasks.jsonl"))
    if body is None:
        raise FrozenTasksUnavailable(f"{env_id}: its frozen tasks are not in the subnet bucket")
    return _checked(env_id, body)


def tasks_from_controller(base_url: str, env_id: str, *, get=None, path: str = RL_TASKS_PATH) -> bytes:
    """A miner's copy, from its task's controller, checked against the version's id and the served digest."""
    if get is None:
        import httpx

        def get(url, params):
            return httpx.get(url, params=params, timeout=300.0)

    response = get(f"{base_url.rstrip('/')}{path}", {"env": env_id})
    if response.status_code != 200:
        raise FrozenTasksUnavailable(f"{env_id}: the controller serves no tasks ({response.status_code})")
    return _checked(env_id, response.content, response.headers.get(TASKS_HEADER))


class FrozenTaskSource:
    """One version's frozen agentic tasks, by position."""

    def __init__(self, env_id: str, tasks_body: bytes, *, identity: str | None = None,
                 image: str | None = None) -> None:
        _checked(env_id, tasks_body)
        self.identity, self.image = identity, image
        env = parse_env_id(env_id)
        self.env_id = env_id
        self.split = f"{env.account}/{env.name}@{env.sha256}"
        self.tasks_sha256 = env.sha256
        self._tasks = [json.loads(line) for line in tasks_body.splitlines() if line.strip()]
        formats = {t.get("format") or "verifiers" for t in self._tasks}
        if len(formats) != 1 or not self._tasks:
            raise FrozenTasksUnavailable(f"{env_id}: a version holds tasks of one format")
        self.format = formats.pop()
        if self.format not in TOOLS:
            raise FrozenTasksUnavailable(f"{env_id}: format {self.format!r} has no agentic episode")

    def __len__(self) -> int:
        return len(self._tasks)

    def _declared(self, index: int) -> dict[str, Any]:
        index = int(index)
        if not 0 <= index < len(self._tasks):
            raise IndexError(f"{self.env_id} has no task {index}")
        return self._tasks[index]

    def native_unbuildable(self) -> str | None:
        """``native_unbuildable`` of its tasks, built once (the admin builds it off its event loop, at the read)."""
        if not hasattr(self, "_unbuildable"):
            self._unbuildable = _unbuildable(self)
        return self._unbuildable

    def task_lines(self) -> list[dict[str, Any]]:
        """Its frozen task lines, in order (copies: the gateway builds each one's env spec from its line)."""
        return json.loads(json.dumps(self._tasks))

    def prompt(self, index: int) -> str:
        turns = self._declared(index).get("messages")
        if (not isinstance(turns, list) or len(turns) != 1 or turns[0].get("role") != "user"
                or not isinstance(turns[0].get("content"), str)):
            raise FrozenTasksUnavailable(f"{self.env_id}: task {index}'s prompt is not one user turn")
        return turns[0]["content"]

    def instance_id(self, index: int) -> str:
        return str(self._declared(index)["key"])

    def task_image(self, index: int) -> str | None:
        """The task's image, or the version's when its tasks name none (a verifiers package version)."""
        return self._declared(index).get("image") or self.image

    def installed_identity(self) -> str | None:
        return self.identity

    def manifest_sha256(self) -> str:
        if self.identity is None:
            raise FrozenTasksUnavailable(f"{self.env_id}: a manifest needs the gateway entry's identity")
        return customer_manifest_sha256(env_id=self.env_id, identity=self.identity, image=self.image,
                                        tasks_sha256=self.tasks_sha256, rows=len(self))

    def shows_images(self) -> bool:
        """Whether its first tasks' prompts hold a screenshot."""
        return any("data:image/" in self.prompt(i) for i in range(min(len(self), IMAGE_SAMPLE)))

    @property
    def tools(self) -> tuple[str, ...]:
        """Its format's tools for a model without a native family (``tools_for``)."""
        return TOOLS[self.format]

    def tools_for(self, model: str | None) -> tuple[str, ...]:
        """The tools an episode offers when ``model`` (the order's base model) plays it."""
        return episode_tools(self.format, model)

    def harness(self, model: str | None = None) -> tuple[str, str] | None:
        """The harness that plays the version for ``model``: ``native@1`` in its family, else the format's."""
        if native_family(self.format, model) is not None:
            return NATIVE
        return episode_harness(self.format, images=self.format in HARNESS and self.shows_images())


def job_tasks_reader(job_id: str, *, base_url: str | None = None, get=None):
    """``read(env_id) -> bytes``: a miner's copy of an eval job's version tasks, from the order control serving the
    job (``base_url``; default ``RELIQUARY_CUSTOMER_EVAL_CONTROL_URL``), checked; None without one."""
    import os
    from urllib.parse import quote

    base_url = base_url if base_url is not None else os.environ.get(EVAL_CONTROL_URL_ENV, "")
    if not base_url:
        return None
    job_url = f"{base_url.rstrip('/')}/corpus/jobs/{quote(str(job_id), safe='')}"

    def read(env_id: str) -> bytes:
        return tasks_from_controller(job_url, env_id, get=get, path=EVAL_TASKS_PATH)

    return read


def job_prompts_reader(job_id: str, *, base_url: str | None = None, get=None):
    """``read() -> {(split, index): (prompt, instance_id)}``: a bridged eval job's task prompts from the order control
    serving it (``base_url``; default ``RELIQUARY_CUSTOMER_EVAL_CONTROL_URL``), so a miner needs no copy of the env
    package; None without a control. FrozenTasksUnavailable when the control serves none."""
    import os
    from urllib.parse import quote

    base_url = base_url if base_url is not None else os.environ.get(EVAL_CONTROL_URL_ENV, "")
    if not base_url:
        return None
    url = f"{base_url.rstrip('/')}/corpus/jobs/{quote(str(job_id), safe='')}{EPISODE_PROMPTS_PATH}"
    if get is None:
        import httpx

        def get(url, params):
            return httpx.get(url, params=params, timeout=300.0)

    def read() -> dict[tuple[str, int], tuple[str, str]]:
        response = get(url, {})
        if response.status_code != 200:
            raise FrozenTasksUnavailable(f"{job_id}: the order control serves no task prompts ({response.status_code})")
        body = response.content
        served = response.headers.get(TASKS_HEADER)
        if served is not None and served != hashlib.sha256(body).hexdigest():
            raise FrozenTasksUnavailable(f"{job_id}: the task prompts are not the ones the control hashed")
        out = {}
        for line in body.splitlines():
            if line.strip():
                row = json.loads(line)
                out[(str(row["split"]), int(row["index"]))] = (str(row["prompt"]), str(row["instance_id"]))
        return out

    return read


def tasks_body_and_sha(env_id: str, read) -> tuple[bytes, str]:
    body = read_tasks(env_id, read)
    return body, hashlib.sha256(body).hexdigest()


__all__ = ["EPISODE_PROMPTS_PATH", "EVAL_CONTROL_URL_ENV", "EVAL_TASKS_PATH", "HARNESS", "NATIVE_FORMATS",
           "NATIVE_ONLY_FORMATS", "RL_TASKS_PATH", "TASKS_HEADER", "TOOLS", "legacy_refusal", "native_family",
           "native_only",
           "FrozenTaskSource", "FrozenTasksUnavailable", "customer_manifest_sha256", "job_prompts_reader",
           "job_tasks_reader", "read_tasks",
           "tasks_body_and_sha", "tasks_from_controller"]
