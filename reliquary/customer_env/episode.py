"""The in-box runner of an agentic customer env (docs/design/2026-11-29-agentic-customer-envs.md).

The gateway serves a customer version by running, in the task's own box of the version's image:

    python -I -m reliquary.customer_env.episode <setup|finalize|grading_setup|score> <task key>
    python -I -m reliquary.customer_env.episode tool <task key> <tool name> <base64 canonical JSON arguments>

It loads the taskset of the image's manifest, runs that hook of the task on a local runtime of this box and writes
one JSON line on its protocol descriptor (the original stdout; fd 1 then points at stderr, so nothing the customer's
code or the agent's prints reads as the result):

* ``{"ok": true, "result": "done"}``: setup, grading_setup or finalize returned;
* ``{"ok": true, "result": "scored", "rewards": {...}, "metrics": {...}, "reward": x}``: ``Task.score`` ran;
* ``{"ok": true, "result": "tool", "output": "..."}``: a tool of the task (a method marked ``@vf.tool``) answered;
* ``{"ok": false, "kind": "raised" | "load_failed" | "unknown_task" | "unknown_tool" | "bad_arguments" | "usage",
  "detail": "..."}``.

Grading files (docs 2026-12-28-customer-grading-files-and-tools.md, in reliquary-envhub): the package's files kept out of
its image sit in ``RELIQUARY_GRADING_DIR`` when the gateway staged them: in the grading box for every hook, in the
agent's box for the tools only (they run as the grader uid; the agent, ``setup`` and ``finalize`` cannot read them).
A tool reads what the agent wrote with ``read_agent_file``.

The gateway classifies the outcome as for a bridged task (``reliquary_sandbox_verifiers.bridge``): no line, or
``load_failed``, is ours before the agent's state is applied, graded 0 after.

``declaration(task, index)`` is what qualification freezes for the gateway and the validator (the worker's
``declare`` op, on the reward host): the task's prompt and the raw ``TaskData`` fields its sandbox needs.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import IO, Any

MANIFEST_PATH = "/opt/reliquary/manifest.json"
HOOKS = ("setup", "grading_setup", "finalize", "score")
MAX_DETAIL_CHARS = 2000
GRADING_DIR_ENV = "RELIQUARY_GRADING_DIR"
MAX_TOOLS = 32
MAX_TOOL_OUTPUT_CHARS = 1_000_000
RESERVED_TOOL_NAMES = frozenset({"bash", "edit", "step"})
_TOOL_NAME = __import__("re").compile(r"\A[A-Za-z_][A-Za-z0-9_.-]{0,63}\Z")
_PARAMETER_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}
_CONTEXT_PARAMETERS = frozenset({"self", "runtime", "trace"})


class NotServed(ValueError):
    """The task cannot run as an agentic customer episode; the message says why."""


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def messages(task) -> list[dict]:
    """The task's prompt as the one user turn an episode starts with (the agent's harness adds its own system
    part), or NotServed."""
    data = task.data
    if getattr(data, "system_prompt", None) is not None:
        raise NotServed("an agentic task's prompt is one user turn: it has a system prompt")
    prompt = data.prompt
    if isinstance(prompt, list) and len(prompt) == 1:
        message = prompt[0]
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
        prompt = (message.get("content") if isinstance(message, dict) else getattr(message, "content", None)) \
            if role == "user" else None
    elif prompt is None:
        raise NotServed("it has no prompt")
    if not _text(prompt):
        raise NotServed("an agentic task's prompt is one user turn of text")
    return [{"role": "user", "content": prompt}]


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def declaration(task, index: int) -> dict:
    """What the gateway and the validator read of one task, or NotServed. ``content_sha256`` (the gateway's task
    fingerprint) is the sha256 of the rest of it, so it changes with anything the task's sandbox depends on."""
    data = task.data
    if list(getattr(task.config, "judges", None) or ()):
        raise NotServed("LLM judges are not served")
    if not task.hooks("reward"):
        raise NotServed("the task has no @vf.reward")
    resources = data.resources.model_dump(mode="json")
    if resources.get("gpu"):
        raise NotServed("GPU tasks are not served")
    if data.image:
        raise NotServed(f"the task names its own image {data.image!r}: the tasks of a version run in its image")
    env = task.runtime_env()
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
        raise NotServed("its runtime env is not a mapping of strings")
    turns = messages(task)
    tools = declared_tools(task)
    body = {
        "key": str(task.key), "index": int(index), "name": data.name, "messages": turns,
        "prompt_sha256": hashlib.sha256(_canonical(turns)).hexdigest(),
        "workdir": data.workdir, "resources": resources, "timeout": data.timeout.model_dump(mode="json"),
        "artifacts": [a.model_dump(mode="json") for a in data.artifacts], "runtime_env": env,
        "task_hash": str(task.hash),
        # Only when the task has tools: a declaration without keeps its content_sha256.
        **({"tools": tools} if tools else {}),
    }
    return {**body, "content_sha256": hashlib.sha256(_canonical(body)).hexdigest()}


def _tool_methods(task) -> dict[str, Any]:
    """The task's methods marked ``@vf.tool`` (verifiers' marker: ``tool`` and ``tool_name`` attributes), by tool name.
    Read from the class, as verifiers' ``discover_decorated`` does, so no property of the task runs."""
    names = {name for klass in type(task).__mro__ for name, fn in vars(klass).items()
             if callable(fn) and getattr(fn, "tool", False) is True}
    found: dict[str, Any] = {}
    for name in sorted(names):
        method = getattr(task, name)
        if getattr(method, "tool", False) is not True:
            continue  # an undecorated override
        tool = getattr(method, "tool_name", None) or name
        if tool in found:
            raise NotServed(f"two tools are named {tool!r}")
        found[tool] = method
    return found


def _parameter_schema(annotation: Any, where: str) -> dict:
    import typing

    if annotation in _PARAMETER_TYPES:
        return {"type": _PARAMETER_TYPES[annotation]}
    if typing.get_origin(annotation) is list:
        (item,) = typing.get_args(annotation) or (None,)
        if item in _PARAMETER_TYPES:
            return {"type": "array", "items": {"type": _PARAMETER_TYPES[item]}}
    raise NotServed(f"{where}: a tool parameter is str, int, float, bool or a list of those")


def _signature(method) -> tuple[dict, list[str]]:
    """(properties, required) of a tool's arguments: every parameter but ``self``, ``runtime`` and ``trace``."""
    import inspect
    import typing

    hints = typing.get_type_hints(method)
    properties, required = {}, []
    for name, parameter in inspect.signature(method).parameters.items():
        if name in _CONTEXT_PARAMETERS:
            continue
        if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
            raise NotServed(f"tool {method.__name__}: *args and **kwargs are not served")
        if name not in hints:
            raise NotServed(f"tool {method.__name__}: parameter {name!r} has no annotation")
        properties[name] = _parameter_schema(hints[name], f"tool {method.__name__}, parameter {name!r}")
        if parameter.default is parameter.empty:
            required.append(name)
    return properties, required


def declared_tools(task) -> list[dict]:
    """The functions the task offers the model besides ``bash`` and ``edit``, as the env spec shows them:
    ``[{name, description, parameters}]`` sorted by name, or NotServed."""
    import inspect

    tools = []
    for name, method in sorted(_tool_methods(task).items()):
        if not _TOOL_NAME.match(name) or name in RESERVED_TOOL_NAMES:
            raise NotServed(f"tool name {name!r} is not allowed (bash, edit and step are ours)")
        properties, required = _signature(method)
        tools.append({"name": name, "description": (inspect.getdoc(method) or "").strip()[:4000],
                      "parameters": {"type": "object", "properties": properties, "required": required,
                                     "additionalProperties": False}})
    if len(tools) > MAX_TOOLS:
        raise NotServed(f"more than {MAX_TOOLS} tools")
    return tools


def _arguments(method, raw: str) -> dict:
    """The call's arguments, checked against the tool's signature (ValueError says why)."""
    import base64

    try:
        arguments = json.loads(base64.b64decode(raw, validate=True).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise ValueError("the arguments are not base64 JSON") from None
    if not isinstance(arguments, dict):
        raise ValueError("the arguments are a JSON object")
    properties, required = _signature(method)
    if unknown := sorted(set(arguments) - set(properties)):
        raise ValueError(f"unknown arguments {unknown}")
    if missing := [n for n in required if n not in arguments]:
        raise ValueError(f"missing arguments {missing}")
    for name, value in arguments.items():
        schema = properties[name]
        values = value if schema["type"] == "array" and isinstance(value, list) else [value]
        kind = schema["items"]["type"] if schema["type"] == "array" else schema["type"]
        if (schema["type"] == "array" and not isinstance(value, list)) or not all(_is(v, kind) for v in values):
            raise ValueError(f"argument {name!r} is not of type {schema['type']}")
    return arguments


def _is(value: Any, kind: str) -> bool:
    """Whether a JSON value is of a JSON Schema type (a bool is no number)."""
    if isinstance(value, bool):
        return kind == "boolean"
    return isinstance(value, {"string": str, "integer": int, "number": (int, float), "boolean": bool}[kind])


def read_agent_file(path: str, max_bytes: int = 1 << 20) -> str:
    """What the agent wrote at ``path``, for a tool (it runs as another uid than the agent): a regular file of a user
    other than this process's, opened without following a link, at most ``max_bytes``; else ValueError. Without this
    check, the agent points a link (or a hard link) at a grading file and the tool shows it."""
    import stat

    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise ValueError(f"cannot open {path}: {exc.strerror}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid == os.geteuid() or st.st_nlink != 1:
            raise ValueError(f"{path} is not a file the agent wrote")
        data = os.read(fd, max_bytes + 1)
    finally:
        os.close(fd)
    if len(data) > max_bytes:
        raise ValueError(f"{path} is over {max_bytes} bytes")
    return data.decode("utf-8", "replace")


async def run_tool(task, name: str, raw_arguments: str) -> dict:
    """Run the task's tool ``name`` here with the call's arguments; its exception is a ``raised`` result."""
    from verifiers.v1.utils.decorators import invoke

    method = _tool_methods(task).get(name)
    if method is None:
        return {"ok": False, "kind": "unknown_tool", "detail": name[:200]}
    try:
        arguments = _arguments(method, raw_arguments)
    except (ValueError, NotServed) as exc:
        return {"ok": False, "kind": "bad_arguments", "detail": str(exc)[:MAX_DETAIL_CHARS]}
    runtime = box_runtime(task.data.workdir or "/")
    await runtime.start()
    try:
        context = {"runtime": runtime, **arguments}
        if "trace" in __import__("inspect").signature(method).parameters:
            context["trace"] = grading_trace(task)
        result = invoke(method, context)
        if __import__("inspect").isawaitable(result):
            result = await result
    except Exception as exc:
        return {"ok": False, "kind": "raised", "detail": f"{type(exc).__name__}: {exc}"[:MAX_DETAIL_CHARS]}
    output = result if isinstance(result, str) else json.dumps(result, default=str)
    return {"ok": True, "result": "tool", "output": output[:MAX_TOOL_OUTPUT_CHARS]}


def grading_trace(task):
    """A fresh trace for the task's hooks, as the gateway's bridge makes one: no messages (a reward grades the final
    state, never the conversation)."""
    import verifiers.v1 as vf
    from verifiers.v1.state import state_cls
    from verifiers.v1.trace import Trace, TraceTask

    return Trace(task=TraceTask(type=type(task).__name__, data=task.data, key=task.key, hash=task.hash),
                 state=state_cls(type(task))(),
                 agent=vf.AgentInfo(config=vf.AgentConfig(), name="reliquary-sandbox", trainable=False))


def box_runtime(workdir: str):
    """A verifiers runtime on this box: commands run here, in the task's workdir."""
    from pathlib import Path

    from verifiers.v1.runtimes.subprocess import SubprocessConfig, SubprocessRuntime

    class BoxRuntime(SubprocessRuntime):
        async def start(self) -> None:
            self.workdir = Path(workdir)
            self.info.id = workdir

    return BoxRuntime(SubprocessConfig(), name="box")


def _number(value: Any) -> float | None:
    """A finite number, else None (the gateway grades a missing or non-finite reward 0)."""
    import math

    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def summary(trace) -> dict:
    total = trace.reward
    return {"ok": True, "result": "scored",
            "rewards": {str(n): None if r is None else _number(r.score) for n, r in trace.rewards.items()},
            "metrics": {str(n): _number(v) for n, v in trace.metrics.items()},
            "reward": _number(total), "reward_repr": repr(total)[:200]}


async def run_hook(task, hook: str) -> dict:
    """Run ``hook`` of ``task`` here; its exception is a ``raised`` result, never ours."""
    from verifiers.v1.utils.decorators import invoke

    runtime = box_runtime(task.data.workdir or "/")
    await runtime.start()
    trace = grading_trace(task)
    try:
        if hook == "score":
            await task.score(trace, runtime)
            return summary(trace)
        await invoke(getattr(task, hook), {"trace": trace, "runtime": runtime})
        return {"ok": True, "result": "done"}
    except Exception as exc:
        return {"ok": False, "kind": "raised", "detail": f"{type(exc).__name__}: {exc}"[:MAX_DETAIL_CHARS]}


def _write(out: IO[bytes], result: dict) -> None:
    out.write(json.dumps(result, allow_nan=False, separators=(",", ":")).encode() + b"\n")
    out.flush()


def _load_task(key: str):
    from reliquary.eval import verifiers_source as vs

    with open(MANIFEST_PATH, encoding="utf-8") as handle:
        manifest = json.load(handle)
    handle_ = vs.open_taskset(manifest["taskset"], manifest.get("args") or {})
    return handle_.task(key)


def main(argv: list[str] | None = None, *, load_task=_load_task, out: IO[bytes] | None = None) -> int:
    import asyncio

    args = sys.argv[1:] if argv is None else argv
    if out is None:
        from reliquary.customer_env.worker import protocol_stdout

        out = protocol_stdout()
    tool = len(args) == 4 and args[0] == "tool"
    if not tool and (len(args) != 2 or args[0] not in HOOKS):
        _write(out, {"ok": False, "kind": "usage",
                     "detail": f"usage: <{'|'.join(HOOKS)}> <task key> | tool <task key> <name> <base64 JSON>"})
        return 2
    hook, key = args[:2]
    try:
        task = load_task(key)
    except KeyError:
        _write(out, {"ok": False, "kind": "unknown_task", "detail": key[:200]})
        return 0
    except Exception as exc:
        _write(out, {"ok": False, "kind": "load_failed", "detail": f"{type(exc).__name__}: {exc}"[:MAX_DETAIL_CHARS]})
        return 0
    if tool:
        mask = os.umask(0o077)  # what the tool writes (a temporary copy of a grading file) stays its own
        try:
            _write(out, asyncio.run(run_tool(task, args[2], args[3])))
        finally:
            os.umask(mask)
        return 0
    if hook == "grading_setup" and not callable(getattr(task, "grading_setup", None)):
        _write(out, {"ok": True, "result": "done"})
        return 0
    _write(out, asyncio.run(run_hook(task, hook)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.exit(main())


__all__ = ["GRADING_DIR_ENV", "HOOKS", "NotServed", "declaration", "declared_tools", "main", "messages",
           "read_agent_file", "run_hook", "run_tool", "summary"]
