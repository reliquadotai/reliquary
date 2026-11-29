"""The in-box runner of an agentic customer env (docs/design/2026-11-29-agentic-customer-envs.md).

The gateway serves a customer version by running, in the task's own box of the version's image:

    python -I -m reliquary.customer_env.episode <setup|finalize|grading_setup|score> <task key>

It loads the taskset of the image's manifest, runs that hook of the task on a local runtime of this box and writes
one JSON line on its protocol descriptor (the original stdout; fd 1 then points at stderr, so nothing the customer's
code or the agent's prints reads as the result):

* ``{"ok": true, "result": "done"}``: setup, grading_setup or finalize returned;
* ``{"ok": true, "result": "scored", "rewards": {...}, "metrics": {...}, "reward": x}``: ``Task.score`` ran;
* ``{"ok": false, "kind": "raised" | "load_failed" | "unknown_task" | "usage", "detail": "..."}``.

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


class NotServed(ValueError):
    """The task cannot run as an agentic customer episode; the message says why."""


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def messages(task) -> list[dict]:
    """The task's prompt as text turns (an optional system turn first), or NotServed."""
    data = task.data
    out = []
    system = getattr(data, "system_prompt", None)
    if system is not None:
        if not _text(system):
            raise NotServed("its system prompt is not text")
        out.append({"role": "system", "content": system})
    prompt = data.prompt
    if isinstance(prompt, str):
        prompt = [{"role": "user", "content": prompt}]
    if not isinstance(prompt, list) or not prompt:
        raise NotServed("it has no prompt")
    for message in prompt:
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
        content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
        if role not in ("system", "user", "assistant") or not _text(content):
            raise NotServed("its prompt is not text turns")
        out.append({"role": role, "content": content})
    if out[-1]["role"] != "user":
        raise NotServed("its prompt does not end with a user turn")
    return out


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
    body = {
        "key": str(task.key), "index": int(index), "name": data.name, "messages": turns,
        "prompt_sha256": hashlib.sha256(_canonical(turns)).hexdigest(),
        "workdir": data.workdir, "resources": resources, "timeout": data.timeout.model_dump(mode="json"),
        "artifacts": [a.model_dump(mode="json") for a in data.artifacts], "runtime_env": env,
        "task_hash": str(task.hash),
    }
    return {**body, "content_sha256": hashlib.sha256(_canonical(body)).hexdigest()}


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
    if len(args) != 2 or args[0] not in HOOKS:
        _write(out, {"ok": False, "kind": "usage", "detail": f"usage: <{'|'.join(HOOKS)}> <task key>"})
        return 2
    hook, key = args
    try:
        task = load_task(key)
    except KeyError:
        _write(out, {"ok": False, "kind": "unknown_task", "detail": key[:200]})
        return 0
    except Exception as exc:
        _write(out, {"ok": False, "kind": "load_failed", "detail": f"{type(exc).__name__}: {exc}"[:MAX_DETAIL_CHARS]})
        return 0
    if hook == "grading_setup" and not callable(getattr(task, "grading_setup", None)):
        _write(out, {"ok": True, "result": "done"})
        return 0
    _write(out, asyncio.run(run_hook(task, hook)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.exit(main())


__all__ = ["HOOKS", "NotServed", "declaration", "main", "messages", "run_hook", "summary"]
