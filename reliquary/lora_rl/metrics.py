"""The cookbook's ``metrics.jsonl`` mapped onto the training-outputs measurements and published to the public bucket."""
from __future__ import annotations

import json
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path

from reliquary.shared.training_outputs import append_metrics, metrics_key

_SAFE = re.compile(r"[A-Za-z0-9_.-]{1,96}")
_CUSTOMER = re.compile(r"customer:([^/]+)/([^@]+)@([0-9a-f]{64})")
_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]")
MAX_TAG = 96
_HEAD_CACHE = "no-cache"

_ENV_KEYS = {"reward/total": "reward_mean", "correct": "correct_ratio",
             "ac_tokens_per_turn": "raw_completion_tokens", "total_episodes": "rollouts"}
_GLOBAL_KEYS = {"optim/entropy": "train/entropy", "optim/kl_sample_train_v1": "train/kl", "optim/lr": "train/lr"}


def metric_env(name: str) -> str:
    """A name safe in a metric key: customer ids (``customer:<account>/<name>@<sha256>``) become ``c.<account>.<name>.<sha12>``."""
    if _SAFE.fullmatch(name):
        return name
    match = _CUSTOMER.fullmatch(name)
    if match:
        account, env, sha = match.groups()
        name = f"c.{account}.{env}.{sha[:12]}"
    return _UNSAFE.sub("_", name)[:MAX_TAG] or "_"


STEP_KEYS = ("progress/batch", "step")      # cookbook 0.8 logs ``step``; older versions ``progress/batch``


def row_step(row) -> int | None:
    """A cookbook metrics row's step, None for a row without one."""
    if not isinstance(row, Mapping):
        return None
    for key in STEP_KEYS:
        if key in row and not isinstance(row[key], bool):
            try:
                return int(row[key])
            except (TypeError, ValueError):
                return None
    return None


def map_row(row: Mapping[str, float], env_tags: Sequence[str]) -> tuple[int, dict[str, float]]:
    """``(step, values)`` for one cookbook row. A single-env mix only logs ``env/all/*``: it is that env's."""
    values: dict[str, float] = {}
    for tag in env_tags:
        source = "all" if len(env_tags) == 1 else tag
        for key, out in _ENV_KEYS.items():
            if f"env/{source}/{key}" in row:
                values[f"train/env/{tag}/{out}"] = row[f"env/{source}/{key}"]
    for key, out in _GLOBAL_KEYS.items():
        if key in row:
            values[out] = row[key]
    step = row_step(row)
    if step is None:
        raise KeyError("step")
    return step, values


class MetricsPublisher:
    """Publishes the log's steps that the bucket does not hold yet. ``put``/``get``: the public bucket's."""

    def __init__(self, task_id: str, put: Callable[..., Awaitable[None]], get: Callable[[str], Awaitable[bytes | None]],
                 clock: Callable[[], float] = time.time) -> None:
        self.task_id, self.put, self.get, self.clock = task_id, put, get, clock

    async def publish(self, log_path: Path, env_tags: Sequence[str]) -> int:
        if not Path(log_path).exists():
            return 0
        key = metrics_key(self.task_id)
        body = await self.get(key)
        previous = json.loads(body) if body else None
        seen = {m["checkpoint"] for m in previous["metrics"]} if previous else set()
        new: dict[int, dict[str, float]] = {}
        for line in Path(log_path).read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                step, values = map_row(row, env_tags)
            except (ValueError, KeyError, TypeError):
                continue
            if step not in seen:
                new[step] = values
        if not new:
            return 0
        document = previous
        for step in sorted(new):
            document = append_metrics(document, self.task_id, step, self.clock(), new[step])
        await self.put(key, json.dumps(document, sort_keys=True).encode(), "application/json", _HEAD_CACHE)
        return len(new)
