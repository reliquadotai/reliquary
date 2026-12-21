"""Publish allowlisted measurements from the managed cookbook loop."""
from __future__ import annotations

import json
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path

from reliquary.shared.training_outputs import (
    adapter_saves, append_measurements, configuration_values, finite, metric_values, metrics_key, valid_step,
)

_SAFE = re.compile(r"[A-Za-z0-9_.-]{1,96}")
_CUSTOMER = re.compile(r"customer:([^/]+)/([^@]+)@([0-9a-f]{64})")
_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]")
MAX_TAG = 96
_HEAD_CACHE = "no-cache"
_CONFIG_PREFIX = "reliquary/config/"

_ENV_KEYS = {"reward/total": "reward_mean", "correct": "correct_ratio",
             "total_ac_tokens": "raw_completion_tokens", "total_episodes": "rollouts"}
_GLOBAL_KEYS = {
    "optim/entropy": "train/entropy", "optim/kl_sample_train_v1": "train/kl",
    "optim/lr": "train/lr", "train/loss": "train/loss", "train/ppo_loss": "train/ppo_loss",
    "optim/loss": "train/loss", "train/grad_norm": "train/grad_norm",
    "grad_norm": "train/grad_norm", "optim/grad_norm": "train/grad_norm",
    "env/all/reward/total": "train/reward", "env/all/total_ac_tokens": "async/completion_tokens",
    "time/save_checkpoint": "async/snapshot_s", "time/save_checkpoint:total": "async/snapshot_s",
    "async/staleness_mean": "async/lag_mean", "time/train_step": "async/train_s",
    "reliquary/step_s": "async/step_s", "reliquary/wait_s": "async/wait_s",
    "reliquary/groups_accepted": "async/groups_accepted", "reliquary/groups_rejected": "async/groups_rejected",
}


def metric_env(name: str) -> str:
    """A name safe in a metric key: customer ids (``customer:<account>/<name>@<sha256>``) become ``c.<account>.<name>.<sha12>``."""
    if _SAFE.fullmatch(name):
        return name
    match = _CUSTOMER.fullmatch(name)
    if match:
        account, env, sha = match.groups()
        name = f"c.{account}.{env}.{sha[:12]}"
    return _UNSAFE.sub("_", name)[:MAX_TAG] or "_"


def metric_step(row) -> int | None:
    """The sync and async training counters. Eval and cost-only rows also carry a generic step."""
    if not isinstance(row, Mapping):
        return None
    step = row.get("progress/batch", row.get("training_client/step"))
    return int(step) if valid_step(step) else None


def step_configuration(config, max_tokens: int | None) -> dict:
    """Capture only the actual loop settings at a completed update. Never serialize the config."""
    builder = getattr(config, "dataset_builder", None)
    limit = getattr(config, "max_tokens", None)
    lengths = json.loads(getattr(builder, "lengths", "{}"))
    if lengths and valid_step(limit):
        caps = {min(limit, n) for n in lengths.values() if valid_step(n)}
        limit = next(iter(caps)) if len(caps) == 1 else None
    fields = configuration_values({
        "model.lora_rank": getattr(config, "lora_rank", None),
        "optimizer.learning_rate": getattr(config, "learning_rate", None),
        "rl.kl_coefficient": getattr(config, "kl_penalty_coef", None),
        "rollout.temperature": getattr(config, "temperature", None),
        "rollout.max_new_tokens": limit,
        "rollout.samples_per_prompt": getattr(builder, "group_size", None),
        "batch.groups": getattr(getattr(config, "async_config", None), "groups_per_batch", None),
        "repro.data_seed": getattr(builder, "seed", None),
        "repro.checkpoint_interval": getattr(config, "save_every", None),
        "limits.max_tokens": max_tokens,
    })
    return {_CONFIG_PREFIX + k: v for k, v in fields.items()}


def group_measurements(loops, groups) -> dict:
    """One tag per registry group. The cookbook omits per-tag metrics for homogeneous batches."""
    if not groups or len(loops) != len(groups):
        return {}
    totals = {}
    for loop, group in zip(loops, groups):
        tags = loop.logging_tags()
        if len(tags) != 1 or not _SAFE.fullmatch(tags[0]):
            return {}
        counts = totals.setdefault(tags[0], [0, 0])
        for reward in group.get_total_rewards():
            if not finite(reward):
                return {}
            counts[0] += int(reward != 0)
            counts[1] += 1
    result = {f"reliquary/nonzero/{tag}": n / total for tag, (n, total) in totals.items() if total}
    if len(totals) == 1:
        result[f"reliquary/only/{next(iter(totals))}"] = 1
    return result


def map_row(row: Mapping[str, float], env_tags: Sequence[str]) -> tuple[int, dict[str, float]]:
    """One optimizer step. An average per turn cannot stand in for the batch's token count."""
    step = metric_step(row)
    if step is None:
        raise ValueError("not a training row")
    values = {out: row[key] for key, out in _GLOBAL_KEYS.items() if finite(row.get(key))}
    for key in ("async/completion_tokens", "async/train_s", "async/snapshot_s", "async/wait_s",
                "async/groups_accepted", "async/groups_rejected"):
        if values.get(key, 0) < 0:
            del values[key]
    duration = values.get("async/step_s", 0)
    if duration <= 0:
        values.pop("async/step_s", None)
    tokens = values.get("async/completion_tokens")
    if duration > 0 and tokens is not None and tokens >= 0:
        values["async/completion_tokens_per_s"] = tokens / duration
    for tag in env_tags:
        if env_tags.count(tag) > 1 or (tag == "all" and len(env_tags) > 1):
            continue
        source = "all" if len(env_tags) == 1 or row.get(f"reliquary/only/{tag}") == 1 else tag
        for key, out in _ENV_KEYS.items():
            if f"env/{source}/{key}" in row:
                values[f"train/env/{tag}/{out}"] = row[f"env/{source}/{key}"]
        nonzero = row.get(f"reliquary/nonzero/{tag}")
        if finite(nonzero) and 0 <= nonzero <= 1:
            values[f"train/env/{tag}/reward_nonzero_ratio"] = nonzero
    return step, metric_values(values)


class MetricsPublisher:
    """Publish new steps and real adapter save markers, including the final save after the last row."""

    def __init__(self, task_id: str, put: Callable[..., Awaitable[None]], get: Callable[[str], Awaitable[bytes | None]],
                 clock: Callable[[], float] = time.time) -> None:
        self.task_id, self.put, self.get, self.clock = task_id, put, get, clock

    async def publish(self, log_path: Path, env_tags: Sequence[str], *, rows=None, records=None) -> int:
        if rows is None:
            if not Path(log_path).exists():
                return 0
            rows = []
            for line in Path(log_path).read_text().splitlines():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
        saves = adapter_saves(records)
        if not rows and not saves:
            return 0
        key = metrics_key(self.task_id)
        body = await self.get(key)
        previous = json.loads(body) if body else {}
        seen = {m["checkpoint"]: m["observed_at"] for m in previous.get("metrics", [])}
        floor = min(seen, default=0) if previous.get("metrics_truncated") else 0
        # A failed attempt can leave logged steps past the last durable save.
        # Only a fresh first update at a known save may invalidate that tail.
        latest_at = max(seen.values(), default=0)
        high = max(seen, default=-1)
        # Re-reading the same concatenated log must not resurrect steps from before a rewind.
        restart = max(((m["observed_at"], m["checkpoint"]) for m in previous.get("metrics", [])
                       if m["values"].get("async/resume_batch") == m["checkpoint"]), default=None)
        save_batches = {s["batch"] for s in saves}
        new = {}
        for row in rows:
            step = metric_step(row)
            if step is None:
                continue
            at = row.get("reliquary/observed_at")
            measured = finite(at) and 0 < at < 1e11
            beginning = row.get("reliquary/attempt_start") == 1 and step in save_batches and measured
            if restart and step >= restart[1] and measured and at < restart[0]:
                continue
            if beginning and at > latest_at and step <= high:
                if previous:
                    previous = dict(previous)
                    previous["metrics"] = [m for m in previous["metrics"] if m["checkpoint"] < step]
                    previous.pop("training_configuration", None)
                restart = (at, step)
                high = step
                seen = {k: t for k, t in seen.items() if k < step}
                new = {k: item for k, item in new.items() if k < step}
                floor = min(floor, step)
                latest_at = at
            if step < floor or (step in seen and (not measured or at <= seen[step])):
                continue
            _, values = map_row(row, env_tags)
            if beginning:
                values["async/resume_batch"] = step
            fields = {k.removeprefix(_CONFIG_PREFIX): v for k, v in row.items() if k.startswith(_CONFIG_PREFIX)}
            new[step] = (step, at if measured else self.clock(), values, fields)
            high = max(high, step)
            if measured:
                seen[step] = at
                latest_at = max(latest_at, at)
        if not new and (not saves or saves == previous.get("adapter_saves")):
            return 0
        document = append_measurements(previous or None, self.task_id, (new[k] for k in sorted(new)),
                                       saves=saves)
        await self.put(key, json.dumps(document, sort_keys=True).encode(), "application/json", _HEAD_CACHE)
        return len(new)
