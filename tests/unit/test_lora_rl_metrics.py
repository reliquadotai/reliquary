"""The cookbook's metrics.jsonl mapped onto the training-outputs measurements, and published."""
from __future__ import annotations

import asyncio
import json
import re

from reliquary.lora_rl.metrics import MetricsPublisher, map_row, metric_env
from reliquary.shared.training_outputs import metric_values, metrics_key

TAG = re.compile(r"[A-Za-z0-9_.-]{1,96}")


def test_map_row_two_envs():
    row = {"progress/batch": 12, "env/reliquary_dapo_math_v1/reward/total": 0.4,
           "env/reliquary_dapo_math_v1/correct": 0.35, "env/all/reward/total": 0.5,
           "optim/entropy": 0.9, "optim/lr": 4e-5, "time/total": 3.0}
    assert map_row(row, ["reliquary_dapo_math_v1", "other"]) == (12, {
        "train/env/reliquary_dapo_math_v1/reward_mean": 0.4,
        "train/env/reliquary_dapo_math_v1/correct_ratio": 0.35,
        "train/entropy": 0.9, "train/lr": 4e-5})


def test_map_row_single_env_uses_all():
    row = {"progress/batch": 3, "env/all/reward/total": 0.7, "env/all/correct": 0.6,
           "env/all/ac_tokens_per_turn": 100.0, "env/all/total_episodes": 8,
           "optim/kl_sample_train_v1": 0.01}
    assert map_row(row, ["reliquary_dapo_math_v1"]) == (3, {
        "train/env/reliquary_dapo_math_v1/reward_mean": 0.7,
        "train/env/reliquary_dapo_math_v1/correct_ratio": 0.6,
        "train/env/reliquary_dapo_math_v1/raw_completion_tokens": 100.0,
        "train/env/reliquary_dapo_math_v1/rollouts": 8,
        "train/kl": 0.01})


def test_metric_env_customer():
    tag = metric_env("customer:acme/my-env@" + "ab" * 32)
    assert tag == "c.acme.my-env.abababababab"
    assert TAG.fullmatch(tag)
    assert metric_env("reliquary_dapo_math_v1") == "reliquary_dapo_math_v1"
    long = metric_env("customer:" + "a" * 200 + "/x@" + "cd" * 32)
    assert TAG.fullmatch(long) and len(long) == 96
    assert TAG.fullmatch(metric_env("weird name:é"))


def test_customer_env_metric_survives_the_allowlist():
    tag = metric_env("customer:acme/my-env@" + "ab" * 32)
    _, values = map_row({"progress/batch": 1, "env/all/reward/total": 0.2, "env/all/correct": 0.1}, [tag])
    assert metric_values(values) == values and len(values) == 2


def test_metric_values_keep_correct_ratio():
    assert metric_values({"train/env/x/correct_ratio": 0.5}) == {"train/env/x/correct_ratio": 0.5}


def test_publisher_appends_only_new_steps(tmp_path):
    log = tmp_path / "metrics.jsonl"
    rows = [{"progress/batch": s, "env/all/reward/total": 0.1 * s, "optim/lr": 1e-5} for s in (1, 2)]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    store = {}

    async def put(key, body, content_type, cache_control):
        store[key] = body

    async def get(key):
        return store.get(key)

    publisher = MetricsPublisher("order-t1", put, get, lambda: 1000.0)
    assert asyncio.run(publisher.publish(log, ["e1"])) == 2
    assert asyncio.run(publisher.publish(log, ["e1"])) == 0
    with log.open("a") as f:
        f.write(json.dumps({"progress/batch": 3, "optim/lr": 2e-5}) + "\n")
    assert asyncio.run(publisher.publish(log, ["e1"])) == 1
    doc = json.loads(store[metrics_key("order-t1")])
    assert [m["checkpoint"] for m in doc["metrics"]] == [1, 2, 3]
    assert doc["metrics"][0]["values"]["train/env/e1/reward_mean"] == 0.1
    # a fresh publisher (restart) reads what is already published
    assert asyncio.run(MetricsPublisher("order-t1", put, get, lambda: 1.0).publish(log, ["e1"])) == 0
    assert asyncio.run(publisher.publish(tmp_path / "missing.jsonl", ["e1"])) == 0


def test_a_row_logged_as_step_maps_like_progress_batch():
    # tinker-cookbook 0.8 logs ``step``; older versions ``progress/batch``.
    from reliquary.lora_rl.metrics import map_row, row_step

    assert map_row({"step": 4, "env/all/reward/total": 0.3}, ["t"])[0] == 4
    assert row_step({"progress/batch": 2}) == 2 and row_step({"env/all/reward/total": 1}) is None
