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
        "train/entropy": 0.9, "train/lr": 4e-5, "train/reward": 0.5})


def test_map_row_single_env_uses_all():
    row = {"progress/batch": 3, "env/all/reward/total": 0.7, "env/all/correct": 0.6,
           "env/all/ac_tokens_per_turn": 100.0, "env/all/total_ac_tokens": 800, "env/all/total_episodes": 8,
           "optim/kl_sample_train_v1": 0.01}
    assert map_row(row, ["reliquary_dapo_math_v1"]) == (3, {
        "train/env/reliquary_dapo_math_v1/reward_mean": 0.7,
        "train/env/reliquary_dapo_math_v1/correct_ratio": 0.6,
        "train/env/reliquary_dapo_math_v1/raw_completion_tokens": 800,
        "train/reward": 0.7, "async/completion_tokens": 800,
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
    assert metric_values(values) == values and len(values) == 3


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


def test_async_rows_are_distinct_from_eval_and_cost_rows():
    from reliquary.lora_rl.metrics import metric_step
    for bad in (None, {}, [], {"step": 4}, {"training_client/step": False}, {"progress/batch": 1.5},
                {"training_client/step": -1}, {"progress/batch": float("inf")}, {"progress/batch": 10**400}):
        assert metric_step(bad) is None
    step, values = map_row({"training_client/step": 0, "env/all/ac_tokens_per_turn": 500,
                            "optim/lr": float("nan"), "env/all/total_ac_tokens": 0,
                            "async/staleness_mean": 1.5, "grad_norm": 0, "time/train_step": 2, "time/save_checkpoint": 0.1,
                            "reliquary/step_s": 0, "env/all/correct": 0.8, "loss:sum": 2.7}, ["math"])
    assert step == 0
    assert values == {"train/grad_norm": 0, "async/train_s": 2, "async/snapshot_s": 0.1, "async/lag_mean": 1.5,
                      "train/env/math/correct_ratio": 0.8, "async/completion_tokens": 0,
                      "train/env/math/raw_completion_tokens": 0}
    assert map_row({"training_client/step": 1, "env/math/reward/total": 1}, ["math", "math"])[1] == {}


def test_publisher_backlog_replay_and_privacy(tmp_path, monkeypatch):
    from reliquary.shared import training_outputs as outputs

    monkeypatch.setattr(outputs, "MAX_POINTS", 2)
    log = tmp_path / "metrics.jsonl"
    log.write_text("".join(json.dumps({"training_client/step": k, "reliquary/observed_at": 100 + k,
                                       "env/all/reward/total": 0, "reliquary/config/repro.data_seed": 0,
                                       "reliquary/config/api_key": "do-not-export",
                                       "reliquary/config/optimizer.learning_rate": 1e-5,
                                       "reliquary/config/rollout.temperature": 11,
                                       "reliquary/config/batch.groups": 1.5}) + "\n" for k in range(4))
                   + '{"step": 76}\n{"invalid')
    stored = {}

    async def put(key, body, *args):
        stored[key] = body

    async def get(key):
        return stored.get(key)

    pub = MetricsPublisher("task-a", put, get, clock=lambda: 999)
    assert asyncio.run(pub.publish(log, ["code"])) == 4
    assert asyncio.run(pub.publish(log, ["code"])) == 0
    key = metrics_key("task-a")
    assert b"do-not-export" not in stored[key]
    # The same batch retrained after restart gets its own measured time and replaces the old row.
    replay = {"training_client/step": 3, "reliquary/observed_at": 112, "env/all/reward/total": 0.4}
    assert asyncio.run(pub.publish(log, ["code"], rows=[replay])) == 1
    assert asyncio.run(pub.publish(log, ["code"])) == 0
    raw = json.loads(stored[key])
    assert raw["metrics_truncated"] and [r["checkpoint"] for r in raw["metrics"]] == [2, 3]
    assert raw["metrics"][-1]["values"]["train/reward"] == 0.4
    assert raw["metrics"][0]["parameters"] == {"repro.data_seed": 0, "optimizer.learning_rate": 1e-5}
    assert "parameters" not in raw["metrics"][1]  # replay did not report settings
    raw["metrics"][0]["parameters"].update({"api_key": "private", "rollout.temperature": -1})
    raw["training_configuration"]["values"]["arbitrary"] = "private"
    raw["adapter_saves"] = [{"batch": k, "state_path": "private", "final": k == 130} for k in range(131)]
    raw["adapter_saves"].append({"batch": True, "final": "bad"})

    class Store(outputs.TrainingOutputsStore):
        def read(self, name):
            return raw if name == key else None

    result = Store(client=object()).outputs("task-a")
    assert result["metrics"][0]["parameters"] == {"repro.data_seed": 0, "optimizer.learning_rate": 1e-5}
    assert "parameters" not in result["metrics"][1]
    assert result["training_configuration"] == {
        "schema": "reliquary/training-configuration/v1", "checkpoint": 3, "observed_at": 103,
        "values": {"repro.data_seed": 0, "optimizer.learning_rate": 1e-5},
    }
    assert result["observed_at"] == 112 and "private" not in json.dumps(result)
    assert len(result["adapter_saves"]) == 128
    assert result["adapter_saves"][-1] == {"batch": 130, "final": True}
    assert result["latest_checkpoint"] is None and not result["checkpoints"]


def test_restart_removes_only_the_abandoned_tail(tmp_path):
    store = {}

    async def put(key, body, *args):
        store[key] = body

    async def get(key):
        return store.get(key)

    publisher = MetricsPublisher("replay", put, get)
    key = metrics_key("replay")
    saves = [{"batch": 0}, {"batch": 10}]
    rows = [{"training_client/step": n, "reliquary/observed_at": 200 + n,
             "reliquary/config/model.lora_rank": 16, "env/all/reward/total": 0.1} for n in range(14)]

    def publish(updates):
        asyncio.run(publisher.publish(tmp_path / "metrics.jsonl", ["math"], rows=updates, records=saves))
        return json.loads(store[key])

    assert len(publish(rows)["metrics"]) == 14
    assert len(publish(rows[:10])["metrics"]) == 14  # partial log
    resume = {"training_client/step": 10, "reliquary/attempt_start": 1, "env/all/reward/total": 0}
    assert len(publish([{**resume, "reliquary/observed_at": 100}])["metrics"]) == 14
    new = rows[:10] + [{**resume, "reliquary/observed_at": 400},
                      {"training_client/step": 11, "reliquary/observed_at": 402, "env/all/reward/total": 0.2}]
    doc = publish(new)
    assert [r["checkpoint"] for r in doc["metrics"]] == list(range(12))
    assert doc["metrics"][10]["values"]["async/resume_batch"] == 10
    assert "training_configuration" not in doc
    assert publish(new) == doc
    # The first collection may contain the old and resumed attempts together.
    store.clear()
    backlog = rows + new[10:]
    merged = publish(backlog)
    assert [r["checkpoint"] for r in merged["metrics"]] == list(range(12))
    assert "parameters" not in merged["metrics"][-1]
    assert merged["metrics"][10]["values"]["async/resume_batch"] == 10
    assert publish(backlog) == merged
    saves.append({"batch": 12, "name": "final", "state_path": "private"})
    assert publish(new)["adapter_saves"][-1] == {"batch": 12, "final": True}
