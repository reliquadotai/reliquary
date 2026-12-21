import hashlib
import json

import pytest

from reliquary.customer_env import env_id
from reliquary.customer_env.registry import subnet_key
from reliquary.customer_env.rl import CustomerEnvironment, load_rows
from reliquary.customer_env.remote import RewardInfrastructureError, ScoreResult
from reliquary.customer_env.scoring import CustomerScorer
from reliquary.environment.grader_client import GraderInfrastructureError

ENV = env_id("acct", "my-env", "a" * 64)
ROWS = [{"key": f"t{i}", "system": None, "prompt": f"{i}+{i}=", "prompt_sha256": f"{i}" * 64} for i in range(3)]
BODY = b"".join(json.dumps(r).encode() + b"\n" for r in ROWS)


def bucket(record=None, body=BODY):
    record = record or {"status": "qualified", "uses": ["rl", "batch", "eval"],
                        "prompt_set": {"sha256": hashlib.sha256(BODY).hexdigest()}}
    objects = {subnet_key(ENV, "record.json"): json.dumps(record).encode(), subnet_key(ENV, "prompts.jsonl"): body}
    return objects.get


class Client:
    def __init__(self, fail=None):
        self.fail, self.items = fail, []

    def score(self, items):
        self.items += items
        if self.fail == "host":
            raise RewardInfrastructureError("worker_hung")
        if self.fail == "item":
            return [ScoreResult(None, "grader_error: KeyError") for _ in items]
        return [ScoreResult(1.0 if i["answer"].strip() == "2" else 0.0) for i in items]

    def close(self):
        pass


def env_with(client):
    return CustomerEnvironment(str(ENV), rows=load_rows(str(ENV), read=bucket(), rows_dir=""),
                               scorer=CustomerScorer(lambda e: "img@sha256:" + "c" * 64, lambda image: client))


def test_problems_come_from_the_frozen_rows_and_rewards_from_the_reward_host():
    client = Client()
    env = env_with(client)
    assert len(env) == 3
    problem = env.get_problem(4)
    assert (problem["prompt"], problem["key"], problem["environment"]) == ("1+1=", "t1", str(ENV))
    assert env.compute_reward(problem, "<think>x</think>2") == 1.0
    assert env.compute_reward(problem, "3") == 0.0
    assert client.items[0] == {"key": "t1", "prompt_sha256": "1" * 64, "answer": "2"}


@pytest.mark.parametrize("fail", ["host", "item"])
def test_a_failure_is_infrastructure_never_a_zero(fail):
    env = env_with(Client(fail))
    with pytest.raises(GraderInfrastructureError):
        env.compute_reward(env.get_problem(0), "0")


@pytest.mark.parametrize("record, body, reason", [
    ({"status": "qualified", "uses": ["eval"], "prompt_set": {"sha256": "x"}}, BODY, "not qualified for RL"),
    ({"status": "disabled", "uses": ["rl"], "prompt_set": {"sha256": "x"}}, BODY, "not qualified for RL"),
    (None, BODY + b"\n{}", "missing or changed"),
])
def test_rows_must_match_a_version_qualified_for_rl(record, body, reason):
    with pytest.raises(RuntimeError, match=reason):
        load_rows(str(ENV), read=bucket(record, body), rows_dir="")


def test_a_row_with_a_system_prompt_is_served_to_rl_with_it():
    rows = [dict(ROWS[0], system="Answer with a number."), ROWS[1]]
    body = b"".join(json.dumps(r).encode() + b"\n" for r in rows)
    record = {"status": "qualified", "uses": ["rl"], "prompt_set": {"sha256": hashlib.sha256(body).hexdigest()}}
    env = CustomerEnvironment(str(ENV), rows=load_rows(str(ENV), read=bucket(record, body), rows_dir=""))
    assert env.get_problem(0)["system"] == "Answer with a number."
    assert "system" not in env.get_problem(1)


def test_a_contract_naming_a_customer_env_makes_it_known_to_the_registry():
    from reliquary.customer_env.rl import register_customer_envs
    from reliquary.environment.registry import find_environment_spec, get_environment_spec

    other = str(env_id("acct", "other-env", "b" * 64))
    assert find_environment_spec(other) is None
    assert register_customer_envs([other, "math", "customer:bad"]) == [other]
    assert find_environment_spec(other) is not None
    register_customer_envs([str(ENV)])
    spec = get_environment_spec(str(ENV))
    assert (spec.contract_version, spec.attainable_rewards, spec.validator_authoritative_reward) == (
        "reliquary/customer-env/v1", (), True)
    assert find_environment_spec("customer:bad") is None
    env = spec.create()
    assert isinstance(env, CustomerEnvironment) and env.name == str(ENV)


def test_the_bucket_is_read_from_inside_a_running_event_loop(monkeypatch):
    """The managed LoRA loop builds its dataset in a coroutine and sizes a version through the sync ``len``,
    which reads the bucket: that read must not call ``asyncio.run`` on the running loop."""
    import asyncio

    from reliquary.customer_env import rl as customer_rl
    from reliquary.eval import storage

    class _Store:
        async def get_bytes(self, key):
            await asyncio.sleep(0)
            return b"body:" + key.encode()

    monkeypatch.setattr(storage, "SubnetEvalStore", _Store)
    assert customer_rl._bucket_get("k") == b"body:k"  # no loop running

    async def inside_a_loop():
        return customer_rl._bucket_get("k")

    assert asyncio.run(inside_a_loop()) == b"body:k"
