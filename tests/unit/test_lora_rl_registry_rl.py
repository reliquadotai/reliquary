from collections import Counter

import pytest

from reliquary.lora_rl import registry_rl
from reliquary.lora_rl.registry_rl import MixSchedule, parse_mix


def test_a_mix_is_normalized_and_refuses_bad_entries():
    assert parse_mix("a:3, b:1") == {"a": 0.75, "b": 0.25}
    assert parse_mix("a") == {"a": 1.0}
    for bad in ("", "a:0", "a:1,a:2", ":1", "a:-1"):
        with pytest.raises(ValueError):
            parse_mix(bad)


def test_each_env_walks_all_its_problems_in_a_seeded_order():
    schedule = MixSchedule({"a": 12, "b": 7}, {"a": 0.5, "b": 0.5}, seed=3)
    for name, n in (("a", 12), ("b", 7)):
        walk = [schedule.env_order(name, p) for p in range(n)]
        assert sorted(walk) == list(range(n)), "a permutation: every problem once per pass"
    assert MixSchedule({"a": 12, "b": 7}, {"a": 0.5, "b": 0.5}, seed=4).env_order("a", 0) != \
        schedule.env_order("a", 0) or schedule.env_order("a", 1) != \
        MixSchedule({"a": 12, "b": 7}, {"a": 0.5, "b": 0.5}, seed=4).env_order("a", 1)


def test_a_batch_is_deterministic_and_follows_the_weights():
    schedule = MixSchedule({"math": 1000, "code": 1000}, {"math": 0.8, "code": 0.2})
    assert schedule.batch(5, 32) == MixSchedule({"math": 1000, "code": 1000}, {"math": 0.8, "code": 0.2}).batch(5, 32)
    counts = Counter(name for i in range(50) for name, _ in schedule.batch(i, 32))
    assert 0.75 < counts["math"] / 1600 < 0.85


def test_only_single_turn_environments_are_served(monkeypatch):
    class SingleTurn:
        def __len__(self):
            return 3

        def get_problem(self, i):
            return {"prompt": "p", "ground_truth": 1}

        def compute_reward(self, problem, completion):
            return 1.0

    class Episode:
        pass

    import reliquary.environment as environment

    monkeypatch.setattr(environment, "load_environment", lambda name: SingleTurn() if name == "st" else Episode())
    assert list(registry_rl.load_single_turn(["st"])) == ["st"]
    with pytest.raises(ValueError, match="single-turn"):
        registry_rl.load_single_turn(["ep"])


def test_a_groups_sample_calls_become_one_call_with_its_size():
    import asyncio

    import pytest

    tinker = pytest.importorskip("tinker")
    from reliquary.lora_rl.registry_rl import SampleCoalescer

    calls = []

    class Client:
        async def sample(self, *, prompt, num_samples, sampling_params):
            calls.append((tuple(prompt.to_ints()), num_samples))
            seqs = [tinker.SampledSequence(stop_reason="stop", sequence_id=f"s{i}", _tokens_list=[i, 7],
                                           _logprobs_list=[-0.1, -0.2]) for i in range(num_samples)]
            return tinker.SampleResponse(sequences=seqs)

    async def run():
        coalescer, client = SampleCoalescer(window_s=0.01), Client()
        a, b = tinker.ModelInput.from_ints([1, 2, 3]), tinker.ModelInput.from_ints([4, 5])
        return await asyncio.gather(*[coalescer.sample(client, prompt=p, stop=[9], max_tokens=8, temperature=1.0)
                                      for p in [a] * 16 + [b] * 4])

    results = asyncio.run(run())
    assert sorted(calls) == [((1, 2, 3), 16), ((4, 5), 4)]
    assert all(len(r.sequences) == 1 for r in results)
    assert sorted(r.sequences[0].tokens[0] for r in results[:16]) == list(range(16))


def test_a_job_the_gateway_gave_up_is_asked_again_and_other_failures_are_not():
    import asyncio

    import pytest

    tinker = pytest.importorskip("tinker")
    from reliquary.lora_rl.registry_rl import SampleCoalescer

    class Client:
        def __init__(self, errors):
            self.errors, self.calls = list(errors), 0

        async def sample(self, *, prompt, num_samples, sampling_params):
            self.calls += 1
            if self.errors:
                raise RuntimeError(self.errors.pop(0))
            seq = tinker.SampledSequence(stop_reason="stop", sequence_id="s", _tokens_list=[1], _logprobs_list=[-0.1])
            return tinker.SampleResponse(sequences=[seq] * num_samples)

    async def one(client):
        return await SampleCoalescer(window_s=0.01, retries=2).sample(
            client, prompt=tinker.ModelInput.from_ints([1]), stop=[9], max_tokens=4, temperature=1.0)

    given_up = Client(["Request failed: no miner answered in time"] * 2)
    assert len(asyncio.run(one(given_up)).sequences) == 1 and given_up.calls == 3
    refused = Client(["market refused the job: bad"])
    with pytest.raises(RuntimeError, match="refused"):
        asyncio.run(one(refused))
    assert refused.calls == 1


def test_env_rollout_limits_per_env(monkeypatch):
    import asyncio
    import json

    pytest.importorskip("tinker_cookbook")
    from tinker_cookbook import renderers, tokenizer_utils

    class SingleTurn:
        def __len__(self):
            return 4

        def get_problem(self, i):
            return {"prompt": f"p{i}", "ground_truth": 1}

        def compute_reward(self, problem, completion):
            return 1.0

    loaded = {}

    def load(names, *, account=None):
        loaded["account"] = account
        return {n: SingleTurn() for n in names}

    monkeypatch.setattr(registry_rl, "load_single_turn", load)
    monkeypatch.setattr(tokenizer_utils, "get_tokenizer", lambda name: object())
    monkeypatch.setattr(renderers, "get_renderer", lambda name, tokenizer: object())
    *_, Builder = registry_rl.build_classes()
    builder = Builder(envs="a:5000,b:5000", lengths=json.dumps({"a": 512, "b": 4096}), account="acme",
                      groups_per_batch=16, group_size=2, model_name_for_tokenizer="m", renderer_name="r")
    dataset, _ = asyncio.run(builder())
    limits = {}
    for group in dataset.get_batch(0) + dataset.get_batch(1):
        for env in asyncio.run(group.make_envs()):
            limits.setdefault(env.env_name, set()).add(env.rollout_limits.max_turn_tokens)
    assert limits == {"a": {512}, "b": {4096}}
    assert loaded["account"] == "acme"


def test_group_logging_tags_are_metric_safe():
    pytest.importorskip("tinker_cookbook")
    from reliquary.lora_rl.metrics import metric_env

    _, Group, *_ = registry_rl.build_classes()
    name = "customer:acme/x@" + "0" * 64
    assert Group(name, None, {}, None, 2).logging_tags() == [metric_env(name)]


def test_customer_env_loaded_through_customer_environment(monkeypatch):
    import reliquary.customer_env.rl as customer_rl

    built = []

    class Fake:
        def __init__(self, name):
            built.append(name)

        def __len__(self):
            return 1

        def get_problem(self, i):
            return {"prompt": "p"}

        def compute_reward(self, problem, completion):
            return 0.0

    name = "customer:acme/x@" + "0" * 64
    monkeypatch.setattr(customer_rl, "CustomerEnvironment", Fake)
    envs = registry_rl.load_single_turn([name], account="acme")
    assert built == [name] and isinstance(envs[name], Fake)


def test_a_mix_names_customer_versions():
    name = "customer:acme/x@" + "0" * 64
    assert parse_mix(f"{name}:3000,a:7000") == {name: 0.3, "a": 0.7}
    assert parse_mix(name) == {name: 1.0}
    for bad in ("a:b", "env:O.3"):
        with pytest.raises(ValueError):
            parse_mix(bad)
