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

    from reliquary.environment import native_versions

    monkeypatch.setattr(native_versions, "single_turn_environment",
                        lambda name, version=None: SingleTurn() if name == "st" else Episode())
    assert list(registry_rl.load_single_turn(["st"])) == ["st"]
    with pytest.raises(ValueError, match="single-turn"):
        registry_rl.load_single_turn(["ep"])


def test_a_native_env_is_graded_by_the_registrys_served_spec(monkeypatch):
    from reliquary.environment import native_versions

    class SingleTurn:
        def __len__(self):
            return 3

        def get_problem(self, i):
            return {"prompt": "p"}

        def compute_reward(self, problem, completion):
            return 1.0

    asked = []
    monkeypatch.setattr(native_versions, "single_turn_environment",
                        lambda name, version=None: asked.append((name, version)) or SingleTurn())
    version = "customer:reliquary/st@" + "a" * 64
    assert list(registry_rl.load_single_turn(["st", "other"], versions={"st": version})) == ["st", "other"]
    assert asked == [("st", version), ("other", None)]


def test_the_loop_refuses_without_a_served_registry_or_an_env_it_does_not_serve(tmp_path, monkeypatch):
    import json

    import reliquary.environment as environment
    from reliquary.environment import native_versions

    monkeypatch.setattr(environment, "load_environment", lambda name: pytest.fail("code registry read"))
    monkeypatch.delenv(native_versions.CATALOG_FILE_ENV, raising=False)
    with pytest.raises(native_versions.RegistryUnavailable):
        registry_rl.load_single_turn(["reliquary_dapo_math_v1"])
    path = tmp_path / "env-catalog.json"
    path.write_text(json.dumps({"schema": "reliquary/env-catalog/v1", "environments": []}))
    monkeypatch.setenv(native_versions.CATALOG_FILE_ENV, str(path))
    with pytest.raises(native_versions.NotInRegistry):
        registry_rl.load_single_turn(["reliquary_dapo_math_v1"])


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

    coalescer = SampleCoalescer(window_s=0.01)

    async def run():
        client = Client()
        a, b = tinker.ModelInput.from_ints([1, 2, 3]), tinker.ModelInput.from_ints([4, 5])
        return await asyncio.gather(*[coalescer.sample(client, prompt=p, stop=[9], max_tokens=8, temperature=1.0)
                                      for p in [a] * 16 + [b] * 4])

    results = asyncio.run(run())
    assert sorted(calls) == [((1, 2, 3), 16), ((4, 5), 4)]
    assert coalescer.sampled_tokens == 2 * 20 and coalescer.input_tokens == 3 + 2      # one prompt per job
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

    def load(names, *, account=None, versions=None):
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


def test_builder_loads_agentic_envs_apart(monkeypatch):
    import asyncio
    import json

    pytest.importorskip("tinker_cookbook")
    from tinker_cookbook import renderers, tokenizer_utils

    from reliquary.lora_rl import agentic_rl

    class SingleTurn:
        def __len__(self):
            return 4

        def get_problem(self, i):
            return {"prompt": f"p{i}"}

    agentic = "customer:acme/tools@" + "c" * 64
    block = {"episode": {"max_turns": 4, "max_tokens_per_turn": 512, "max_episode_tokens": 4096}}
    seen = {}

    def load(names, *, account=None, versions=None):
        seen["single"] = list(names)
        return {n: SingleTurn() for n in names}

    async def loop_episodes(blocks, **kw):
        seen["blocks"], seen["kw"] = blocks, kw
        return {agentic: agentic_rl.AgenticSource(name=agentic, size=9, player=None, max_turn_tokens=512,
                                                  max_episode_tokens=4096)}

    monkeypatch.setattr(registry_rl, "load_single_turn", load)
    monkeypatch.setattr(agentic_rl, "loop_episodes", loop_episodes)
    monkeypatch.setattr(tokenizer_utils, "get_tokenizer", lambda name: object())
    monkeypatch.setattr(renderers, "get_renderer", lambda name, tokenizer: object())
    *_, Builder = registry_rl.build_classes()
    builder = Builder(envs=f"a:5000,{agentic}:5000", lengths=json.dumps({"a": 512, agentic: 512}), account="acme",
                      groups_per_batch=16, group_size=2, model_name_for_tokenizer="m", renderer_name="r",
                      episodes=json.dumps({agentic: block}), task_id="order-tinker-t1", model_revision="rev",
                      max_live_sessions=64)
    dataset, _ = asyncio.run(builder())
    assert seen["single"] == ["a"] and seen["blocks"] == {agentic: block}
    assert seen["kw"] == {"task_id": "order-tinker-t1", "model": "m", "revision": "rev", "max_live": 64,
                          "sessions_file": None}
    assert dataset.schedule.sizes == {"a": 4, agentic: 9}
    assert {type(g).__name__ for g in dataset.get_batch(0)} == {"RegistryGroup", "AgenticGroup"}


def test_a_group_s_rewards_feed_the_prompt_book_and_the_next_pass_skips_solved_prompts(monkeypatch, tmp_path):
    import asyncio

    pytest.importorskip("tinker_cookbook")
    from types import SimpleNamespace

    from tinker_cookbook import renderers, tokenizer_utils

    from reliquary.lora_rl.cooldown import BOOK_FILE, PromptBook

    class SingleTurn:
        def __len__(self):
            return 4

        def get_problem(self, i):
            return {"prompt": f"p{i}", "ground_truth": 1}

    monkeypatch.setattr(registry_rl, "load_single_turn", lambda names, **kw: {n: SingleTurn() for n in names})
    monkeypatch.setattr(tokenizer_utils, "get_tokenizer", lambda name: object())
    monkeypatch.setattr(renderers, "get_renderer", lambda name, tokenizer: object())
    *_, Builder = registry_rl.build_classes()
    book_file = tmp_path / BOOK_FILE
    builder = Builder(envs="a:1", groups_per_batch=4, group_size=2, model_name_for_tokenizer="m", renderer_name="r",
                      book_file=str(book_file))
    dataset, _ = asyncio.run(builder())
    first = dataset.get_batch(0)
    assert sorted(g.index for g in first) == [0, 1, 2, 3]

    def trajectories(*rewards):
        return [SimpleNamespace(transitions=[SimpleNamespace(reward=r)]) for r in rewards]
    for group in first:
        rewards = (1.0, 1.0) if group.index in (0, 1) else (0.0, 1.0)
        asyncio.run(group.compute_group_rewards(trajectories(*rewards), []))
    assert sorted(g.index for g in dataset.get_batch(1)[:2]) == [2, 3]
    assert PromptBook(book_file).solved == {"a": {0, 1}}


def test_a_dropped_grading_call_is_asked_again(monkeypatch):
    import asyncio

    from reliquary.environment.grader_client import GraderInfrastructureError
    from reliquary.lora_rl import registry_rl

    class Flaky:
        calls = 0

        def compute_reward(self, problem, completion):
            self.calls += 1
            if self.calls < 3:
                raise GraderInfrastructureError("customer_env: reward_host_unreachable")
            return 0.5

    monkeypatch.setattr(registry_rl, "GRADE_BACKOFF_S", (0.0,))
    env = Flaky()
    assert asyncio.run(registry_rl.graded(env, {}, "x")) == 0.5 and env.calls == 3

    monkeypatch.setattr(registry_rl, "GRADE_RETRY_S", 0.0)
    with pytest.raises(GraderInfrastructureError):
        asyncio.run(registry_rl.graded(Flaky(), {}, "x"))
