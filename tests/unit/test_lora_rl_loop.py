import asyncio
import json
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from reliquary.lora_rl import loop
from reliquary.lora_rl.loop import LoopSpec, read_spec_file, stop_reason, write_spec_file


def _spec(tmp_path, **over):
    fields = dict(task_id="order-tinker-t1", base_url="https://tinker-t1.example", model="Qwen/Qwen3-8B",
                  renderer="qwen3_disable_thinking", environments=(("reliquary_dapo_math_v1", 10000, 2048),),
                  group_size=8, groups_per_batch=32, learning_rate=4e-5, lora_rank=32, max_completion_tokens=2048,
                  temperature=1.0, max_tokens=None, deadline_at=10_000.0, account=None,
                  log_path=str(tmp_path / "order-tinker-t1"))
    fields.update(over)
    return LoopSpec(**fields)


def test_stop_reason_margins(tmp_path):
    spec = _spec(tmp_path, deadline_at=10_000.0)
    quiet = dict(tokens_used=0, stop_requested=False, market_stopped=False)
    assert stop_reason(spec, now=9_100, **quiet) == "deadline"
    assert stop_reason(spec, now=9_099, **quiet) is None

    # two batches in hand (524_288 tokens each): the one trained and the one sampled ahead
    budget = _spec(tmp_path, max_tokens=2_000_000, groups_per_batch=32, group_size=8, max_completion_tokens=2048,
                   deadline_at=1e12)
    assert stop_reason(budget, now=0, tokens_used=951_424, stop_requested=False, market_stopped=False) == "max_tokens"
    assert stop_reason(budget, now=0, tokens_used=951_423, stop_requested=False, market_stopped=False) is None
    assert stop_reason(budget, now=0, tokens_used=0, stop_requested=False, market_stopped=True) == "market_stopped"

    assert stop_reason(budget, now=1e13, tokens_used=10**9, stop_requested=True, market_stopped=True) == "cancel"
    assert stop_reason(budget, now=1e13, tokens_used=10**9, stop_requested=False, market_stopped=True) == \
        "market_stopped"
    assert stop_reason(budget, now=1e13, tokens_used=10**9, stop_requested=False, market_stopped=False) == "deadline"


def test_from_admin_reads_the_row(tmp_path):
    row = {"task_id": "order-tinker-t1", "model": "Qwen/Qwen3-8B", "model_revision": "r", "account": "acme",
           "deadline_at": 12345.0, "max_tokens": 9_000_000, "loop_stop_requested_at": None,
           "lora": {"environments": [{"name": "a", "share_bps": 7000, "max_new_tokens": 512, "thinking": False},
                                     {"name": "b", "share_bps": 3000, "max_new_tokens": 4096, "thinking": False}],
                    "training": {"group_size": 8, "groups_per_batch": 16, "learning_rate": 1e-5, "lora_rank": 16,
                                 "max_completion_tokens": 4096, "temperature": 0.9},
                    "renderer": "qwen3_disable_thinking", "gateway_url": "https://tinker-t1.example"}}
    spec = LoopSpec.from_admin(row, log_root=tmp_path)
    assert spec == LoopSpec(task_id="order-tinker-t1", base_url="https://tinker-t1.example", model="Qwen/Qwen3-8B",
                            renderer="qwen3_disable_thinking", environments=(("a", 7000, 512), ("b", 3000, 4096)),
                            group_size=8, groups_per_batch=16, learning_rate=1e-5, lora_rank=16,
                            max_completion_tokens=4096, temperature=0.9, max_tokens=9_000_000, deadline_at=12345.0,
                            account="acme", log_path=str(tmp_path / "order-tinker-t1"), model_revision="r")


BLOCK = {"episode": {"max_turns": 12, "max_tokens_per_turn": 1024, "max_episode_tokens": 32768},
         "catalogue": {"customer": {"env_id": "customer:acme/tools@" + "c" * 64, "tasks_sha256": "c" * 64}}}


def test_spec_from_admin_carries_episodes(tmp_path):
    agentic = "customer:acme/tools@" + "c" * 64
    row = {"task_id": "order-tinker-t1", "model": "Qwen/Qwen3-8B", "model_revision": "r", "account": "acme",
           "deadline_at": 1.0, "max_tokens": None,
           "lora": {"environments": [{"name": "a", "share_bps": 5000, "max_new_tokens": 512, "thinking": True},
                                     {"name": agentic, "share_bps": 5000, "max_new_tokens": 1024, "thinking": True,
                                      "max_turns": 12, "episode": BLOCK}],
                    "training": {"group_size": 8, "groups_per_batch": 16, "learning_rate": 1e-5, "lora_rank": 16,
                                 "max_completion_tokens": 4096, "temperature": 0.9},
                    "renderer": "qwen3", "gateway_url": "https://tinker-t1.example"}}
    spec = LoopSpec.from_admin(row, log_root=tmp_path)
    assert spec.environments == (("a", 5000, 512), (agentic, 5000, 1024))
    assert spec.episodes == {agentic: BLOCK} and spec.model_revision == "r"
    assert spec.save_every == 1, "an episode step is slow: saved every time"
    row["lora"]["environments"].pop()
    assert LoopSpec.from_admin(row, log_root=tmp_path).save_every == 5
    row["lora"]["training"]["max_completion_tokens"] = 16384
    assert LoopSpec.from_admin(row, log_root=tmp_path).save_every == 1
    path = tmp_path / "spec.json"
    write_spec_file(path, spec, admin_url="http://a", admin_secret=b"s" * 40)
    assert read_spec_file(path)[0] == spec


def test_spec_from_an_older_dict(tmp_path):
    old = _spec(tmp_path).to_dict()
    for key in ("episodes", "model_revision", "versions"):
        old.pop(key)
    spec = LoopSpec.from_dict(old)
    assert spec.episodes == {} and spec.model_revision is None and spec.versions == {}


def test_spec_carries_each_native_envs_registry_version(tmp_path):
    version = "customer:reliquary/a@" + "a" * 64
    row = {"task_id": "order-tinker-t1", "model": "Qwen/Qwen3-8B", "account": None, "deadline_at": 1.0,
           "max_tokens": None,
           "lora": {"environments": [{"name": "a", "share_bps": 5000, "max_new_tokens": 512, "thinking": True,
                                      "version": version},
                                     {"name": "b", "share_bps": 5000, "max_new_tokens": 512, "thinking": True}],
                    "training": {"group_size": 8, "groups_per_batch": 16, "learning_rate": 1e-5, "lora_rank": 16,
                                 "max_completion_tokens": 4096, "temperature": 0.9},
                    "renderer": "qwen3", "gateway_url": "https://tinker-t1.example"}}
    spec = LoopSpec.from_admin(row, log_root=tmp_path)
    assert spec.versions == {"a": version}
    assert LoopSpec.from_dict(spec.to_dict()) == spec
    pytest.importorskip("tinker_cookbook")
    assert json.loads(loop.cookbook_config(spec).dataset_builder.versions) == {"a": version}


def test_an_agentic_order_with_max_tokens_can_start(tmp_path):
    # the worst case of the default block (32 turns, 64k tokens) would reserve ~33M tokens: never reserved
    agentic = "customer:acme/tools@" + "c" * 64
    block = {"episode": {"max_turns": 32, "max_tokens_per_turn": 2048, "max_episode_tokens": 65536}}
    spec = _spec(tmp_path, max_tokens=10_000_000, groups_per_batch=32, group_size=8, max_completion_tokens=2048,
                 deadline_at=1e12, environments=((agentic, 10000, 2048),), episodes={agentic: block})
    quiet = dict(stop_requested=False, market_stopped=False)
    assert stop_reason(spec, now=0, tokens_used=0, **quiet) is None
    # before any measure: a modest estimate per batch (each rollout a few turns of the per-turn cap)
    estimate = 32 * 8 * 2048 * loop.AGENTIC_TURNS_ESTIMATE
    assert stop_reason(spec, now=0, tokens_used=10_000_000 - 2 * estimate, **quiet) == "max_tokens"
    assert stop_reason(spec, now=0, tokens_used=10_000_000 - 2 * estimate - 1, **quiet) is None
    # once measured: two batches of what a step actually spent
    assert stop_reason(spec, now=0, tokens_used=8_000_000, batch_tokens=1_000_000, **quiet) == "max_tokens"
    assert stop_reason(spec, now=0, tokens_used=7_999_999, batch_tokens=1_000_000, **quiet) is None


def test_a_single_turn_mix_keeps_its_reserve(tmp_path):
    spec = _spec(tmp_path, max_tokens=2_000_000, deadline_at=1e12)
    quiet = dict(stop_requested=False, market_stopped=False)
    assert stop_reason(spec, now=0, tokens_used=951_424, batch_tokens=1, **quiet) == "max_tokens"


def test_the_gate_measures_what_a_step_spends(tmp_path):
    spent = [0]
    state = loop._StopState(_spec(tmp_path, deadline_at=1e12), lambda: 0, spent=lambda: spent[0])
    state.gate(0)
    assert state.batch_tokens is None
    spent[0] = 300
    state.gate(1)
    assert state.batch_tokens == 300
    spent[0] = 1000
    state.gate(2)
    assert state.batch_tokens == 700
    spent[0] = 1100
    state.gate(3)
    assert state.batch_tokens == 700          # the larger of the last two steps


def test_cookbook_config_carries_episodes(tmp_path):
    pytest.importorskip("tinker_cookbook")
    agentic = "customer:acme/tools@" + "c" * 64
    spec = _spec(tmp_path, environments=(("a", 5000, 2048), (agentic, 5000, 1024)), episodes={agentic: BLOCK},
                 model_revision="r", group_size=4, groups_per_batch=8)
    builder = loop.cookbook_config(spec).dataset_builder
    assert json.loads(builder.episodes) == {agentic: BLOCK}
    assert builder.task_id == "order-tinker-t1" and builder.model_revision == "r"
    assert builder.max_live_sessions == 2 * 4 * 8      # the batch trained and the one sampled ahead
    assert builder.sessions_file == str(tmp_path / "order-tinker-t1" / "sessions.json")
    assert builder.book_file == str(tmp_path / "order-tinker-t1" / "prompt-book.json"), "kept with the run's resume"


def test_spec_file_roundtrip_and_mode(tmp_path):
    spec = _spec(tmp_path, account="acme", max_tokens=5_000_000,
                 environments=(("a", 6000, 512), ("customer:acme/x@" + "0" * 64, 4000, 1024)))
    path = tmp_path / "state" / "order-tinker-t1" / "spec.json"
    write_spec_file(path, spec, admin_url="http://admin:8080", admin_secret=b"s" * 40)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert set(json.loads(path.read_text())) == {"loop", "admin_url", "admin_secret"}
    assert read_spec_file(path) == (spec, "http://admin:8080", b"s" * 40)


def test_admin_poll_calls_the_loop_poll_route():
    calls = []

    class Admin:
        def json(self, method, path):
            calls.append((method, path))
            return {"tokens_used": 3, "stop_requested": False, "market_stopped": False}

    poll = loop.admin_poll(Admin(), "order-tinker-t1")
    assert asyncio.run(poll())["tokens_used"] == 3
    assert calls == [("GET", "/admin/v1/training/lora/order-tinker-t1/loop-poll")]


def _keep_completer(monkeypatch):
    """``coalesce_cookbook_sampling`` patches the cookbook's completer: put it back after the test."""
    from tinker_cookbook import completers

    monkeypatch.setattr(completers.TinkerTokenCompleter, "__call__", completers.TinkerTokenCompleter.__call__)
    from tinker_cookbook.rl import train

    async def fake_step(config, i_batch, *args, **kwargs):     # the fake runs call it as the cookbook does
        return None, {}

    monkeypatch.setattr(train, "do_train_step_and_get_sampling_client", fake_step)


def test_run_loop_saves_final_on_stop(tmp_path, monkeypatch):
    pytest.importorskip("tinker_cookbook")
    import tinker
    from tinker_cookbook.rl import train

    _keep_completer(monkeypatch)
    events = []

    def done(path):
        async def result():
            return SimpleNamespace(path=path)
        return result()

    class FakeTraining:
        def save_state(self, name, ttl_seconds=None):
            events.append(("save_state", name))
            return done(f"tinker://m/weights/{name}")

        def save_weights_for_sampler(self, name, ttl_seconds=None):
            events.append(("save_weights_for_sampler", name))
            return done(f"tinker://m/sampler_weights/{name}")

    class FakeService:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            events.append(("close",))

        async def create_lora_training_client(self, base_model, rank=32, user_metadata=None):
            return FakeTraining()

    seen = {}

    async def fake_main(config):
        seen["config"] = config
        with tinker.ServiceClient(base_url=config.base_url) as service:
            await service.create_lora_training_client(config.model_name, rank=config.lora_rank)
            while True:
                await asyncio.sleep(0.01)

    polls = []

    async def poll():
        polls.append(1)
        return {"tokens_used": 0, "stop_requested": len(polls) >= 2, "market_stopped": False}

    monkeypatch.setattr(train, "main", fake_main)
    monkeypatch.setattr(tinker, "ServiceClient", FakeService)
    spec = _spec(tmp_path, deadline_at=1e12)
    originals = dict(FakeService.__dict__)
    assert asyncio.run(loop.run_loop(spec, api_key="tml-x", poll=poll, every_s=0.02, step_grace_s=0.05)) == "cancel"
    saves = [e for e in events if e[0] != "close"]
    assert sorted(saves) == [("save_state", "final"), ("save_weights_for_sampler", "final")]
    assert events[-1] == ("close",), "the session stays open until the final save is made"
    record = json.loads((tmp_path / "order-tinker-t1" / "checkpoints.jsonl").read_text().splitlines()[-1])
    assert record["name"] == "final" and record["final"] is True
    config = seen["config"]
    assert (config.max_tokens, config.save_every, config.eval_every, config.recipe_name, config.log_path) == \
        (2048, 5, 0, "reliquary_lora_rl", spec.log_path)
    assert dict(FakeService.__dict__) == originals, "the client class is put back as it was"


def test_run_loop_resumes_from_checkpoint_record(tmp_path, monkeypatch):
    pytest.importorskip("tinker_cookbook")
    import tinker
    from tinker_cookbook import checkpoint_utils
    from tinker_cookbook.rl import train

    _keep_completer(monkeypatch)
    spec = _spec(tmp_path, deadline_at=1e12)
    log = tmp_path / "order-tinker-t1"
    log.mkdir()
    (log / "checkpoints.jsonl").write_text(json.dumps(
        {"name": "000010", "batch": 10, "epoch": 0, "final": False, "state_path": "tinker://m/weights/000010",
         "sampler_path": "tinker://m/sampler_weights/000010"}) + "\n")

    class Sentinel(Exception):
        pass

    calls = []

    class FakeService:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def create_lora_training_client(self, *args, **kwargs):
            calls.append(("create_lora_training_client", args))
            raise Sentinel

        def create_training_client_from_state_with_optimizer(self, path, **kwargs):
            calls.append(("create_training_client_from_state_with_optimizer", path))
            raise Sentinel

    async def no_check(*args, **kwargs):
        return None

    async def poll():
        return {"tokens_used": 0, "stop_requested": False, "market_stopped": False}

    monkeypatch.setattr(tinker, "ServiceClient", FakeService)
    monkeypatch.setattr(checkpoint_utils, "check_renderer_name_for_checkpoint_async", no_check)
    monkeypatch.setattr(train, "fetch_model_pricing", lambda *args, **kwargs: None)
    with pytest.raises(Sentinel):
        asyncio.run(loop.run_loop(spec, api_key="tml-x", poll=poll, every_s=0.05))
    assert calls == [("create_training_client_from_state_with_optimizer", "tinker://m/weights/000010")]


def test_cli_exit_codes(tmp_path, monkeypatch):
    path = tmp_path / "spec.json"
    write_spec_file(path, _spec(tmp_path), admin_url="http://admin", admin_secret=b"s" * 40)
    monkeypatch.setenv("TINKER_API_KEY", "tml-loop")
    outcomes = {"ok": "cancel", "save": loop.FinalSaveFailed("no"), "other": RuntimeError("boom")}
    codes = {}
    for case, outcome in outcomes.items():
        async def fake_run(spec, *, api_key, poll, every_s=15.0, outcome=outcome):
            assert api_key == "tml-loop"
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(loop, "run_loop", fake_run)
        codes[case] = loop.main(["--spec", str(path)])
    assert codes == {"ok": 0, "save": 3, "other": 1}


def test_run_loop_stops_at_the_deadline_while_the_admin_is_down(tmp_path, monkeypatch):
    pytest.importorskip("tinker_cookbook")
    import tinker
    from tinker_cookbook.rl import train

    _keep_completer(monkeypatch)
    saved = []

    class FakeTraining:
        def save_state(self, name, ttl_seconds=None):
            saved.append(name)

            async def result():
                return SimpleNamespace(path=f"tinker://m/weights/{name}")
            return result()

        save_weights_for_sampler = save_state

    class FakeService:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        async def create_lora_training_client(self, *args, **kwargs):
            return FakeTraining()

    async def fake_main(config):
        with tinker.ServiceClient() as service:
            await service.create_lora_training_client(config.model_name)
            while True:
                await asyncio.sleep(0.01)

    async def poll():
        raise ConnectionError("admin down")

    monkeypatch.setattr(train, "main", fake_main)
    monkeypatch.setattr(tinker, "ServiceClient", FakeService)
    spec = _spec(tmp_path, deadline_at=0.0)
    assert asyncio.run(loop.run_loop(spec, api_key="tml-x", poll=poll, every_s=0.02, step_grace_s=0.05)) == \
        "deadline"
    assert saved == ["final", "final"]


def _fake_envs(monkeypatch):
    from tinker_cookbook import renderers, tokenizer_utils

    from reliquary.lora_rl import registry_rl

    class SingleTurn:
        def __len__(self):
            return 4

        def get_problem(self, i):
            return {"prompt": f"p{i}"}

        def compute_reward(self, problem, completion):
            return 0.0

    monkeypatch.setattr(registry_rl, "load_single_turn",
                        lambda names, *, account=None, versions=None: {n: SingleTurn() for n in names})
    monkeypatch.setattr(tokenizer_utils, "get_tokenizer", lambda name: object())
    monkeypatch.setattr(renderers, "get_renderer", lambda name, tokenizer: object())


def _fake_service(events, *, save_hangs=False):
    async def saved(path):
        if save_hangs:
            await asyncio.Event().wait()        # a save stuck behind a lost request turn
        return SimpleNamespace(path=path)

    class FakeTraining:
        def save_state(self, name, ttl_seconds=None):
            events.append(("save_state", name))
            return asyncio.ensure_future(saved(f"tinker://m/weights/{name}"))   # a request future

        def save_weights_for_sampler(self, name, ttl_seconds=None):
            events.append(("save_weights_for_sampler", name))
            return asyncio.ensure_future(saved(f"tinker://m/sampler_weights/{name}"))   # a request future

    class FakeService:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            events.append(("close",))

        async def create_lora_training_client(self, *args, **kwargs):
            return FakeTraining()

    return FakeService


def _last_record(spec):
    return json.loads((Path(spec.log_path) / "checkpoints.jsonl").read_text().splitlines()[-1])


def test_a_stop_ends_the_run_between_two_steps(tmp_path, monkeypatch):
    pytest.importorskip("tinker_cookbook")
    import tinker
    from tinker_cookbook.rl import train

    _keep_completer(monkeypatch)
    _fake_envs(monkeypatch)
    events, steps = [], []

    async def fake_main(config):
        with tinker.ServiceClient() as service:
            await service.create_lora_training_client(config.model_name)
            dataset, _ = await config.dataset_builder()
            for i in range(1000):
                await train.do_train_step_and_get_sampling_client(config, i)
                steps.append(("start", i))
                await asyncio.sleep(0.05)       # a step: sampling, forward_backward, optim_step
                steps.append(("end", i))

    polls = []

    async def poll():
        polls.append(1)
        return {"tokens_used": 0, "stop_requested": len(polls) >= 2, "market_stopped": False}

    monkeypatch.setattr(train, "main", fake_main)
    monkeypatch.setattr(tinker, "ServiceClient", _fake_service(events))
    spec = _spec(tmp_path, deadline_at=1e12)
    reason = asyncio.run(asyncio.wait_for(
        loop.run_loop(spec, api_key="tml-x", poll=poll, every_s=0.02, step_grace_s=60.0), timeout=10))
    assert reason == "cancel"
    started = [i for kind, i in steps if kind == "start"]
    assert started == [i for kind, i in steps if kind == "end"], "no step is cut in half"
    assert _last_record(spec)["batch"] == started[-1] + 1
    assert [e for e in events if e[0] != "close"] == [("save_state", "final"), ("save_weights_for_sampler", "final")]


@pytest.mark.parametrize("save_hangs", [False, True])
def test_a_step_that_never_ends_is_cancelled_and_the_save_is_bounded(tmp_path, monkeypatch, save_hangs):
    pytest.importorskip("tinker_cookbook")
    import tinker
    from tinker_cookbook.rl import train

    _keep_completer(monkeypatch)
    _fake_envs(monkeypatch)
    events = []

    async def fake_main(config):
        with tinker.ServiceClient() as service:
            await service.create_lora_training_client(config.model_name)
            dataset, _ = await config.dataset_builder()
            await train.do_train_step_and_get_sampling_client(config, 0)
            await asyncio.Event().wait()        # a training request that never returns

    async def poll():
        return {"tokens_used": 0, "stop_requested": True, "market_stopped": False}

    monkeypatch.setattr(train, "main", fake_main)
    monkeypatch.setattr(tinker, "ServiceClient", _fake_service(events, save_hangs=save_hangs))
    spec = _spec(tmp_path, deadline_at=1e12)
    run = loop.run_loop(spec, api_key="tml-x", poll=poll, every_s=0.02, step_grace_s=0.05, save_timeout_s=0.2)
    if save_hangs:
        with pytest.raises(loop.FinalSaveFailed):
            asyncio.run(asyncio.wait_for(run, timeout=10))
    else:
        assert asyncio.run(asyncio.wait_for(run, timeout=10)) == "cancel"
        assert _last_record(spec)["name"] == "final"
    assert ("save_state", "final") in events


@pytest.mark.parametrize(("resumed", "stop_batch"), [(0, 2), (50, 0)])
def test_the_local_token_count_stops_before_a_stale_poll(tmp_path, monkeypatch, resumed, stop_batch):
    pytest.importorskip("tinker_cookbook")
    import tinker
    from tinker_cookbook import completers
    from tinker_cookbook.rl import train

    _keep_completer(monkeypatch)
    _fake_envs(monkeypatch)
    events, sampled = [], []

    class Sampler:
        async def sample(self, *, prompt, num_samples, sampling_params):
            seqs = [tinker.SampledSequence(stop_reason="length", sequence_id=f"s{i}", _tokens_list=[7] * 16,
                                           _logprobs_list=[-0.1] * 16) for i in range(num_samples)]
            sampled.append(16 * num_samples)
            return tinker.SampleResponse(sequences=seqs)

    async def fake_main(config):
        with tinker.ServiceClient() as service:
            await service.create_lora_training_client(config.model_name)
            dataset, _ = await config.dataset_builder()
            completer = completers.TinkerTokenCompleter(sampling_client=Sampler(), max_tokens=16)
            for i in range(1000):
                await train.do_train_step_and_get_sampling_client(config, i)
                await asyncio.gather(*[completer(tinker.ModelInput.from_ints([1, 2]), stop=[9]) for _ in range(2)])
                await asyncio.sleep(0.03)

    async def poll():
        return {"tokens_used": 0, "stop_requested": False, "market_stopped": False}   # stale: nothing verified yet

    spec = _spec(tmp_path, deadline_at=1e12, max_tokens=100, groups_per_batch=1, group_size=2,
                 max_completion_tokens=16, environments=(("a", 10000, 16),))
    if resumed:
        Path(spec.log_path).mkdir(parents=True)
        (Path(spec.log_path) / "checkpoints.jsonl").write_text(json.dumps(
            {"name": "000010", "batch": 10, "state_path": "tinker://m/weights/000010",
             "cumulative_tokens": {"sampled": resumed}}) + "\n")
    monkeypatch.setattr(train, "main", fake_main)
    monkeypatch.setattr(tinker, "ServiceClient", _fake_service(events))
    reason = asyncio.run(asyncio.wait_for(
        loop.run_loop(spec, api_key="tml-x", poll=poll, every_s=0.02, step_grace_s=60.0), timeout=10))
    assert reason == "max_tokens"
    assert _last_record(spec)["batch"] == stop_batch
    assert resumed + sum(sampled) <= spec.max_tokens, "the order stays within its budget"


def test_the_worst_stop_path_fits_the_final_save_margin():
    # the stop seen one poll late, the grace, one more wait, the cancel's unwinding, the save
    every_s = 15.0
    worst = (every_s + loop.POLL_TIMEOUT_S) + loop.STEP_GRACE_S + every_s + loop.CANCEL_WAIT_S + loop.SAVE_TIMEOUT_S
    assert worst <= loop.FINAL_SAVE_MARGIN_S
    assert worst <= 900.0                       # the platform's LORA_LOOP_STOP_WAIT_S after a cancel


@pytest.mark.parametrize("save_hangs", [False, True])
def test_a_cancelled_step_that_does_not_unwind_still_gets_the_save(tmp_path, monkeypatch, save_hangs):
    # was InvalidStateError (exit 1): the save is tried, and its failure is exit 3's FinalSaveFailed
    pytest.importorskip("tinker_cookbook")
    import tinker
    from tinker_cookbook.rl import train

    _keep_completer(monkeypatch)
    _fake_envs(monkeypatch)
    events = []

    async def fake_main(config):
        with tinker.ServiceClient() as service:
            await service.create_lora_training_client(config.model_name)
            dataset, _ = await config.dataset_builder()
            await train.do_train_step_and_get_sampling_client(config, 0)
            try:
                await asyncio.Event().wait()    # a training request that never returns
            except asyncio.CancelledError:
                await asyncio.sleep(0.5)        # and a slow unwind, past the cancel wait

    async def poll():
        return {"tokens_used": 0, "stop_requested": True, "market_stopped": False}

    monkeypatch.setattr(train, "main", fake_main)
    monkeypatch.setattr(tinker, "ServiceClient", _fake_service(events, save_hangs=save_hangs))
    spec = _spec(tmp_path, deadline_at=1e12)
    run = loop.run_loop(spec, api_key="tml-x", poll=poll, every_s=0.02, step_grace_s=0.05, save_timeout_s=0.2,
                        cancel_wait_s=0.05)
    if save_hangs:
        with pytest.raises(loop.FinalSaveFailed):
            asyncio.run(asyncio.wait_for(run, timeout=10))
    else:
        assert asyncio.run(asyncio.wait_for(run, timeout=10)) == "cancel"
        assert _last_record(spec)["name"] == "final"
    assert ("save_state", "final") in events


def test_prunable_keeps_the_newest_periodic_saves_and_final():
    records = [{"name": f"{s:06d}", "batch": s, "state_path": f"tinker://m/weights/{s:06d}",
                "sampler_path": f"tinker://m/sampler_weights/{s:06d}"} for s in (10, 20, 30, 40, 50)]
    records.append({"name": "final", "final": True, "state_path": "tinker://m/weights/final"})
    assert loop.prunable(records, 3) == ["tinker://m/weights/000010", "tinker://m/sampler_weights/000010",
                                         "tinker://m/weights/000020", "tinker://m/sampler_weights/000020"]
    # a resume under another model re-saves a name: the newest record of that name is the one kept
    records.append({"name": "000050", "batch": 50, "state_path": "tinker://n/weights/000050"})
    assert "tinker://n/weights/000050" not in loop.prunable(records, 1)
    assert loop.prunable(records[:2], 3) == []


def test_the_loop_deletes_its_old_periodic_saves(tmp_path, monkeypatch):
    # I1: the market's per-order caps; deletes go through the gateway, which removes the market's copy first
    pytest.importorskip("tinker_cookbook")
    import tinker
    from tinker_cookbook.rl import train

    from reliquary.tinker_market.checkpoints import MANAGED_PERIODIC_KEPT

    _keep_completer(monkeypatch)
    _fake_envs(monkeypatch)
    events, deleted, attempts = [], [], []

    class Gone(Exception):
        status_code = 404

    def delete(path):
        attempts.append(path)
        if path.endswith("sampler_weights/000010"):
            raise Gone(path)                    # already gone: done all the same
        deleted.append(path)

    async def fake_main(config):
        with tinker.ServiceClient() as service:
            await service.create_lora_training_client(config.model_name)
            dataset, _ = await config.dataset_builder()
            for i in range(1000):
                await train.do_train_step_and_get_sampling_client(config, i)
                await asyncio.sleep(0.03)
                if i % 2 == 1 and i < 12:       # a periodic save
                    name = f"{(i + 1) * 10:06d}"
                    with open(Path(config.log_path) / "checkpoints.jsonl", "a") as f:
                        f.write(json.dumps({"name": name, "batch": i + 1,
                                            "state_path": f"tinker://m/weights/{name}",
                                            "sampler_path": f"tinker://m/sampler_weights/{name}"}) + "\n")

    polls = []

    async def poll():
        polls.append(1)
        return {"tokens_used": 0, "stop_requested": len(polls) >= 40, "market_stopped": False}

    monkeypatch.setattr(train, "main", fake_main)
    monkeypatch.setattr(tinker, "ServiceClient", _fake_service(events))
    spec = _spec(tmp_path, deadline_at=1e12)
    reason = asyncio.run(asyncio.wait_for(loop.run_loop(spec, api_key="tml-x", poll=poll, every_s=0.02,
                                                        step_grace_s=60.0, delete_checkpoint=delete), timeout=20))
    assert reason == "cancel"
    names = [f"{s:06d}" for s in range(20, 140, 20)]
    old = names[:-MANAGED_PERIODIC_KEPT]
    expected = {f"tinker://m/{k}/{n}" for n in old for k in ("weights", "sampler_weights")}
    assert set(attempts) == expected and len(attempts) == len(expected), "each old save once, none kept or final"
    assert not any("final" in p for p in attempts)
    # a restarted loop does not delete them again
    pruner = loop._Pruner(spec.log_path, delete, MANAGED_PERIODIC_KEPT)
    assert pruner.due() == []


def test_the_loop_trains_asynchronously_with_a_verified_loss(tmp_path):
    pytest.importorskip("tinker_cookbook")
    config = loop.cookbook_config(_spec(tmp_path))
    assert config.async_config is not None, "no synchronous mode"
    assert config.async_config.sampling_steps_ahead == loop.SAMPLING_STEPS_AHEAD == 1
    assert config.async_config.groups_per_batch == 32
    assert config.async_config.inflight_weight_updates is False, "a market job samples one adapter"
    # the gateway verifies (and pays) miner samples only under its substituted losses
    assert config.training_loss_fn() in ("importance_sampling", "ppo", "cispo", "dro", "gspo")
    assert config.training_loss_fn() == "ppo"
    # constant groups train: their turns are verified (and paid) like any other
    assert config.remove_constant_reward_groups is False


def _created_lora_kwargs(tmp_path, monkeypatch, model):
    """The keyword arguments the loop's training client is created with, for a spec on ``model``."""
    pytest.importorskip("tinker_cookbook")
    import tinker
    from tinker_cookbook.rl import train

    _keep_completer(monkeypatch)
    created = []

    def done(path):
        async def result():
            return SimpleNamespace(path=path)
        return result()

    class FakeTraining:
        def save_state(self, name, ttl_seconds=None):
            return done(f"tinker://m/weights/{name}")

        def save_weights_for_sampler(self, name, ttl_seconds=None):
            return done(f"tinker://m/sampler_weights/{name}")

    class FakeService:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        async def create_lora_training_client(self, base_model, rank=32, **kwargs):
            created.append(kwargs)
            return FakeTraining()

    async def fake_main(config):
        with tinker.ServiceClient(base_url=config.base_url) as service:
            await service.create_lora_training_client(config.model_name, rank=config.lora_rank)
            while True:
                await asyncio.sleep(0.01)

    polls = []

    async def poll():
        polls.append(1)
        return {"tokens_used": 0, "stop_requested": len(polls) >= 2, "market_stopped": False}

    monkeypatch.setattr(train, "main", fake_main)
    monkeypatch.setattr(tinker, "ServiceClient", FakeService)
    spec = _spec(tmp_path, model=model, deadline_at=1e12)
    asyncio.run(loop.run_loop(spec, api_key="tml-x", poll=poll, every_s=0.02, step_grace_s=0.05))
    return created


def test_native_target_family_trains_no_unembed(tmp_path, monkeypatch):
    # Qwen4's gateway serves native targets without the LM head and refuses train_unembed=True (the cookbook default).
    assert _created_lora_kwargs(tmp_path, monkeypatch, "Qwen/Qwen4-35B-A3B") == [{"train_unembed": False}]


def test_bridge_family_keeps_the_cookbook_default(tmp_path, monkeypatch):
    assert _created_lora_kwargs(tmp_path, monkeypatch, "Qwen/Qwen3-8B") == [{}]


def test_real_cookbook_metrics_and_configuration_without_sampling(tmp_path, monkeypatch):
    pytest.importorskip("tinker_cookbook")
    from tinker_cookbook.rl import train
    from tinker_cookbook.rl.metric_util import compute_trajectory_metrics
    from tinker_cookbook.rl.types import TrajectoryGroup

    from reliquary.lora_rl.metrics import map_row, step_configuration

    spec = _spec(tmp_path, account="private-account", max_tokens=123456,
                 environments=(("code", 5000, 256), ("math", 5000, 1024)), group_size=2)
    config = loop.cookbook_config(spec)
    fields = step_configuration(config, spec.max_tokens)
    assert "reliquary/config/rollout.max_new_tokens" not in fields
    assert "private-account" not in json.dumps(fields)
    # A homogeneous batch from a mixed curriculum has only env/all in cookbook 0.8.
    def trajectory(reward, size):
        action = SimpleNamespace(tokens=range(size), prompt_cache_hit_tokens=0)
        step = SimpleNamespace(reward=reward, ac=action, ob=SimpleNamespace(length=3),
                               metrics={"correct": float(reward == 1)})
        return SimpleNamespace(transitions=[step])

    group = TrajectoryGroup(trajectories_G=[trajectory(0.5, 6), trajectory(0.0, 4)],
                            final_rewards_G=[0.0, 0.0], metrics_G=[{}, {}])
    builders = [SimpleNamespace(logging_tags=lambda: ["code"])]
    sampler = object()
    events = []

    async def update(config, i_batch, *args, **kwargs):
        return sampler, compute_trajectory_metrics([group], [["code"]])

    def drop(trajectory_group, *args, **kwargs):
        return None

    monkeypatch.setattr(train, loop._StepGate.NAME, update)
    monkeypatch.setattr(train, "drop_constant_reward_group", drop)
    times = iter([1.0, 2.0, 5.0, 7.0])
    monkeypatch.setattr(loop, "time", SimpleNamespace(monotonic=lambda: next(times), time=lambda: 1234.0))

    async def run():
        with loop._StepGate(train, events.append, max_tokens=spec.max_tokens):
            train.drop_constant_reward_group(group)
            train.drop_constant_reward_group(None)
            client, first = await train.do_train_step_and_get_sampling_client(
                config, 0, None, None, None, None, builders, [group])
            assert client is sampler
            _, second = await train.do_train_step_and_get_sampling_client(
                config, 1, rollout_loops_P=builders, trajectory_groups_P=[group])
        return first, second

    first, second = asyncio.run(run())
    assert events == [0, 1] and train.drop_constant_reward_group is drop
    assert train.do_train_step_and_get_sampling_client is update
    assert "reliquary/step_s" not in first and first["reliquary/groups_rejected"] == 1
    assert first["reliquary/observed_at"] == 1234
    assert first["reliquary/config/model.lora_rank"] == 32
    assert first["reliquary/config/limits.max_tokens"] == 123456
    assert first["reliquary/config/repro.data_seed"] == 0
    assert first["reliquary/config/rollout.samples_per_prompt"] == 2
    assert "env/code/reward/total" not in second
    step, values = map_row({**second, "training_client/step": 1}, ["code", "math"])
    assert step == 1
    assert values["async/step_s"] == 5 and values["async/wait_s"] == 3
    assert values["async/completion_tokens"] == 10 and values["async/completion_tokens_per_s"] == 2
    assert values["async/groups_accepted"] == 1 and values["async/groups_rejected"] == 0
    assert values["train/reward"] == values["train/env/code/reward_mean"] == 0.25
    assert values["train/env/code/reward_nonzero_ratio"] == 0.5
    assert values["train/env/code/correct_ratio"] == 0
    assert not any("math" in k for k in values)


def test_the_loops_failure_reaches_the_log_after_bittensor_muted_it(tmp_path, monkeypatch, caplog):
    # bittensor's import sets every logger that exists then to CRITICAL: the loop's "the loop failed" was lost.
    import logging

    path = tmp_path / "spec.json"
    write_spec_file(path, _spec(tmp_path), admin_url="http://admin", admin_secret=b"s" * 40)
    monkeypatch.setenv("TINKER_API_KEY", "tml-loop")

    async def fake_run(spec, *, api_key, poll, every_s=15.0):
        raise RuntimeError("boom")

    monkeypatch.setattr(loop, "run_loop", fake_run)
    monkeypatch.setattr(loop.logger, "level", logging.CRITICAL)
    with caplog.at_level(logging.INFO):
        assert loop.main(["--spec", str(path)]) == 1
    assert any(r.name == loop.logger.name and "the loop failed" in r.getMessage() for r in caplog.records)


def test_a_cancellation_that_ends_the_loop_is_logged(tmp_path, monkeypatch, caplog):
    # An exit code 1 with nothing in the log: a BaseException went past ``except Exception``.
    import logging

    path = tmp_path / "spec.json"
    write_spec_file(path, _spec(tmp_path), admin_url="http://admin", admin_secret=b"s" * 40)
    monkeypatch.setenv("TINKER_API_KEY", "tml-loop")

    async def fake_run(spec, *, api_key, poll, every_s=15.0):
        raise asyncio.CancelledError()

    monkeypatch.setattr(loop, "run_loop", fake_run)
    with caplog.at_level(logging.INFO), pytest.raises(asyncio.CancelledError):
        loop.main(["--spec", str(path)])
    assert any("the loop ended on CancelledError" in r.getMessage() for r in caplog.records)
