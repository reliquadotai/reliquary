"""Agentic RL on the managed loop: the bridge between the cookbook's env and the shared episode runner, the episode
player on the loop's sandbox sessions, and the cookbook classes (with fakes: no sandbox, no gateway)."""
from __future__ import annotations

import asyncio
import importlib.util
from types import SimpleNamespace

import pytest

from reliquary.lora_rl import agentic_rl
from reliquary.lora_rl.agentic_rl import EpisodeBridge, EpisodePlayer, episode_reward

def run(coro):
    return asyncio.run(coro)


def graded(reward):
    return SimpleNamespace(error=None, final={"body": {"status": "graded", "reward": reward}},
                           transcript={"t": 1})


# -- the bridge ----------------------------------------------------------------------------------------------------

def test_bridge_plays_two_turns_then_reward():
    async def main():
        seen = []

        async def play(bridge):
            tokens, reason = await bridge.turn([1, 2], [9])
            seen.append((tokens, reason))
            tokens, reason = await bridge.turn([1, 2, *tokens, 5], [9])
            seen.append((tokens, reason))
            return 0.75

        bridge = EpisodeBridge(play)
        assert await bridge.start() == ("prompt", [1, 2], [9])
        assert await bridge.step([3], "stop") == ("prompt", [1, 2, 3, 5], [9])
        assert await bridge.step([6], "length") == ("done", 0.75)
        assert seen == [([3], "stop"), ([6], "length")]

    run(main())


def test_bridge_failed_episode_is_none():
    async def main():
        async def play(bridge):
            await bridge.turn([1], [9])
            raise RuntimeError("box failed")

        bridge = EpisodeBridge(play)
        assert (await bridge.start())[0] == "prompt"
        assert await bridge.step([2], "stop") == ("done", None)

    run(main())


def test_bridge_episode_ending_before_a_prompt():
    async def main():
        async def play(bridge):
            return None                 # no session

        assert await EpisodeBridge(play).start() == ("done", None)

    run(main())


def test_bridge_step_after_the_episode_gave_up_mid_turn():
    async def main():
        async def play(bridge):
            try:
                async with asyncio.timeout(0.01):
                    await bridge.turn([1], [9])
            except TimeoutError:
                return None             # the runner's wall deadline while the cookbook sampled

        bridge = EpisodeBridge(play)
        assert (await bridge.start())[0] == "prompt"
        await asyncio.sleep(0.05)
        assert await bridge.step([2], "stop") == ("done", None)

    run(main())


def test_bridge_close_cancels():
    async def main():
        cancelled = []

        async def play(bridge):
            try:
                await bridge.turn([1], [9])
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

        bridge = EpisodeBridge(play)
        await bridge.start()
        await bridge.close()
        await bridge.close()            # idempotent
        assert cancelled == [True]

    run(main())


# -- the player ----------------------------------------------------------------------------------------------------

class Sessions:
    def __init__(self, answers):
        self.answers, self.opened, self.closed = list(answers), [], []

    async def open(self, job_id, prompt_index, episode_id):
        self.opened.append((job_id, prompt_index, episode_id))
        return self.answers.pop(0)

    async def close(self, session_id, transcript, *, kept):
        self.closed.append((session_id, transcript, kept))
        return "closed"


GRANT = SimpleNamespace(session_id="s1", token={"t": "secret"}, gateway_url="https://gw")


class Renderer:
    stop_ids = frozenset({9, 8})


class Runner:
    """Plays ``turns`` prompts through ``generate``, then answers ``result``."""

    def __init__(self, keep, prompts, result):
        self.keep, self.prompts, self.result = keep, prompts, result
        self.turns = []

    async def run(self, *, token, prompt, generate):
        self.keep(Renderer())
        self.token, self.prompt = token, prompt
        for ids in self.prompts:
            self.turns.append(await generate(ids, None))
        return self.result


def player(sessions, runner_box, *, prompts=((1, 2),), result=None, **kw):
    def factory(grant, keep):
        runner = runner_box["runner"] = Runner(keep, prompts, result or graded(1.0))
        return runner

    kw.setdefault("make_turn", lambda renderer, prompt, tokens, reason: (tuple(prompt), tuple(tokens), reason))
    kw.setdefault("overlong", lambda message: OverflowError(message))
    return EpisodePlayer(sessions=sessions, runner_factory=factory, job_id="order-tinker-t1.v_x",
                         prompt_of=lambda i: f"task {i}", max_episode_tokens=100, **kw)


class Agent:
    """Answers each prompt of a bridge with fixed tokens, as the cookbook's policy would."""

    def __init__(self, tokens=(7,)):
        self.tokens, self.prompts = list(tokens), []

    async def drive(self, bridge):
        event = await bridge.start()
        while event[0] == "prompt":
            self.prompts.append(event)
            event = await bridge.step(self.tokens, "stop")
        return event


def test_player_reward_from_graded_final():
    async def main():
        sessions, box = Sessions([GRANT]), {}
        p = player(sessions, box, result=graded(0.5))
        agent = Agent()
        event = await agent.drive(EpisodeBridge(lambda bridge: p.play(3, bridge)))
        assert event == ("done", 0.5)
        assert agent.prompts == [("prompt", [1, 2], [8, 9])]
        assert box["runner"].turns == [((1, 2), (7,), "stop")]
        assert box["runner"].prompt == "task 3" and box["runner"].token == {"t": "secret"}
        assert sessions.opened[0][:2] == ("order-tinker-t1.v_x", 3)
        assert sessions.closed == [("s1", {"t": 1}, False)]

    run(main())


def ended(status=None, *, stop="agent_completed", error=None, reward=None):
    body = {} if status is None else {"status": status, "reward": reward}
    return SimpleNamespace(error=error, stop=stop, final={"body": body} if body else {}, transcript=None)


def test_episode_reward_needs_a_graded_final():
    assert episode_reward(graded(1.0)) == 1.0
    assert episode_reward(None) is None
    assert episode_reward(ended("graded", error="boom", reward=1.0)) is None
    assert episode_reward(ended()) is None
    assert episode_reward(ended("box_failed")) is None
    assert episode_reward(ended("expired", stop="episode_closed")) is None


def test_limit_ends_score_zero():
    # a budget the model spent, its context full, the loop's wall cap: a finished rollout scored 0
    assert episode_reward(ended("budget_exhausted", stop="episode_closed")) == 0.0
    assert episode_reward(ended("budget_exhausted", stop="agent_completed")) is None
    assert episode_reward(ended("graded", stop="context_length", reward=1.0)) == 0.0
    from reliquary.agentic.runner import WALL_STOPPED

    assert episode_reward(ended("graded", error=WALL_STOPPED, reward=1.0)) == 0.0
    assert episode_reward(ended(error=WALL_STOPPED)) == 0.0


def test_player_ungraded_final_fails():
    async def main():
        sessions = Sessions([GRANT])
        bad = SimpleNamespace(error=None, final={"body": {"status": "box_failed"}}, transcript=None)
        event = await Agent().drive(EpisodeBridge(lambda bridge: player(sessions, {}, result=bad).play(0, bridge)))
        assert event == ("done", None)
        assert sessions.closed == [("s1", None, False)]

    run(main())


def test_player_waits_on_capacity_then_plays():
    async def main():
        slept = []

        async def sleep(s):
            slept.append(s)

        busy = SimpleNamespace(token=None, reason="sandbox_capacity", retry_after=7)
        sessions = Sessions([busy, GRANT])
        p = player(sessions, {}, sleep=sleep)
        assert await Agent().drive(EpisodeBridge(lambda bridge: p.play(0, bridge))) == ("done", 1.0)
        assert slept == [7]
        # each attempt is a fresh request (the issuer answers a resent request id with its first answer)
        assert len({episode for _, _, episode in sessions.opened}) == 2

    run(main())


def test_player_capacity_wait_is_bounded():
    async def main():
        now = [0.0]

        async def sleep(s):
            now[0] += s

        busy = SimpleNamespace(token=None, reason="live_cap", retry_after=None)
        p = player(Sessions([busy] * 100), {}, sleep=sleep, clock=lambda: now[0], open_wait_s=25)
        assert await Agent().drive(EpisodeBridge(lambda bridge: p.play(0, bridge))) == ("done", None)
        assert now[0] <= 25

    run(main())


def test_player_permanent_refusal_fails():
    async def main():
        refused = SimpleNamespace(token=None, reason="prompt_mismatch", retry_after=None)
        sessions = Sessions([refused])
        p = player(sessions, {})
        assert await Agent().drive(EpisodeBridge(lambda bridge: p.play(0, bridge))) == ("done", None)
        assert len(sessions.opened) == 1 and sessions.closed == []

    run(main())


def test_player_overlong_prompt_stops_the_episode():
    async def main():
        sessions = Sessions([GRANT])

        class Overlong(Runner):
            async def run(self, *, token, prompt, generate):
                self.keep(Renderer())
                with pytest.raises(OverflowError):
                    await generate(list(range(99)), None)     # 1 token of room under 100: never sampled
                return graded(0.0)

        def factory(grant, keep):
            return Overlong(keep, (), None)

        p = EpisodePlayer(sessions=sessions, runner_factory=factory, job_id="j", prompt_of=lambda i: None,
                          max_episode_tokens=100, overlong=lambda m: OverflowError(m), make_turn=None)
        agent = Agent()
        assert await agent.drive(EpisodeBridge(lambda bridge: p.play(0, bridge))) == ("done", 0.0)
        assert agent.prompts == []

    run(main())


# -- the session terms -----------------------------------------------------------------------------------------------

@pytest.fixture
def sandbox_modules(monkeypatch):
    """The real session types, or stand-ins where the sandbox client is not installed."""
    if importlib.util.find_spec("reliquary_sandbox") is not None:
        from reliquary.sandbox.sessions import Refusal, SandboxPolicy
        return Refusal, SandboxPolicy
    import sys
    from dataclasses import dataclass
    from types import ModuleType

    @dataclass(frozen=True)
    class Refusal:
        reason: str
        detail: dict
        retry_after: int | None = None

    @dataclass(frozen=True)
    class SandboxPolicy:
        io_timeout_s: int = 10
        retry_after_s: int = 10
        open_window_s: int = 900

    sessions = ModuleType("reliquary.sandbox.sessions")
    sessions.Refusal, sessions.EngagementTerms = Refusal, lambda **kw: SimpleNamespace(**kw)
    sessions.session_tools_version = lambda tools: None
    sessions.token_validity_s = lambda window, wall, prepare=None: int(window) + int(wall) + 720
    engagements = ModuleType("reliquary.sandbox.rl_engagements")
    engagements.MAX_SESSION_SPAN_S = 86_400
    monkeypatch.setitem(sys.modules, "reliquary.sandbox.sessions", sessions)
    monkeypatch.setitem(sys.modules, "reliquary.sandbox.rl_engagements", engagements)
    return Refusal, SandboxPolicy


def test_engagement_terms_from_the_block(sandbox_modules):
    from reliquary.lora_rl.agentic_rl import LoopEngagements, LoopEnvView

    Refusal, SandboxPolicy = sandbox_modules

    policy = SimpleNamespace(sandbox_env="customer", split="acme/tools@c", env_package="gw==1", tools=("bash",),
                             budgets_dict=lambda: {"wall_s": 600, "memory_bytes": 1 << 30, "cpu_s": 600})

    async def resolve(index):
        return SimpleNamespace(image="img@sha256:" + "a" * 64, limits={"wall_s": 900}, cpu_millis=2000,
                               prepare_timeout_s=None, env_options_sha256=None, env_lock_sha256=None)

    async def resolve_long(index):
        return SimpleNamespace(image="img@sha256:" + "a" * 64, limits={"wall_s": 7200}, cpu_millis=None,
                               prepare_timeout_s=None, env_options_sha256=None, env_lock_sha256=None)

    views = {"order-tinker-t1.v_x": LoopEnvView(policy=policy, resolve_task=resolve, size=4)}
    book = LoopEngagements(views.get, SandboxPolicy(), checkpoint="lora:order-tinker-t1")
    terms = run(book.terms("hk", {"kind": "orchestrator", "job_id": "order-tinker-t1.v_x", "prompt_index": 2,
                                  "episode_id": "e"}))
    assert terms.engagement == "corpus:order-tinker-t1.v_x:2" and terms.index == 2 and terms.split == "acme/tools@c"
    assert terms.budgets["wall_s"] == 900 and terms.checkpoint == "lora:order-tinker-t1"
    # the customer margins of the orchestrator's terms: CPU for the wall on every CPU, memory over the declared
    assert terms.budgets["cpu_s"] == 1800
    assert terms.budgets["memory_bytes"] == (1 << 30) + (512 << 20)
    assert terms.reserve == {"cpu_millis": 2000, "memory_bytes": terms.budgets["memory_bytes"]}
    # a task declaring 2 h plays at most the loop's wall cap (its first turns stay in the gateway's registry)
    views["order-tinker-t1.v_y"] = LoopEnvView(policy=policy, resolve_task=resolve_long, size=4)
    long = run(book.terms("hk", {"kind": "orchestrator", "job_id": "order-tinker-t1.v_y", "prompt_index": 0}))
    assert long.budgets["wall_s"] == agentic_rl.LOOP_EPISODE_WALL_S == 2700
    out = run(book.terms("hk", {"kind": "orchestrator", "job_id": "order-tinker-t1.v_x", "prompt_index": 4}))
    assert isinstance(out, Refusal) and out.reason == "prompt_mismatch"
    out = run(book.terms("hk", {"kind": "orchestrator", "job_id": "other", "prompt_index": 0}))
    assert isinstance(out, Refusal) and out.reason == "job_not_served"


def test_too_long_a_session_is_refused(sandbox_modules):
    from reliquary.lora_rl.agentic_rl import LoopEngagements, LoopEnvView

    Refusal, SandboxPolicy = sandbox_modules
    policy = SimpleNamespace(sandbox_env="customer", split="s", env_package="gw==1", tools=("bash",),
                             budgets_dict=lambda: {"wall_s": 600, "memory_bytes": 1 << 30, "cpu_s": 600})

    async def resolve(index):
        return SimpleNamespace(image="i@sha256:" + "a" * 64, limits={}, cpu_millis=None, prepare_timeout_s=90_000,
                               env_options_sha256=None, env_lock_sha256=None)

    book = LoopEngagements({"j": LoopEnvView(policy=policy, resolve_task=resolve, size=1)}.get, SandboxPolicy(),
                           checkpoint="c")
    if importlib.util.find_spec("reliquary_sandbox") is None:
        import sys
        sys.modules["reliquary.sandbox.sessions"].token_validity_s = lambda w, wall, p=None: int(p or 0) + wall
    out = run(book.terms("hk", {"kind": "orchestrator", "job_id": "j", "prompt_index": 0}))
    assert isinstance(out, Refusal) and out.reason == "session_too_long"


def test_job_id_names_the_order_and_the_env():
    assert agentic_rl.episode_job_id("order-tinker-t1", "customer:acme/tools@" + "c" * 64).startswith(
        "order-tinker-t1.v_tools_")


# -- the cookbook classes --------------------------------------------------------------------------------------------

class Scripted:
    """A player: episode ``i`` plays ``turns`` prompts then ends with ``rewards[i]`` (None: failed)."""

    def __init__(self, rewards, turns=2):
        self.rewards, self.turns, self.played = list(rewards), turns, []

    async def play(self, index, bridge):
        n = len(self.played)
        self.played.append(index)
        context = [100 + n]
        for _ in range(self.turns):
            tokens, _ = await bridge.turn(context, [9])
            context = context + tokens + [5]          # the tool output extends the context
        return self.rewards[n]


def test_agentic_env_two_turns():
    pytest.importorskip("tinker_cookbook")
    AgenticEnv, _ = agentic_rl.agentic_classes()

    async def main():
        player = Scripted([0.5])
        env = AgenticEnv(lambda bridge: player.play(4, bridge), max_turn_tokens=64, max_episode_tokens=1000)
        ob, stop = await env.initial_observation()
        assert ob.to_ints() == [100] and stop == [9]
        step = await env.step([7], extra={"stop_reason": "stop"})
        assert not step.episode_done and step.reward == 0.0 and step.next_observation.to_ints() == [100, 7, 5]
        step = await env.step([8])
        assert step.episode_done and step.reward == 0.5
        assert env.rollout_limits.max_turn_tokens == 64 and env.rollout_limits.max_trajectory_tokens == 1000
        assert player.played == [4]

    run(main())


def test_agentic_env_failed_episode_raises():
    pytest.importorskip("tinker_cookbook")
    AgenticEnv, _ = agentic_rl.agentic_classes()

    async def main():
        player = Scripted([None], turns=1)
        env = AgenticEnv(lambda bridge: player.play(0, bridge), max_turn_tokens=64, max_episode_tokens=1000)
        await env.initial_observation()
        with pytest.raises(agentic_rl.EpisodeFailed):
            await env.step([7])
        never = AgenticEnv(lambda bridge: asyncio.sleep(0), max_turn_tokens=64, max_episode_tokens=1000)
        with pytest.raises(agentic_rl.EpisodeFailed):
            await never.initial_observation()

    run(main())


class Policy:
    """The cookbook's policy: the same tokens for every prompt."""

    def __init__(self):
        self.prompts = []

    async def __call__(self, model_input, stop, *, max_tokens=None):
        from tinker_cookbook.completers import TokensWithLogprobs

        self.prompts.append(model_input.to_ints())
        return TokensWithLogprobs(tokens=[7], maybe_logprobs=[-0.1])


def test_agentic_group_keeps_g_minus_1_and_drops_under_2():
    pytest.importorskip("tinker_cookbook")
    from tinker_cookbook.exceptions import AllTrajectoriesFailedError

    _, AgenticGroup = agentic_rl.agentic_classes()

    async def main():
        player = Scripted([1.0, None, 0.0, 1.0])
        group = AgenticGroup("customer:acme/tools@x", 3, 4, player, max_turn_tokens=64, max_episode_tokens=1000)
        result = await group.run(Policy())
        assert sorted(result.get_total_rewards()) == [0.0, 1.0, 1.0]
        assert all(len(t.transitions) == 2 for t in result.trajectories_G)
        assert player.played == [3, 3, 3, 3]
        from reliquary.lora_rl.metrics import metric_env

        assert group.logging_tags() == [metric_env("customer:acme/tools@x")]

        lonely = AgenticGroup("e", 0, 3, Scripted([None, 1.0, None]), max_turn_tokens=64, max_episode_tokens=1000)
        with pytest.raises(AllTrajectoriesFailedError):
            await lonely.run(Policy())

    run(main())


def test_agentic_group_cleanup_closes_unfinished_episodes():
    pytest.importorskip("tinker_cookbook")
    _, AgenticGroup = agentic_rl.agentic_classes()

    async def main():
        closed = []

        class Hanging:
            async def play(self, index, bridge):
                try:
                    await bridge.turn([1], [9])
                except asyncio.CancelledError:
                    closed.append(index)
                    raise

        group = AgenticGroup("e", 2, 2, Hanging(), max_turn_tokens=64, max_episode_tokens=1000)
        envs = await group.make_envs()
        for env in envs:
            await env.initial_observation()
        await group.cleanup()
        assert closed == [2, 2]

    run(main())


def test_mix_dataset_yields_agentic_groups():
    pytest.importorskip("tinker_cookbook")
    from reliquary.lora_rl.registry_rl import MixSchedule, build_classes

    RegistryEnv, RegistryGroup, RegistryMixDataset, _ = build_classes()
    _, AgenticGroup = agentic_rl.agentic_classes()

    class Single:
        def __len__(self):
            return 5

        def get_problem(self, i):
            return {"prompt": f"p{i}"}

    agentic = "customer:acme/tools@x"
    source = agentic_rl.AgenticSource(name=agentic, size=7, player=Scripted([]), max_turn_tokens=64,
                                      max_episode_tokens=1000)
    schedule = MixSchedule({"single": 5, agentic: 7}, {"single": 0.5, agentic: 0.5}, seed=1)
    dataset = RegistryMixDataset({"single": Single()}, schedule, renderer=None, groups_per_batch=16, group_size=4,
                                 n_batches=10, agentic={agentic: source})
    batch = dataset.get_batch(0)
    kinds = {type(g).__name__ for g in batch}
    assert kinds == {"RegistryGroup", "AgenticGroup"}
    for group, (name, index) in zip(batch, schedule.batch(0, 16)):
        if name == agentic:
            assert isinstance(group, AgenticGroup) and group.index == index and group.group_size == 4
        else:
            assert isinstance(group, RegistryGroup)


def test_an_episode_trains_as_one_datum_with_the_tool_output_masked():
    pytest.importorskip("tinker_cookbook")
    from tinker_cookbook.rl.data_processing import trajectory_to_data

    _, AgenticGroup = agentic_rl.agentic_classes()

    async def main():
        group = AgenticGroup("e", 0, 2, Scripted([1.0, 0.0]), max_turn_tokens=64, max_episode_tokens=1000)
        return await group.run(Policy())

    result = run(main())
    (datum,) = trajectory_to_data(result.trajectories_G[0], 1.0, include_provenance=False)
    # context | 7 (sampled) | 5 (tool output) | 7 (sampled): only the sampled tokens carry weight
    first = datum.model_input.to_ints()[0]                  # 100 or 101: whichever episode ended first
    assert datum.model_input.to_ints() == [first, 7, 5]
    assert list(datum.loss_fn_inputs["target_tokens"].to_numpy()) == [7, 5, 7]
    assert list(datum.loss_fn_inputs["mask"].to_numpy()) == [1.0, 0.0, 1.0]


def test_loop_episodes_wires_sources_renderers_and_sessions(monkeypatch):
    import reliquary.agentic.blocks as episodes
    import reliquary.agentic.renderers as service
    import reliquary.agentic.runner as runner
    import reliquary.sandbox.orchestrator as orchestrator
    import reliquary.validator.eval_control as eval_control
    from tests.unit.test_customer_env_training import AGENTIC, GATEWAY, agentic

    from reliquary.customer_env.rl_episodes import episode_block

    block = episode_block(agentic()(AGENTIC, "acme"), identity=GATEWAY, model="Qwen/Qwen3.5-9B", max_turns=6,
                          max_tokens_per_turn=512)
    seen = {}

    class Source:
        def __len__(self):
            return 11

        def prompt(self, i):
            return f"task {i}"

        async def resolve(self, i):
            return i

    monkeypatch.setattr(eval_control, "_model_files", lambda repo, rev: seen.setdefault("files", (repo, rev)))
    monkeypatch.setattr(episodes, "load_episode_environment",
                        lambda name, b: seen.setdefault("loaded", (name, b)) and SimpleNamespace(source=Source()))
    monkeypatch.setattr(service, "renderer_for_checkpoint", lambda d: lambda policy: ("renderer", policy.max_turns))

    class FakeSessions:
        async def start(self):
            return []

    def orchestrator_sessions(environ, **kw):
        seen["sessions"] = kw
        return FakeSessions()

    monkeypatch.setattr(orchestrator, "orchestrator_sessions", orchestrator_sessions)
    monkeypatch.setattr(runner, "runner_factory_for", lambda renderer, turns: ("factory", renderer, turns))
    checked = []
    base_check = agentic_rl.turn_renderer_refusal

    def renderer_check(model, policy=None):
        checked.append(policy is not None)
        return base_check(model)               # the harness pin check needs the installed harness

    monkeypatch.setattr(agentic_rl, "turn_renderer_refusal", renderer_check)
    environ = {"RELIQUARY_BASE_MARKET_MAX_CONTEXT": "16384"}
    out = run(agentic_rl.loop_episodes({AGENTIC: block}, task_id="order-tinker-t1", model="Qwen/Qwen3.5-9B",
                                       revision="rev", max_live=32, environ=environ))
    source = out[AGENTIC]
    # the episode stops at the base's context, not at the block's 64k
    assert source.size == 11 and source.max_turn_tokens == 512 and source.max_episode_tokens == 16384
    assert source.player.max_episode_tokens == 16384
    assert checked == [False, True]                # the base, then each env's harness
    assert source.player.job_id == agentic_rl.episode_job_id("order-tinker-t1", AGENTIC)
    assert source.player.runner_factory == ("factory", ("renderer", 6), 6)
    assert source.player.prompt_of(3) == "task 3"
    assert seen["files"] == ("Qwen/Qwen3.5-9B", "rev")
    assert seen["sessions"]["prefix"] == "reliquary/sandbox/lora-loop-sessions/order-tinker-t1/"
    assert seen["sessions"]["max_live"] == 32
    book = seen["sessions"]["engagements"](None, SimpleNamespace(io_timeout_s=1, retry_after_s=1))
    assert isinstance(book, agentic_rl.LoopEngagements)


def test_loop_episodes_refuses_a_base_without_a_turn_renderer():
    with pytest.raises(RuntimeError, match="turn renderer"):
        run(agentic_rl.loop_episodes({}, task_id="t", model="Qwen/Qwen3-8B", revision=None, max_live=1,
                                     environ={}))


def test_loop_episodes_needs_the_sandbox_key(monkeypatch):
    import reliquary.sandbox.orchestrator as orchestrator
    import reliquary.validator.eval_control as eval_control

    monkeypatch.setattr(eval_control, "_model_files", lambda repo, rev: "/x")
    monkeypatch.setattr(orchestrator, "orchestrator_sessions", lambda environ, **kw: None)
    with pytest.raises(RuntimeError, match="RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE"):
        run(agentic_rl.loop_episodes({}, task_id="t", model="Qwen/Qwen3.5-9B", revision=None, max_live=1,
                                     environ={}))


# -- review fixes ------------------------------------------------------------------------------------------------

def test_a_failed_sample_frees_its_episode_at_once():
    pytest.importorskip("tinker_cookbook")
    _, AgenticGroup = agentic_rl.agentic_classes()

    async def main():
        freed = asyncio.Event()

        class Player:
            def __init__(self):
                self.n = 0

            async def play(self, index, bridge):
                n, self.n = self.n, self.n + 1
                if n == 0:
                    try:
                        await bridge.turn([100], [9])
                        await bridge.turn([100, 7, 5], [9])
                    except asyncio.CancelledError:
                        freed.set()                         # its session is closed now, not at the group's end
                        raise
                    return 1.0
                await asyncio.wait_for(freed.wait(), 5)     # the others end only once the failed one is freed
                await bridge.turn([200 + n], [9])
                return float(n % 2)

        class Failing(Policy):
            async def __call__(self, model_input, stop, *, max_tokens=None):
                if model_input.to_ints()[:3] == [100, 7, 5]:
                    raise RuntimeError("no miner answered")
                return await super().__call__(model_input, stop, max_tokens=max_tokens)

        group = AgenticGroup("e", 0, 3, Player(), max_turn_tokens=64, max_episode_tokens=1000)
        result = await group.run(Failing())
        assert sorted(result.get_total_rewards()) == [0.0, 1.0]

    run(main())


def test_a_lost_open_answer_is_asked_again_under_the_same_request():
    async def main():
        class Flaky(Sessions):
            async def open(self, job_id, prompt_index, episode_id):
                self.opened.append((job_id, prompt_index, episode_id))
                if len(self.opened) == 1:
                    raise TimeoutError("store slow")
                return GRANT

        sessions = Flaky([])
        p = player(sessions, {})
        assert await Agent().drive(EpisodeBridge(lambda bridge: p.play(0, bridge))) == ("done", 1.0)
        assert sessions.opened[0][2] == sessions.opened[1][2]

    run(main())


def test_the_session_budget_holds_episodes_back(tmp_path):
    async def main():
        path = tmp_path / "sessions.json"
        budget = agentic_rl.SessionBudget(path, need=4, clock=lambda: 0.0)
        assert budget.cap() == 0                       # no share written yet: nothing opens
        path.write_text('{"cap": 1}')
        budget = agentic_rl.SessionBudget(path, need=4, clock=lambda: 0.0)
        assert budget.cap() == 1 and budget.take() and not budget.take()
        budget.give()
        assert budget.take()
        path.write_text('{"cap": 9}')
        assert agentic_rl.SessionBudget(path, need=4).cap() == 4

        slept = []

        async def sleep(s):
            slept.append(s)
            budget.give()                              # another episode ended meanwhile

        sessions = Sessions([GRANT])
        p = player(sessions, {}, sleep=sleep, budget=budget)
        assert await Agent().drive(EpisodeBridge(lambda bridge: p.play(0, bridge))) == ("done", 1.0)
        assert slept and budget.held == 0

    run(main())


def test_the_loop_s_live_sessions_are_released_at_exit():
    released = []

    class Live:
        async def release_restored(self):
            released.append(True)
            return 2

    agentic_rl._SESSIONS.clear()
    agentic_rl._SESSIONS.append(Live())
    try:
        assert run(agentic_rl.release_sessions()) == 2
    finally:
        agentic_rl._SESSIONS.clear()
    assert released == [True]


def test_a_hung_rollout_times_out_within_the_episode_caps():
    """A rollout stuck past its session wait and the episode's wall cap fails (its group trains on the others)
    instead of stalling the async buffer."""
    pytest.importorskip("tinker_cookbook")
    _, AgenticGroup = agentic_rl.agentic_classes()
    strategy = AgenticGroup("e", 0, 4, player=None, max_turn_tokens=8, max_episode_tokens=64).rollout_strategy()
    assert strategy.min_successful == agentic_rl.MIN_GOOD_EPISODES and strategy.max_retries == 0
    assert strategy.per_rollout_timeout == agentic_rl.LOOP_ROLLOUT_TIMEOUT_S
    assert agentic_rl.LOOP_ROLLOUT_TIMEOUT_S >= agentic_rl.OPEN_WAIT_S + agentic_rl.LOOP_EPISODE_WALL_S


def test_a_native_agentic_env_plays_under_its_catalog_name():
    """A native agentic env (``reliquary-swe``) is named by its catalog env: its episode env id and the job id its
    sessions name are that name made ``[a-z0-9_]``."""
    assert agentic_rl.episode_job_id("order-tinker-t1", "reliquary-swe") == "order-tinker-t1.reliquary_swe"
    customer = "customer:acme/tools@" + "c" * 64
    from reliquary.customer_env.rl_episodes import version_alias

    assert agentic_rl.episode_job_id("t", customer) == f"t.{version_alias(customer)}"


# -- gateway refusals after the grant ------------------------------------------------------------------------------

class GatewayError(Exception):
    """The sandbox client's ``EpisodeError`` shape: an HTTP status."""

    def __init__(self, status):
        super().__init__(f"{status}: gateway")
        self.status = status


def scripted_player(sessions, plays, **kw):
    """A player whose n-th runner plays ``plays[n]``: an exception raised before any turn, ``("turn", exc)`` (one
    turn, then the exception) or None (a graded episode)."""
    built = []

    class Scripted(Runner):
        async def run(self, *, token, prompt, generate):
            self.keep(Renderer())
            play = plays[min(len(built) - 1, len(plays) - 1)]
            if isinstance(play, tuple):
                await generate((1, 2), None)
                raise play[1]
            if play is not None:
                raise play
            await generate((1, 2), None)
            return graded(1.0)

    def factory(grant, keep):
        built.append(1)
        return Scripted(keep, (), None)

    kw.setdefault("make_turn", lambda renderer, prompt, tokens, reason: (tuple(prompt), tuple(tokens), reason))
    p = EpisodePlayer(sessions=sessions, runner_factory=factory, job_id="j", prompt_of=lambda i: None,
                      max_episode_tokens=100, **kw)
    return p, built


def test_a_gateway_refusal_before_the_first_turn_opens_again(tmp_path):
    async def main():
        slept = []

        async def sleep(s):
            slept.append(s)

        path = tmp_path / "sessions.json"
        path.write_text('{"cap": 1}')
        budget = agentic_rl.SessionBudget(path, need=1, clock=lambda: 0.0)
        sessions = Sessions([GRANT, GRANT, GRANT])
        p, built = scripted_player(sessions, [GatewayError(503), GatewayError(502), None], sleep=sleep, budget=budget)
        agent = Agent()
        assert await agent.drive(EpisodeBridge(lambda bridge: p.play(0, bridge))) == ("done", 1.0)
        assert len(built) == 3 and len(agent.prompts) == 1
        # each refused session closed and its share given back before the next open, under a fresh request
        assert sessions.closed == [("s1", None, False), ("s1", None, False), ("s1", {"t": 1}, False)]
        assert len({episode for _, _, episode in sessions.opened}) == 3
        assert slept == [agentic_rl.GATEWAY_REOPEN_WAIT_S] * 2 and budget.held == 0

    run(main())


def test_gateway_reopens_are_bounded():
    async def main():
        async def sleep(s):
            pass

        sessions = Sessions([GRANT] * 20)
        p, built = scripted_player(sessions, [GatewayError(503)], sleep=sleep)
        assert await Agent().drive(EpisodeBridge(lambda bridge: p.play(0, bridge))) == ("done", None)
        assert len(built) == agentic_rl.GATEWAY_REOPENS + 1 == len(sessions.closed)

    run(main())


def test_gateway_reopens_share_the_open_wait():
    async def main():
        now = [0.0]

        async def sleep(s):
            now[0] += s

        sessions = Sessions([GRANT] * 20)
        p, built = scripted_player(sessions, [GatewayError(502)], sleep=sleep, clock=lambda: now[0],
                                   open_wait_s=agentic_rl.GATEWAY_REOPEN_WAIT_S * 1.5)
        assert await Agent().drive(EpisodeBridge(lambda bridge: p.play(0, bridge))) == ("done", None)
        assert len(built) == 2 and now[0] <= agentic_rl.GATEWAY_REOPEN_WAIT_S * 1.5

    run(main())


def test_a_gateway_failure_after_the_first_turn_drops_the_episode():
    async def main():
        sessions = Sessions([GRANT] * 3)
        p, built = scripted_player(sessions, [("turn", GatewayError(502))])
        agent = Agent()
        assert await agent.drive(EpisodeBridge(lambda bridge: p.play(0, bridge))) == ("done", None)
        assert len(built) == 1 and len(sessions.opened) == 1 and len(sessions.closed) == 1

    run(main())


def test_other_errors_before_the_first_turn_are_not_retried():
    async def main():
        for error in (GatewayError(500), GatewayError(410), RuntimeError("boom")):
            sessions = Sessions([GRANT] * 3)
            p, built = scripted_player(sessions, [error])
            assert await Agent().drive(EpisodeBridge(lambda bridge: p.play(0, bridge))) == ("done", None)
            assert len(built) == 1 and len(sessions.opened) == 1

    run(main())


# -- a missing task resolver -----------------------------------------------------------------------------------------

def test_a_missing_task_resolver_is_a_permanent_refusal(sandbox_modules, caplog):
    from reliquary.base_market.episodes import CAPACITY_REFUSALS
    from reliquary.lora_rl.agentic_rl import LoopEngagements, LoopEnvView

    Refusal, SandboxPolicy = sandbox_modules
    policy = SimpleNamespace(sandbox_env="customer", split="s", env_package="gw==1", tools=("bash",),
                             budgets_dict=lambda: {"wall_s": 600, "memory_bytes": 1 << 30, "cpu_s": 600})

    async def resolve(index):
        raise ModuleNotFoundError("No module named 'reliquary_sandbox_verifiers.customer_harbor'",
                                  name="reliquary_sandbox_verifiers.customer_harbor")

    book = LoopEngagements({"j": LoopEnvView(policy=policy, resolve_task=resolve, size=1)}.get, SandboxPolicy(),
                           checkpoint="c")
    with caplog.at_level("ERROR", logger="reliquary.lora_rl.agentic_rl"):
        out = run(book.terms("hk", {"kind": "orchestrator", "job_id": "j", "prompt_index": 0}))
    assert isinstance(out, Refusal) and out.reason == agentic_rl.RESOLVER_MISSING
    assert out.retry_after is None and out.reason not in CAPACITY_REFUSALS
    assert out.detail["module"] == "reliquary_sandbox_verifiers.customer_harbor"
    assert any(r.levelname == "ERROR" and "customer_harbor" in r.getMessage() for r in caplog.records)

    # the player fails that episode at once: no wait
    async def main():
        slept = []

        async def sleep(s):
            slept.append(s)

        sessions = Sessions([SimpleNamespace(token=None, reason=out.reason, retry_after=out.retry_after)])
        p = player(sessions, {}, sleep=sleep)
        assert await Agent().drive(EpisodeBridge(lambda bridge: p.play(0, bridge))) == ("done", None)
        assert slept == [] and len(sessions.opened) == 1

    run(main())


def test_a_loop_bounds_episodes_by_its_gateway_context():
    from reliquary.models.registry import family_for_repo

    qwen4 = family_for_repo("Qwen/Qwen4-35B-A3B")
    assert agentic_rl.loop_context(qwen4, {}) == 32768
    assert agentic_rl.loop_context(qwen4, {"RELIQUARY_BASE_MARKET_MAX_CONTEXT": "16384"}) == 16384
    from reliquary.base_market.__main__ import base_context

    nine = family_for_repo("Qwen/Qwen3.5-9B")
    assert agentic_rl.loop_context(nine, {}) == base_context(nine, {}), "no gateway context: the base's"


def test_an_image_prompt_reaches_the_cookbook_as_text_and_image_chunks():
    pytest.importorskip("tinker")
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (1, 2, 3)).save(buf, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    pad = 248056

    async def main():
        async def play(bridge):
            await bridge.turn([1, pad, pad, 2], [9], [uri], pad)
            return 1.0

        bridge = EpisodeBridge(play)
        event = await bridge.start()
        assert event == ("prompt", [1, pad, pad, 2], [9], ([uri], pad))
        observation = agentic_rl._observation(event[1], event[3:])
        assert [c.type for c in observation.chunks] == ["encoded_text", "image", "encoded_text"]
        assert observation.chunks[1].data == buf.getvalue() and observation.length == 4
        assert agentic_rl._observation([1, 2], ()).to_ints() == [1, 2]
        await bridge.step([3], "stop")

    run(main())
