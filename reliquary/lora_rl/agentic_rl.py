"""Agentic RL on the managed loop: an agentic version's episodes played by the loop, each model turn sampled through
the order's gateway (the cookbook's policy), the episode run by the shared ``agentic.runner.EpisodeRunner`` on
sandbox sessions the loop opens under the orchestrator's key.

* ``EpisodeBridge`` turns the runner's ``generate(prompt_ids)`` (awaited per turn) into the cookbook's
  ``initial_observation`` / ``step(action)``: each prompt the runner asks for is an observation, each sampled action
  goes back to the waiting ``generate``.
* ``EpisodePlayer`` plays one episode of task ``index``: a session (capacity refusals wait and retry, up to
  ``OPEN_WAIT_S``), the runner, the session closed. A gateway 502/503 before the first model turn is a capacity
  refusal too (session closed, opened again, at most ``GATEWAY_REOPENS`` times). Its reward is the signed final's
  grade; any other end (no session, a run error, an ungraded final) is a failed episode (None).
* ``agentic_classes()``: the cookbook env and group. A failed episode raises in its env; the group keeps the others
  (``MinViableGroup``: at least 2 good episodes, else the group is dropped).
* ``loop_episodes(...)``: the agentic envs of a spec, their task sources, renderers and the loop's sessions
  (store prefix ``LOOP_SESSION_PREFIX<task>/``, at most the spec's live cap).

Only model tokens train: the runner's next prompt extends the last context with the tool output, which the cookbook
masks (one datum per run of extending turns); each turn's prompt is its datum's prefix, as the gateway matches it.
"""
from __future__ import annotations

import asyncio
import contextvars
import functools
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# How long an episode waits for a session (capacity refusals) before it counts as failed.
OPEN_WAIT_S = 1800.0
DEFAULT_RETRY_S = 10.0
# Gateway answers that free the box before the first turn (503 no free episode slot, 502 gateway restart): the
# session is closed and the episode opens again, at most this many times, within the same open wait.
GATEWAY_REFUSAL_STATUSES = frozenset({502, 503})
GATEWAY_REOPENS = 3
GATEWAY_REOPEN_WAIT_S = 30.0
# A task the env hub cannot resolve on this host (a resolver module missing): refused for good, not retried.
RESOLVER_MISSING = "task_resolver_missing"
# How long a group's cleanup waits for a cancelled episode to unwind (it carries on in the background).
CLOSE_WAIT_S = 30.0
# An episode needs a good partner for an advantage: fewer good ones and the group is dropped.
MIN_GOOD_EPISODES = 2
LOOP_SESSION_PREFIX = "reliquary/sandbox/lora-loop-sessions/"
ORCHESTRATOR_KIND = "orchestrator"         # sessions.ORCHESTRATOR_KIND (imported lazily: it needs the sandbox)
# An episode's wall clock at most: its first turn's sample must still be in the gateway's registry (sample TTL
# 3600 s) when the episode trains, after the async buffer's wait.
LOOP_EPISODE_WALL_S = 2700
# A rollout at most: its session wait, its episode's wall cap and the finish and close after it. A hung one (a
# sample or a gateway call that never answers) then fails instead of stalling the async buffer.
ROLLOUT_SLACK_S = 300.0
LOOP_ROLLOUT_TIMEOUT_S = OPEN_WAIT_S + LOOP_EPISODE_WALL_S + ROLLOUT_SLACK_S
# reliquary_harness.loop stop conditions (the harness is imported lazily)
CONTEXT_LENGTH, EPISODE_CLOSED = "context_length", "episode_closed"
BUDGET_REREAD_S = 15.0


class EpisodeFailed(RuntimeError):
    """The episode ended without a graded final: it does not train."""


def episode_job_id(task_id: str, env_name: str) -> str:
    """The job id a loop's sessions name for one agentic env of the order."""
    from reliquary.agentic.blocks import episode_env_alias

    return f"{task_id}.{episode_env_alias(env_name)}"


def episode_reward(result) -> float | None:
    """The graded final's reward; 0 for a limit end (a budget the model spent, its context full, the loop's wall
    cap), as on the RL lease and base market paths; None (dropped) for any other end: an error, an ungraded final."""
    from reliquary.agentic.runner import WALL_STOPPED

    if result is None:
        return None
    error = getattr(result, "error", None)
    if error == WALL_STOPPED:
        return 0.0
    if error:
        return None
    body = (getattr(result, "final", None) or {}).get("body") or {}
    stop = getattr(result, "stop", None)
    if body.get("status") == "budget_exhausted" and stop == EPISODE_CLOSED:
        return 0.0
    if body.get("status") != "graded" or body.get("reward") is None:
        return None
    return 0.0 if stop == CONTEXT_LENGTH else float(body["reward"])


def prompt_images(renderer) -> list[str]:
    from reliquary.base_market.turns import prompt_images as images

    return images(renderer)


def _observation(ids, media):
    """A prompt event's model input: text tokens, or text and image chunks (``media``: ``[(images, pad id)]``)."""
    from reliquary.lora_rl.image_inputs import episode_model_input

    images, pad = media[0] if media else ((), None)
    return episode_model_input(ids, images, pad)


class EpisodeBridge:
    """One episode between the cookbook (``start``, ``step``) and the runner (``turn``, from its ``generate``).
    Events: ``("prompt", ids, stop_ids)`` (``("prompt", ids, stop_ids, (images, image_pad_id))`` when the prompt
    shows images) or ``("done", reward | None)``."""

    def __init__(self, play: Callable[[EpisodeBridge], Awaitable[float | None]]) -> None:
        self._play = play
        self._events: asyncio.Queue = asyncio.Queue()
        self._action: asyncio.Future | None = None
        self._task: asyncio.Task | None = None

    async def start(self) -> tuple:
        self._task = asyncio.create_task(self._run())
        return await self._events.get()

    async def _run(self) -> None:
        try:
            reward = await self._play(self)
        except Exception:  # noqa: BLE001 - a failed episode, not a failed run
            logger.exception("agentic episode failed")
            reward = None
        self._events.put_nowait(("done", reward))

    async def turn(self, prompt_ids, stop, images=(), image_pad_id: int | None = None) -> tuple[list[int], Any]:
        """The runner asks for a turn: ``(tokens, stop_reason)`` once the cookbook sampled it."""
        self._action = asyncio.get_running_loop().create_future()
        event = ("prompt", [int(t) for t in prompt_ids], [int(t) for t in stop])
        if images:
            event += ((list(images), image_pad_id),)
        self._events.put_nowait(event)
        return await self._action

    async def step(self, tokens, stop_reason) -> tuple:
        action, self._action = self._action, None
        if action is not None and not action.done():
            action.set_result(([int(t) for t in tokens], stop_reason))
        return await self._events.get()

    async def close(self) -> None:
        task = self._task
        if task is not None and not task.done():
            task.cancel()                       # the runner finishes its episode and the session is closed
            await asyncio.wait({task}, timeout=CLOSE_WAIT_S)


class EpisodePlayer:
    """Plays episodes of one agentic env on the loop's sessions (``open(job_id, index, episode_id)``,
    ``close(session_id, transcript, kept=)``). ``runner_factory(grant, keep_renderer)``: an ``EpisodeRunner`` on
    the grant's gateway (``agentic.runner.runner_factory_for``). ``prompt_of(index)``: the task prompt."""

    def __init__(self, *, sessions, runner_factory, job_id: str, prompt_of: Callable[[int], str | None],
                 max_episode_tokens: int, open_wait_s: float = OPEN_WAIT_S, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep, make_turn=None, overlong=None,
                 budget: SessionBudget | None = None) -> None:
        self.sessions, self.runner_factory, self.job_id, self.prompt_of = sessions, runner_factory, job_id, prompt_of
        self.budget = budget                    # the loop's share of the host's sessions
        self.max_episode_tokens, self.open_wait_s = int(max_episode_tokens), float(open_wait_s)
        self.clock, self.sleep = clock, sleep
        self._make_turn, self._overlong = make_turn, overlong

    def make_turn(self, renderer, prompt_ids, tokens, stop_reason):
        if self._make_turn is not None:
            return self._make_turn(renderer, prompt_ids, tokens, stop_reason)
        from reliquary.agentic.runner import turn_from_tokens

        return turn_from_tokens(renderer, prompt_ids, tokens, stop_reason)

    def overlong(self, message: str) -> Exception:
        if self._overlong is not None:
            return self._overlong(message)
        from reliquary_harness.engine import OverlongPrompt

        return OverlongPrompt(message)

    async def _open(self, index: int, deadline: float):
        """A session for task ``index`` by ``deadline``, or None. A refused attempt is followed by a new request (the
        issuer answers a resent request id with its first answer); an open that raised is asked again once under the
        same request, so a session granted but not answered is found, not leaked."""
        from reliquary.base_market.episodes import CAPACITY_REFUSALS

        request, resent = uuid.uuid4().hex, False
        while True:
            if self.budget is not None and not self.budget.take():
                grant = SimpleRefusal("loop_session_budget", DEFAULT_RETRY_S)
            else:
                try:
                    grant = await self.sessions.open(self.job_id, index, request)
                except Exception as exc:  # noqa: BLE001 - the issuer's store or the fleet: retried
                    logger.warning("agentic episode: session open for %s/%d failed (%r)", self.job_id, index, exc)
                    grant = SimpleRefusal("open_failed", None if not resent else DEFAULT_RETRY_S)
                    if not resent:
                        resent = True
                        if self.budget is not None:
                            self.budget.give()
                        continue
                if getattr(grant, "token", None) is not None:
                    return grant
                if self.budget is not None:
                    self.budget.give()
                request, resent = uuid.uuid4().hex, False
            reason, retry = getattr(grant, "reason", None), getattr(grant, "retry_after", None)
            if reason not in CAPACITY_REFUSALS and reason != "loop_session_budget" and retry is None:
                logger.info("agentic episode: no session for %s/%d (%s)", self.job_id, index, reason)
                return None
            wait = float(retry or DEFAULT_RETRY_S)
            if self.clock() + wait > deadline:
                logger.warning("agentic episode: no session for %s/%d in %.0f s (%s)", self.job_id, index,
                               self.open_wait_s, reason)
                return None
            await self.sleep(wait)

    async def play(self, index: int, bridge: EpisodeBridge) -> float | None:
        deadline = self.clock() + self.open_wait_s
        reopens = 0
        while True:
            grant = await self._open(index, deadline)
            if grant is None:
                return None
            outcome = await self._play_on(grant, index, bridge, reopen=reopens < GATEWAY_REOPENS)
            if outcome is not _REOPEN:
                return outcome
            reopens += 1
            if self.clock() + GATEWAY_REOPEN_WAIT_S > deadline:
                logger.warning("agentic episode: no gateway for %s/%d in %.0f s", self.job_id, index, self.open_wait_s)
                return None
            await self.sleep(GATEWAY_REOPEN_WAIT_S)

    async def _play_on(self, grant, index: int, bridge: EpisodeBridge, *, reopen: bool):
        """The episode on ``grant``'s session: its reward, or ``_REOPEN`` (``reopen`` and the gateway refused it
        before the first turn)."""
        held: dict[str, Any] = {}
        asked: list[int] = []                       # turns asked: once one is, the cookbook holds the episode

        async def generate(prompt_ids, bridged_from):
            del bridged_from                        # the cookbook samples the whole context
            asked.append(1)
            renderer = held["renderer"]
            prompt_ids = list(prompt_ids)
            if self.max_episode_tokens - len(prompt_ids) < 2:
                raise self.overlong(f"prompt of {len(prompt_ids)} tokens: no room under the episode's "
                                    f"{self.max_episode_tokens}")
            tokens, reason = await bridge.turn(prompt_ids, sorted(int(t) for t in renderer.stop_ids),
                                               prompt_images(renderer), getattr(renderer, "image_pad_id", None))
            return self.make_turn(renderer, prompt_ids, tokens, reason)

        result, refused = None, False
        try:
            runner = self.runner_factory(grant, lambda renderer: held.__setitem__("renderer", renderer))
            result = await runner.run(token=grant.token, prompt=self.prompt_of(index), generate=generate)
        except Exception as exc:  # noqa: BLE001 - a failed episode
            refused = reopen and not asked and getattr(exc, "status", None) in GATEWAY_REFUSAL_STATUSES
            if refused:
                logger.warning("agentic episode %s/%d: gateway %s before the first turn, opening again",
                               self.job_id, index, exc.status)
            else:
                logger.exception("agentic episode %s/%d failed", self.job_id, index)
        finally:
            try:
                await self.sessions.close(grant.session_id, getattr(result, "transcript", None), kept=False)
            except Exception:  # noqa: BLE001 - the session lapses on its own
                logger.exception("agentic episode: session %s not closed", grant.session_id)
            finally:
                if self.budget is not None:
                    self.budget.give()
        if refused:
            return _REOPEN
        reward = episode_reward(result)
        if reward is None and result is not None:
            body = (result.final or {}).get("body") or {}
            logger.info("agentic episode %s/%d not graded: %s", self.job_id, index,
                        result.error or f"final {body.get('status')} ({body.get('reason')})")
        return reward


_REOPEN = object()


class SessionBudget:
    """The loop's share of the host's sandbox sessions: ``min(need, the supervisor's share)`` held at once (the
    share in ``path``, re-read every ``BUDGET_REREAD_S``; none written yet: nothing opens)."""

    def __init__(self, path, *, need: int, clock: Callable[[], float] = time.monotonic) -> None:
        from pathlib import Path

        self.path, self.need, self.clock = Path(path), int(need), clock
        self.held = 0
        self._cap, self._read_at = 0, None

    def cap(self) -> int:
        now = self.clock()
        if self._read_at is None or now - self._read_at >= BUDGET_REREAD_S:
            import json

            try:
                self._cap = int(json.loads(self.path.read_text())["cap"])
            except (OSError, ValueError, KeyError, TypeError):
                pass                            # keeps the last share read (0 before any)
            self._read_at = now
        return min(self.need, self._cap)

    def take(self) -> bool:
        if self.held >= self.cap():
            return False
        self.held += 1
        return True

    def give(self) -> None:
        self.held = max(0, self.held - 1)


@dataclass(frozen=True)
class SimpleRefusal:
    reason: str
    retry_after: float | None = None
    token: Any = None


@dataclass(frozen=True)
class LoopEnvView:
    """One agentic env as the loop's session terms read it: its ``EpisodeEnvPolicy``, task resolver and size."""
    policy: Any
    resolve_task: Callable[[int], Awaitable[Any]]
    size: int


class LoopEngagements:
    """The loop's engagement (``{"kind": "orchestrator", "job_id", "prompt_index", "episode_id"}``): task
    ``prompt_index`` of the env ``views(job_id)``, its terms the RL path's (the block's budgets raised to the task's
    limits, its CPU and memory reserved)."""

    kind = ORCHESTRATOR_KIND

    def __init__(self, views: Callable[[str], LoopEnvView | None], policy, *, checkpoint: str) -> None:
        self._views, self._policy, self._checkpoint = views, policy, str(checkpoint)

    async def terms(self, hotkey: str, engagement: Mapping[str, Any]):
        from reliquary.corpus.signed_reasons import corpus_engagement
        from reliquary.sandbox.rl_engagements import MAX_SESSION_SPAN_S
        from reliquary.sandbox.sessions import EngagementTerms, Refusal, session_tools_version, token_validity_s
        from reliquary.sandbox.task_budgets import task_budgets

        job_id, index = engagement.get("job_id"), engagement.get("prompt_index")
        view = self._views(job_id) if isinstance(job_id, str) else None
        if view is None:
            return Refusal("job_not_served", {"job_id": job_id})
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < view.size:
            return Refusal("prompt_mismatch", {"prompt_index": index})
        try:
            task = await asyncio.wait_for(view.resolve_task(index), self._policy.io_timeout_s)
        except ImportError as exc:
            # The host lacks the hub's resolver: no retry can resolve it (``supervisor.sandbox_ready`` checks them).
            logger.error("loop session open: task %d of %s has no resolver here (%s)", index, job_id, exc)
            return Refusal(RESOLVER_MISSING, {"prompt_index": index, "module": exc.name})
        except Exception as exc:  # noqa: BLE001 - retried by the player
            logger.warning("loop session open: task %d of %s unresolved (%s)", index, job_id, type(exc).__name__)
            return Refusal("task_unavailable", {"prompt_index": index}, retry_after=self._policy.retry_after_s)
        policy = view.policy
        # The orchestrator's budgets (customer CPU and memory margins), the wall clock capped for the registry.
        budgets = task_budgets(policy.budgets_dict(), task, customer=policy.sandbox_env == "customer")
        budgets["wall_s"] = min(int(budgets["wall_s"]), LOOP_EPISODE_WALL_S)
        prepare = getattr(task, "prepare_timeout_s", None)
        if token_validity_s(self._policy.open_window_s, int(budgets["wall_s"]), prepare) > MAX_SESSION_SPAN_S:
            return Refusal("session_too_long", {"wall_s": int(budgets["wall_s"]), "max_span_s": MAX_SESSION_SPAN_S})
        return EngagementTerms(
            engagement=corpus_engagement(job_id, index), env=policy.sandbox_env, split=policy.split, index=index,
            checkpoint=self._checkpoint, image=task.image, env_package=policy.env_package, budgets=budgets,
            job_id=job_id, prompt_index=index, prepare_timeout_s=prepare,
            env_options_sha256=getattr(task, "env_options_sha256", None),
            env_lock_sha256=getattr(task, "env_lock_sha256", None),
            reserve={"cpu_millis": getattr(task, "cpu_millis", None), "memory_bytes": int(budgets["memory_bytes"])},
            tools_version=session_tools_version(policy.tools))


@dataclass(frozen=True)
class AgenticSource:
    """One agentic env of the mix: its tasks (``size``), its player and its token bounds."""
    name: str
    size: int
    player: Any
    max_turn_tokens: int
    max_episode_tokens: int

    def group(self, index: int, group_size: int, *, book=None):
        _, AgenticGroup = agentic_classes()
        return AgenticGroup(self.name, index, group_size, self.player, max_turn_tokens=self.max_turn_tokens,
                            max_episode_tokens=self.max_episode_tokens, book=book)


_CURRENT_ENV: contextvars.ContextVar = contextvars.ContextVar("agentic_env", default=None)


class _ClosingPolicy:
    """The cookbook's policy; a sample that fails closes the episode of the rollout asking it (its session freed
    now, not at the group's end)."""

    def __init__(self, policy) -> None:
        self.policy = policy

    async def __call__(self, model_input, stop, **kwargs):
        try:
            return await self.policy(model_input, stop, **kwargs)
        except Exception:
            env = _CURRENT_ENV.get()
            if env is not None:
                asyncio.get_running_loop().create_task(env.bridge.close())
            raise


@functools.cache
def agentic_classes():
    """The cookbook env and group of an agentic env (built lazily: they subclass cookbook types)."""
    import tinker
    from tinker_cookbook.rl.rollout_limits import RolloutLimits
    from tinker_cookbook.rl.rollout_strategy import MinViableGroup
    from tinker_cookbook.rl.types import Env, EnvGroupBuilder, StepResult

    from reliquary.lora_rl.metrics import metric_env

    class AgenticEnv(Env):
        """One episode: each prompt the runner asks for is an observation, its graded final the last reward."""

        def __init__(self, play, *, max_turn_tokens: int, max_episode_tokens: int) -> None:
            self.bridge = EpisodeBridge(play)
            self.rollout_limits = RolloutLimits(max_turn_tokens=int(max_turn_tokens),
                                                max_trajectory_tokens=int(max_episode_tokens))
            self._stop: list[int] = []

        async def initial_observation(self):
            _CURRENT_ENV.set(self)              # this rollout's task: a failed sample closes this episode
            event = await self.bridge.start()
            if event[0] != "prompt":
                raise EpisodeFailed("the episode ended before its first turn")
            _, ids, self._stop, *media = event
            return _observation(ids, media), self._stop

        async def step(self, action, *, extra=None):
            event = await self.bridge.step(action, (extra or {}).get("stop_reason"))
            if event[0] == "prompt":
                _, ids, self._stop, *media = event
                return StepResult(reward=0.0, episode_done=False, next_observation=_observation(ids, media),
                                  next_stop_condition=self._stop)
            reward = event[1]
            if reward is None:
                raise EpisodeFailed("the episode ended without a graded final")
            return StepResult(reward=float(reward), episode_done=True, next_observation=tinker.ModelInput.empty(),
                              next_stop_condition=self._stop, metrics={"correct": float(reward >= 1.0)})

    class AgenticGroup(EnvGroupBuilder):
        """``group_size`` episodes of task ``index``; a failed one is left out, under 2 good the group drops."""

        def __init__(self, env_name: str, index: int, group_size: int, player, *, max_turn_tokens: int,
                     max_episode_tokens: int, book=None) -> None:
            self.env_name, self.index, self.group_size, self.player = env_name, int(index), int(group_size), player
            self.book = book                # the order's prompt book (``cooldown``): the good episodes' rewards
            self.max_turn_tokens, self.max_episode_tokens = int(max_turn_tokens), int(max_episode_tokens)
            self._envs: list[AgenticEnv] = []

        async def make_envs(self):
            envs = [AgenticEnv(lambda bridge: self.player.play(self.index, bridge),
                               max_turn_tokens=self.max_turn_tokens, max_episode_tokens=self.max_episode_tokens)
                    for _ in range(self.group_size)]
            self._envs.extend(envs)
            return envs

        def rollout_strategy(self):
            return MinViableGroup(min_successful=MIN_GOOD_EPISODES, max_retries=0,
                                  per_rollout_timeout=LOOP_ROLLOUT_TIMEOUT_S)

        async def run(self, policy):
            return await super().run(_ClosingPolicy(policy))

        async def compute_group_rewards(self, trajectory_group, env_group):
            from reliquary.lora_rl.registry_rl import record_outcome

            record_outcome(self.book, self.env_name, self.index, trajectory_group)
            return [(0.0, {}) for _ in trajectory_group]

        async def cleanup(self) -> None:
            for env in self._envs:
                await env.bridge.close()

        def logging_tags(self):
            return [metric_env(self.env_name)]

    return AgenticEnv, AgenticGroup


# Background tasks of the loop's sessions (the fleet's loop, the session upkeep): kept for the process's life.
_BACKGROUND: list[asyncio.Task] = []
HOTKEY_ENV = "RELIQUARY_SIGNER_EXPECTED_HOTKEY"


_SESSIONS: list = []                       # the loop's sessions, released at its exit


async def release_sessions() -> int:
    """At the loop's exit: its sessions still live closed (they hold sandbox and the loop's share otherwise)."""
    released = 0
    for sessions in list(_SESSIONS):
        try:
            released += int(await sessions.release_restored())
        except Exception:  # noqa: BLE001 - they lapse on their own
            logger.exception("agentic sessions not released")
    return released


def turn_renderer_refusal(model: str, policy=None) -> str | None:
    """Why ``model`` (the order's base) cannot play an agentic env's turns (``agentic.renderers``), or None."""
    from reliquary.agentic import renderers

    if policy is None:
        return renderers.base_turn_renderer_refusal(model)
    from reliquary.environment.agentic_swe import policy_pin

    refusal = renderers.turn_renderer_refusal(model, policy_pin(policy))
    return None if refusal is None else f"{policy.environment}: {refusal}"


def loop_context(family, environ) -> int | None:
    """The longest episode a loop's gateway takes: the base's context and the family's LoRA gateway context, the
    smaller; None when neither is known."""
    from reliquary.base_market.__main__ import base_context

    known = [c for c in (base_context(family, environ),
                         family.lora.gateway_context if family is not None and family.lora is not None else None) if c]
    return min(known) if known else None


async def loop_episodes(blocks: Mapping[str, Mapping[str, Any]], *, task_id: str | None, model: str,
                        revision: str | None, max_live: int, environ: Mapping[str, str] | None = None,
                        sessions_file: str | None = None) -> dict[str, AgenticSource]:
    """The agentic envs of a managed loop, by env name: each block validated (the RL path's rules), its task
    source (the env hub's for a version), its turn renderer (the order's base tokenizer over the block's tools and
    harness), all played on one set of sessions under the orchestrator's key (``LOOP_SESSION_PREFIX<task>/``, at
    most ``max_live`` live). RuntimeError when the host cannot open sessions."""
    import os

    from reliquary.agentic import blocks as episode_blocks
    from reliquary.agentic.renderers import renderer_for_checkpoint
    from reliquary.agentic.runner import runner_factory_for
    from reliquary.base_market.__main__ import base_context
    from reliquary.models.registry import family_for_repo
    from reliquary.sandbox.orchestrator import orchestrator_sessions
    from reliquary.validator.eval_control import _model_files

    if (refusal := turn_renderer_refusal(model)) is not None:
        raise RuntimeError(refusal)
    if not task_id:
        raise RuntimeError("agentic envs need the order's task id (its sessions' store prefix)")
    environ = os.environ if environ is None else environ
    context = loop_context(family_for_repo(model), environ)
    checkpoint_dir = await asyncio.to_thread(_model_files, model, revision)
    renderer_for = renderer_for_checkpoint(checkpoint_dir)
    views: dict[str, LoopEnvView] = {}
    planned = []
    for name, raw in blocks.items():
        alias = episode_blocks.episode_env_alias(name)
        block = episode_blocks.validate_episode_block(alias, raw)
        environment = await asyncio.to_thread(episode_blocks.load_episode_environment, alias, block)
        policy = episode_blocks.async_episode_policy(alias, block)
        if (refusal := turn_renderer_refusal(model, policy)) is not None:
            raise RuntimeError(refusal)
        renderer = await asyncio.to_thread(renderer_for, policy)
        job_id = episode_job_id(task_id, name)
        views[job_id] = LoopEnvView(policy=policy, resolve_task=environment.source.resolve,
                                    size=len(environment.source))
        planned.append((name, job_id, environment.source, policy, renderer, block["episode"]))
    sessions = orchestrator_sessions(
        environ, hotkey=environ.get(HOTKEY_ENV) or ORCHESTRATOR_KIND, prefix=f"{LOOP_SESSION_PREFIX}{task_id}/",
        max_live=max_live,
        engagements=lambda _views, policy: LoopEngagements(views.get, policy, checkpoint=f"lora:{task_id}"))
    if sessions is None:
        raise RuntimeError("agentic envs play in sandboxes: RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE is not set")
    _BACKGROUND.extend(await sessions.start())
    _SESSIONS.append(sessions)
    budget = SessionBudget(sessions_file, need=max_live) if sessions_file else None
    out = {}
    for name, job_id, source, policy, renderer, episode in planned:
        # The episode ends on context_length at the base's context too (as the market's own turns do).
        length = int(episode["max_episode_tokens"]) if context is None else min(int(episode["max_episode_tokens"]),
                                                                               int(context))
        player = EpisodePlayer(sessions=sessions, runner_factory=runner_factory_for(renderer, int(policy.max_turns)),
                               job_id=job_id, prompt_of=source.prompt, max_episode_tokens=length, budget=budget)
        out[name] = AgenticSource(name=name, size=len(source), player=player,
                                  max_turn_tokens=int(episode["max_tokens_per_turn"]), max_episode_tokens=length)
        logger.info("agentic env %s: %d tasks, %d turns of %d tokens at most", name, len(source), policy.max_turns,
                    int(episode["max_tokens_per_turn"]))
    return out
