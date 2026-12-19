"""One signed episode played by reliquary-harness's loop, with the model call injected.

The miner injects a `generate` that calls its local engine; the orchestrator injects one that
posts a turn job to the board. Everything else is the same: open the episode on the gateway,
check record 0's tools version, build the renderer and router, play under the wall limit,
finish, read the transcript. Harness and sandbox imports are lazy (the miner image has them,
other hosts may not until they play).
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

FINISH_MARGIN_S = 60.0
"""The agent stops this long before the episode's wall deadline, so `finish` is in time."""
WALL_STOPPED = "stopped before the episode's wall budget ran out"
"""`EpisodeResult.error` of an episode its wall deadline stopped."""
CANCELLED_FINISH_TIMEOUT_S = 120.0
"""When the run is cancelled, `finish` (which frees the box) gets at most this long before
the cancellation propagates; the gateway's own deadline closes the episode otherwise."""


class StopEpisode(Exception):
    """Raised by `generate` to end the episode cleanly with this stop condition."""

    def __init__(self, condition: str) -> None:
        super().__init__(condition)
        self.condition = condition


@dataclass(frozen=True)
class EpisodeResult:
    """One episode's outcome. `final`, `state` and `transcript` are the gateway's; `trace`
    has the session `id` and the loop's `stop_condition`. `error` set means the run did not
    complete cleanly: do not submit the episode. `stop` is the loop's stop condition and
    `turns` the turns played (also set when `generate` ended the episode)."""

    episode_id: str
    trace: Any
    final: dict[str, Any]
    state: bytes | None
    transcript: dict[str, Any]
    refusals: tuple[tuple[int, int, str], ...]
    error: str | None
    stop: str | None
    turns: tuple[Any, ...]


def numbered_calls(renderer, completion_ids, prompt_ids) -> tuple[tuple[str, str, str], ...]:
    """The calls the validator reads in a completion, as `(id, name, arguments)`."""
    return tuple((f"call_{i}", name, arguments)
                 for i, (name, arguments) in enumerate(renderer.tool_calls(completion_ids, prompt_ids)))


def turn_from_tokens(renderer, prompt_ids, completion_ids, stop_reason):
    """A loop `Turn` from one generation's tokens, its calls parsed as the validator does."""
    from reliquary_harness.engine import Turn

    return Turn(tuple(prompt_ids), tuple(completion_ids), numbered_calls(renderer, completion_ids, prompt_ids),
                stop_reason)


Generate = Callable[[list[int], "int | None"], Awaitable[Any]]
RendererFactory = Callable[[dict[str, Any]], Awaitable[tuple[Any, Any, bool]]]
"""`await factory(record0_body) -> (renderer, offered tools, content)`: `content` is a native
episode, answered with content blocks and started from the env spec's first message."""


class EpisodeRunner:
    """Episodes on one gateway. `episode_client` is an async context manager over the gateway
    (`EpisodeClient(url)`) with `open(token)`."""

    def __init__(self, *, renderer_factory: RendererFactory, episode_client, max_turns: int,
                 wall_margin_s: float = FINISH_MARGIN_S) -> None:
        self._renderer_factory = renderer_factory
        self._episode_client = episode_client
        self._max_turns = int(max_turns)
        self._wall_margin_s = float(wall_margin_s)

    async def run(self, *, token: dict[str, Any], prompt: str | None, generate: Generate,
                  on_trace=None) -> EpisodeResult:
        """Open the token's episode and play it. The offered tools are record 0's (signed),
        for both the renderer's tool list and the router's refusals."""
        from reliquary_harness.loop import play

        from reliquary_sandbox.observation import require_tools_version
        from reliquary_sandbox.tool_routing import ToolRouter

        loop = asyncio.get_running_loop()
        # Taken before the open: the gateway's wall time starts no earlier (when the box is
        # prepared), so this deadline is never later than the gateway's.
        started = loop.time()
        trace = SimpleNamespace(id=uuid.uuid4().hex, stop_condition=None)
        played: list[Any] = []
        outcome = None
        async with self._episode_client as client:
            episode = await client.open(token)
            router, error = None, None
            try:
                body = episode.record0["body"]
                deadline = started + max(1.0, body["budgets"]["wall_s"] - self._wall_margin_s)
                require_tools_version(body["tools_version"])
                renderer, offered, content = await self._renderer_factory(body)
                router = ToolRouter(episode, offered=offered, content=content)
                if content:
                    prompt = None                          # the env spec's first message
                if on_trace is not None:
                    on_trace(trace)

                async def played_generate(prompt_ids, bridged_from):
                    turn = await generate(prompt_ids, bridged_from)
                    played.append(turn)
                    return turn

                async def answer(turn, calls, call_id):
                    # The gateway's rendering of the signed record, in the variant's observation format;
                    # a refused call (no record) is answered with its fixed text as is.
                    before = len(router.records)
                    text = await router.answer(turn, calls, call_id)
                    if len(router.records) > before:
                        if getattr(renderer, "observation_format", "plain") != "plain":
                            text = renderer.observation(router.records[-1]["body"], text)
                        return text
                    # A call answered locally: the harness may have its own text for it (mini's format errors).
                    _, name, arguments = next(call for call in calls if call[0] == call_id)
                    local = getattr(renderer, "refusal_observation", None)
                    own = local(name, arguments) if local is not None else None
                    return text if own is None else own

                async with asyncio.timeout_at(deadline):
                    outcome = await play(renderer=renderer, prompt=prompt, max_turns=self._max_turns,
                                         generate=played_generate, answer=answer,
                                         closed=lambda: router.final is not None)
                trace.stop_condition = outcome.stop
            except StopEpisode as stopped:
                trace.stop_condition = stopped.condition
            except TimeoutError:
                error = WALL_STOPPED
            except Exception as failure:  # the episode is still finished below
                error = f"{type(failure).__name__}: {failure}"
            except BaseException:
                # Cancelled or interrupted: try to free the box, briefly, then propagate.
                with suppress(Exception):
                    async with asyncio.timeout(CANCELLED_FINISH_TIMEOUT_S):
                        await episode.finish()
                raise
            finished = await episode.finish()
            transcript = (await episode.transcript())["transcript"]
        refusals = tuple(router.refusals) if router is not None else ()
        turns = tuple(outcome.turns) if outcome is not None else tuple(played)
        return EpisodeResult(episode.id, trace, finished.record, finished.state, transcript, refusals, error,
                             trace.stop_condition, turns)


def runner_factory_for(renderer, max_turns: int):
    """``runner_factory(grant, keep_renderer)``: the shared ``EpisodeRunner`` on the grant's gateway, each episode's
    renderer ``renderer`` (a native one built from the episode's record 0)."""

    def factory(grant, keep_renderer):
        from reliquary_sandbox.attest.records import FUNCTIONS_TOOLS_VERSION
        from reliquary_sandbox.env_spec import function_names
        from reliquary_sandbox.episode_client import EpisodeClient

        from reliquary.agentic.renderers import episode_renderer, native_env_spec

        async def renderers(body):
            if body["tools_version"] == FUNCTIONS_TOOLS_VERSION:
                own = await asyncio.to_thread(episode_renderer, renderer, body)
                offered, content = function_names(native_env_spec(body)), True
            else:
                own, offered, content = renderer, tuple(body["tools"]), False
            keep_renderer(own)
            return own, offered, content

        return EpisodeRunner(renderer_factory=renderers, episode_client=EpisodeClient(grant.gateway_url),
                             max_turns=int(max_turns))

    return factory


__all__ = ["CANCELLED_FINISH_TIMEOUT_S", "EpisodeResult", "EpisodeRunner", "FINISH_MARGIN_S", "StopEpisode",
           "WALL_STOPPED", "numbered_calls", "runner_factory_for", "turn_from_tokens"]
