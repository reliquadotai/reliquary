"""RL on the registry's environments through a Tinker-mode order: the Tinker cookbook's RL loop, its prompts and
rewards from Reliquary environments (``get_problem`` and ``compute_reward``, graded by the env registry's served
specs: ``environment.native_versions``; the host serves the registry, ``RELIQUARY_ENV_CATALOG_FILE``, or nothing
runs).

Run it where the cookbook and reliquary are installed, against the order's gateway and key (the order's creation
answer)::

    TINKER_API_KEY=tml-... python -m reliquary.lora_rl.registry_rl \\
        base_url=https://tinker-<id>.<domain> envs=reliquary_dapo_math_v1:0.7,reliquary_code_v1:0.3 \\
        group_size=8 groups_per_batch=32 max_tokens=2048 max_steps=50 log_path=runs/first

Each batch draws ``groups_per_batch`` problems, each env by its weight, every env walking its own problems in a
seeded order; a group is ``group_size`` samples of one problem, its reward the env's grade of each completion. An
agentic env (its episode block in ``episodes``, the managed loop's) is played by ``agentic_rl``.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import logging
import random
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

logger = logging.getLogger(__name__)

GRADE_RETRY_S = 600.0                           # a grading service away longer than this ends the loop
GRADE_BACKOFF_S = (1.0, 2.0, 5.0, 10.0, 30.0)


def parse_mix(text: str) -> dict[str, float]:
    """``name:weight,...`` (a bare name weighs 1) as normalized weights; ValueError on an empty, duplicate or
    non-positive entry. A customer id has a colon of its own: its weight is after the last one."""
    from reliquary.customer_env import is_customer_env

    mix: dict[str, float] = {}
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        name, _, weight = part.partition(":")
        if is_customer_env(part):
            name, sep, weight = part.rpartition(":")
            if not sep or (weight.strip() and not _is_number(weight)):
                name, weight = part, ""
        name = name.strip()
        value = float(weight) if weight.strip() else 1.0
        if not name or name in mix or not value > 0:
            raise ValueError(f"bad env entry {part!r} (name:weight, weights above 0, each env once)")
        mix[name] = value
    if not mix:
        raise ValueError("no environment named")
    total = sum(mix.values())
    return {name: weight / total for name, weight in mix.items()}


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


class MixSchedule:
    """Which problem each group of each batch trains on: deterministic in (seed, batch), every env walking a
    seeded permutation of its own problems (wrapping), so a resumed run draws the same problems."""

    def __init__(self, sizes: Mapping[str, int], weights: Mapping[str, float], *, seed: int = 0) -> None:
        if set(sizes) != set(weights):
            raise ValueError("sizes and weights name different environments")
        if any(n < 1 for n in sizes.values()):
            raise ValueError("an environment without problems")
        self.names = sorted(sizes)
        self.sizes = dict(sizes)
        self.weights = [float(weights[n]) for n in self.names]
        self.seed = seed

    def env_order(self, name: str, position: int) -> int:
        """The problem index at ``position`` of ``name``'s walk (a seeded affine permutation of its indices)."""
        n = self.sizes[name]
        rng = random.Random(f"{self.seed}:{name}")
        step = rng.randrange(1, n) if n > 1 else 1
        while n > 1 and _gcd(step, n) != 1:
            step = step % (n - 1) + 1
        offset = rng.randrange(n)
        return (offset + position * step) % n

    def batch(self, index: int, groups: int, book=None) -> list[tuple[str, int]]:
        """``groups`` (env, problem index) pairs of batch ``index``. With a ``book`` (``cooldown.PromptBook``), each
        env walks on from its cursor, pass after pass, past its blacklisted (solved) prompts, those waiting for their
        result after the others; an env with nothing ready leaves the slot to the others; a mix with all solved draws
        the plain walk."""
        out = []
        for g in range(groups):
            rng = random.Random(f"{self.seed}:batch:{index}:{g}")
            name = rng.choices(self.names, weights=self.weights)[0]
            plain = (name, self.env_order(name, index * groups + g))
            if book is None:
                out.append(plain)
                continue
            order = [name] + sorted((n for n in self.names if n != name), key=lambda n: rng.random())
            picked = next(((n, i) for waiting in (False, True) for n in order
                           if (i := self._next_ready(n, book, waiting=waiting)) is not None), plain)
            book.drawn(*picked)
            out.append(picked)
        if book is not None:
            book.save()
        return out

    def _next_ready(self, name: str, book, *, waiting: bool = True) -> int | None:
        """The next prompt of ``name``'s walk not blacklisted (its cursor moves past it), None when all are; with
        ``waiting`` False, not waiting for its result either."""
        start = book.cursor.get(name, 0)
        for step in range(self.sizes[name]):
            problem = self.env_order(name, start + step)
            if book.ready(name, problem, waiting=waiting):
                book.cursor[name] = start + step + 1
                return problem
        return None


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def load_single_turn(names: Sequence[str], *, account: str | None = None,
                     versions: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The named environments, single-turn only (``get_problem`` / ``compute_reward``): a ``customer:`` version
    through ``CustomerEnvironment`` (rows and reward host, as on the RL contract path), a catalog env graded by the
    env registry's served spec (``native_versions.single_turn_environment``; ``versions``: the native version the
    order pinned, by name). No code fallback: ``RegistryUnavailable`` on a host serving no registry,
    ``NotInRegistry`` for a catalog env it does not serve. A customer version needs the order's ``account`` to be
    set; its ownership (own or public version) was checked when the order was created."""
    from reliquary.customer_env import is_customer_env
    from reliquary.customer_env import rl as customer_rl
    from reliquary.environment import native_versions

    versions = dict(versions or {})
    customer_rl.register_customer_envs(names)
    out = {}
    for name in names:
        if is_customer_env(name):
            if account is None:
                raise ValueError(f"{name} is a customer environment: the order's account is needed")
            env = customer_rl.CustomerEnvironment(name)
        else:
            env = native_versions.single_turn_environment(name, versions.get(name))
        if not (hasattr(env, "get_problem") and hasattr(env, "compute_reward") and hasattr(env, "__len__")):
            raise ValueError(f"{name} is not a single-turn environment (episodes are not served here)")
        out[name] = env
    return out


class SampleCoalescer:
    """Same-prompt ``sample`` calls made together (the ``group_size`` envs of one group) become one call with
    ``num_samples`` = their count: an RL step is then ``groups_per_batch`` sample jobs, not
    ``groups_per_batch x group_size`` (each a miner job and a long-poll through the validator's front), and a miner
    prefills each prompt once. Each caller gets a one-sequence response, as the cookbook expects."""

    # The gateway gives a sample job up when no miner returned it in time (miners short of capacity): asked again
    # rather than ending the run.
    RETRIED = ("no miner answered in time",)

    def __init__(self, window_s: float = 0.05, retries: int = 3) -> None:
        self.window_s = window_s
        self.retries = retries
        self._pending: dict[tuple, list] = {}
        self.sampled_tokens = 0          # completion tokens returned so far (the loop's own spend count)
        self.input_tokens = 0            # prompt tokens sent so far, once per sample job

    async def sample(self, client, *, prompt, stop, max_tokens: int, temperature: float):
        from reliquary.lora_rl.image_inputs import prompt_key

        # an image prompt has no to_ints(): its key holds each image's digest
        key = (id(client), prompt_key(prompt), repr(stop), int(max_tokens), float(temperature))
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        waiting = self._pending.setdefault(key, [])
        waiting.append(future)
        if len(waiting) == 1:
            loop.call_later(self.window_s, lambda: asyncio.ensure_future(
                self._flush(key, client, prompt, stop, max_tokens, temperature)))
        return await future

    async def _flush(self, key, client, prompt, stop, max_tokens, temperature) -> None:
        import tinker

        futures = self._pending.pop(key, [])
        try:
            for attempt in range(self.retries + 1):
                try:
                    result = await client.sample(prompt=prompt, num_samples=len(futures),
                                                 sampling_params=tinker.SamplingParams(
                                                     stop=stop, max_tokens=max_tokens, temperature=temperature))
                    break
                except Exception as error:  # noqa: BLE001 - only the gateway's give-up is asked again
                    if attempt == self.retries or not any(m in str(error) for m in self.RETRIED):
                        raise
                    logger.warning("sample job given up by the gateway (%s); asking again (%d/%d)",
                                   error, attempt + 1, self.retries)
            if len(result.sequences) != len(futures):
                raise RuntimeError(f"asked {len(futures)} samples, got {len(result.sequences)}")
            self.sampled_tokens += sum(len(sequence.tokens) for sequence in result.sequences)
            self.input_tokens += int(prompt.length)
        except Exception as error:  # noqa: BLE001 - every caller of the batch sees the failure
            for future in futures:
                if not future.done():
                    future.set_exception(error)
            return
        for future, sequence in zip(futures, result.sequences, strict=True):
            if not future.done():
                future.set_result(tinker.SampleResponse(sequences=[sequence],
                                                        prompt_cache_hit_tokens=result.prompt_cache_hit_tokens))


def coalesce_cookbook_sampling(coalescer: SampleCoalescer | None = None) -> SampleCoalescer:
    """Route the cookbook's ``TinkerTokenCompleter`` (one ``sample`` per env) through ``coalescer``."""
    from tinker_cookbook import completers

    coalescer = coalescer or SampleCoalescer()

    async def call(self, model_input, stop, *, max_tokens=None):
        max_tokens = self.max_tokens if max_tokens is None else min(self.max_tokens, max_tokens)
        if self.context_window is not None:
            max_tokens = min(max_tokens, self.context_window - model_input.length)
            if max_tokens <= 0:
                raise ValueError(f"Prompt length ({model_input.length}) exceeds context window "
                                 f"({self.context_window}). No room for generation.")
        result = await coalescer.sample(self.sampling_client, prompt=model_input, stop=stop, max_tokens=max_tokens,
                                        temperature=self.temperature)
        return completers.TokensWithLogprobs.from_sample_response(result)

    completers.TinkerTokenCompleter.__call__ = call
    return coalescer


def record_outcome(book, env_name: str, index: int | None, trajectory_group) -> None:
    """The group's rewards (each trajectory's summed step rewards) into the order's prompt book, when it has one."""
    if book is None or index is None:
        return
    book.record(env_name, index, [sum(float(t.reward) for t in traj.transitions) for traj in trajectory_group])


def answer_content(message, termination, renderer) -> str:
    """What the grader reads: the text after the reasoning. A thinking reply cut off comes back as plain text (its
    block opens in the prompt): only what follows ``</think>`` is an answer, a draft in the reasoning is not."""
    from tinker_cookbook import renderers

    from reliquary.eval.grading import answer_text

    content = renderers.get_text_content(message)
    if termination.is_clean or renderer.disables_thinking or not isinstance(message["content"], str):
        return content
    return answer_text("text", content, thinking=True)


def _cookbook_types():
    """The cookbook classes, imported only when training (the rest of this module needs none)."""
    import chz
    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.rl.types import Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder, StepResult

    return chz, tinker, renderers, Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder, StepResult


async def graded(env: Any, problem: dict, content: str) -> float:
    """The env's grade, asked again while its grading service fails (a dropped connection, a restart): grading twice
    changes nothing, and a raise here ends the whole loop."""
    from reliquary.environment.grader_client import GraderInfrastructureError

    deadline = time.monotonic() + GRADE_RETRY_S
    for attempt in itertools.count():
        try:
            return await asyncio.to_thread(env.compute_reward, problem, content)
        except GraderInfrastructureError as error:
            if time.monotonic() >= deadline:
                raise
            logger.warning("grading failed, asked again: %s", error)
            await asyncio.sleep(GRADE_BACKOFF_S[min(attempt, len(GRADE_BACKOFF_S) - 1)])


def build_classes():
    """The cookbook-facing env, group, dataset and builder classes (built lazily: they subclass cookbook types)."""
    chz, tinker, renderers, Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder, StepResult = _cookbook_types()
    from tinker_cookbook.rl.rollout_limits import RolloutLimits

    from reliquary.lora_rl import renderer_qwen4
    from reliquary.lora_rl.metrics import metric_env

    renderer_qwen4.register()                   # before get_renderer / get_tokenizer name Qwen4

    class RegistryEnv(Env):
        """One problem of one registry environment: the prompt rendered as a user turn, the env's grade as the
        reward. ``max_new_tokens``: the env's own completion length (the turn's cap), when given."""

        def __init__(self, env_name: str, env: Any, problem: dict, renderer, max_new_tokens: int | None = None) -> None:
            self.env_name, self.env, self.problem, self.renderer = env_name, env, problem, renderer
            self.rollout_limits = None if max_new_tokens is None else RolloutLimits(max_turn_tokens=int(max_new_tokens))

        @property
        def stop_condition(self):
            return self.renderer.get_stop_sequences()

        async def initial_observation(self):
            convo = [{"role": "user", "content": self.problem["prompt"]}]
            if self.problem.get("system"):
                convo.insert(0, {"role": "system", "content": self.problem["system"]})
            return self.renderer.build_generation_prompt(convo), self.stop_condition

        async def step(self, action, *, extra=None):
            message, termination = self.renderer.parse_response(action)
            content = answer_content(message, termination, self.renderer)
            reward = await graded(self.env, self.problem, content)
            reward = min(1.0, max(0.0, float(reward)))
            return StepResult(reward=reward, episode_done=True, next_observation=tinker.ModelInput.empty(),
                              next_stop_condition=self.stop_condition,
                              metrics={"correct": float(reward >= 1.0)})

    class RegistryGroup(EnvGroupBuilder):
        def __init__(self, env_name: str, env: Any, problem: dict, renderer, group_size: int,
                     max_new_tokens: int | None = None, *, index: int | None = None, book=None) -> None:
            self.env_name, self.env, self.problem, self.renderer, self.group_size = (
                env_name, env, problem, renderer, group_size)
            self.max_new_tokens, self.index, self.book = max_new_tokens, index, book

        async def make_envs(self):
            return [RegistryEnv(self.env_name, self.env, self.problem, self.renderer, self.max_new_tokens)
                    for _ in range(self.group_size)]

        async def compute_group_rewards(self, trajectory_group, env_group):
            record_outcome(self.book, self.env_name, self.index, trajectory_group)
            return [(0.0, {}) for _ in trajectory_group]

        def logging_tags(self):
            return [metric_env(self.env_name)]

    class RegistryMixDataset(RLDataset):
        # Called with the batch index before a batch is drawn, i.e. between two steps; it may raise to end the run
        # there (the managed loop's stop).
        gate: Callable[[int], None] | None = None

        def __init__(self, envs: Mapping[str, Any], schedule: MixSchedule, *, renderer, groups_per_batch: int,
                     group_size: int, n_batches: int, lengths: Mapping[str, int] | None = None,
                     agentic: Mapping[str, Any] | None = None, book=None) -> None:
            # ``agentic``: the agentic envs of the mix (``agentic_rl.AgenticSource``), by name; ``book``: the order's
            # ``cooldown.PromptBook`` (None: the plain seeded walk).
            self.envs, self.schedule, self.renderer, self.lengths = envs, schedule, renderer, dict(lengths or {})
            self.groups_per_batch, self.group_size, self.n_batches = groups_per_batch, group_size, n_batches
            self.agentic, self.book = dict(agentic or {}), book

        def get_batch(self, index: int):
            if self.gate is not None:
                self.gate(index)
            return [self.agentic[name].group(i, self.group_size, book=self.book) if name in self.agentic else
                    RegistryGroup(name, self.envs[name], self.envs[name].get_problem(i), self.renderer,
                                  self.group_size, self.lengths.get(name), index=i, book=self.book)
                    for name, i in self.schedule.batch(index, self.groups_per_batch, book=self.book)]

        def __len__(self) -> int:
            return self.n_batches

    @chz.chz
    class RegistryMixDatasetBuilder(RLDatasetBuilder):
        envs: str
        groups_per_batch: int
        group_size: int
        model_name_for_tokenizer: str
        renderer_name: str
        n_batches: int = 1000
        seed: int = 0
        lengths: str = "{}"                 # JSON {name: max_new_tokens}: each env's completion length
        account: str | None = None          # the order's account, for its customer environments
        episodes: str = "{}"                # JSON {name: episode block}: the agentic envs of the mix
        versions: str = "{}"                # JSON {name: native registry version}: what its grader is pinned by
        task_id: str | None = None          # the order (its sandbox sessions' store prefix)
        model_revision: str | None = None   # the base's revision (the agentic turn renderer's tokenizer)
        max_live_sessions: int = 0          # sandbox sessions held at most (0: one per rollout of a batch)
        sessions_file: str | None = None    # the supervisor's share of the host's sessions for this loop
        book_file: str | None = None        # the order's prompt book (``cooldown``); None: the plain seeded walk

        async def __call__(self):
            from tinker_cookbook.tokenizer_utils import get_tokenizer

            weights = parse_mix(self.envs)
            lengths = {str(n): int(v) for n, v in json.loads(self.lengths).items()}
            blocks = {str(n): b for n, b in json.loads(self.episodes).items()}
            envs = load_single_turn([n for n in weights if n not in blocks], account=self.account,
                                    versions={str(n): str(v) for n, v in json.loads(self.versions).items()})
            agentic = {}
            if blocks:
                from reliquary.lora_rl import agentic_rl

                agentic = await agentic_rl.loop_episodes(
                    blocks, task_id=self.task_id, model=self.model_name_for_tokenizer, revision=self.model_revision,
                    max_live=self.max_live_sessions or self.groups_per_batch * self.group_size,
                    sessions_file=self.sessions_file)
            sizes = {**{n: len(e) for n, e in envs.items()}, **{n: s.size for n, s in agentic.items()}}
            schedule = MixSchedule(sizes, weights, seed=self.seed)
            renderer = renderers.get_renderer(self.renderer_name, tokenizer=get_tokenizer(self.model_name_for_tokenizer))
            from reliquary.lora_rl.cooldown import PromptBook

            book = PromptBook(self.book_file) if self.book_file else None
            return RegistryMixDataset(envs, schedule, renderer=renderer, groups_per_batch=self.groups_per_batch,
                                      group_size=self.group_size, n_batches=self.n_batches,
                                      lengths=lengths, agentic=agentic, book=book), None

    return RegistryEnv, RegistryGroup, RegistryMixDataset, RegistryMixDatasetBuilder


def main() -> None:
    import chz
    from tinker_cookbook.rl.train import AsyncConfig, Config
    from tinker_cookbook.rl.train import main as train_main

    *_, Builder = build_classes()

    @chz.chz
    class CLIConfig:
        base_url: str
        envs: str
        model_name: str = "Qwen/Qwen3.5-9B"
        renderer_name: str = "qwen3_5_disable_thinking"
        lora_rank: int = 32
        group_size: int = 8
        groups_per_batch: int = 32
        learning_rate: float = 4e-5
        max_tokens: int = 2048
        temperature: float = 1.0
        loss_fn: str = "importance_sampling"
        sampling_steps_ahead: int | None = None
        max_steps: int | None = None
        save_every: int = 10
        log_path: str = "runs/registry-rl"
        wandb_project: str | None = None
        wandb_name: str | None = None
        seed: int = 0

    cfg = chz.entrypoint(CLIConfig)
    parse_mix(cfg.envs)                         # refuse a bad mix before any call to the gateway
    coalesce_cookbook_sampling()                # one sample job per group, not per sequence
    config = Config(
        learning_rate=cfg.learning_rate,
        dataset_builder=Builder(envs=cfg.envs, groups_per_batch=cfg.groups_per_batch, group_size=cfg.group_size,
                                model_name_for_tokenizer=cfg.model_name, renderer_name=cfg.renderer_name,
                                n_batches=cfg.max_steps or 1000, seed=cfg.seed),
        model_name=cfg.model_name, recipe_name="reliquary_registry_rl", renderer_name=cfg.renderer_name,
        lora_rank=cfg.lora_rank, max_tokens=cfg.max_tokens, temperature=cfg.temperature,
        wandb_project=cfg.wandb_project, wandb_name=cfg.wandb_name, log_path=cfg.log_path, base_url=cfg.base_url,
        eval_every=0, save_every=cfg.save_every, loss_fn=cfg.loss_fn, max_steps=cfg.max_steps,
        async_config=AsyncConfig(sampling_steps_ahead=cfg.sampling_steps_ahead, groups_per_batch=cfg.groups_per_batch,
                                 loss_fn=cfg.loss_fn) if cfg.sampling_steps_ahead is not None else None,
    )
    asyncio.run(train_main(config))


if __name__ == "__main__":
    main()
