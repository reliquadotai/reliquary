"""RL on the registry's environments through a Tinker-mode order: the Tinker cookbook's RL loop, its prompts and
rewards from Reliquary environments (``reliquary.environment.load_environment``: ``get_problem`` and
``compute_reward``, the same graders hosted training uses).

Run it where the cookbook and reliquary are installed, against the order's gateway and key (the order's creation
answer)::

    TINKER_API_KEY=tml-... python -m reliquary.tinker_market.registry_rl \\
        base_url=https://tinker-<id>.<domain> envs=reliquary_dapo_math_v1:0.7,reliquary_code_v1:0.3 \\
        group_size=8 groups_per_batch=32 max_tokens=2048 max_steps=50 log_path=runs/first

Each batch draws ``groups_per_batch`` problems, each env by its weight, every env walking its own problems in a
seeded order; a group is ``group_size`` samples of one problem, its reward the env's grade of each completion. Only
single-turn environments are served here.
"""
from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Mapping, Sequence
from typing import Any

logger = logging.getLogger(__name__)


def parse_mix(text: str) -> dict[str, float]:
    """``name:weight,...`` (a bare name weighs 1) as normalized weights; ValueError on an empty, duplicate or
    non-positive entry."""
    mix: dict[str, float] = {}
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        name, _, weight = part.partition(":")
        name = name.strip()
        value = float(weight) if weight.strip() else 1.0
        if not name or name in mix or not value > 0:
            raise ValueError(f"bad env entry {part!r} (name:weight, weights above 0, each env once)")
        mix[name] = value
    if not mix:
        raise ValueError("no environment named")
    total = sum(mix.values())
    return {name: weight / total for name, weight in mix.items()}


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

    def batch(self, index: int, groups: int) -> list[tuple[str, int]]:
        """``groups`` (env, problem index) pairs of batch ``index``."""
        out = []
        for g in range(groups):
            rng = random.Random(f"{self.seed}:batch:{index}:{g}")
            name = rng.choices(self.names, weights=self.weights)[0]
            out.append((name, self.env_order(name, index * groups + g)))
        return out


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def load_single_turn(names: Sequence[str]) -> dict[str, Any]:
    """The named registry environments, single-turn only (``get_problem`` / ``compute_reward``)."""
    from reliquary.environment import load_environment

    out = {}
    for name in names:
        env = load_environment(name)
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

    async def sample(self, client, *, prompt, stop, max_tokens: int, temperature: float):
        key = (id(client), tuple(prompt.to_ints()), repr(stop), int(max_tokens), float(temperature))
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


def _cookbook_types():
    """The cookbook classes, imported only when training (the rest of this module needs none)."""
    import chz
    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.rl.types import Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder, StepResult

    return chz, tinker, renderers, Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder, StepResult


def build_classes():
    """The cookbook-facing env, group, dataset and builder classes (built lazily: they subclass cookbook types)."""
    chz, tinker, renderers, Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder, StepResult = _cookbook_types()

    class RegistryEnv(Env):
        """One problem of one registry environment: the prompt rendered as a user turn, the env's grade as the
        reward."""

        def __init__(self, env_name: str, env: Any, problem: dict, renderer) -> None:
            self.env_name, self.env, self.problem, self.renderer = env_name, env, problem, renderer

        @property
        def stop_condition(self):
            return self.renderer.get_stop_sequences()

        async def initial_observation(self):
            convo = [{"role": "user", "content": self.problem["prompt"]}]
            return self.renderer.build_generation_prompt(convo), self.stop_condition

        async def step(self, action, *, extra=None):
            message, _termination = self.renderer.parse_response(action)
            content = renderers.get_text_content(message)
            reward = await asyncio.to_thread(self.env.compute_reward, self.problem, content)
            reward = min(1.0, max(0.0, float(reward)))
            return StepResult(reward=reward, episode_done=True, next_observation=tinker.ModelInput.empty(),
                              next_stop_condition=self.stop_condition,
                              metrics={"correct": float(reward >= 1.0)})

    class RegistryGroup(EnvGroupBuilder):
        def __init__(self, env_name: str, env: Any, problem: dict, renderer, group_size: int) -> None:
            self.env_name, self.env, self.problem, self.renderer, self.group_size = (
                env_name, env, problem, renderer, group_size)

        async def make_envs(self):
            return [RegistryEnv(self.env_name, self.env, self.problem, self.renderer)
                    for _ in range(self.group_size)]

        async def compute_group_rewards(self, trajectory_group, env_group):
            return [(0.0, {}) for _ in trajectory_group]

        def logging_tags(self):
            return [self.env_name]

    class RegistryMixDataset(RLDataset):
        def __init__(self, envs: Mapping[str, Any], schedule: MixSchedule, *, renderer, groups_per_batch: int,
                     group_size: int, n_batches: int) -> None:
            self.envs, self.schedule, self.renderer = envs, schedule, renderer
            self.groups_per_batch, self.group_size, self.n_batches = groups_per_batch, group_size, n_batches

        def get_batch(self, index: int):
            return [RegistryGroup(name, self.envs[name], self.envs[name].get_problem(i), self.renderer,
                                  self.group_size)
                    for name, i in self.schedule.batch(index, self.groups_per_batch)]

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

        async def __call__(self):
            from tinker_cookbook.tokenizer_utils import get_tokenizer

            weights = parse_mix(self.envs)
            envs = load_single_turn(list(weights))
            schedule = MixSchedule({n: len(e) for n, e in envs.items()}, weights, seed=self.seed)
            renderer = renderers.get_renderer(self.renderer_name, tokenizer=get_tokenizer(self.model_name_for_tokenizer))
            return RegistryMixDataset(envs, schedule, renderer=renderer, groups_per_batch=self.groups_per_batch,
                                      group_size=self.group_size, n_batches=self.n_batches), None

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
        model_name: str = "Qwen/Qwen3-8B"
        renderer_name: str = "qwen3_disable_thinking"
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
