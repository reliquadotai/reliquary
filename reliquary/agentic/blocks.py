"""An RL episode env's block (``{episode, catalogue?, version?, rows?}``): checked with the order's rules, its
``EpisodeEnvPolicy`` and its task source. Shared by the async RL validator (``validator.rl_async_episodes``, which
re-exports these) and the managed LoRA loop (``lora_rl.agentic_rl``).
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

def episode_env_alias(name: str) -> str:
    """The episode env id (``[a-z0-9_]``) a mix names an agentic env by: a customer version's ``version_alias``,
    a catalog env's name with every other character made ``_``."""
    import re

    from reliquary.customer_env import is_customer_env

    if is_customer_env(name):
        from reliquary.customer_env.rl_episodes import version_alias

        return version_alias(name)
    return re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")[:63] or "env"


_BLOCK_FIELDS = frozenset({"episode", "catalogue", "version", "rows"})


def _rollouts() -> int:
    from reliquary.protocol.rl_submit import GROUP_ROLLOUTS

    return GROUP_ROLLOUTS


def validate_episode_block(name: str, block: Any) -> dict:
    """One ``rl_episode_envs`` entry, checked with the order's rules; a canonical copy. ValueError otherwise."""
    from reliquary.protocol.service_contract import (
        _ENV_ID, MAX_RL_EPISODE_TOKENS, PUBLIC_SEED_POOL, ServiceContractError, _validate_episode,
        validate_catalogue,
    )

    if not isinstance(name, str) or not _ENV_ID.fullmatch(name):
        raise ValueError(f"invalid episode environment id {name!r}")
    if not isinstance(block, Mapping) or "episode" not in block or not set(block) <= _BLOCK_FIELDS:
        raise ValueError(f"{name}: an episode env entry is {{episode, catalogue?, version?, rows?}}")
    copy = json.loads(json.dumps(dict(block)))
    env = {"episode": copy["episode"], "sampling": {"kind": PUBLIC_SEED_POOL}, "missing_box": "graded"}
    try:
        _validate_episode(name, env, max_episode_tokens=MAX_RL_EPISODE_TOKENS)
        if "catalogue" in copy:
            validate_catalogue(name, copy["catalogue"], copy["episode"])
    except ServiceContractError as exc:
        raise ValueError(str(exc)) from exc
    version = copy.get("version")
    if version is not None and (not isinstance(version, str) or len(version) != 64
                                or any(c not in "0123456789abcdef" for c in version)):
        raise ValueError(f"{name}.version must be a sha256 hex digest")
    rows = None
    if "rows" in copy:
        from reliquary.protocol.rl_prompt_ranges import parse_prompt_rows

        rows = parse_prompt_rows(copy["rows"], f"{name}.rows")
    if "customer" not in (copy.get("catalogue") or {}):
        # A version's frozen tasks train when its owner opened it to RL (the admin's index, checked at the order);
        # every other env's rows are the catalog's RL rows.
        _refuse_outside_rl_rows(name, copy["episode"], rows)
    return copy


def _refuse_outside_rl_rows(name: str, episode: Mapping[str, Any], rows) -> None:
    """The environment catalog decides what RL may draw: the block's package must be a catalog env, its split an
    RL split, and its rows (all of the split without ``rows``) RL rows of it. Never an eval or batch split."""
    from reliquary.env_catalog import package_name, refuse_rl_rows

    intervals: list[tuple[int, int]] = []
    if rows is not None:
        start = rows.start
        for a, b in (*rows.exclude, (rows.end, rows.end)):
            if start < a:
                intervals.append((start, a))
            start = b
    try:
        refuse_rl_rows(package_name(episode["env_package"]), episode["split"], intervals, whole_split=rows is None)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None


def episode_prompt_rows(name: str, block: Mapping[str, Any], taskset_rows: int):
    """The ``PromptRows`` a validated block offers of a taskset of ``taskset_rows`` rows (no ``rows``: all of
    them). ValueError when the declared rows run past the taskset."""
    from reliquary.protocol.rl_prompt_ranges import PromptRows, parse_prompt_rows

    taskset_rows = int(taskset_rows)
    if "rows" not in block:
        return PromptRows(0, taskset_rows)
    rows = parse_prompt_rows(block["rows"], f"{name}.rows")
    if rows.end > taskset_rows:
        raise ValueError(f"{name}.rows ends at {rows.end}, past the installed taskset's {taskset_rows} rows")
    return rows


def async_episode_policy(name: str, block: Mapping[str, Any], *, rollouts: int | None = None):
    """The ``EpisodeEnvPolicy`` of a validated block on the async path (its pool: 2 x the lease's rollouts)."""
    from reliquary.protocol.service_contract import (
        EPISODE_BUDGET_FIELDS, EpisodeEnvPolicy, harness_mix_pairs, harness_pairs,
    )

    episode = block["episode"]
    return EpisodeEnvPolicy(
        environment=name, sandbox_env=episode["sandbox_env"], split=episode["split"],
        env_package=episode["env_package"], tools=tuple(episode["tools"]), max_turns=episode["max_turns"],
        max_tokens_per_turn=episode["max_tokens_per_turn"], max_episode_tokens=episode["max_episode_tokens"],
        budgets=tuple((f, episode["budgets"][f]) for f in EPISODE_BUDGET_FIELDS),
        pool_seeds=2 * int(rollouts or _rollouts()), harness=harness_pairs(episode),
        harness_mix=harness_mix_pairs(episode))


def load_episode_environment(name: str, block: Mapping[str, Any], *, build_source=None):
    """The env's ``SignedEpisodeEnvironment`` (its ``source`` is the task source). Blocking: a bridged env loads
    its package and its taskset. ValueError when the install is not the block's."""
    from reliquary.environment.agentic_swe import harness_value_refusal
    from reliquary.environment.registry import find_environment_spec
    from reliquary.environment.signed_episode import SignedEpisodeEnvironment

    # The harness (or every harness of the mix) the block names must be one this build serves at that digest,
    # and a code scaffold needs the block's tools to be bash (+ edit) (refused, never judged).
    refusal = harness_value_refusal(block["episode"].get("harness"), block["episode"].get("tools"))
    if refusal:
        raise ValueError(f"{name}: {refusal}")
    catalogue = block.get("catalogue")
    if catalogue is None:
        from reliquary.environment import load_environment

        spec = find_environment_spec(name)
        if spec is None or spec.interaction_mode != "signed_episode":
            raise ValueError(f"{name}: no catalogue and not a registered signed-episode environment")
        environment = load_environment(name)
        episode_prompt_rows(name, block, len(environment))
        return environment
    from reliquary.environment.bridged_episode import (
        BridgedEnvConfig, BridgedEpisodeSource, catalogue_spec, customer_source, is_customer_catalogue,
    )
    from reliquary.environment.registry import register_catalogue_spec

    pinned = block["episode"]["env_package"]
    if is_customer_catalogue(catalogue):
        # A version's frozen tasks, served by the gateways' customer entry: read through the env hub.
        source = (build_source or customer_source)(catalogue, env_package=pinned, validator=True)
    else:
        config = BridgedEnvConfig.from_catalogue(name, catalogue)
        source = (build_source or BridgedEpisodeSource)(config)
    if source.identity != pinned:
        raise ValueError(f"{name}: {source.identity} is installed, the task pins {pinned}")
    manifest = source.manifest_sha256()
    if block.get("version") is not None and manifest != block["version"]:
        raise ValueError(f"{name}: the installed taskset's manifest {manifest[:16]} is not the task's "
                         f"{str(block['version'])[:16]}")
    episode_prompt_rows(name, block, len(source))
    register_catalogue_spec(catalogue_spec(name, manifest))
    return SignedEpisodeEnvironment(name, source)


__all__ = ["async_episode_policy", "episode_env_alias", "episode_prompt_rows", "load_episode_environment",
           "validate_episode_block"]
