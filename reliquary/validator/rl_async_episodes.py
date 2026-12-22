"""Signed-episode envs on the async RL validator (rl-async-design.md §4.10; implementation map §9).

Where the policies come from. The window path reads an episode env's policy from the order contract (its env
entry's ``episode`` block and public ``catalogue``). The async path has no order: the task's registry entry
carries the same blocks, under ``params["rl_episode_envs"]`` (``EPISODE_ENVS_PARAM``)::

    {"<env>": {"episode": {kind, sandbox_env, split, env_package, tools, max_turns, max_tokens_per_turn,
                           max_episode_tokens, budgets},          # the order's episode block, validated as such
               "catalogue": {package, options, rl_split, image_lock_sha256},   # optional: a bridged env
               "version": "<manifest sha256>",                   # optional: the bridged install's manifest
               "rows": {start, end, exclude?}}}                  # optional: the taskset rows RL draws from

The blocks are validated with the contract's own rules (``service_contract._validate_episode``,
``validate_catalogue``), so a block that an order would refuse is refused here too, except the token
ceiling: an RL episode is bounded by ``MAX_RL_EPISODE_TOKENS`` (the RL rollout cap), not the corpus trajectory
cap. The env name must be in the entry's ``env_split`` (the trainer's mix). The registry is the one document validators, miners and the
trainer already read, signed off by the operator who declared the task: no second source of truth. Miners read
it back from the validator (``GET /rl/episodes``, ``episodes_answer``), which serves exactly the blocks it grades
with. The seed pool of an async policy is ``2 x GROUP_ROLLOUTS`` (a lease has 16 rollouts, its sessions are
numbered 0..15; ``pool_seeds`` only sizes the session policy's per-key caps).

Rows (``rows``, ``rl_prompt_ranges.PromptRows``): ``[start, end)`` of the taskset minus ``exclude`` (rows and
``[a, b)`` intervals: tasks the RL run must not draw, e.g. a corpus's rows or tasks whose grading is broken).
Without it the whole taskset. Checked against the installed taskset's length when the env loads; the validator
refuses a lease outside it and the miner draws inside it, both from this block (``episode_prompt_rows``).

The task source: a bridged env (a ``catalogue``) is built from it (``bridged_episode``: the same
``BridgedEpisodeSource`` the window validator and miners build) and registered as a catalogue spec; its
installed identity must be the block's ``env_package`` and, with ``version``, its manifest that digest. An env
without a catalogue must be a registered signed-episode env (``load_environment(name).source``).

Lease lifetime (``episode_lease_expiry_s``): sandbox time counts in a lease's latency (§4.10). Default for an
episode env: the episode's whole token budget at the reference decode speed times the margin (the single-turn
rule, with ``max_episode_tokens``), plus the session's ``wall_s`` budget (tools may use all of it), plus
``EPISODE_SESSION_SLACK_S`` (opens queued behind the fleet, image prepare, transcript upload). The 16 episodes of
a lease run side by side, so one session's budget, not 16. ``params["rl_lease_expiry_s"] = {env: seconds}``
(``LEASE_EXPIRY_PARAM``) overrides any env's lifetime, single-turn ones included (calibrated at qualification).

The sandbox side (``build_rl_lease_sandbox``) is the window's (``rl_sandbox_wiring``) without windows: the
validator's token key, the machine directory and fleet, a session book and issuer whose only engagement book is
``RlLeaseEngagements`` (kind ``rl_lease``: the lease is the precommit), sessions stored under their own prefix
(``RL_LEASE_SESSION_PREFIX``), the session open / close routes under ``/rl`` (no precommit route), and one
``LeaseEpisodeChecker`` per env. Per-hotkey live and hourly-open caps are lifted: the lease quota bounds a hotkey
(at most 16 sessions per open lease, ``exclusive``), the daily abort cap is kept, scaled for 16-session groups.

Not ported, by design: the window's session settlement (sessions marked submitted or handed back on a group's
verdict) and the yield ledger / yield quota. The engagement already makes a transcript single-use (one session
per (lease, rollout), a lease closes at its first submission) and the lease quota decides how many sessions a
hotkey holds; settlement and yield are the window's capacity accounting (who may open how much), which the
lease quota replaces. Sessions end by their close (final record) or their expiry (``maintain_forever``).

Sandbox failures (``lease_failure``, the lease book's ``sandbox_failure``): a lease that ends unsubmitted (expiry
or forfeit) while the last session of one of its rollouts was ended by our side (a signed ``box_failed`` or
``aborted`` final, a drained machine, a signed open refusal) is released without a quota cut. Only the session
book's records count, verified at their close: a miner's forfeit reason is a label, never evidence.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from reliquary.agentic.blocks import (  # noqa: F401 - shared with the LoRA loop, re-exported here
    _BLOCK_FIELDS, _refuse_outside_rl_rows, _rollouts, async_episode_policy, episode_prompt_rows,
    load_episode_environment, validate_episode_block,
)

logger = logging.getLogger(__name__)

EPISODE_ENVS_PARAM = "rl_episode_envs"
LEASE_EXPIRY_PARAM = "rl_lease_expiry_s"
EPISODE_SESSION_SLACK_S = 300.0
"""Beyond the session's wall budget: an open waiting for a fleet slot, the image prepare, the transcript upload."""
SESSION_MAINTAIN_SECONDS = 60.0
RESTORE_ATTEMPTS = 3
RESTORE_TIMEOUT_S = 900.0   # 17k sessions (4 days of SWE/TMax) took ~40 s at 64 reads; 60 s at 16 timed out
RESTORE_BACKOFF_S = 5.0
STOP_TIMEOUT_S = 10.0
MEMORY_FLOOR_ENV = "RELIQUARY_RL_EPISODE_MEMORY_FLOOR_BYTES"
"""Controller-side memory floor per env (``memory_floors``): JSON {env: bytes}, e.g. {"swe_v1": 4294967296}."""


def episode_blocks(params: Mapping[str, Any], envs=None) -> dict[str, dict]:
    """The task's episode env blocks (``EPISODE_ENVS_PARAM``), validated; every one must be an env of ``envs``
    (the entry's env split) when given."""
    raw = params.get(EPISODE_ENVS_PARAM) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{EPISODE_ENVS_PARAM} must map env names to episode blocks")
    blocks = {str(name): validate_episode_block(name, block) for name, block in raw.items()}
    if envs is not None:
        missing = sorted(set(blocks) - set(envs))
        if missing:
            raise ValueError(f"episode envs {missing} are not in the task's env_split")
    return blocks


def memory_floors(raw: str | None = None) -> dict[str, int]:
    """``MEMORY_FLOOR_ENV``: env -> the least memory (bytes) a session of it is issued, at most the sandbox's
    ceiling (``EPISODE_BUDGET_CEILINGS``). ``raw`` None: the environment's. ValueError when malformed."""
    import os

    from reliquary.protocol.service_contract import EPISODE_BUDGET_CEILINGS

    raw = os.environ.get(MEMORY_FLOOR_ENV) if raw is None else raw
    if raw is None or not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{MEMORY_FLOOR_ENV} is not JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{MEMORY_FLOOR_ENV} must map env names to bytes")
    ceiling = EPISODE_BUDGET_CEILINGS["memory_bytes"]
    for name, floor in value.items():
        if type(floor) is not int or not 0 < floor <= ceiling:
            raise ValueError(f"{MEMORY_FLOOR_ENV}[{name!r}] must be an int of bytes in (0, {ceiling}]")
    return dict(value)


def episode_policies(blocks: Mapping[str, Mapping[str, Any]], floors: Mapping[str, int] | None = None) -> dict:
    """The validator's policies: each block's, its memory budget raised to the env's floor (``memory_floors``;
    None: the environment's). Only the issued sessions change: ``GET /rl/episodes`` serves the blocks as declared."""
    floors = memory_floors() if floors is None else dict(floors)
    unknown = sorted(set(floors) - set(blocks))
    if unknown:
        raise ValueError(f"{MEMORY_FLOOR_ENV} names envs that are not episode envs: {unknown}")
    policies = {name: async_episode_policy(name, block) for name, block in blocks.items()}
    for name, floor in sorted(floors.items()):
        budgets = policies[name].budgets_dict()
        if floor > budgets["memory_bytes"]:          # only ever raised
            budgets["memory_bytes"] = floor
            policies[name] = dataclasses.replace(policies[name], budgets=tuple(budgets.items()))
        logger.info("rl episode env %s: session budgets %s (memory floor %d)", name, budgets, floor)
    return policies


def expiry_overrides(params: Mapping[str, Any]) -> dict[str, float]:
    raw = params.get(LEASE_EXPIRY_PARAM) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{LEASE_EXPIRY_PARAM} must map env names to seconds")
    out = {}
    for name, seconds in raw.items():
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not float(seconds) > 0:
            raise ValueError(f"{LEASE_EXPIRY_PARAM}[{name!r}] must be a positive number of seconds")
        out[str(name)] = float(seconds)
    return out


# --- the sandbox side ---------------------------------------------------------------------------------------------
@dataclass
class RlLeaseSandbox:
    signer: Any = field(repr=False)
    token_verifier: Any = field(repr=False)
    fleet: Any
    book: Any
    issuer: Any
    routers: tuple
    checkers: dict
    environments: tuple[str, ...] = ()
    views: dict = field(default_factory=dict)        # env -> EpisodeEnvironmentView (its policy, its task resolver)
    rollouts: int = 16
    restore_attempts: int = RESTORE_ATTEMPTS
    restore_timeout_s: float = RESTORE_TIMEOUT_S
    restore_backoff_s: float = RESTORE_BACKOFF_S

    async def lease_refusal(self, environment: str, prompt_idx: int) -> tuple[str, dict] | None:
        """Why a lease on this episode task is not granted now, or None: the fleet must host its ``rollouts``
        sessions at once (``rl_sandbox_wiring.placement_refusal``: ``fleet_unavailable`` retryable,
        ``task_unservable`` for that task). Not an episode env here: None."""
        from reliquary.validator.rl_sandbox_wiring import placement_refusal

        view = self.views.get(environment)
        if view is None:
            return None
        try:
            return await placement_refusal(fleet=self.fleet, view=view, session_policy=self.book.policy,
                                           environment=environment, task_index=int(prompt_idx),
                                           group=self.rollouts, clock=time.time)
        except Exception as exc:
            logger.warning("episode lease admission failed (%s): refused retryably", type(exc).__name__)
            return "fleet_unavailable", {"environment": environment}

    def lease_failure(self, lease) -> tuple[str, str] | None:
        """``LeaseBook.sandbox_failure``: why our side failed one of this lease's episodes, from the session book
        (``rl_engagements.lease_sandbox_failure``); None for a lease of an env this sandbox does not serve."""
        from reliquary.sandbox.rl_engagements import lease_sandbox_failure

        if lease.environment not in self.environments:
            return None
        return lease_sandbox_failure(self.book, lease)

    async def start(self) -> None:
        """Before serving: the directory read once, then the lease sessions restored (bounded, retried; a restore
        that still fails raises: a validator that lost its sessions would let a rollout be played twice)."""
        await self.fleet.refresh_if_due()
        restored = 0
        for attempt in range(1, self.restore_attempts + 1):
            try:
                restored = await asyncio.wait_for(self.issuer.restore(), self.restore_timeout_s)
                break
            except Exception as exc:
                if attempt == self.restore_attempts:
                    logger.error("rl lease sessions not restored after %d attempts (%s): the validator does not "
                                 "start", attempt, type(exc).__name__)
                    raise
                await asyncio.sleep(self.restore_backoff_s * 2 ** (attempt - 1))
        logger.info("rl lease sessions restored: %d", restored)

    def background(self) -> list:
        return [self.fleet.run(), self.issuer.maintain_forever(SESSION_MAINTAIN_SECONDS)]

    async def stop(self, timeout: float = STOP_TIMEOUT_S) -> None:
        await self.issuer.drain(timeout)


__all__ = ["EPISODE_ENVS_PARAM", "EPISODE_SESSION_SLACK_S", "LEASE_EXPIRY_PARAM", "MEMORY_FLOOR_ENV",
    "RlLeaseSandbox", "async_episode_policy", "episode_blocks", "episode_policies", "episode_prompt_rows",
    "memory_floors", "expiry_overrides", "load_episode_environment", "validate_episode_block"]
