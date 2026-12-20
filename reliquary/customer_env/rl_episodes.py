"""A training order on an agentic version: the RL episode env block its task declares.

An agentic version (a record of ``kind: agentic``: Harbor tasks, a verifiers package's agentic tasks, an OpenEnv
server) trains as an episode env of the order's task (``rl_episode_envs``), named by a short alias (the contract's
env ids are ``[a-z0-9_]``). Its catalogue names the version (``{"customer": ...}``): miners read its frozen tasks
from the controller, validators through the env hub, the gateways serve them through their ``customer`` entry.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from reliquary.customer_env import parse_env_id
from reliquary.customer_env.frozen import NATIVE, TOOLS, episode_harness, episode_tools, legacy_refusal, native_family

EPISODE_CAPABILITY = "signed-sandbox-episode/v1"
DEFAULT_MAX_TURNS = 32
DEFAULT_MAX_EPISODE_TOKENS = 65536
DEFAULT_BUDGETS = {"max_calls": 128, "per_call_timeout_s": 600, "cpu_s": 3600, "wall_s": 3600,
                   "memory_bytes": 4 * 1024**3, "pids": 1024, "disk_bytes": 8 * 1024**3}


def version_alias(env_id: str) -> str:
    """The episode env id an order names a version by: ``v_<name>_<sha256 head>`` (``[a-z0-9_]``, under 64)."""
    env = parse_env_id(env_id)
    name = re.sub(r"[^a-z0-9]+", "_", env.name.lower()).strip("_")[:40] or "version"
    return f"v_{name}_{env.sha256[:12]}"


def is_agentic(record: Any) -> bool:
    return (record.get("kind") if isinstance(record, Mapping) else getattr(record, "kind", None)) == "agentic"


def episode_block(record: Any, *, identity: str, model: str, max_turns: int | None = None, max_tokens_per_turn: int,
                  max_episode_tokens: int | None = None, budgets: Mapping[str, int] | None = None,
                  native: bool = True) -> dict:
    """The order's block for an agentic version: its split, the gateway entry's identity, the tools and harness its
    format offers ``model`` (the order's base model: an env server's version plays ``native@1`` at its family's
    digest with the env's functions; a model without a family keeps ``openenv-step@1``; Harbor and verifiers keep
    the bash compatibility harness; on a native-only family every format plays ``native@1``), the order's turn and
    token bounds, the session budgets; its catalogue naming the version. ``native`` False: the legacy choice
    whatever the model (a task builds no env spec), refused on a native-only family (``legacy_refusal``)."""
    view = record if isinstance(record, Mapping) else record.view()
    env_id = view["env_id"]
    env = parse_env_id(env_id)
    fmt = view.get("format") or "verifiers"
    if fmt not in TOOLS:
        raise ValueError(f"{env_id}: format {fmt!r} has no agentic episode")
    episode = {"kind": EPISODE_CAPABILITY, "sandbox_env": "customer",
               "split": f"{env.account}/{env.name}@{env.sha256}", "env_package": identity,
               "tools": sorted(episode_tools(fmt, model if native else None)),
               "max_turns": int(max_turns or DEFAULT_MAX_TURNS),
               "max_tokens_per_turn": int(max_tokens_per_turn),
               "max_episode_tokens": int(max_episode_tokens or DEFAULT_MAX_EPISODE_TOKENS),
               "budgets": {**DEFAULT_BUDGETS, **dict(budgets or {})}}
    family = native_family(fmt, model) if native else None
    if family is None and (refusal := legacy_refusal(model)) is not None:
        raise ValueError(f"{refusal} ({env_id})")
    if family is not None:
        from reliquary_harness.native import NATIVE_V1

        episode["harness"] = {"id": NATIVE[0], "version": NATIVE[1], "digest": NATIVE_V1.digest_for(family.name)}
    elif (harness := episode_harness(fmt)) is not None:
        from reliquary_harness.spec import get_spec

        spec = get_spec(*harness)
        episode["harness"] = {"id": spec.id, "version": spec.version, "digest": spec.digest}
    customer = {"env_id": env_id, "tasks_sha256": env.sha256}
    if view.get("image_digest"):
        customer["image"] = view["image_digest"]
    return {"episode": episode, "catalogue": {"customer": customer}}


__all__ = ["DEFAULT_BUDGETS", "DEFAULT_MAX_TURNS", "episode_block", "is_agentic", "version_alias"]
