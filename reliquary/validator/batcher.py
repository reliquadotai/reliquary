"""GrpoWindowBatcher — orchestrator for the free-prompt GRPO market.

Holds a flat list of validated submissions per window + a reference to the
validator's shared ``CooldownMap``.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import field
from typing import Any


from reliquary.environment.registry import get_environment_spec
from reliquary.validator.prompt_content import render_canonical_prompt

logger = logging.getLogger(__name__)


def _environment_policy(env: Any, field: str, default: Any = None) -> Any:
    """Resolve registered policy while retaining local test-env embedding."""

    try:
        return getattr(
            get_environment_spec(str(getattr(env, "name", ""))),
            field,
        )
    except (AttributeError, ValueError):
        return getattr(env, field, default)


def _render_environment_prompt(env: Any, tokenizer: Any, prompt_idx: int) -> str:
    mode = _environment_policy(env, "interaction_mode", "single_turn")
    if mode == "signed_episode":
        # The task source's prompt verbatim (exactly what the harness renders, which the
        # admission compared token for token with the trajectory's prompt); never a chat template here.
        return str(env.get_problem(prompt_idx)["prompt"])
    if mode == "episode":
        from reliquary.environment.agentic.compat import rendered_episode_prompt

        return rendered_episode_prompt(env, prompt_idx)
    problem = env.get_problem(prompt_idx)
    from reliquary.constants import thinking_for_environment

    return render_canonical_prompt(
        tokenizer,
        str(problem["prompt"]),
        thinking=thinking_for_environment(str(getattr(env, "name", ""))),
        system=problem.get("system") or None,
    )


def admission_problem_materials(env: Any, tokenizer: Any, prompt_idx: int):
    """The trusted problem data admission grades against: the problem, its rendered prompt and its reward
    materials. Shared by the window batcher and the async submission path (``rl_submit``)."""
    from reliquary.validator.admission import AdmissionProblemMaterials

    problem = env.get_problem(prompt_idx)
    rendered_prompt = _render_environment_prompt(env, tokenizer, prompt_idx)
    code_cases = None
    reward_materials = None
    try:
        from reliquary.environment.registry import get_environment_spec

        spec = get_environment_spec(getattr(env, "name", ""))
    except ValueError:
        spec = None
    materializer_name = (
        spec.reward_materializer_method if spec is not None else None
    )
    cases_loader = (
        getattr(env, materializer_name, None)
        if materializer_name
        else None
    )
    if callable(cases_loader):
        reward_materials = cases_loader(problem)
        # `code_cases` is the older, narrower channel; what fills it is the
        # environment asking for the sandbox, not its name. The name test
        # this replaces would never have matched a packaged code
        # environment, which is the same environment under another name.
        if spec is not None and spec.admission_resource_class == "sandbox":
            code_cases = list(reward_materials)
    return AdmissionProblemMaterials(
        problem=dict(problem),
        rendered_prompt=rendered_prompt,
        code_cases=code_cases,
        reward_materials=reward_materials,
    )


# What a signed episode's proof copy never carries: the transcript (up to 8 MiB, with a session token;
# no proof reads it) and the BFT carve-out keys (a signed episode has no injected span: every model
# position is drawn, so nothing may exempt one from the forced-seed check).
_SIGNED_EPISODE_PROOF_DROPPED_META = ("forced", "force_span")


# Admission stages that consume no grading work and produce no candidate, so
# they must not hold one of the MAX_PROOF_GRADING_ATTEMPTS_PER_WINDOW receipts
# the rest of the fleet needs to fill the window.
#
# Everything up to "logical_dedup" is decided before the grader runs: these are
# protocol-conformance failures a correctly configured miner never produces.
# "zone" is the deliberate exception that DID grade — a reward landing outside
# the difficulty band is a natural outcome of honest prompt prospecting, not a
# fault, so it is not charged either. Post-grading stages that are
# miner-attributable ("reward", "code_grader*") stay charged: they consumed
# real work and the submission was not honest about it.
_NON_PRODUCTIVE_ADMISSION_STAGES = frozenset(
    {
        "seal_extension",
        "window",
        "checkpoint",
        "prompt",
        "prompt_range",
        "cooldown",
        "prompt_capacity",
        "schema",
        "token_invariant",
        "legacy_merkle",
        "tokens",
        "prompt_binding",
        "dedup",
        "logical_dedup",
        "zone",
        "service_exploration_banned",
    }
)

_PROOF_FAILURE_DEBT_STAGES = frozenset(
    {
        "code_grader_crash",
        "grail",
        "termination",
        "force_span",
        "logprob",
        "distribution",
        "boxed_answer",
        "token_authenticity",
        "all_token_authenticity",
        "code_semantic_auth",
        "forced_seed",
    }
)


# v2 difficulty auction: batch selection is drand-anchored at seal time (see
# ``batch_selection.py``). Multiple miners may submit on the same ``prompt_idx``
# within a window, capped at ``MAX_SUBMISSIONS_PER_PROMPT`` per prompt. The
# same-prompt winner is resolved at SEAL (the first submission for a prompt that
# PASSES the proof takes the slot), not at admission, so no wire-level
# PROMPT_CLAIMED reject is needed.


# Monotone across every ``_ProvenGroup`` this process builds. Only compared
# within one batcher's pool; process-wide scope makes every order total.
_proven_group_sequence = itertools.count(1)
