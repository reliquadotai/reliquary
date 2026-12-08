"""How a newly declared task uses each environment by default.

Each body is restated from the compiled profile named in
``CATALOG_PROVENANCE``; a test holds them equal and pins every digest. The
compiled profiles keep their own literals: this catalog is read only when a
task is declared, never by a running validator.

A model that needs another budget gets a per-task override, not a new default.

``RELIQUARY_ENV_CATALOG_FILE`` (``env_catalog.CATALOG_FILE_ENV``) serves the bodies of the registry snapshot in
force instead (``customer_env.snapshot.served_catalog``): every env the file serves takes the body its version
pins, verified there against the version's digest and here to parse back to the same bytes; the code's other
bodies stay. A file that is unreadable, or serves an env the code has a body for without one, stops the process:
the code's bodies are never served by mistake. ``CODE_ENVIRONMENT_CATALOG`` is the code's, the shadow reference.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from reliquary.protocol.profiles import (
    EnvironmentProfile,
    EpisodeProfile,
    PromptTemplateProfile,
    ProtocolProfile,
    SamplingProfile,
)

# The only fields a task may override. Everything else is what the environment
# is; `bft` is left out because only legacy thinking-model profiles use it.
TUNABLE_FIELDS = frozenset({
    "max_new_tokens",
    "thinking",
    "batch_target",
    "prompt_cooldown_windows",
    "episode.max_turns",
    "episode.max_action_tokens",
    "episode.max_episode_tokens",
})

_EXTERNAL_PROMPT = PromptTemplateProfile("reliquary-external-prompt-v1", "$problem")


def _jsonl_tools_episode(max_turns: int) -> EpisodeProfile:
    return EpisodeProfile(
        schema="reliquary/episode/v1",
        renderer_id="reliquary-jsonl-tools-v1",
        max_turns=max_turns,
        max_action_tokens=1024,
        max_episode_tokens=16384,
        max_observation_bytes=65536,
    )


CODE_ENVIRONMENT_CATALOG: Mapping[str, EnvironmentProfile] = MappingProxyType({
    "openmathinstruct": EnvironmentProfile(
        max_new_tokens=8192,
        bft=None,
        answer_format="boxed",
        prompt_template=PromptTemplateProfile(
            "openmathinstruct-step-by-step-v1",
            "Solve the following math problem step by step.\n\n"
            "$problem\n\n"
            "Put your final answer within \\boxed{}.",
        ),
    ),
    "opencodeinstruct": EnvironmentProfile(
        max_new_tokens=8192,
        bft=None,
        prompt_template=PromptTemplateProfile(
            "opencodeinstruct-step-by-step-v1",
            "Solve the following programming problem step by step.\n\n"
            "$problem$contract\n\n"
            "After your reasoning, provide the final implementation in the last "
            "fenced Python code block.",
        ),
    ),
    "reliquary_logic_v2": EnvironmentProfile(
        max_new_tokens=8192,
        bft=None,
        answer_format="last_json_object_v1",
        batch_target=16,
        prompt_template=_EXTERNAL_PROMPT,
        environment_contract_id="reliquary/answer-json/v1",
        environment_manifest_sha256=(
            "1e4e05cae799d8e71d8876b0f7526c5b09ca1d5a9ab05f364fb35539288c5019"
        ),
    ),
    "reliquaryverifiable_v1": EnvironmentProfile(
        max_new_tokens=1024,
        bft=None,
        answer_format="last_json_object_v1",
        prompt_template=PromptTemplateProfile("reliquary-records-v1", "$problem"),
        batch_target=16,
        environment_contract_id="reliquary-records-v1",
        environment_manifest_sha256=(
            "d0d5d838e40b383d1c95a62d1cdded8458f4a7b62df621c87c9435b62207929b"
        ),
    ),
    "reliquary_stateful_tools_v1": EnvironmentProfile(
        max_new_tokens=16384,
        bft=None,
        answer_format="episode_json_action_v1",
        batch_target=16,
        environment_contract_id="reliquary-stateful-tools-v1",
        environment_manifest_sha256=(
            "0f490881544ba065bf33b974032adbc3f844d2c3978bcd6ca8dbb7089baa8f18"
        ),
        episode=_jsonl_tools_episode(max_turns=8),
    ),
    "reliquary_retrieval_tools_v1": EnvironmentProfile(
        max_new_tokens=16384,
        bft=None,
        answer_format="episode_json_action_v1",
        batch_target=16,
        environment_contract_id="reliquary-retrieval-tools-v1",
        environment_manifest_sha256=(
            "1c53afdf6acc59dd7df0693b7486e47de94d79977404841d1368ffb2571c0c7d"
        ),
        episode=_jsonl_tools_episode(max_turns=6),
    ),
    "reliquary_workspace_tools_v1": EnvironmentProfile(
        max_new_tokens=16384,
        bft=None,
        answer_format="episode_json_action_v1",
        batch_target=16,
        environment_contract_id="reliquary-workspace-tools-v1",
        environment_manifest_sha256=(
            "7f0465cff80aefc489e0302d21222728115e0094df33858d6c613fa5423489e2"
        ),
        episode=_jsonl_tools_episode(max_turns=7),
    ),
    "reliquarylogic_v1": EnvironmentProfile(
        max_new_tokens=8192,
        bft=None,
        answer_format="last_json_object_v1",
        prompt_template=PromptTemplateProfile(
            "reliquary-logic-step-by-step-v1",
            "Solve the following problem step by step.\n\n"
            "$problem\n\n"
            "After your reasoning, give the final answer in the last fenced JSON "
            "code block.",
        ),
        batch_target=16,
        environment_contract_id="reliquary-logic-v1",
        environment_manifest_sha256=(
            "9cb29e487321b2e6c005f2a1a89ccffecf01b1c09bfd03337094e338ab912ca9"
        ),
    ),
    "reliquary_dapo_math_v1": EnvironmentProfile(
        max_new_tokens=32768,
        bft=None,
        answer_format="boxed",
        batch_target=8,
        prompt_template=_EXTERNAL_PROMPT,
        environment_contract_id="reliquary/boxed-answer/v1",
        environment_manifest_sha256=(
            "cca437d73e8183a6df4af4780e00e34cd26fed03238b18208898b1e2586d2035"
        ),
        prompt_cooldown_windows=1741,
    ),
    "reliquary_science_v1": EnvironmentProfile(
        max_new_tokens=32768,
        bft=None,
        answer_format="boxed",
        batch_target=8,
        prompt_template=_EXTERNAL_PROMPT,
        environment_contract_id="reliquary/boxed-answer/v1",
        environment_manifest_sha256=(
            "eca7e0cc921202d4eafc640a3538832821839ed912b76f71fe7fe6112f291473"
        ),
        prompt_cooldown_windows=1359,
    ),
    "reliquary_hard_math_v1": EnvironmentProfile(
        max_new_tokens=32768,
        bft=None,
        answer_format="boxed",
        batch_target=8,
        prompt_template=_EXTERNAL_PROMPT,
        environment_contract_id="reliquary/boxed-answer/v1",
        environment_manifest_sha256=(
            "cda025161a6c551abed72a96b7cbbefdac5cf5eab217df37831d947b2e55a6df"
        ),
        prompt_cooldown_windows=2904,
    ),
    "reliquary_instruction_following_v1": EnvironmentProfile(
        max_new_tokens=8192,
        bft=None,
        answer_format="text",
        batch_target=16,
        prompt_template=_EXTERNAL_PROMPT,
        environment_contract_id="reliquary/checked-answer/v1",
        environment_manifest_sha256=(
            "84b8698446e68e057faea54ea4045cd198c21fb6bd0a7c8fc259a7659c4e483d"
        ),
        prompt_cooldown_windows=1839,
        thinking=False,
    ),
    "reliquary_code_v1": EnvironmentProfile(
        max_new_tokens=8192,
        bft=None,
        answer_format="fenced_python",
        batch_target=16,
        prompt_template=_EXTERNAL_PROMPT,
        environment_contract_id="reliquary/python-cases/v1",
        environment_manifest_sha256=(
            "71e4f23c614b7f321bbb9f6cf74f98b772137442bdf9960e5b6d9b6387f41216"
        ),
    ),
    "reliquary_competitive_code_v1": EnvironmentProfile(
        max_new_tokens=16384,
        bft=None,
        answer_format="fenced_python",
        batch_target=8,
        prompt_template=_EXTERNAL_PROMPT,
        environment_contract_id="reliquary/stdio-program/v1",
        environment_manifest_sha256=(
            "42a38bda5b3e5910fde5fdfb0ea8537a5f2e53cdd1b2447ef4a8649757beac50"
        ),
        prompt_cooldown_windows=340,
    ),
    "reliquary_general_v1": EnvironmentProfile(
        max_new_tokens=16384,
        bft=None,
        answer_format="text",
        batch_target=16,
        prompt_template=_EXTERNAL_PROMPT,
        environment_contract_id="reliquary/checked-answer/v1",
        environment_manifest_sha256=(
            "fc874fefc78de44891b94401a77f71d1b6fb4d5048e04d7908b073eb681b84f1"
        ),
        prompt_cooldown_windows=7664,
    ),
    "reliquary_telecom_solo_v1": EnvironmentProfile(
        max_new_tokens=49152,
        bft=None,
        answer_format="episode_json_action_v1",
        batch_target=4,
        environment_contract_id="reliquary/episode-json/v1",
        environment_manifest_sha256=(
            "74d0e7569247eabc3d4fb2d909773f2b1f1d8430a4ce4f4fd09c6ad6e6794b05"
        ),
        prompt_cooldown_windows=60,
        episode=EpisodeProfile(
            schema="reliquary/episode/v1",
            renderer_id="reliquary-chatml-tools-v1",
            max_turns=40,
            max_action_tokens=4096,
            max_episode_tokens=49152,
            max_observation_bytes=65536,
        ),
    ),
})

# Environment -> the compiled profile its body was taken from: the newest one
# declaring it, which for OMI/OCI is also the first with a prompt template.
CODE_PROVENANCE: Mapping[str, str] = MappingProxyType({
    "openmathinstruct": "qwen3-4b-base-dapo-reliquary-v1",
    "opencodeinstruct": "qwen3-4b-base-dapo-reliquary-v1",
    "reliquary_logic_v2": "qwen3-4b-base-dapo-reliquary-v1",
    "reliquaryverifiable_v1": "qwen3-4b-reliquary-verifiable-v6-dev1",
    "reliquary_stateful_tools_v1": "qwen3-4b-reliquary-episode-v7-dev1",
    "reliquary_retrieval_tools_v1": "qwen3-4b-reliquary-episode-v7-dev1",
    "reliquary_workspace_tools_v1": "qwen3-4b-reliquary-episode-v7-dev1",
    "reliquarylogic_v1": "qwen3-4b-reliquary-logic-v8-dev1",
    "reliquary_dapo_math_v1": "teutonic-9b-reliquary-suite-v9-dev1",
    "reliquary_science_v1": "teutonic-9b-reliquary-suite-v9-dev1",
    "reliquary_hard_math_v1": "teutonic-9b-reliquary-suite-v9-dev1",
    "reliquary_instruction_following_v1": "teutonic-9b-reliquary-suite-v9-dev1",
    "reliquary_code_v1": "teutonic-9b-reliquary-suite-v9-dev1",
    "reliquary_competitive_code_v1": "teutonic-9b-reliquary-suite-v9-dev1",
    "reliquary_general_v1": "teutonic-9b-reliquary-suite-v9-dev1",
    "reliquary_telecom_solo_v1": "teutonic-9b-reliquary-suite-v9-dev1",
})


def body_contract(name: str, profile: EnvironmentProfile) -> dict:
    """``profile`` exactly as a contract writes it under ``environments``.

    Serialized through a throwaway profile, so there is one writer for the bytes.
    """
    holder = ProtocolProfile(
        profile_id="catalog", model_id="-", model_revision="-", protocol_version=0,
        collection_seconds=0, upload_grace_seconds=0, prompt_encoding="raw",
        sampling=SamplingProfile(rollouts=1, temperature=1.0, top_p=1.0, top_k=0, do_sample=False),
        environments={name: profile},
    )
    return holder.to_generation_contract()["environments"][name]


def environment_body_contract(name: str) -> dict:
    """A catalog body exactly as a contract writes it under ``environments``."""
    return body_contract(name, ENVIRONMENT_CATALOG[name])


def from_document(document: Mapping[str, Any], code: Mapping[str, EnvironmentProfile] = CODE_ENVIRONMENT_CATALOG,
                  provenance: Mapping[str, str] = CODE_PROVENANCE
                  ) -> tuple[dict[str, EnvironmentProfile], dict[str, str]]:
    """The bodies and provenance a served catalog document gives: each served env's ``runtime.body``, parsed and
    written back byte for byte; the code's bodies of the envs it does not serve. ValueError when a body does not
    parse back to itself, or an env the code has a body for is served without one."""
    from reliquary.protocol.profiles import _environment_from_contract
    from reliquary.protocol.release_contract import canonical_json_bytes

    if not isinstance(document, Mapping) or document.get("schema") != "reliquary/env-catalog/v1":
        raise ValueError("not an environment catalog")
    bodies, origin = dict(code), dict(provenance)
    for env in document["environments"]:
        name, runtime = env["name"], env.get("runtime")
        if runtime is None:
            if name in code:
                raise ValueError(f"{name} is served without its runtime body (the code has one)")
            continue
        body = runtime["body"]
        profile = _environment_from_contract(name, body)
        if canonical_json_bytes(body_contract(name, profile)) != canonical_json_bytes(body):
            raise ValueError(f"{name}: its runtime body does not parse back to itself")
        bodies[name] = profile
        if runtime.get("provenance"):
            origin[name] = runtime["provenance"]
        else:
            origin.pop(name, None)
    return bodies, origin


def _load() -> tuple[Mapping[str, EnvironmentProfile], Mapping[str, str]]:
    path = os.environ.get("RELIQUARY_ENV_CATALOG_FILE")          # env_catalog.CATALOG_FILE_ENV
    if not path:
        return CODE_ENVIRONMENT_CATALOG, CODE_PROVENANCE
    try:
        with open(path, encoding="utf-8") as f:
            bodies, origin = from_document(json.load(f))
    except (OSError, ValueError, KeyError, TypeError) as exc:   # fail closed: never serve the code's by mistake
        raise RuntimeError(f"RELIQUARY_ENV_CATALOG_FILE={path}: {exc}") from exc
    return MappingProxyType(bodies), MappingProxyType(origin)


ENVIRONMENT_CATALOG, CATALOG_PROVENANCE = _load()


__all__ = [
    "CATALOG_PROVENANCE",
    "CODE_ENVIRONMENT_CATALOG",
    "CODE_PROVENANCE",
    "ENVIRONMENT_CATALOG",
    "TUNABLE_FIELDS",
    "body_contract",
    "environment_body_contract",
    "from_document",
]
