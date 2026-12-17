"""An RL episode env that is a version's frozen tasks: its catalogue, the miner's and the validator's source."""

import hashlib
import json

import pytest

from reliquary.customer_env import env_id
from reliquary.customer_env.frozen import FrozenTaskSource
from reliquary.environment.bridged_episode import customer_source, is_customer_catalogue
from reliquary.protocol.service_contract import ServiceContractError, validate_catalogue

IDENTITY = "reliquary-sandbox-gateway==0.1.0+g0123456789abcdef"


def _body(fmt="harbor", n=4):
    return b"".join(json.dumps({"format": fmt, "key": f"t{i}", "index": i, "image": f"r/img@sha256:{'a' * 64}",
                                "messages": [{"role": "user", "content": f"do {i}"}]}, sort_keys=True).encode()
                    + b"\n" for i in range(n))


def _version(body=None):
    body = body or _body()
    version = env_id("reliquary-catalog", "smol", hashlib.sha256(body).hexdigest())
    catalogue = {"customer": {"env_id": str(version), "tasks_sha256": version.sha256}}
    episode = {"split": f"{version.account}/{version.name}@{version.sha256}", "env_package": IDENTITY,
               "tools": ["bash", "edit"]}
    return body, version, catalogue, episode


def test_a_versions_catalogue_is_checked_against_the_version():
    body, version, catalogue, episode = _version()
    assert is_customer_catalogue(catalogue)
    validate_catalogue("smol", catalogue, episode)
    validate_catalogue("smol", catalogue, {**episode, "tools": ["step"]})
    for bad_catalogue, bad_episode, why in [
        ({"customer": {**catalogue["customer"], "tasks_sha256": "0" * 64}}, episode, "own sha256"),
        (catalogue, {**episode, "split": "x/y@" + "0" * 64}, "split"),
        (catalogue, {**episode, "env_package": "reliquary-swe==0.3.0+gabc.vfb2"}, "identity"),
        (catalogue, {**episode, "tools": ["edit"]}, "tools"),
        ({"customer": catalogue["customer"], "package": "x==1"}, episode, "catalogue"),
    ]:
        with pytest.raises(ServiceContractError, match=why):
            validate_catalogue("smol", bad_catalogue, bad_episode)


def test_a_miner_builds_the_source_from_the_controllers_tasks():
    body, version, catalogue, episode = _version()
    source = customer_source(catalogue, env_package=IDENTITY, validator=False, read_tasks=lambda v: body)
    assert isinstance(source, FrozenTaskSource) and len(source) == 4 and source.identity == IDENTITY
    assert source.prompt(3) == "do 3" and source.manifest_sha256()


def test_a_miner_without_its_controllers_url_refuses(monkeypatch):
    monkeypatch.delenv("RELIQUARY_CUSTOMER_ENV_ROWS_URL", raising=False)
    body, version, catalogue, episode = _version()
    with pytest.raises(ValueError, match="controller"):
        customer_source(catalogue, env_package=IDENTITY, validator=False)


def test_the_validator_loads_the_versions_env_through_the_hub(monkeypatch):
    from reliquary.validator.rl_async_episodes import load_episode_environment

    body, version, catalogue, episode = _version()
    source = FrozenTaskSource(str(version), body, identity=IDENTITY)
    built = []

    def build(cat, *, env_package, validator):
        built.append((cat, env_package, validator))
        return source

    block = {"episode": {"env_package": IDENTITY, "split": episode["split"], "tools": ["bash", "edit"]},
             "catalogue": catalogue, "version": source.manifest_sha256()}
    environment = load_episode_environment("smol", block, build_source=build)
    assert len(environment) == 4 and built == [(catalogue, IDENTITY, True)]
    with pytest.raises(ValueError, match="manifest"):
        load_episode_environment("smol", {**block, "version": "0" * 64}, build_source=build)


def _episode(split, *, sandbox_env="customer", tools=("bash", "edit"), env_package=IDENTITY):
    return {"kind": "signed-sandbox-episode/v1", "sandbox_env": sandbox_env, "split": split,
            "env_package": env_package, "tools": list(tools), "max_turns": 32, "max_tokens_per_turn": 4096,
            "max_episode_tokens": 32768,
            "budgets": {"max_calls": 64, "per_call_timeout_s": 300, "cpu_s": 1800, "wall_s": 3600,
                        "memory_bytes": 4 * 1024**3, "pids": 512, "disk_bytes": 4 * 1024**3}}


def test_an_rl_block_on_a_version_passes_the_orders_rules():
    from reliquary.validator.rl_async_episodes import validate_episode_block

    body, version, catalogue, episode = _version()
    block = {"episode": _episode(episode["split"]), "catalogue": catalogue}
    assert validate_episode_block("v_smol", block)["catalogue"] == catalogue
    stepped = {"episode": _episode(episode["split"], tools=("step",)), "catalogue": catalogue}
    assert validate_episode_block("v_smol", stepped)["episode"]["tools"] == ["step"]


def test_step_and_a_version_split_are_the_customer_entrys_only():
    from reliquary.validator.rl_async_episodes import validate_episode_block

    body, version, catalogue, episode = _version()
    with pytest.raises(ValueError, match="step"):
        validate_episode_block("swe", {"episode": _episode("train", sandbox_env="swe", tools=("step",),
                                                            env_package="reliquary-swe==0.3.0")})
    with pytest.raises(ValueError, match="sandbox identifier"):
        validate_episode_block("swe", {"episode": _episode(episode["split"], sandbox_env="swe",
                                                            env_package="reliquary-swe==0.3.0")})
    with pytest.raises(ValueError, match="step"):
        validate_episode_block("v_smol", {"episode": _episode(episode["split"], tools=("bash", "step")),
                                          "catalogue": catalogue})


def test_a_registry_with_a_functions_episode_parses():
    from dataclasses import replace

    from reliquary.environment.agentic_swe import NATIVE_DIGESTS
    from reliquary.protocol.release_contract import canonical_sha256
    from reliquary.shared.task_registry import RegistryError, parse_registry, render_registry
    from tests.unit.episode_v2_fixtures import EPISODE, episode_block, episode_contract_dict
    from tests.unit.service_v2_fixtures import MATH, contract_v2_dict
    from tests.unit.test_service_task_registry import _service_entry

    native = {"id": "native", "version": "1", "digest": NATIVE_DIGESTS["qwen38"]}
    contract = episode_contract_dict(episode=episode_block(tools=["functions"], harness=native))
    contract["checkpoint"]["repo"] = "Qwen/Qwen3.8-9B"
    generation = {"model_id": "Qwen/Qwen3.8-9B", "model_revision": contract["checkpoint"]["revision"],
                  "environments": {MATH: {}, EPISODE: {}}}
    contract["generation_contract_sha256"] = canonical_sha256(generation)
    entry = replace(_service_entry(contract), contract=generation, profile_sha256=contract["generation_contract_sha256"],
                    service_contract=contract)
    parsed = parse_registry(render_registry({entry.task_id: entry}))[entry.task_id]
    assert parsed == entry
    assert parsed.service_contract["environments"][EPISODE]["episode"]["tools"] == ["functions"]
    # Beside a legacy entry, which parses as before.
    legacy = replace(_service_entry(contract_v2_dict()), task_id="legacy-rl")
    both = parse_registry(render_registry({entry.task_id: entry, legacy.task_id: legacy}))
    assert both[legacy.task_id] == legacy
    # A native digest this build does not serve (a newer client's) refuses its task only, never the registry.
    newer = json.loads(json.dumps(contract))
    newer["environments"][EPISODE]["episode"]["harness"] = {**native, "digest": "0" * 64}
    newer_entry = replace(entry, task_id="newer-rl", service_contract=newer)
    parsed = parse_registry(render_registry({newer_entry.task_id: newer_entry, legacy.task_id: legacy}))
    assert parsed[legacy.task_id] == legacy and parsed[newer_entry.task_id] == newer_entry
    from reliquary.environment.agentic_swe import harness_value_refusal

    assert "this build serves" in harness_value_refusal(newer["environments"][EPISODE]["episode"]["harness"])
    # A functions episode without a native harness invalidates the registry.
    bad = json.loads(json.dumps(contract))
    del bad["environments"][EPISODE]["episode"]["harness"]
    with pytest.raises(RegistryError, match="functions"):
        parse_registry(render_registry({entry.task_id: replace(entry, service_contract=bad)}))


@pytest.mark.parametrize("model, family", [("Qwen/Qwen3.8-27B", "qwen38"), ("Qwen/Qwen3.5-4B", "qwen35")])
def test_an_openenv_versions_rl_block_pins_native_in_its_models_family(model, family, monkeypatch):
    from reliquary_harness.native import NATIVE_V1

    monkeypatch.setenv("RELIQUARY_NATIVE_HARNESS", "1")
    from reliquary.customer_env.rl_episodes import episode_block, version_alias
    from reliquary.validator.rl_async_episodes import validate_episode_block

    body, version, catalogue, _ = _version(_body("openenv"))
    record = {"env_id": str(version), "kind": "agentic", "format": "openenv"}
    block = episode_block(record, identity=IDENTITY, model=model, max_turns=8, max_tokens_per_turn=4096)
    assert block["episode"]["tools"] == ["functions"]
    assert block["episode"]["harness"] == {"id": "native", "version": "1", "digest": NATIVE_V1.digest_for(family)}
    assert validate_episode_block(version_alias(str(version)), block)["catalogue"] == catalogue
    # A model without a family keeps the step tool and openenv-step@1; a Harbor version keeps bash-vf.
    legacy = episode_block(record, identity=IDENTITY, model="ReliquaryForge/teutonic-i-graft-sft-cot-v2",
                           max_turns=8, max_tokens_per_turn=4096)["episode"]
    assert legacy["tools"] == ["step"] and (legacy["harness"]["id"], legacy["harness"]["version"]) == (
        "openenv-step", "1")
    harbor = episode_block({**record, "format": "harbor"}, identity=IDENTITY, model=model, max_turns=8,
                           max_tokens_per_turn=4096)["episode"]
    assert harbor["tools"] == ["bash", "edit"] and "harness" not in harbor
    # Switch off: a family model keeps the legacy block, byte for byte.
    monkeypatch.delenv("RELIQUARY_NATIVE_HARNESS")
    off = episode_block(record, identity=IDENTITY, model=model, max_turns=8, max_tokens_per_turn=4096)["episode"]
    assert off == legacy
