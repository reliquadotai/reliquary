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
