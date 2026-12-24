"""Any verifiers env served through the sandbox bridge, as a signed-episode env, described by a public
catalogue in its order entry."""
import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest

from reliquary.environment import registry
from reliquary.environment.bridged_episode import (
    BridgedEnvConfig,
    BridgedEpisodeSource,
    bridged_manifest_sha256,
    describe,
    image_lock_sha256,
)
from reliquary.protocol.service_contract import ServiceContract, ServiceContractError
from reliquary.sandbox.tasks import ResolvedTask
from tests.unit.episode_v2_fixtures import (
    BUDGETS,
    CATALOGUE,
    CATALOGUE_IMAGES,
    ENV_PACKAGE,
    EPISODE,
    episode_contract,
    episode_contract_dict,
)

IMAGE = "registry.example/tmax@sha256:" + "a" * 64
IDENTITY = "reliquary-terminal==0.3.0+g827598fa320ad040.vfb2"
OPTIONS = {"tools": ["bash"], "splits": {"tmax": {"split": "tmax"}}}
CONFIG = BridgedEnvConfig(environment="tmax_v2", package="reliquary-terminal==0.3.0", rl_split="tmax",
                          options=OPTIONS)
GIB = 1024**3


class FakeEnv:
    """What BridgedEpisodeSource reads of a VerifiersEnv."""

    def __init__(self, rows=5, sized=True, images=None, split="tmax"):
        self.rows, self.sized, self.split = rows, sized, split
        self.lock = SimpleNamespace(images=images or {"tmax-base": IMAGE})
        self.sandbox_calls = 0

    def taskset(self, split):
        assert split == self.split
        return list(range(self.rows)) if self.sized else (i for i in range(self.rows))

    def task(self, split, index):
        if not 0 <= index < self.rows:
            raise IndexError(index)
        return SimpleNamespace(data=SimpleNamespace(prompt=f"task {index}"))

    def sandbox_task(self, split, index):
        self.sandbox_calls += 1
        limits = SimpleNamespace(cpus=4.0, memory_bytes=2 * GIB, disk_bytes=None, pids=512, wall_s=None,
                                 per_call_timeout_s=None, max_calls=None)
        return SimpleNamespace(image=IMAGE, limits=limits, prepare_timeout_s=900.0)


def source(env=None):
    pytest.importorskip("reliquary_sandbox_verifiers")
    return BridgedEpisodeSource(CONFIG, env=env or FakeEnv(), identity=IDENTITY)


def test_the_source_serves_prompts_rows_and_resolved_tasks_with_their_options_digest():
    src = source()
    assert len(src) == 5 and src.prompt(2) == "task 2" and src.task_image(2) == IMAGE
    resolved = asyncio.run(src.resolve(2))
    assert resolved == ResolvedTask(IMAGE, {"memory_bytes": 2 * GIB, "pids": 512},
                                    env_options_sha256=src.options_sha256, prepare_timeout_s=900.0,
                                    cpu_millis=4000, env_lock_sha256=src.lock_sha256)   # placed under its lock
    assert len(src.options_sha256) == 64


def test_the_options_digest_is_the_gateways():
    """The boot check reads ``source.options_sha256``: the digest a gateway serving these options publishes."""
    loading = pytest.importorskip("reliquary_sandbox_verifiers.loading")
    assert source().options_sha256 == loading.options_sha256(OPTIONS)
    other = BridgedEpisodeSource(BridgedEnvConfig(**{**CONFIG.__dict__, "options": {"tools": ["bash", "edit"]}}),
                                 env=FakeEnv(), identity=IDENTITY)
    assert other.options_sha256 != source().options_sha256


def test_a_tasks_prepare_timeout_is_the_resolved_one():
    env = FakeEnv()
    src = source(env)
    assert src.prepare_timeout_s(3) == 900.0
    asyncio.run(src.resolve(3))
    assert env.sandbox_calls == 1                                  # one resolve serves both


def test_a_taskset_without_len_is_counted_once():
    assert len(source(FakeEnv(rows=7, sized=False))) == 7


def test_resolutions_are_cached():
    env = FakeEnv()
    src = source(env)
    asyncio.run(src.resolve(1))
    asyncio.run(src.resolve(1))
    src.task_image(1)
    assert env.sandbox_calls == 1


def test_the_lock_digest_is_the_sandboxs_canonical_one():
    images = {"b": IMAGE, "a": IMAGE}
    expected = hashlib.sha256(
        json.dumps({"version": 1, "images": dict(sorted(images.items()))}, sort_keys=True,
                   separators=(",", ":")).encode()).hexdigest()
    assert image_lock_sha256(images) == expected
    image_lock = pytest.importorskip("reliquary_sandbox_verifiers.image_lock")
    assert image_lock.ImageLock(images=images).sha256() == expected


def test_the_lock_digest_matches_the_sandboxs_golden_vector():
    """The sandbox's own test pins this exact hex for this lock: both sides hash the same bytes."""
    images = {"base": "registry.example/task@sha256:" + "a" * 64,
              "other": "registry.example/other@sha256:" + "b" * 64}
    assert image_lock_sha256(images) == "e5459c4580f905f85e61aa8114aec37194919bbf2484a2443357edb429330731"
    assert image_lock_sha256(dict(reversed(list(images.items())))) == image_lock_sha256(images)


def test_the_manifest_follows_identity_options_lock_split_and_rows():
    src = source()
    base = {"identity": IDENTITY, "options_sha256": src.options_sha256, "lock_sha256": src.lock_sha256,
            "rl_split": "tmax", "rows": 5}
    assert src.manifest_sha256() == bridged_manifest_sha256(**base)
    for field, value in (("identity", IDENTITY + "x"), ("rows", 6), ("rl_split", "rl"), ("lock_sha256", "0" * 64),
                         ("options_sha256", "0" * 64)):
        assert bridged_manifest_sha256(**{**base, field: value}) != src.manifest_sha256()


def test_a_prompt_that_is_not_text_is_refused():
    env = FakeEnv()
    env.task = lambda split, index: SimpleNamespace(data=SimpleNamespace(prompt=[{"role": "user"}]))
    with pytest.raises(TypeError):
        source(env).prompt(0)


def test_an_order_entry_carries_its_public_catalogue():
    contract = episode_contract(catalogue=CATALOGUE)
    assert contract.catalogue_of(EPISODE) == CATALOGUE
    assert contract.catalogue_of("missing") is None
    assert BridgedEnvConfig.from_catalogue(EPISODE, CATALOGUE) == BridgedEnvConfig(
        EPISODE, CATALOGUE["package"], CATALOGUE["rl_split"], CATALOGUE["options"], CATALOGUE["image_lock_sha256"])
    conformed = {**CATALOGUE, "conformance_sha256": "e" * 64}
    assert episode_contract(catalogue=conformed).catalogue_of(EPISODE) == conformed


def test_a_catalogue_lock_that_is_not_the_installed_packages_is_refused():
    pytest.importorskip("reliquary_sandbox_verifiers")
    pinned = BridgedEnvConfig(environment="tmax_v2", package="reliquary-terminal==0.3.0", rl_split="tmax",
                              options=OPTIONS, image_lock_sha256=image_lock_sha256({"tmax-base": IMAGE}))
    assert BridgedEpisodeSource(pinned, env=FakeEnv(), identity=IDENTITY).lock_sha256 == pinned.image_lock_sha256
    typo = BridgedEnvConfig(**{**pinned.__dict__, "image_lock_sha256": "0" * 64})
    with pytest.raises(ValueError, match="image lock"):
        BridgedEpisodeSource(typo, env=FakeEnv(), identity=IDENTITY)


def test_an_order_without_a_catalogue_keeps_its_bytes():
    plain = episode_contract()
    assert b"catalogue" not in plain.canonical and plain.catalogue_of(EPISODE) is None
    assert ServiceContract.from_dict(episode_contract_dict()).sha256 == plain.sha256
    assert episode_contract(catalogue=CATALOGUE).sha256 != plain.sha256


@pytest.mark.parametrize("change, why", [
    ({"package": "reliquary-swe"}, "name==version"),
    ({"package": "reliquary-other==0.1.0a1"}, "bridged identity"),
    ({"rl_split": "train:other"}, "split"),
    ({"image_lock_sha256": "x"}, "image_lock_sha256"),
    ({"conformance_sha256": "x"}, "conformance_sha256"),
    ({"options": {"x": "y" * 20_000}}, "options"),
    ({"options": []}, "options"),
    ({"options": {"api_key": "x"}}, "credential"),                        # the catalogue is public
    ({"options": {"splits": {"tmax": {"client_secret": "x"}}}}, "credential"),
    ({"options": {"auth": [{"Bearer": "x"}]}}, "credential"),
    ({"options": {**CATALOGUE["options"], "defaults": {"note": "hf_" + "a" * 30}}}, "credential"),   # values too
    ({"options": {**CATALOGUE["options"], "x": ["https://user:pass@example.org/data"]}}, "credential"),
    ({"options": {**CATALOGUE["options"], "x": "-----BEGIN OPENSSH PRIVATE KEY-----"}}, "credential"),
    ({"options": {"tools": ["bash", "edit"]}}, "not a split the options serve"),     # the bridge serves `rl` only
    ({"options": {**CATALOGUE["options"], "splits": {"other": {"split": "other"}}}}, "not a split"),
    ({"options": {**CATALOGUE["options"], "tools": ["bash"]}}, "episode tools"),
    ({"options": {"splits": CATALOGUE["options"]["splits"]}}, None),          # default tools: bash and edit
    ({"options": {**CATALOGUE["options"], "tools": ["edit", "bash"]}}, None),   # the bridge sorts them
    ({"extra": 1}, "catalogue"),
])
def test_a_malformed_catalogue_is_refused(change, why):
    if why is None:
        episode_contract(catalogue={**CATALOGUE, **change})
        return
    with pytest.raises(ServiceContractError, match=why):
        episode_contract(catalogue={**CATALOGUE, **change})


def test_ordinary_option_values_are_not_taken_for_credentials():
    options = {**CATALOGUE["options"], "defaults": {"per_call_timeout_s": 600},
               "x": ["https://example.org/data", "task-sk-1", "ghp", "the hf_ prefix"]}
    assert episode_contract(catalogue={**CATALOGUE, "options": options}).catalogue_of(EPISODE)["options"] == options


def test_a_catalogue_needs_a_bridged_identity():
    plain_identity = {**episode_contract_dict()["environments"][EPISODE]["episode"],
                      "env_package": "reliquary-swe==0.1.0a1+g0123456789abcdef"}
    with pytest.raises(ServiceContractError, match="bridged identity"):
        episode_contract(episode=plain_identity, catalogue=CATALOGUE)


def test_a_catalogue_needs_an_episode_block():
    value = episode_contract_dict()
    name = next(n for n in value["environments"] if "episode" not in value["environments"][n])
    value["environments"][name]["catalogue"] = dict(CATALOGUE)          # on the order's single-turn env
    with pytest.raises(ServiceContractError):
        ServiceContract.from_dict(value)


def test_describe_gives_an_entry_and_a_catalogue_the_order_accepts():
    pytest.importorskip("reliquary_sandbox_verifiers")
    episode = {"sandbox_env": "reliquary-swe", "tools": ["bash", "edit"], "max_turns": 8,
               "max_tokens_per_turn": 512, "max_episode_tokens": 4096, "budgets": dict(BUDGETS)}
    block = describe(name=EPISODE, package=CATALOGUE["package"], rl_split=CATALOGUE["rl_split"],
                     options=CATALOGUE["options"],
                     episode=episode, cooldown_windows=10, attestation=b"report",
                     env=FakeEnv(images=CATALOGUE_IMAGES, split=CATALOGUE["rl_split"]), identity=ENV_PACKAGE)
    assert block["catalogue"] == {**CATALOGUE, "conformance_sha256": hashlib.sha256(b"report").hexdigest()}
    value = episode_contract_dict()
    share = value["environments"][EPISODE]["share_bps"]
    value["environments"][EPISODE] = {**block["environment"], "share_bps": share, "catalogue": block["catalogue"]}
    contract = ServiceContract.from_dict(value)
    assert contract.episode_policy(EPISODE).env_package == ENV_PACKAGE
    assert contract.environments[EPISODE]["dataset"]["rows"] == 5


# --- the validator's CLI mix: catalogue envs of the order are built at start, never resolved from the registry ---

def _cli():
    from reliquary.cli import main as cli

    return cli


# --- the validator's start: the catalogue env is built into its envs, its manifest compared with the order ---


def test_a_catalogue_split_must_be_the_episode_split():
    from tests.unit.episode_v2_fixtures import episode_block

    with pytest.raises(ServiceContractError, match="must be the episode split"):
        episode_contract(episode=episode_block(), catalogue=CATALOGUE)        # the episode split is SPLIT
