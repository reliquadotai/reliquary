"""A training on a customer env: its task carries a contract with the env's settings; controller, leases and
miners follow it; the miner reads the rows from the task's controller."""
import hashlib
import importlib.util
import json

import pytest

from reliquary.admin.training import CreateTraining, order_digest, training_entry, training_refusal
from reliquary.customer_env import env_id
from reliquary.environment.abi import canonical_sha256
from reliquary.protocol.profiles import PROFILES, entry_profile, profile_from_contract

# The env-spec check imports reliquary_sandbox: the signed-sandbox CI job installs it, the CPU shards do not.
needs_sandbox = pytest.mark.skipif(importlib.util.find_spec("reliquary_sandbox") is None, reason="needs reliquary_sandbox")

PROFILE = "qwen35-4b-reliquary-suite-v10-gumbel-dev1"


@pytest.fixture(autouse=True)
def _native_switch_on(monkeypatch):
    monkeypatch.setenv("RELIQUARY_NATIVE_HARNESS", "1")
ENV = str(env_id("acct", "my-env", "a" * 64))


def body(**over):
    order = {"training_id": "t1", "profile_id": PROFILE, "account": "acct",
             "environments": [{"name": "reliquary_dapo_math_v1", "share_bps": 6000},
                              {"name": ENV, "share_bps": 4000, "max_new_tokens": 2048, "thinking": False}],
             "limits": {"max_steps": 5, "deadline_seconds": 3600}, "max_price_usd_per_mtoken": 1.0,
             "batch_groups": 8}
    return CreateTraining(**{**order, **over})


def ok(env, account):
    if account != "acct":
        raise ValueError("customer_env_not_yours")


def prices():
    from reliquary.validator.corpus_periods import usd_price_params

    return usd_price_params(usd_per_mtoken_input=0., usd_per_mtoken_output=1., alpha_usd=1., tao_usd=1.,
                            miner_alpha_per_period=1., set_at=1000.)


@pytest.mark.parametrize("over, why", [
    ({"account": None}, "names its account"),
    ({"environments": [{"name": ENV, "share_bps": 10000}]}, "needs max_new_tokens"),
    ({"account": "other"}, "not_yours"),
    ({"environments": [{"name": "reliquary_dapo_math_v1", "share_bps": 10000, "max_new_tokens": 99}]},
     "keeps its profile's settings"),
])
def test_a_customer_env_order_is_refused_with_its_reason(over, why):
    assert why in training_refusal(body(**over), customer_env=ok)


def test_without_customer_envs_on_this_admin_it_is_refused():
    assert "unavailable" in training_refusal(body(), customer_env=None)


def test_the_entry_carries_the_profile_contract_with_the_customer_env_added():
    entry = training_entry(body(), task_prefix="order-", created_at=1000, price_params=prices(), customer_env=ok,
                           model_architecture="Qwen3_5ForConditionalGeneration")
    assert entry.profile_id == PROFILE and entry.contract["profile_id"] == PROFILE
    assert entry.profile_sha256 == canonical_sha256(entry.contract)
    assert set(entry.contract["environments"]) == {*PROFILES[PROFILE].environments, ENV}
    assert entry.contract["environments"][ENV] == {"max_new_tokens": 2048, "answer_format": None, "bft": None,
                                                    "thinking": False}
    assert entry.env_split[ENV] == 0.4 and entry.env_split["reliquary_dapo_math_v1"] == 0.6
    profile = entry_profile(entry)
    assert profile.environments[ENV].max_new_tokens == 2048 and profile.environments[ENV].thinking is False
    assert profile_from_contract(entry.contract).model_architecture == "Qwen3_5ForConditionalGeneration"
    # The profile's own envs are the profile's, byte for byte.
    template = PROFILES[PROFILE].to_generation_contract()["environments"]
    assert all(entry.contract["environments"][n] == template[n] for n in template)


def test_a_customer_entry_needs_the_model_architecture():
    with pytest.raises(ValueError, match="architecture"):
        training_entry(body(), task_prefix="order-", created_at=1000, price_params=prices(), customer_env=ok)


def test_orders_without_the_new_fields_keep_their_digest():
    plain = {"training_id": "t1", "profile_id": PROFILE,
             "environments": [{"name": "reliquary_dapo_math_v1", "share_bps": 6000},
                              {"name": "envscaler_tools_v2", "share_bps": 4000}],
             "limits": {"max_steps": 200, "deadline_seconds": 86400}, "max_price_usd_per_mtoken": 2.0,
             "batch_groups": 128}
    assert order_digest(CreateTraining(**plain)) == "33a31835ba45c4f5eaa0904cd701b016eabd6377351a608f00edd735ce688bb0"
    assert order_digest(body()) != order_digest(body(account="acct2"))


def test_the_controller_starts_on_a_contract_naming_a_customer_env():
    from reliquary.validator.task_config import resolve_task_config

    entry = training_entry(body(), task_prefix="order-", created_at=1000, price_params=prices(), customer_env=ok,
                           model_architecture="Qwen3_5ForConditionalGeneration")
    config = resolve_task_config({entry.task_id: entry}, entry.task_id, profile_id=PROFILE,
                                 generation_contract=entry.contract)
    assert set(config.env_caps) >= {ENV}


def test_a_lease_on_a_customer_env_carries_its_settings_and_the_miner_reads_them(monkeypatch):
    from reliquary.miner.rl_async import HeldLease
    from reliquary.validator.rl_leases import Lease

    monkeypatch.setattr("reliquary.constants.max_new_tokens_for_environment", lambda env: 2048)
    monkeypatch.setattr("reliquary.constants.thinking_for_environment", lambda env: False)
    fields = {f: None for f in Lease.__dataclass_fields__}
    fields.update(lease_id="L1", environment=ENV, prompt_idx=3, checkpoint=2, nonce="ab" * 32, issued_at=1.0,
                  expires_at=2.0, state="open")
    public = Lease(**{k: v for k, v in fields.items()}).to_public()
    assert public["env_settings"] == {"max_new_tokens": 2048, "thinking": False}
    held = HeldLease.from_wire(public)
    monkeypatch.setattr("reliquary.constants.max_new_tokens_for_environment", lambda env: 99)
    assert (held.max_new_tokens(), held.thinking()) == (2048, False)       # the lease's, not the miner's profile
    assert HeldLease.from_wire(held.to_wire()) == held
    plain = {k: v for k, v in public.items() if k != "env_settings"}
    assert HeldLease.from_wire(plain).env_settings is None
    with pytest.raises(ValueError):
        HeldLease.from_wire({**public, "env_settings": {"max_new_tokens": "x", "thinking": False}})


def test_a_lease_on_a_profile_env_carries_nothing_new():
    from reliquary.validator.rl_leases import Lease

    fields = {f: None for f in Lease.__dataclass_fields__}
    fields.update(lease_id="L1", environment="reliquary_dapo_math_v1", prompt_idx=3, checkpoint=2, nonce="ab" * 32,
                  issued_at=1.0, expires_at=2.0, state="open")
    assert "env_settings" not in Lease(**fields).to_public()


def test_an_opted_in_miner_serves_a_tasks_customer_envs():
    from reliquary.miner.rl_task_choice import expected_pay, served_in

    task = {"task_id": "t", "auction": {"environments": {
        ENV: {"budget": 1, "share": 1.0, "price_alpha_per_mtoken": 2.0}}}}
    assert served_in(task, ["math"]) == ["math"]
    assert served_in(task, ["math"], customer_envs=True) == ["math", ENV]
    assert expected_pay(task, served_envs=["math"], asks={}) is None
    assert expected_pay(task, served_envs=["math"], asks={}, customer_envs=True) == 2.0


def test_the_controller_serves_the_rows_and_the_miner_checks_them(monkeypatch):
    from fastapi import APIRouter, FastAPI
    from fastapi.testclient import TestClient

    from reliquary.customer_env import rl

    rows = [{"key": "t0", "system": None, "prompt": "1+1=", "prompt_sha256": "0" * 64}]
    body = b"".join(json.dumps(r, sort_keys=True, separators=(",", ":")).encode() + b"\n" for r in rows)
    monkeypatch.setattr(rl, "task_environments", lambda: [ENV])
    monkeypatch.setattr(rl, "_ROWS_CACHE", {ENV: (body, hashlib.sha256(body).hexdigest())})
    router = APIRouter()
    rl.mount_rows_routes(router)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    assert client.get("/rl/customer-envs").json() == {"environments": [ENV]}
    assert client.get("/rl/customer-envs/rows", params={"env": "customer:x/y@" + "b" * 64}).status_code == 404

    def get(url, params):
        return client.get(url.replace("http://controller", ""), params=params)

    assert rl.load_rows(ENV, rows_url="http://controller/rl", get=get) == rows

    def tampered(url, params):
        response = get(url, params)
        response.headers[rl.PROMPT_SET_HEADER] = "f" * 64
        return response

    with pytest.raises(RuntimeError, match="do not hash"):
        rl.load_rows(ENV, rows_url="http://controller/rl", get=tampered)


def test_a_validator_finds_the_image_in_the_versions_bucket_record():
    from reliquary.customer_env.registry import subnet_key
    from reliquary.customer_env.scoring import bucket_image_for

    key = subnet_key(env_id("acct", "my-env", "a" * 64), "record.json")
    image_for = bucket_image_for({key: json.dumps({"status": "qualified", "image_digest": "img@sha256:" + "c" * 64})
                                  .encode()}.get)
    assert image_for(ENV) == "img@sha256:" + "c" * 64
    with pytest.raises(LookupError):
        bucket_image_for({key: json.dumps({"status": "disabled"}).encode()}.get)(ENV)


AGENTIC = str(env_id("reliquary-catalog", "smoldataenvs-harbor-train", "c" * 64))
GATEWAY = "reliquary-sandbox-gateway==0.1.0+g0123456789abcdef"


def agentic(fmt="harbor"):
    def resolve(env, account):
        return {"env_id": env, "kind": "agentic", "format": fmt, "status": "qualified", "uses": ["rl", "batch"]}
    return resolve


def agentic_body(**over):
    return body(environments=[{"name": "reliquary_dapo_math_v1", "share_bps": 5000},
                              {"name": AGENTIC, "share_bps": 5000, "max_new_tokens": 4096, "max_turns": 24}],
                **over)


def test_an_agentic_version_trains_as_an_episode_env_of_the_task():
    from reliquary.customer_env.rl_episodes import version_alias
    from reliquary.validator.rl_async_episodes import validate_episode_block

    entry = training_entry(agentic_body(), task_prefix="order-", created_at=1000, price_params=prices(),
                           customer_env=agentic(), customer_identity=lambda: GATEWAY)
    alias = version_alias(AGENTIC)
    assert entry.env_split[alias] == 0.5 and AGENTIC not in entry.env_split
    block = entry.params["rl_episode_envs"][alias]
    assert block["catalogue"] == {"customer": {"env_id": AGENTIC, "tasks_sha256": "c" * 64}}
    assert block["episode"]["split"] == "reliquary-catalog/smoldataenvs-harbor-train@" + "c" * 64
    assert block["episode"]["tools"] == ["bash", "edit"] and block["episode"]["max_turns"] == 24
    assert block["episode"]["env_package"] == GATEWAY and "harness" not in block["episode"]
    assert validate_episode_block(alias, block)["catalogue"] == block["catalogue"]


BUILDABLE = {"format": "openenv", "key": "t0", "index": 0, "messages": [{"role": "user", "content": "Reach 10."}]}
UNBUILDABLE = {"format": "openenv", "key": "t1", "index": 1, "messages": [{"role": "user", "content": ""}]}


class _Source:
    """A version's frozen tasks as the admin reads them: whether their prompts hold screenshots, and their lines
    (each must build an env spec for native@1)."""

    def __init__(self, images=False, lines=(BUILDABLE,)):
        self.images, self.lines = images, list(lines)

    def shows_images(self):
        return self.images

    def task_lines(self):
        return list(self.lines)


def _sources(images=False, lines=(BUILDABLE,)):
    return lambda env_id: _Source(images, lines)


def _openenv_order(profile, **over):
    return body(profile_id=profile,
                environments=[{"name": AGENTIC, "share_bps": 10000, "max_new_tokens": 4096, "max_turns": 24}],
                **over)


def _openenv_entry(profile, *, images=False, backend="fsdp2", lines=(BUILDABLE,)):
    return training_entry(_openenv_order(profile), task_prefix="order-", created_at=1000, price_params=prices(),
                          customer_env=agentic("openenv"), customer_identity=lambda: GATEWAY,
                          customer_source=_sources(images, lines), trainer_backend=backend)


@pytest.mark.parametrize("images", [False, True])
@needs_sandbox
def test_a_version_with_a_task_that_builds_no_env_spec_keeps_the_legacy_harness(images):
    """Native only when the gateway builds an env spec for every task (the env hub's rule): otherwise the step
    tool under openenv-step@1, and no image refusal (those are native's)."""
    from reliquary.customer_env.rl_episodes import version_alias

    for profile in (PROFILE, QWEN38_PROFILE):
        entry = _openenv_entry(profile, images=images, backend="miles", lines=(BUILDABLE, UNBUILDABLE))
        episode = entry.params["rl_episode_envs"][version_alias(AGENTIC)]["episode"]
        assert episode["tools"] == ["step"]
        assert (episode["harness"]["id"], episode["harness"]["version"]) == ("openenv-step", "1")


@needs_sandbox
def test_native_unbuildable_names_the_first_task_without_an_env_spec():
    from reliquary.customer_env.frozen import native_unbuildable

    assert native_unbuildable(_Source(lines=(BUILDABLE, BUILDABLE))) is None
    assert native_unbuildable(_Source(lines=(BUILDABLE, UNBUILDABLE))).startswith("task 1: ")
    assert native_unbuildable(object()) is not None


QWEN38_PROFILE = "qwen38-27b-reliquary-suite-v10-gumbel-dev1"
TEUTONIC_PROFILE = "teutonic-9b-reliquary-suite-v10-gumbel-dev1"


@pytest.mark.parametrize("profile, family", [(PROFILE, "qwen35"), (QWEN38_PROFILE, "qwen38")])
@needs_sandbox
def test_an_openenv_version_trains_with_native_in_its_models_family(profile, family):
    from reliquary_harness.native import NATIVE_V1

    from reliquary.customer_env.rl_episodes import version_alias
    from reliquary.validator.rl_async_episodes import validate_episode_block

    entry = _openenv_entry(profile)
    alias = version_alias(AGENTIC)
    block = entry.params["rl_episode_envs"][alias]
    assert block["episode"]["tools"] == ["functions"]
    assert block["episode"]["harness"] == {"id": "native", "version": "1", "digest": NATIVE_V1.digest_for(family)}
    assert validate_episode_block(alias, block)["episode"]["harness"] == block["episode"]["harness"]


@needs_sandbox
def test_an_openenv_version_on_a_model_without_a_family_keeps_step():
    entry = _openenv_entry(TEUTONIC_PROFILE)
    from reliquary.customer_env.rl_episodes import version_alias

    episode = entry.params["rl_episode_envs"][version_alias(AGENTIC)]["episode"]
    assert episode["tools"] == ["step"]
    assert (episode["harness"]["id"], episode["harness"]["version"]) == ("openenv-step", "1")


@pytest.mark.parametrize("profile", [QWEN38_PROFILE, TEUTONIC_PROFILE])
@needs_sandbox
def test_an_image_env_rl_order_on_a_text_model_is_refused(profile):
    with pytest.raises(ValueError, match="^image_env_needs_vision_model"):
        _openenv_entry(profile, images=True)


@needs_sandbox
def test_an_image_env_rl_order_on_miles_is_refused_until_it_reads_images(monkeypatch):
    from reliquary.admin.training import RL_ORDER_TRAINER_BACKEND_ENV

    with pytest.raises(ValueError, match="^image_rl_needs_miles_vision"):
        _openenv_entry(PROFILE, images=True, backend="miles")
    # Orders train on Miles unless the deployment names another backend.
    monkeypatch.delenv(RL_ORDER_TRAINER_BACKEND_ENV, raising=False)
    with pytest.raises(ValueError, match="^image_rl_needs_miles_vision"):
        _openenv_entry(PROFILE, images=True, backend=None)
    monkeypatch.setenv(RL_ORDER_TRAINER_BACKEND_ENV, "fsdp2")
    assert _openenv_entry(PROFILE, images=True, backend=None)
    # A text env trains on Miles; a vision model on fsdp2 trains on images.
    assert _openenv_entry(PROFILE, images=False, backend="miles")
    from reliquary.customer_env.rl_episodes import version_alias

    entry = _openenv_entry(PROFILE, images=True, backend="fsdp2")
    assert entry.params["rl_episode_envs"][version_alias(AGENTIC)]["episode"]["tools"] == ["functions"]


def test_a_harbor_version_still_trains_with_bash_vf():
    from reliquary.customer_env.rl_episodes import version_alias

    def no_source(env_id):
        raise AssertionError("a Harbor version's tasks are not read at the order")

    for profile in (PROFILE, QWEN38_PROFILE):
        entry = training_entry(_openenv_order(profile), task_prefix="order-", created_at=1000,
                               price_params=prices(), customer_env=agentic("harbor"),
                               customer_identity=lambda: GATEWAY, customer_source=no_source, trainer_backend="miles")
        episode = entry.params["rl_episode_envs"][version_alias(AGENTIC)]["episode"]
        # No pin: the compatibility harness, bash-vf-b2e4e81@1.
        assert episode["tools"] == ["bash", "edit"] and "harness" not in episode
    from reliquary.environment.agentic_swe import harness_of

    assert (harness_of(None).id, harness_of(None).version) == ("bash-vf-b2e4e81", "1")


@pytest.mark.parametrize("value", [None, "", "0", "true"])
def test_with_the_native_switch_off_an_openenv_order_keeps_the_legacy_choice(monkeypatch, value):
    """Until the fleet runs native@1 (``RELIQUARY_NATIVE_HARNESS=1``), an env server version trains as before this
    release: the step tool under openenv-step@1, its tasks never read and no image refusal."""
    import asyncio

    from reliquary.admin.training import read_version_sources
    from reliquary.customer_env.rl_episodes import version_alias

    if value is None:
        monkeypatch.delenv("RELIQUARY_NATIVE_HARNESS", raising=False)
    else:
        monkeypatch.setenv("RELIQUARY_NATIVE_HARNESS", value)

    def unread(env_id):
        raise AssertionError("no task is read with the switch off")

    for profile in (PROFILE, QWEN38_PROFILE, TEUTONIC_PROFILE):
        entry = training_entry(_openenv_order(profile), task_prefix="order-", created_at=1000, price_params=prices(),
                               customer_env=agentic("openenv"), customer_identity=lambda: GATEWAY,
                               customer_source=unread, trainer_backend="miles")
        episode = entry.params["rl_episode_envs"][version_alias(AGENTIC)]["episode"]
        assert episode["tools"] == ["step"]
        assert (episode["harness"]["id"], episode["harness"]["version"]) == ("openenv-step", "1")
        entry = training_entry(_openenv_order(profile), task_prefix="order-", created_at=1000, price_params=prices(),
                               customer_env=agentic("openenv"), customer_identity=lambda: GATEWAY)
        assert entry.params["rl_episode_envs"][version_alias(AGENTIC)]["episode"] == episode

    class NoStore:
        async def get_bytes(self, key):
            raise AssertionError("no bucket read with the switch off")

    assert asyncio.run(read_version_sources(_openenv_order(QWEN38_PROFILE), customer_env=agentic("openenv"),
                                            store=NoStore())) == {}


def test_an_agentic_version_needs_its_max_turns():
    order = body(environments=[{"name": AGENTIC, "share_bps": 10000, "max_new_tokens": 4096}])
    with pytest.raises(ValueError, match="max_turns"):
        training_entry(order, task_prefix="order-", created_at=1000, price_params=prices(),
                       customer_env=agentic(), customer_identity=lambda: GATEWAY)
