"""Managed LoRA RL orders on the admin: an environment mix and a training config, checked, capped and listed."""
from __future__ import annotations

import json
import time

import pytest

import reliquary.env_catalog  # noqa: F401 - both load their catalog at import: the code's, before the fixture's file
import reliquary.protocol.environment_catalog  # noqa: F401
from reliquary.admin import training
from reliquary.admin.training import (
    CreateLora, LoraMixRefused, LoraTraining, TrainingEnvironment, lora_mix_check, lora_order_digest,
)
from reliquary.protocol.profiles import DRAW_GUMBEL_MAX, PROFILES
from tests.unit.test_admin_eval_jobs import MODEL, admin  # noqa: F401
from tests.unit.test_admin_token_ceilings import rates  # noqa: F401
from tests.unit.test_jobs_cli import registry  # noqa: F401

Q9 = "Qwen/Qwen3.5-9B"
DAPO, CODE, IF = "reliquary_dapo_math_v1", "reliquary_code_v1", "reliquary_instruction_following_v1"
TRAINING = {"group_size": 8, "groups_per_batch": 32, "learning_rate": 4e-5, "lora_rank": 32,
            "max_completion_tokens": 2048, "temperature": 1.0}
MIX = [{"name": DAPO, "share_bps": 7000}, {"name": CODE, "share_bps": 3000}]
GATEWAY = "https://lora-abc.example.com"


def _version(name, digest="a"):
    return f"customer:reliquary/{name}@" + digest * 64


def registry_document(*, without=(), versions=None):
    """A served catalog naming each code catalog env (as ``reliquary registry sync`` writes it)."""
    from reliquary.env_catalog import CODE_CATALOG, catalog_document

    versions = versions or {}
    return {"schema": "reliquary/env-catalog/v1", "environments": [
        {**e, "version": versions.get(e["name"], _version(e["name"]))}
        for e in catalog_document(CODE_CATALOG)["environments"] if e["name"] not in without]}


@pytest.fixture(autouse=True)
def served_registry(tmp_path, monkeypatch):
    """Every test runs on a host serving the registry (it is mandatory for managed mixes)."""
    path = tmp_path / "env-catalog.json"
    path.write_text(json.dumps(registry_document()))
    monkeypatch.setenv("RELIQUARY_ENV_CATALOG_FILE", str(path))
    return path


def _training(**over):
    return LoraTraining(**{**TRAINING, **over})


def _envs(mix):
    return [TrainingEnvironment(**e) for e in mix]


def _check(mix=MIX, *, runner=None, model=Q9, **over):
    runner = {"grader_socket": True, "written_at": time.time()} if runner is None else runner
    return lora_mix_check(model, _envs(mix), _training(**over), account=None, customer_env=None, runner=runner,
                          running=0, limit=4)


def _native_length(name):
    """The rule's pick: the last Gumbel-max profile (by id) listing the env."""
    profile = [p for p in sorted(PROFILES) if PROFILES[p].sampling.draw == DRAW_GUMBEL_MAX
               and name in PROFILES[p].environments][-1]
    return PROFILES[profile].environments[name].max_new_tokens


def test_check_resolves_native_lengths_capped():
    short = {e["name"]: e["max_new_tokens"] for e in _check()["environments"]}
    assert short == {DAPO: 2048, CODE: 2048}
    long = {e["name"]: e["max_new_tokens"] for e in _check(max_completion_tokens=131072)["environments"]}
    assert long == {DAPO: _native_length(DAPO), CODE: _native_length(CODE)}
    assert long == {DAPO: 65536, CODE: 8192}


def test_check_agreeing_mix():
    result = _check()
    assert result["thinking"] is True and result["renderer"] == "qwen3_5"
    assert result["queue"] == {"running": 0, "limit": 4}
    assert [(e["name"], e["share_bps"], e["thinking"]) for e in result["environments"]] == [
        (DAPO, 7000, True), (CODE, 3000, True)]


def test_check_renderer_without_thinking():
    result = _check([{"name": IF, "share_bps": 10000}])
    assert result["thinking"] is False and result["renderer"] == "qwen3_5_disable_thinking"


def test_check_refuses_thinking_conflict():
    with pytest.raises(LoraMixRefused) as refused:
        _check([{"name": DAPO, "share_bps": 7000}, {"name": IF, "share_bps": 3000}])
    assert refused.value.code == "environment_mix_conflict"


def test_check_refuses_episode_env():
    with pytest.raises(LoraMixRefused) as refused:
        _check([{"name": "envscaler_tools_v2", "share_bps": 10000}])
    assert refused.value.code == "environment_not_single_turn"


def _agentic_check(env, *, runner=None, training_over=None):
    from tests.unit.test_customer_env_training import GATEWAY, agentic

    runner = {"grader_socket": True, "sandbox": True, "written_at": time.time()} if runner is None else runner
    return lora_mix_check(Q9, [env], _training(**(training_over or {})), account="acme", customer_env=agentic(),
                          customer_identity=lambda: GATEWAY, runner=runner, running=0, limit=4)


def test_check_agentic_customer_env_carries_its_episode_block():
    from reliquary.validator.rl_async_episodes import validate_episode_block
    from tests.unit.test_customer_env_training import AGENTIC, GATEWAY

    env = TrainingEnvironment(name=AGENTIC, share_bps=10000, max_new_tokens=4096, max_turns=24)
    (resolved,) = _agentic_check(env, training_over={"max_completion_tokens": 1024})["environments"]
    assert resolved["name"] == AGENTIC and resolved["max_turns"] == 24 and resolved["max_new_tokens"] == 1024
    block = resolved["episode"]
    assert block["catalogue"] == {"customer": {"env_id": AGENTIC, "tasks_sha256": "c" * 64}}
    assert block["episode"]["max_turns"] == 24 and block["episode"]["max_tokens_per_turn"] == 1024
    assert block["episode"]["env_package"] == GATEWAY
    assert validate_episode_block("v_x", block)["episode"] == block["episode"]
    assert resolved["max_episode_tokens"] <= block["episode"]["max_episode_tokens"]


def test_check_agentic_needs_max_turns():
    from tests.unit.test_customer_env_training import AGENTIC

    env = TrainingEnvironment(name=AGENTIC, share_bps=10000, max_new_tokens=1024)
    with pytest.raises(LoraMixRefused) as refused:
        _agentic_check(env)
    assert refused.value.code == "environment_not_trainable"


def test_check_agentic_needs_the_sandbox():
    from tests.unit.test_customer_env_training import AGENTIC

    env = TrainingEnvironment(name=AGENTIC, share_bps=10000, max_new_tokens=1024, max_turns=8)
    with pytest.raises(LoraMixRefused) as refused:
        _agentic_check(env, runner={"grader_socket": True, "written_at": time.time()})
    assert refused.value.code == "environment_sandbox_unavailable"


def test_check_agentic_needs_a_base_with_a_turn_renderer(monkeypatch):
    import dataclasses

    from reliquary.models import registry as models
    from tests.unit.test_customer_env_training import AGENTIC

    family = models.family_for_repo(Q9)
    monkeypatch.setattr(models, "family_for_repo", lambda model: dataclasses.replace(family, renderer=None))
    env = TrainingEnvironment(name=AGENTIC, share_bps=10000, max_new_tokens=1024, max_turns=8)
    with pytest.raises(LoraMixRefused) as refused:
        _agentic_check(env)
    assert refused.value.code == "model_no_turn_renderer"


def test_check_route_store_failure_is_503(monkeypatch, request):
    async def unreachable(body, *, customer_env, store):
        raise OSError("r2 down")

    monkeypatch.setattr(training, "read_version_sources", unreachable)
    on = request.getfixturevalue("on")
    answer = on("POST", "/admin/v1/training/lora/check", {"model": Q9, "environments": MIX, "training": TRAINING})
    assert answer.status_code == 503 and answer.json()["code"] == "customer_env_tasks_unavailable"


def test_check_refuses_max_turns_on_a_single_turn_env():
    def customer_env(name, account):
        return {"kind": "single_turn"}

    env = TrainingEnvironment(name="customer:acme/math@1", share_bps=10000, max_new_tokens=1024, max_turns=4)
    with pytest.raises(LoraMixRefused) as refused:
        lora_mix_check(Q9, [env], _training(), account="acme", customer_env=customer_env,
                       runner={"grader_socket": True, "sandbox": True, "written_at": time.time()}, running=0,
                       limit=4)
    assert refused.value.code == "environment_not_single_turn"
    with pytest.raises(LoraMixRefused) as refused:
        _check([{"name": DAPO, "share_bps": 10000, "max_turns": 4}])
    assert refused.value.code == "environment_not_single_turn"


def test_check_customer_env_keeps_its_length_capped():
    def customer_env(name, account):
        return {"kind": "single_turn"}

    envs = [TrainingEnvironment(name="customer:acme/math@1", share_bps=10000, max_new_tokens=1024)]
    result = lora_mix_check(Q9, envs, _training(max_completion_tokens=512), account="acme",
                            customer_env=customer_env, runner={"grader_socket": False, "written_at": time.time()},
                            running=0, limit=4)
    assert result["environments"][0]["max_new_tokens"] == 512


def test_check_refuses_code_without_grader():
    with pytest.raises(LoraMixRefused) as refused:
        _check(runner={"grader_socket": False, "written_at": time.time()})
    assert refused.value.code == "environment_grader_unavailable"


def test_check_refuses_an_env_the_registry_does_not_serve(served_registry):
    with pytest.raises(LoraMixRefused) as refused:
        _check([{"name": "no_such_env_v1", "share_bps": 10000}])
    assert refused.value.code == "environment_not_in_registry"
    served_registry.write_text(json.dumps(registry_document(without=(CODE,))))
    with pytest.raises(LoraMixRefused) as refused:      # a code catalog env the registry dropped
        _check()
    assert refused.value.code == "environment_not_in_registry" and CODE in refused.value.message


@pytest.mark.parametrize("body", [None, "", "{}", "not json"])
def test_check_without_a_readable_registry_is_refused(served_registry, monkeypatch, body):
    if body is None:
        monkeypatch.delenv("RELIQUARY_ENV_CATALOG_FILE")
    else:
        served_registry.write_text(body)
    with pytest.raises(LoraMixRefused) as refused:
        _check()
    assert refused.value.code == "registry_unavailable"


def test_check_never_falls_back_to_the_code_catalog_for_a_customer_only_mix(monkeypatch):
    def customer_env(name, account):
        return {"kind": "single_turn"}

    monkeypatch.delenv("RELIQUARY_ENV_CATALOG_FILE")
    envs = [TrainingEnvironment(name="customer:acme/math@1", share_bps=10000, max_new_tokens=1024)]
    with pytest.raises(LoraMixRefused) as refused:
        lora_mix_check(Q9, envs, _training(), account="acme", customer_env=customer_env,
                       runner={"grader_socket": True, "written_at": time.time()}, running=0, limit=4)
    assert refused.value.code == "registry_unavailable"


def test_check_refuses_untrainable_native(served_registry):
    document = registry_document()
    document["environments"].append({"name": "reliquarylogic_v1", "version": _version("reliquarylogic_v1"),
                                     "kind": "single_turn", "rows": []})
    served_registry.write_text(json.dumps(document))
    with pytest.raises(LoraMixRefused) as refused:
        _check([{"name": "reliquarylogic_v1", "share_bps": 10000}])      # served, but no RL rows
    assert refused.value.code == "environment_not_trainable"


def test_check_runner_stale():
    with pytest.raises(LoraMixRefused) as refused:
        _check(runner={"grader_socket": True, "written_at": time.time() - 121})
    assert refused.value.code == "loop_runner_unavailable"
    with pytest.raises(LoraMixRefused) as refused:
        lora_mix_check(Q9, _envs(MIX), _training(), account=None, customer_env=None, runner=None,
                       running=0, limit=4)
    assert refused.value.code == "loop_runner_unavailable"


def test_check_runner_without_loop_key_secret():
    with pytest.raises(LoraMixRefused) as refused:
        _check(runner={"grader_socket": True, "available": False, "reason": "loop_key_secret_unset",
                       "written_at": time.time()})
    assert refused.value.code == "loop_runner_unavailable"
    assert "loop_key_secret_unset" in refused.value.message


# The admin routes.

def _order(training_id="m1", **over):
    return {"training_id": training_id, "model": Q9, "model_revision": "a" * 40, "deadline_seconds": 86400,
            "max_price_usd_per_mtoken": 2.0, "environments": MIX, "training": TRAINING, "gateway_url": GATEWAY,
            **over}


@pytest.fixture
def on(monkeypatch, request, rates):  # noqa: F811
    from reliquary.lora_rl import status
    from reliquary.tinker_market import task

    monkeypatch.setenv(training.TRAINING_ORDERS_ENV, "on")
    monkeypatch.delenv("RELIQUARY_LORA_LOOP_LIMIT", raising=False)
    monkeypatch.setattr(task, "TINKER_BASE_MODELS", frozenset({MODEL, Q9}))
    runner = {"grader_socket": True, "running": 0, "limit": 4, "written_at": time.time()}

    def bucket_get():
        async def get(key):
            if key == status.RUNNER_STATUS_KEY:
                return json.dumps(runner).encode()
            return None
        return get

    monkeypatch.setattr(status, "public_bucket_get", bucket_get)
    call = request.getfixturevalue("admin")
    call.runner = runner
    return call


def _managed(on, n):
    for i in range(n):
        created = on("POST", "/admin/v1/training/lora", _order(f"m{i}"))
        assert created.status_code == 201, created.text


def test_check_route(on):
    answer = on("POST", "/admin/v1/training/lora/check", {"model": Q9, "environments": MIX, "training": TRAINING})
    assert answer.status_code == 200, answer.text
    assert answer.json()["renderer"] == "qwen3_5" and answer.json()["queue"] == {"running": 0, "limit": 4}
    refused = on("POST", "/admin/v1/training/lora/check",
                 {"model": Q9, "environments": [{"name": DAPO, "share_bps": 5000}, {"name": IF, "share_bps": 5000}]})
    assert refused.status_code == 422 and refused.json()["code"] == "environment_mix_conflict"
    on.runner["written_at"] = time.time() - 121
    stale = on("POST", "/admin/v1/training/lora/check", {"model": Q9, "environments": MIX, "training": TRAINING})
    assert stale.status_code == 503 and stale.json()["code"] == "loop_runner_unavailable"


def test_create_managed_capacity(on):
    _managed(on, 3)
    entry = on.registry["entries"]["order-tinker-m2"]
    assert entry.params["training_order"]["lora"]["training"]["group_size"] == 8
    lora = entry.params["training_order"]["lora"]
    assert lora["renderer"] == "qwen3_5" and lora["gateway_url"] == GATEWAY
    assert {e["name"]: e["max_new_tokens"] for e in lora["environments"]} == {DAPO: 2048, CODE: 2048}
    created = on("POST", "/admin/v1/training/lora", _order("m3"))
    assert created.status_code == 201, created.text
    refused = on("POST", "/admin/v1/training/lora", _order("m4"))
    assert refused.status_code == 409 and refused.json()["code"] == "lora_loop_capacity"
    assert "order-tinker-m4" not in on.registry["entries"]
    # A bring-your-own-loop order is not a loop: the limit does not apply to it.
    assert on("POST", "/admin/v1/training/lora",
              {k: v for k, v in _order("b1").items()
               if k not in ("environments", "training", "gateway_url")}).status_code == 201


def test_capacity_counts_active_entries_only(on):
    _managed(on, 4)
    assert on("POST", "/admin/v1/training/order-tinker-m0/retire", {}).status_code == 200
    assert on("POST", "/admin/v1/training/lora", _order("m4")).status_code == 201


def test_replay_wins_over_capacity(on):
    _managed(on, 3)
    assert on("POST", "/admin/v1/training/lora", _order("m3")).status_code == 201
    again = on("POST", "/admin/v1/training/lora", _order("m0"))
    assert again.status_code == 200 and again.json()["task_id"] == "order-tinker-m0"


def test_create_partial_managed_refused(on):
    partial = {k: v for k, v in _order().items() if k != "gateway_url"}
    assert on("POST", "/admin/v1/training/lora", partial).status_code == 422
    assert on("POST", "/admin/v1/training/lora", _order(gateway_url="http://lora.example.com")).status_code == 422
    assert on("POST", "/admin/v1/training/lora", _order(max_lora_rank=16)).status_code == 422


def test_create_refuses_a_mix_the_check_refuses(on):
    refused = on("POST", "/admin/v1/training/lora",
                 _order(environments=[{"name": "envscaler_tools_v2", "share_bps": 10000}]))
    assert refused.status_code == 422 and refused.json()["code"] == "environment_not_single_turn"


def test_account_kept_and_listed(on):
    assert on("POST", "/admin/v1/training/lora", _order(account="acme")).status_code == 201
    entry = on.registry["entries"]["order-tinker-m1"]
    assert entry.params["training_order"]["account"] == "acme"
    rows = on("GET", "/admin/v1/training/lora").json()["orders"]
    assert len(rows) == 1
    row = rows[0]
    assert row["account"] == "acme" and row["task_id"] == "order-tinker-m1" and row["model"] == Q9
    assert set(row) == {"task_id", "model", "model_revision", "account", "deadline_at", "max_tokens", "lora",
                        "loop_stop_requested_at"}
    assert row["lora"]["renderer"] == "qwen3_5" and row["loop_stop_requested_at"] is None


def test_list_leaves_out_byol_and_retired(on):
    _managed(on, 2)
    assert on("POST", "/admin/v1/training/lora",
              {k: v for k, v in _order("b1").items()
               if k not in ("environments", "training", "gateway_url")}).status_code == 201
    assert on("POST", "/admin/v1/training/order-tinker-m0/retire", {}).status_code == 200
    rows = on("GET", "/admin/v1/training/lora").json()["orders"]
    assert [r["task_id"] for r in rows] == ["order-tinker-m1"]


_C2_FIXTURE = {"training_id": "t1", "model": "Qwen/Qwen3-8B", "model_revision": "a" * 40, "deadline_seconds": 86400,
               "max_price_usd_per_mtoken": 2.0, "max_tokens": 5000}


def test_byol_digest_unchanged():
    assert lora_order_digest(CreateLora(**_C2_FIXTURE)) == (
        "3647515076c86fef43f18ac696183f380af8797015614620eec7b93f29f8b6c9")


def test_managed_digest_covers_the_mix():
    a = CreateLora(**_order())
    b = CreateLora(**_order(training={**TRAINING, "group_size": 16}))
    assert lora_order_digest(a) != lora_order_digest(b)


def test_lora_routes_not_shadowed(on):
    listed = on("GET", "/admin/v1/training/lora")
    assert listed.status_code == 200 and listed.json() == {"orders": []}


# The loop's routes.

def _spend(*tokens, stopped=False):
    return {"stopped": stopped, "periods": [{"buckets": {"tinker": [[1e-6, t]]}} for t in tokens]}


def _spend_is(monkeypatch, spend):
    from reliquary.validator import rl_spend

    monkeypatch.setattr(rl_spend, "read_spend", lambda run: spend)


def test_loop_poll_sums_tokens(on, monkeypatch):
    _managed(on, 1)
    entry = on.registry["entries"]["order-tinker-m0"]
    assert training.loop_poll(entry, _spend(1000, 2500), now=0.0)["tokens_used"] == 3500
    assert training.loop_poll(entry, None, now=0.0)["tokens_used"] == 0
    _spend_is(monkeypatch, _spend(1000, 2500))
    answer = on("GET", "/admin/v1/training/lora/order-tinker-m0/loop-poll")
    assert answer.status_code == 200
    assert answer.json() == {"tokens_used": 3500, "stop_requested": False, "market_stopped": False}


def test_loop_poll_market_stopped(on):
    from dataclasses import replace

    _managed(on, 1)
    entry = on.registry["entries"]["order-tinker-m0"]
    deadline = entry.params["training_order"]["deadline_at"]
    assert not training.loop_poll(entry, _spend(1), now=deadline - 1)["market_stopped"]
    assert training.loop_poll(entry, _spend(1), now=deadline)["market_stopped"]
    assert training.loop_poll(entry, _spend(1, stopped=True), now=0.0)["market_stopped"]
    retired = replace(entry, status="retired", retired_at=1)
    assert training.loop_poll(retired, None, now=0.0)["market_stopped"]


def test_loop_stop_idempotent(on, monkeypatch):
    _managed(on, 1)
    _spend_is(monkeypatch, None)
    assert on("POST", "/admin/v1/training/lora",
              {k: v for k, v in _order("b1").items()
               if k not in ("environments", "training", "gateway_url")}).status_code == 201
    first = on("POST", "/admin/v1/training/order-tinker-m0/loop-stop", {})
    assert first.status_code == 200, first.text
    stamp = first.json()["loop_stop_requested_at"]
    assert stamp is not None
    time.sleep(0.01)
    again = on("POST", "/admin/v1/training/order-tinker-m0/loop-stop", {})
    assert again.status_code == 200 and again.json()["loop_stop_requested_at"] == stamp
    entry = on.registry["entries"]["order-tinker-m0"]
    assert entry.params["training_order"]["loop_stop_requested_at"] == stamp
    assert training.loop_poll(entry, None, now=0.0)["stop_requested"] is True
    assert on("GET", "/admin/v1/training/lora/order-tinker-m0/loop-poll").json()["stop_requested"] is True
    assert on("POST", "/admin/v1/training/order-tinker-b1/loop-stop", {}).status_code == 404
    assert on("GET", "/admin/v1/training/lora/order-tinker-b1/loop-poll").status_code == 404
    assert on("POST", "/admin/v1/training/order-tinker-zz/loop-stop", {}).status_code == 404


# The admin view and spend of a managed order.

def _loop_status(**over):
    from reliquary.lora_rl.status import LoopStatus

    fields = dict(task_id="order-tinker-m0", state="running", step=14, last_checkpoint_at=1700.0, restarts=[1.0],
                  failures=[], outages=[], replayed_tokens=0, reason=None, written_at=1800.0)
    return LoopStatus(**{**fields, **over})


def _byol_entry(on):
    assert on("POST", "/admin/v1/training/lora",
              {k: v for k, v in _order("b1").items()
               if k not in ("environments", "training", "gateway_url")}).status_code == 201
    return on.registry["entries"]["order-tinker-b1"]


def test_view_loop_block(on):
    _managed(on, 1)
    entry = on.registry["entries"]["order-tinker-m0"]
    view = training.training_view(entry, _loop_status(), 3_000_000)
    assert view["loop"] == {"state": "running", "step": 14, "tokens_used": 3000000, "last_checkpoint_at": 1700.0,
                            "restarts": 1, "failures": 0, "reason": None}


def test_view_loop_block_carries_a_failed_final_save(on):
    # the platform flags the order on this reason (needs_attention): the customer gets an older periodic save
    _managed(on, 1)
    entry = on.registry["entries"]["order-tinker-m0"]
    loop = training.training_view(entry, _loop_status(state="done", reason="final_save_failed"), 1)["loop"]
    assert (loop["state"], loop["reason"]) == ("done", "final_save_failed")


def test_view_loop_block_before_any_status(on):
    _managed(on, 1)
    entry = on.registry["entries"]["order-tinker-m0"]
    assert training.training_view(entry, None, None)["loop"] == {
        "state": "starting", "step": 0, "tokens_used": 0, "last_checkpoint_at": None, "restarts": 0,
        "failures": 0, "reason": None}


def test_spend_merges_outages(on):
    _managed(on, 1)
    entry = on.registry["entries"]["order-tinker-m0"]
    summary = {"dead": [[10, 20]], "stopped": False}
    answer = training.training_spend(entry, summary, retired_time=None,
                                     loop=_loop_status(outages=[(30.0, 90.0)], replayed_tokens=20000))
    assert answer["dead"] == [[10, 20], [30, 90]] and answer["unbilled_tokens"] == 20000
    assert summary["dead"] == [[10, 20]]


def test_spend_without_loop_status_bills_everything(on):
    _managed(on, 1)
    entry = on.registry["entries"]["order-tinker-m0"]
    answer = training.training_spend(entry, {"dead": [[10, 20]]}, retired_time=None, loop=None)
    assert answer["dead"] == [[10, 20]] and answer["unbilled_tokens"] == 0


def test_byol_spend_unchanged(on):
    entry = _byol_entry(on)
    summary = {"dead": [[10, 20]], "stopped": False, "periods": []}
    before = {**summary, "usd_per_alpha": entry.params["training_order"]["usd_per_alpha"], "final": False}
    after = training.training_spend(entry, summary, retired_time=None)
    assert after["dead"] == before["dead"] == [[10, 20]]
    assert after["unbilled_tokens"] == 0
    assert set(after) - set(before) == {"unbilled_tokens"}
    assert {k: v for k, v in after.items() if k != "unbilled_tokens"} == before
    # a loop status is never read for a bring-your-own-loop order, but if one were passed it changes nothing
    stray = training.training_spend(entry, summary, retired_time=None,
                                    loop=_loop_status(outages=[(30.0, 90.0)], replayed_tokens=5))
    assert stray == after


def test_byol_view_has_no_loop(on):
    entry = _byol_entry(on)
    assert "loop" not in training.training_view(entry, None, None)
    assert "loop" not in training.training_view(entry)


def test_spend_route_reads_the_loop_status(on, monkeypatch):
    from reliquary.lora_rl import status

    _managed(on, 1)
    _spend_is(monkeypatch, {**_spend(1), "task_id": "order-tinker-m0", "dead": [[10, 20]]})
    loop = _loop_status(outages=[(30.0, 90.0)], replayed_tokens=20000)

    def bucket_get():
        async def get(key):
            return json.dumps(loop.to_document()).encode() if key == status.loop_key_path("order-tinker-m0") else None
        return get

    monkeypatch.setattr(status, "public_bucket_get", bucket_get)
    answer = on("GET", "/admin/v1/training/order-tinker-m0/spend")
    assert answer.status_code == 200, answer.text
    assert answer.json()["dead"] == [[10, 20], [30, 90]] and answer.json()["unbilled_tokens"] == 20000
    view = on("GET", "/admin/v1/training/order-tinker-m0")
    assert view.json()["loop"]["restarts"] == 1 and view.json()["loop"]["tokens_used"] == 1


def test_spend_route_loop_status_unreadable_is_503(on, monkeypatch):
    from reliquary.lora_rl import status

    _managed(on, 1)
    _spend_is(monkeypatch, {**_spend(1), "task_id": "order-tinker-m0", "dead": []})

    def bucket_get():
        async def get(key):
            raise OSError("bucket down")
        return get

    monkeypatch.setattr(status, "public_bucket_get", bucket_get)
    assert on("GET", "/admin/v1/training/order-tinker-m0/spend").status_code == 503


def test_retired_managed_order_still_counts_its_outages(on):
    from dataclasses import replace

    _managed(on, 1)
    entry = replace(on.registry["entries"]["order-tinker-m0"], status="retired", retired_at=1)
    answer = training.training_spend(entry, {"dead": []}, retired_time=None,
                                     loop=_loop_status(outages=[(30.0, 90.0)], replayed_tokens=7))
    assert answer["dead"] == [[30, 90]] and answer["unbilled_tokens"] == 7


def test_view_retired_time_is_the_round_in_epoch_seconds(on, monkeypatch):
    from dataclasses import replace

    from reliquary.admin import service

    _managed(on, 1)
    entry = on.registry["entries"]["order-tinker-m0"]
    assert training.training_view(entry)["retired_time"] is None
    monkeypatch.setattr(service, "_round_time", lambda r: 1_000.0 + 3.0 * (r - 1))
    retired = replace(entry, status="retired", retired_at=11)
    view = training.training_view(retired)
    assert (view["retired_at"], view["retired_time"]) == (11, 1_030.0)

    def unknown(r):
        raise RuntimeError("drand chain parameters unknown")

    monkeypatch.setattr(service, "_round_time", unknown)
    assert training.training_view(retired)["retired_time"] is None


# Registry first: a catalog env trains as its native registry version.

SWE = "reliquary-swe"
SWE_TEMPLATE = {  # what `python -m reliquary.environment.bridged_episode describe` gives an operator to review
    "catalogue": {"package": "reliquary-swe==0.3.0", "rl_split": "train", "image_lock_sha256": "7" * 64,
                  "options": {"defaults": {"per_call_timeout_s": 600}, "tools": ["bash", "edit"],
                              "splits": {"train": {"split": "train"}}}},
    "episode": {"kind": "signed-sandbox-episode/v1", "sandbox_env": "reliquary-swe", "split": "train",
                "env_package": "reliquary-swe==0.3.0+ge8e1f1ed62a639ae.vfb2", "tools": ["bash", "edit"],
                "max_turns": 48, "max_tokens_per_turn": 16384, "max_episode_tokens": 65536,
                "budgets": {"cpu_s": 3600, "disk_bytes": 10737418240, "max_calls": 192, "memory_bytes": 2147483648,
                            "per_call_timeout_s": 600, "pids": 1024, "wall_s": 7200}},
    "rows": {"start": 9276, "end": 11248},
}


def _native_check(envs, *, templates=None, versions=None, runner=None, **over):
    runner = {"grader_socket": True, "sandbox": True, "written_at": time.time()} if runner is None else runner
    return lora_mix_check(Q9, [TrainingEnvironment(**e) for e in envs], _training(**over), account=None,
                          customer_env=None, runner=runner, running=0, limit=4,
                          registry=registry_document(versions=versions), episode_template=(templates or {}).get)


def test_check_rows_name_each_native_envs_registry_version():
    version = _version(DAPO, "d")
    rows = _native_check(MIX, versions={DAPO: version})["environments"]
    assert [(r["name"], r.get("version")) for r in rows] == [(DAPO, version), (CODE, _version(CODE))]


def test_check_a_native_agentic_env_trains_with_its_episode_block():
    from reliquary.agentic.blocks import episode_env_alias, validate_episode_block

    version = "customer:reliquary/reliquary-swe@" + "b" * 64
    (row,) = _native_check([{"name": SWE, "share_bps": 10000, "max_new_tokens": 4096, "max_turns": 24}],
                           templates={SWE: SWE_TEMPLATE}, versions={SWE: version},
                           max_completion_tokens=2048)["environments"]
    assert row["name"] == SWE and row["version"] == version and row["max_turns"] == 24
    assert row["max_new_tokens"] == 2048 and row["thinking"] is True
    episode = row["episode"]["episode"]
    assert episode["max_turns"] == 24 and episode["max_tokens_per_turn"] == 2048
    assert row["episode"]["catalogue"] == SWE_TEMPLATE["catalogue"] and row["episode"]["rows"] == SWE_TEMPLATE["rows"]
    assert episode_env_alias(SWE) == "reliquary_swe"
    assert validate_episode_block(episode_env_alias(SWE), row["episode"]) == row["episode"]


@pytest.mark.parametrize("env,templates,code", [
    ({"name": SWE, "share_bps": 10000, "max_turns": 8}, {}, "environment_not_trainable"),         # no template
    ({"name": SWE, "share_bps": 10000}, {SWE: SWE_TEMPLATE}, "environment_not_single_turn"),     # no max_turns
    ({"name": "envscaler_tools_v2", "share_bps": 10000, "max_turns": 8}, {}, "environment_not_trainable"),
])
def test_check_refuses_a_native_agentic_env_it_cannot_play(env, templates, code):
    with pytest.raises(LoraMixRefused) as refused:
        _native_check([env], templates=templates)
    assert refused.value.code == code


def test_check_a_native_agentic_env_needs_the_sandbox():
    with pytest.raises(LoraMixRefused) as refused:
        _native_check([{"name": SWE, "share_bps": 10000, "max_turns": 8}], templates={SWE: SWE_TEMPLATE},
                      runner={"grader_socket": True, "written_at": time.time()})
    assert refused.value.code == "environment_sandbox_unavailable"


def test_episode_templates_are_read_from_the_operators_file(tmp_path, monkeypatch):
    path = tmp_path / "templates.json"
    path.write_text(json.dumps({SWE: SWE_TEMPLATE}))
    monkeypatch.setenv(training.EPISODE_TEMPLATES_ENV, str(path))
    assert training.native_episode_template(SWE) == SWE_TEMPLATE
    assert training.native_episode_template(DAPO) is None
    monkeypatch.delenv(training.EPISODE_TEMPLATES_ENV)
    assert training.native_episode_template(SWE) is None


def test_check_route_pins_the_served_registry_version(on, served_registry):
    version = _version(DAPO, "d")
    served_registry.write_text(json.dumps(registry_document(versions={DAPO: version})))
    # named by its native version or by its catalog env: the same row
    for name in (version, DAPO):
        mix = [{"name": name, "share_bps": 7000}, {"name": CODE, "share_bps": 3000}]
        answer = on("POST", "/admin/v1/training/lora/check", {"model": Q9, "environments": mix, "training": TRAINING})
        assert answer.status_code == 200, answer.text
        assert [(e["name"], e.get("version")) for e in answer.json()["environments"]] == [(DAPO, version),
                                                                                         (CODE, _version(CODE))]


@pytest.mark.parametrize("route", ["/admin/v1/training/lora/check", "/admin/v1/training/lora"])
def test_routes_refuse_without_a_readable_registry(on, served_registry, monkeypatch, route):
    body = _order("r1") if route.endswith("/lora") else {"model": Q9, "environments": MIX, "training": TRAINING}
    monkeypatch.delenv("RELIQUARY_ENV_CATALOG_FILE")
    answer = on("POST", route, body)
    assert answer.status_code == 503 and answer.json()["code"] == "registry_unavailable", answer.text
    # a native version id cannot be mapped either: the same refusal, before anything else
    native = {**body, "environments": [{"name": _version(DAPO), "share_bps": 10000}]}
    answer = on("POST", route, native)
    assert answer.status_code == 503 and answer.json()["code"] == "registry_unavailable", answer.text
    served_registry.write_text(json.dumps(registry_document(without=(CODE,))))
    monkeypatch.setenv("RELIQUARY_ENV_CATALOG_FILE", str(served_registry))
    answer = on("POST", route, body)
    assert answer.status_code == 422 and answer.json()["code"] == "environment_not_in_registry", answer.text
    assert on("GET", "/admin/v1/training/lora").json()["orders"] == []


def test_a_managed_image_env_trains_only_on_a_vision_family_with_image_orders_on():
    from reliquary.admin.training import LORA_IMAGE_ORDERS_ENV, managed_image_refusal

    on = {LORA_IMAGE_ORDERS_ENV: "1"}
    assert managed_image_refusal("Qwen/Qwen4-35B-A3B", on) is None
    assert managed_image_refusal("Qwen/Qwen4-35B-A3B", {}).startswith("image_env_unsupported")
    assert managed_image_refusal(Q9, on).startswith("image_env_unsupported"), "Qwen3.5 reads images, untrained"
    assert managed_image_refusal("Qwen/Qwen3.8-27B", on).startswith("image_env_needs_vision_model")


def test_a_managed_order_on_an_image_env_asks_its_gateway_for_images(rates):  # noqa: F811
    from reliquary.admin.training import lora_entry

    body = CreateLora(**_order(model="Qwen/Qwen4-35B-A3B", account="acme"))
    rows = [{"name": "x", "share_bps": 10000, "max_new_tokens": 64, "thinking": True, "images": True}]
    from reliquary.validator.corpus_periods import MAX_PRICE_ALPHA_USD_PARAM

    entry = lora_entry(body, task_prefix="order-tinker-", price_params={MAX_PRICE_ALPHA_USD_PARAM: 2.0},
                       created_at=1.0, eos_token_id=2, mix={"environments": rows, "renderer": "reliquary_qwen4"})
    assert entry.params["training_order"]["lora"]["vision"] is True
    text = lora_entry(body, task_prefix="order-tinker-", price_params={MAX_PRICE_ALPHA_USD_PARAM: 2.0},
                      created_at=1.0, eos_token_id=2,
                      mix={"environments": [{**rows[0], "images": False}], "renderer": "reliquary_qwen4"})
    assert "vision" not in text.params["training_order"]["lora"]
