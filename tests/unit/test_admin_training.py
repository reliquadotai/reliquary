"""Training orders on the admin API (reliquary/admin/training.py): an async RL task priced by the RL auction."""
from __future__ import annotations

import importlib.util

import pytest

from reliquary.admin import training
from reliquary.validator import corpus_periods as cp
from tests.unit.test_admin_eval_jobs import admin  # noqa: F401
from tests.unit.test_admin_token_ceilings import rates  # noqa: F401
from tests.unit.test_jobs_cli import registry  # noqa: F401

# The env-spec check imports reliquary_sandbox: the signed-sandbox CI job installs it, the CPU shards do not.
needs_sandbox = pytest.mark.skipif(importlib.util.find_spec("reliquary_sandbox") is None, reason="needs reliquary_sandbox")

PROFILE = "qwen35-4b-reliquary-suite-v10-gumbel-dev1"


def _order(**over):
    body = {"training_id": "t1", "profile_id": PROFILE,
            "environments": [{"name": "reliquary_dapo_math_v1", "share_bps": 6000},
                             {"name": "envscaler_tools_v2", "share_bps": 4000}],
            "limits": {"max_steps": 200, "deadline_seconds": 86400}, "max_price_usd_per_mtoken": 2.0,
            "batch_groups": 128}
    return {**body, **over}


@pytest.fixture
def on(monkeypatch, request, rates):  # noqa: F811
    monkeypatch.setenv(training.TRAINING_ORDERS_ENV, "on")
    return request.getfixturevalue("admin")


def test_off_by_default(monkeypatch, request, rates):  # noqa: F811
    monkeypatch.delenv(training.TRAINING_ORDERS_ENV, raising=False)
    client = request.getfixturevalue("admin")
    assert client("POST", "/admin/v1/training", _order()).status_code == 404
    assert client("GET", "/admin/v1/training/capabilities").status_code == 404


def test_a_bad_flag_is_a_configuration_error():
    with pytest.raises(ValueError):
        training.training_enabled({training.TRAINING_ORDERS_ENV: "yes"})


def test_legacy_order_digest_is_preserved_when_quote_binding_is_absent():
    assert training.order_digest(training.CreateTraining(**_order())) == (
        "33a31835ba45c4f5eaa0904cd701b016eabd6377351a608f00edd735ce688bb0")


def test_quote_binding_is_opaque_immutable_and_echoed_by_the_admin(on):
    bound = dict(quote_id="quote-1", quote_sha256="c" * 64, billing_basis=training.BILLING_BASIS)
    created = on("POST", "/admin/v1/training", _order(**bound))
    assert created.status_code == 201
    assert all(created.json()["order"][key] == value for key, value in bound.items())
    assert on("POST", "/admin/v1/training", _order(**bound)).status_code == 200
    assert on("POST", "/admin/v1/training", _order(**{**bound, "quote_sha256": "d" * 64})).status_code == 409


@pytest.mark.parametrize("binding", [
    {"quote_id": "quote-1"}, {"quote_sha256": "c" * 64},
    {"quote_id": "quote-1", "quote_sha256": "c" * 64},
    {"quote_id": "quote-1", "quote_sha256": "not-a-digest", "billing_basis": training.BILLING_BASIS},
])
def test_partial_or_malformed_quote_binding_is_refused(on, binding):
    assert on("POST", "/admin/v1/training", _order(**binding)).status_code == 422


def test_an_order_declares_an_async_rl_task_priced_by_auction(on):
    created = on("POST", "/admin/v1/training", _order())
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["task_id"] == "order-train-t1" and body["created"] is True and body["status"] == "active"
    assert body["environments"] == {"reliquary_dapo_math_v1": 0.6, "envscaler_tools_v2": 0.4}
    entry = on.registry["entries"]["order-train-t1"]
    params = entry.params
    assert entry.mechanism == "rl-discovered-price" and entry.profile_id == PROFILE
    assert params["settlement"] == "period-ema-v1" and params["pricing"] == "auction"
    assert params["rl_auction_lag_target"] == 2 and params["rl_batch_groups"] == 128
    assert params[cp.MAX_PRICE_ALPHA_PARAM] == pytest.approx(0.5)          # 2 USD / 4 USD an alpha
    assert cp.max_input_price(params) is None
    assert params["training_order"]["max_steps"] == 200 and params["cap"] == training.DEFAULT_TRAINING_CAP
    from reliquary.validator.rl_async_service import rl_async_settings

    settings = rl_async_settings(entry, params["cap"], environ={})
    assert settings.auction is not None and settings.batch_groups == 128


def test_a_replay_answers_the_task_and_another_order_under_its_id_is_refused(on):
    assert on("POST", "/admin/v1/training", _order()).status_code == 201
    replay = on("POST", "/admin/v1/training", _order())
    assert replay.status_code == 200 and replay.json()["created"] is False


@pytest.mark.parametrize("over", [
    {"max_price_usd_per_mtoken": 3.0},
    {"environments": [{"name": "reliquary_dapo_math_v1", "share_bps": 10000}]},
    {"limits": {"max_steps": 300, "deadline_seconds": 86400}},
    {"profile_id": "nope"},
])
def test_another_order_under_a_used_id_is_refused(on, over):
    assert on("POST", "/admin/v1/training", _order()).status_code == 201
    replay = on("POST", "/admin/v1/training", _order(**over))
    assert replay.status_code == 409 and "training_id_reused" in replay.text
    assert on.registry["entries"]["order-train-t1"].params[cp.MAX_PRICE_ALPHA_PARAM] == pytest.approx(0.5)


@pytest.mark.parametrize("over, why", [
    ({"profile_id": "qwen35-2b-auction-v2"}, "Gumbel"),
    ({"profile_id": "nope"}, "unknown profile"),
    ({"environments": [{"name": "reliquary_logic_v2", "share_bps": 10000}]}, "not in profile"),
])
def test_an_order_that_cannot_train_is_refused(on, over, why):
    refused = on("POST", "/admin/v1/training", _order(**over))
    assert refused.status_code == 422 and why in refused.text
    assert "order-train-t1" not in on.registry["entries"]


@pytest.mark.parametrize("over", [
    {"environments": [{"name": "reliquary_dapo_math_v1", "share_bps": 5000}]},
    {"environments": [{"name": "reliquary_dapo_math_v1", "share_bps": 5000}] * 2},
    {"limits": {"max_steps": 0, "deadline_seconds": 86400}},
    {"max_price_usd_per_mtoken": 0},
    {"training_id": "Bad_Id"},
    {"extra": 1},
])
def test_a_malformed_order_is_refused(on, over):
    assert on("POST", "/admin/v1/training", _order(**over)).status_code == 422


@pytest.mark.parametrize("profile_id", ["qwen35-9b-reliquary-suite-v10-gumbel-dev1",
                                        "qwen38-27b-reliquary-suite-v10-gumbel-dev1"])
def test_the_larger_models_train_every_env_of_their_profile(on, profile_id):
    from reliquary.protocol.profiles import PROFILES

    names = sorted(PROFILES[profile_id].environments)
    shares = [10000 // len(names)] * len(names)
    shares[0] += 10000 - sum(shares)
    envs = [{"name": name, "share_bps": share} for name, share in zip(names, shares)]
    assert training.training_refusal(training.CreateTraining(**_order(profile_id=profile_id,
                                                                       environments=envs))) is None
    created = on("POST", "/admin/v1/training", _order(profile_id=profile_id))
    assert created.status_code == 201, created.text
    assert on.registry["entries"]["order-train-t1"].profile_id == profile_id


def test_an_env_without_rl_rows_is_refused(monkeypatch):
    from reliquary import env_catalog

    monkeypatch.setattr(env_catalog, "entry", lambda name: None)
    body = training.CreateTraining(**_order())
    assert "no live RL rows" in training.training_refusal(body)


def test_status_and_retire(on):
    assert on("POST", "/admin/v1/training", _order()).status_code == 201
    status = on("GET", "/admin/v1/training/order-train-t1")
    assert status.status_code == 200 and status.json()["order"]["training_id"] == "t1"
    assert status.json()["runtime"] == {"state": "unknown", "managed": False}
    retired = on("POST", "/admin/v1/training/order-train-t1/retire", {})
    assert retired.status_code == 200 and retired.json()["status"] == "retired"
    assert on("POST", "/admin/v1/training/order-train-t1/retire", {}).json()["status"] == "retired"
    assert on("GET", "/admin/v1/training/order-train-nope").status_code == 404
    assert on("GET", "/admin/v1/training/default").status_code == 409


def test_capabilities_do_not_claim_a_managed_paid_runtime(on, monkeypatch):
    monkeypatch.delenv(training.RL_COLLECTOR_RAIL_ENV, raising=False)
    assert on.client.get("/admin/v1/training/capabilities").status_code == 401
    response = on("GET", "/admin/v1/training/capabilities")
    assert response.status_code == 200
    assert response.json() == {"schema": "reliquary/training-capabilities/v1", "task_declaration": True,
                               "runtime_orchestration": False, "final_usage": False,
                               "checkpoint_delivery": False, "paid_admission": False, "collector_rail": False}


def test_admin_retirement_fences_a_live_training_book_without_cancelling_issued_work(on, tmp_path):
    import asyncio

    from reliquary.validator.rl_async_service import build_rl_async, rl_async_settings
    from reliquary.validator.rl_leases import LeaseRequest
    from reliquary.validator.rl_training_orders import TrainingAdmission, load_training_entry

    assert on("POST", "/admin/v1/training", _order()).status_code == 201
    entry = on.registry["entries"]["order-train-t1"]
    settings = rl_async_settings(entry, entry.params["cap"], max_tokens=lambda env: 4000)
    rl = build_rl_async(settings, path=tmp_path / "live.sqlite3", grader=None)
    try:
        gate = TrainingAdmission(entry, rl.book, load=load_training_entry)
        rl.book.auctions.admission = gate.reason
        assert asyncio.run(gate.refresh())
        rl.book.adopt_checkpoint(0)
        env = "reliquary_dapo_math_v1"
        rl.book.auctions.post_ask(env, "A", .2, 8)
        lease = rl.book.grant([LeaseRequest("A", env, (1,), 0)])[0].leases[0]
        assert on("POST", "/admin/v1/training/order-train-t1/retire", {}).status_code == 200
        assert not asyncio.run(gate.refresh()) and gate.reason() == "registry_retired"
        assert not rl.book.grant([LeaseRequest("A", env, (2,), 0)])[0].leases
        assert rl.book.submit(lease.lease_id, "A", in_zone=True).state == "submitted"
    finally:
        rl.close()


def test_the_order_freezes_its_alpha_rate(on):
    assert on("POST", "/admin/v1/training", _order()).status_code == 201
    order = on.registry["entries"]["order-train-t1"].params["training_order"]
    assert order["usd_per_alpha"] == pytest.approx(4.0)                    # the rate the ceiling was converted at


RETIRED_AT = cp.period_end(cp.period_of(1_800_000_000.0)) - 600.0        # the retire's time (round 1)
SETTLED_AFTER = RETIRED_AT + 600.0 + 120.0                                # its period's end + the settle margin


def _summary(*settled, open_leases=0, stopped_at=RETIRED_AT, written_at=SETTLED_AFTER + 1, stopped="retired",
             settled_through=cp.period_of(RETIRED_AT)):
    return {"task_id": "order-train-t1", "run": "order-train-t1", "starved": [], "dead": [[10.0, 20.0]], "stopped_at": stopped_at,
            "pending": {"open_leases": open_leases, "buffered": 0, "audits": 0, "unledgered": 0},
            "settle_margin_s": 120.0, "written_at": written_at, "settled_through": settled_through,
            "periods": [{"period": i, "settled": s, "accrued_alpha": 1.0, "paid_alpha": 1.0 if s else None,
                         "buckets": {}} for i, s in enumerate(settled)], "stopped": stopped,
            "latest_checkpoint": 3}


@pytest.fixture
def spend(monkeypatch):
    from reliquary.validator import rl_spend

    from reliquary.admin import service

    held = {}
    monkeypatch.setattr(rl_spend, "read_spend", lambda run: held.get(run))
    monkeypatch.setattr(service, "_round_time", lambda r: {1: RETIRED_AT}[r])
    return held


def test_the_spend_route_adds_the_frozen_rate(on, spend):
    assert on("POST", "/admin/v1/training", _order()).status_code == 201
    assert on.client.get("/admin/v1/training/order-train-t1/spend").status_code == 401
    assert on("GET", "/admin/v1/training/order-train-t1/spend").status_code == 404     # not written yet
    spend["order-train-t1"] = _summary(True, False)
    answer = on("GET", "/admin/v1/training/order-train-t1/spend")
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body["usd_per_alpha"] == pytest.approx(4.0) and body["final"] is False
    assert [p["settled"] for p in body["periods"]] == [True, False] and body["latest_checkpoint"] == 3
    assert body["dead"] == [[10.0, 20.0]] and body["starved"] == []                # passed through unchanged
    spend["order-train-t1"] = {**_summary(True), "task_id": "order-train-other"}
    assert on("GET", "/admin/v1/training/order-train-t1/spend").status_code == 503
    assert on("GET", "/admin/v1/training/order-train-nope/spend").status_code == 404


def test_spend_is_final_only_when_retired_and_settled(on, spend):
    assert on("POST", "/admin/v1/training", _order()).status_code == 201

    def final(summary):
        spend["order-train-t1"] = summary
        return on("GET", "/admin/v1/training/order-train-t1/spend").json()["final"]

    assert final(_summary(True, True)) is False                                     # still active
    assert on("POST", "/admin/v1/training/order-train-t1/retire", {}).status_code == 200
    assert final(_summary(True, False)) is False                                    # a period still open
    assert final(_summary(True, True, open_leases=2)) is False                      # leases may still deliver
    assert final(_summary(True, True, written_at=SETTLED_AFTER - 1)) is False       # before its period settled
    assert final(_summary(True, True, stopped_at=RETIRED_AT + 3600)) is False       # stopped in a later period
    assert final(_summary(True, True)) is True
    assert final(_summary()) is True                                                # nothing was ever paid
    assert final(_summary(True, True, stopped=None)) is False                       # the controller has not stopped
    assert final(_summary(True, True, stopped_at=None)) is False
    stop_period = cp.period_of(RETIRED_AT)
    assert final(_summary(True, True, settled_through=stop_period - 1)) is False    # its settle had not closed it
    assert final(_summary(True, True, settled_through=None)) is False
    assert final(_summary(True, True, settled_through=stop_period + 1)) is True


def test_a_retired_order_frees_its_cap_once_its_bill_is_final(on, spend):
    """2026-12-15: a failed order kept its cap in the registry, which counts retired caps, and a new order was
    refused. Freed once its bill is final (every period settled), its earned tail kept; never before."""
    assert on("POST", "/admin/v1/training", _order(cap=0.3)).status_code == 201
    assert on("POST", "/admin/v1/training/order-train-t1/retire", {}).status_code == 200
    spend["order-train-t1"] = _summary(True, False)                                 # a period still open
    refused = on("POST", "/admin/v1/training", _order(training_id="t2", cap=0.3))
    assert refused.status_code == 409, refused.text
    assert on.registry["entries"]["order-train-t1"].params["cap"] == 0.3
    spend["order-train-t1"] = _summary(True, True)
    created = on("POST", "/admin/v1/training", _order(training_id="t2", cap=0.3))
    assert created.status_code == 201, created.text
    params = on.registry["entries"]["order-train-t1"].params
    assert params["cap"] == 0.0 and params["floor"] == 0.0 and params["tail_cap"] == 0.3


def test_retire_revokes_the_tasks_trainer_pods(on):
    import hashlib

    assert on("POST", "/admin/v1/training", _order()).status_code == 201
    assert on("POST", "/admin/v1/training", _order(training_id="t2")).status_code == 201

    def pod(executor_id, task_id):
        body = {"executor_id": executor_id, "token_sha256": hashlib.sha256(executor_id.encode()).hexdigest(),
                "model_id": "m", "model_revision": "r", "expires_at": 4e12, "scope": "trainer", "task_id": task_id}
        assert on("POST", "/admin/v1/executors", body).status_code == 201

    pod("pod-1", "order-train-t1")
    pod("pod-2", "order-train-t2")
    retired = on("POST", "/admin/v1/training/order-train-t1/retire", {})
    assert retired.status_code == 200 and retired.json()["final_usage"] is None
    assert on("GET", "/admin/v1/executors/pod-1").json()["status"] == "revoked"
    assert on("GET", "/admin/v1/executors/pod-2").json()["status"] == "active"


def test_quote_bound_order_refuses_external_trainer_registration(on):
    order = _order(quote_id="quote-1", quote_sha256="c" * 64, billing_basis=training.BILLING_BASIS)
    created = on("POST", "/admin/v1/training", order)
    assert created.status_code == 201
    pod = {"executor_id": "external-pod", "token_sha256": "d" * 64, "model_id": "m", "model_revision": "r",
           "expires_at": 4e12, "scope": "trainer", "task_id": created.json()["task_id"]}
    refused = on("POST", "/admin/v1/executors", pod)
    assert refused.status_code == 409 and refused.json()["detail"] == "training_requires_owned_runtime"
    assert on("GET", "/admin/v1/executors/external-pod").status_code == 404


def _order_entry(on, **params):
    from dataclasses import replace

    assert on("POST", "/admin/v1/training", _order()).status_code == 201
    entry = on.registry["entries"]["order-train-t1"]
    return replace(entry, params={**entry.params, **params})


def test_a_training_order_never_carries_the_per_env_pay_guard(on):
    from reliquary.validator.rl_async_service import ENV_PAY_K_PARAM, rl_async_settings

    entry = _order_entry(on, **{ENV_PAY_K_PARAM: 2.0})
    with pytest.raises(ValueError, match="auction"):
        rl_async_settings(entry, entry.params["cap"], environ={})


@pytest.mark.parametrize("where", ["param", "env"])
def test_a_training_order_refuses_a_pay_carry(on, where):
    from reliquary.validator.rl_async_service import CARRY_ENV, CARRY_PARAM, rl_async_settings

    entry = _order_entry(on, **({CARRY_PARAM: 2} if where == "param" else {}))
    environ = {CARRY_ENV: "2"} if where == "env" else {}
    with pytest.raises(ValueError, match="carry"):
        rl_async_settings(entry, entry.params["cap"], environ=environ)
    plain = on.registry["entries"]["order-train-t1"]
    assert rl_async_settings(plain, plain.params["cap"], environ={}).pay_carry_periods == 0


def test_a_pod_orders_model_is_served_from_the_private_bucket(on, monkeypatch):
    from reliquary.rl_orders import checkpoint_delivery as delivery
    from reliquary.rl_orders import pod_delivery

    class Held:
        manifest = None

        def load_manifest(self, task_id):
            assert task_id == "order-train-t1"
            return self.manifest

        def load_none(self, task_id):
            return None

        def open_range(self, task_id, artifact_id, header):
            if header == "bytes=9-1":
                raise delivery.CheckpointRangeError("bad")
            if self.manifest is None:
                raise FileNotFoundError("none")
            return delivery.ArtifactRead(b"abc", {"content_type": "application/octet-stream"}, 1, 3, 10, True, "d" * 64)

    held = Held()
    monkeypatch.setattr(pod_delivery.PodCheckpointStore, "from_env", classmethod(lambda cls, **kw: held))
    assert on("POST", "/admin/v1/training", _order()).status_code == 201
    route = "/admin/v1/training/order-train-t1/checkpoint"
    assert on.client.get(route).status_code == 401
    assert on("GET", route).status_code == 404                                 # not frozen yet
    assert on("GET", f"{route}/files/{'a' * 64}").status_code == 404
    held.manifest = {"schema": pod_delivery.SCHEMA, "task_id": "order-train-t1"}
    assert on("GET", route).json() == held.manifest
    file = on("GET", f"{route}/files/{'a' * 64}")
    assert file.status_code == 206 and file.content == b"abc"
    assert file.headers["Content-Range"] == "bytes 1-3/10"


def test_a_quote_bound_orders_model_stays_on_its_own_runtime(on, monkeypatch):
    from reliquary.rl_orders import pod_delivery

    def refused(cls, **kw):
        raise AssertionError("a quote-bound order never reads the pod store")

    monkeypatch.setattr(pod_delivery.PodCheckpointStore, "from_env", classmethod(refused))
    bound = dict(quote_id="quote-1", quote_sha256="c" * 64, billing_basis=training.BILLING_BASIS)
    assert on("POST", "/admin/v1/training", _order(**bound)).status_code == 201
    assert on("GET", "/admin/v1/training/order-train-t1/checkpoint").status_code == 503


def test_a_retired_order_takes_no_new_trainer_pod(on):
    assert on("POST", "/admin/v1/training", _order()).status_code == 201
    assert on("POST", "/admin/v1/training/order-train-t1/retire", {}).status_code == 200
    answer = on("POST", "/admin/v1/executors", {
        "executor_id": "pod-1", "token_sha256": "a" * 64, "model_id": "m", "model_revision": "r" * 40,
        "expires_at": 4_000_000_000, "scope": "trainer", "task_id": "order-train-t1"})
    assert answer.status_code == 409 and answer.json()["detail"] == "training_not_active"


def test_private_training_identity_is_frozen_and_available_to_the_authenticated_trainer(on):
    from reliquary.shared.private_training_wandb import private_wandb_run_id
    from reliquary.validator.rl_async_service import rl_async_settings

    binding = {"entity": "test-team", "project": "private-training",
               "run_id": private_wandb_run_id("owned-order", "order-train-t1")}
    request = _order(order_id="owned-order", wandb=binding)
    created = on("POST", "/admin/v1/training", request)
    assert created.status_code == 201, created.text
    assert created.json()["order"]["order_id"] == "owned-order"
    assert created.json()["order"]["wandb"] == binding
    entry = on.registry["entries"]["order-train-t1"]
    settings = rl_async_settings(entry, entry.params["cap"], environ={})
    assert settings.order_id == "owned-order" and settings.wandb == binding
    assert on("POST", "/admin/v1/training", request).status_code == 200
    changed = {**binding, "project": "different-private-project"}
    assert on("POST", "/admin/v1/training", {**request, "wandb": changed}).status_code == 409
    assert entry.params["training_order"]["wandb"] == binding


@pytest.mark.parametrize("extra", [
    {"order_id": "owned-order"},
    {"wandb": {"entity": "test-team", "project": "private-training", "run_id": "wrong"}},
    {"order_id": "owned-order", "wandb": {"entity": "test-team", "project": "private-training", "run_id": "wrong"}},
    {"order_id": "owned-order", "wandb": {"entity": "test-team", "project": "private-training",
                                         "run_id": "wrong", "api_key": "not-a-real-key"}},
])
def test_private_telemetry_must_name_one_exact_order_and_task_before_creation(on, extra):
    answer = on("POST", "/admin/v1/training", _order(**extra))
    assert answer.status_code == 422, answer.text
    assert "order-train-t1" not in on.registry["entries"]


def test_legacy_order_digest_does_not_change_when_optional_telemetry_fields_are_absent():
    from reliquary.protocol.release_contract import canonical_sha256

    request = training.CreateTraining(**_order())
    legacy = request.model_dump(mode="json", exclude={"order_id", "wandb", "quote_id", "quote_sha256", "payout_rail",
                                                      "billing_basis", "account"})
    for env in legacy["environments"]:
        for key in ("max_new_tokens", "thinking", "max_turns"):
            if env[key] is None:
                env.pop(key)
    assert training.order_digest(request) == canonical_sha256(legacy)


def test_training_profiles_and_outputs_share_hmac_and_registry_scope(on, monkeypatch):
    profiles = on("GET", "/admin/v1/training/profiles")
    assert profiles.status_code == 200
    assert profiles.json()["capabilities"]["private_training_wandb"] == "reliquary/private-training-wandb/v1"
    assert profiles.json()["training_task_prefix"] == "order-train-"
    profile = next(p for p in profiles.json()["profiles"] if p["id"] == PROFILE)
    assert profile["model"] and len(profile["revision"]) == 40
    assert "reliquary_dapo_math_v1" in profile["environments"]
    assert on.client.get("/admin/v1/training/profiles").status_code == 401
    assert on("POST", "/admin/v1/training", _order()).status_code == 201
    calls = []

    class Store:
        def outputs(self, task):
            calls.append(task)
            return {"schema": "reliquary/training-outputs/v1", "task_id": task}

        def download(self, task, version, filename, **kwargs):
            calls.append((task, version, filename))
            if filename != "config.json":
                raise KeyError(filename)
            return {"task_id": task, "checkpoint": version, "filename": filename, "expires_at": 999}

    monkeypatch.setattr("reliquary.shared.training_outputs.TrainingOutputsStore", Store)
    assert on("GET", "/admin/v1/training/order-train-missing/outputs").status_code == 404
    assert on("GET", "/admin/v1/training/foreign-task/outputs").status_code == 409
    assert calls == []
    assert on("GET", "/admin/v1/training/order-train-t1/outputs").json()["task_id"] == "order-train-t1"
    path = "/admin/v1/training/order-train-t1/checkpoints/5/files/"
    assert on("GET", path + "config.json").status_code == 200
    assert on("GET", path + "absent.json").status_code == 404
    assert on.client.get(path + "config.json").status_code == 401


NATIVE = "customer:reliquary/reliquary-dapo-math-v1@" + "a" * 64


def _native(name):
    if name == NATIVE:
        return "reliquary_dapo_math_v1"
    if name.startswith("customer:reliquary/"):
        raise ValueError("native_version_not_for: rl")
    return None


def _native_order(**over):
    return _order(environments=[{"name": NATIVE, "share_bps": 6000},
                                {"name": "envscaler_tools_v2", "share_bps": 4000}], **over)


def test_a_native_version_is_the_order_under_its_catalog_name():
    old, native = training.CreateTraining(**_order()), training.CreateTraining(**_native_order())
    assert training.native_names(native, _native) == old and training.native_names(old, _native) is old
    assert training.native_names(native, None) is native
    assert training.order_digest(training.native_names(native, _native)) == training.order_digest(old)
    with pytest.raises(ValueError, match="native_version_not_for"):
        training.native_names(training.CreateTraining(**_order(environments=[
            {"name": "customer:reliquary/math-eval@" + "b" * 64, "share_bps": 10000}])), _native)
    with pytest.raises(ValueError, match="named twice"):
        training.native_names(training.CreateTraining(**_order(environments=[
            {"name": NATIVE, "share_bps": 5000}, {"name": "reliquary_dapo_math_v1", "share_bps": 5000}])), _native)


def test_the_admin_declares_a_native_order_as_the_same_task(monkeypatch, request, rates):  # noqa: F811
    from types import SimpleNamespace

    from reliquary.customer_env import hub

    fake = SimpleNamespace(from_environment=lambda: None, order_resolver=lambda envs: None,
                           add_routes=lambda *a, **k: None, native_resolver=lambda envs: _native)
    monkeypatch.setattr(hub, "hub", lambda: fake)
    monkeypatch.setenv(training.TRAINING_ORDERS_ENV, "on")
    client = request.getfixturevalue("admin")
    assert client("POST", "/admin/v1/training", _order()).status_code == 201
    entry = client.registry["entries"]["order-train-t1"]
    replay = client("POST", "/admin/v1/training", _native_order())
    assert replay.status_code == 200 and replay.json()["created"] is False
    assert client.registry["entries"]["order-train-t1"] is entry
    refused = client("POST", "/admin/v1/training", _order(training_id="t2", environments=[
        {"name": "customer:reliquary/math-eval@" + "b" * 64, "share_bps": 10000}]))
    assert refused.status_code == 422 and "native_version_not_for" in refused.text


def test_a_tinker_delivery_answers_410_once_expired(on, monkeypatch):
    from reliquary.rl_orders import checkpoint_delivery as delivery
    from reliquary.rl_orders import pod_delivery

    class Held:
        manifest = {"schema": pod_delivery.SCHEMA_V2, "task_id": "order-train-t1", "expires_at": 1e12}

        def load_manifest(self, task_id):
            return self.manifest

        def open_range(self, task_id, artifact_id, header):
            return delivery.ArtifactRead(b"abc", {"content_type": "application/octet-stream"}, 0, 2, 3, False, "d" * 64)

    held = Held()
    monkeypatch.setattr(pod_delivery.PodCheckpointStore, "from_env", classmethod(lambda cls, **kw: held))
    assert on("POST", "/admin/v1/training", _order()).status_code == 201
    route = "/admin/v1/training/order-train-t1/checkpoint"
    assert on("GET", route).status_code == 200
    assert on("GET", f"{route}/files/{'a' * 64}").status_code == 200
    held.manifest = {**held.manifest, "expires_at": 1.0}
    for path in (route, f"{route}/files/{'a' * 64}"):
        answer = on("GET", path)
        assert answer.status_code == 410 and answer.json()["detail"] == "training_checkpoint_expired"


def test_a_pod_order_that_saved_nothing_says_so(on, monkeypatch):
    from reliquary.rl_orders import pod_delivery

    class Held:
        none = None

        def load_manifest(self, task_id):
            return None

        def load_none(self, task_id):
            return self.none

    held = Held()
    monkeypatch.setattr(pod_delivery.PodCheckpointStore, "from_env", classmethod(lambda cls, **kw: held))
    assert on("POST", "/admin/v1/training", _order()).status_code == 201
    route = "/admin/v1/training/order-train-t1/checkpoint"
    assert on("GET", route).json()["detail"] == "training_checkpoint_unknown"
    held.none = {"schema": pod_delivery.NONE_SCHEMA, "task_id": "order-train-t1", "decided_at": 1.0,
                 "expires_at": 1e12}
    none = on("GET", route)
    assert none.status_code == 404 and none.json()["detail"] == "training_checkpoint_none"
    held.none = {**held.none, "expires_at": 2.0}
    gone = on("GET", route)
    assert gone.status_code == 410 and gone.json()["detail"] == "training_checkpoint_expired"


# An env server version ordered through the route: its frozen tasks are read from the subnet bucket, awaited.
def _openenv_tasks(prompt="Reach 10."):
    import json as _json

    line = {"format": "openenv", "key": "t0", "index": 0, "image": "r/img@sha256:" + "a" * 64,
            "messages": [{"role": "user", "content": prompt}]}
    return _json.dumps(line, sort_keys=True).encode() + b"\n"


def _openenv_route(monkeypatch, request, body=b"", *, put=True):
    import hashlib
    from types import SimpleNamespace

    from reliquary.customer_env import env_id, hub
    from reliquary.customer_env.registry import subnet_key

    version = str(env_id("acct", "gridworld", hashlib.sha256(body).hexdigest()))

    def resolver(envs):
        def resolve(name, account):
            return {"env_id": name, "kind": "agentic", "format": "openenv", "status": "qualified", "uses": ["rl"]}
        return resolve

    fake = SimpleNamespace(from_environment=lambda: None, order_resolver=resolver, add_routes=lambda *a, **k: None,
                           gateway_env_package=lambda: "reliquary-sandbox-gateway==0.1.0+g0123456789abcdef")
    monkeypatch.setattr(hub, "hub", lambda: fake)
    monkeypatch.setenv(training.TRAINING_ORDERS_ENV, "on")
    monkeypatch.delenv(training.RL_ORDER_TRAINER_BACKEND_ENV, raising=False)
    monkeypatch.setenv("RELIQUARY_NATIVE_HARNESS", "1")
    client = request.getfixturevalue("admin")
    if put:
        from reliquary.customer_env import parse_env_id

        client.bucket.objects[subnet_key(parse_env_id(version), "tasks.jsonl")] = (body, '"t"')
    order = _order(account="acct", environments=[
        {"name": version, "share_bps": 10000, "max_new_tokens": 4096, "max_turns": 16}])
    return client, order, version


@needs_sandbox
def test_an_openenv_rl_order_reads_its_tasks_from_the_bucket_through_the_route(monkeypatch, request, rates):  # noqa: F811
    from reliquary_harness.native import NATIVE_V1

    from reliquary.customer_env.rl_episodes import version_alias

    client, order, version = _openenv_route(monkeypatch, request, _openenv_tasks())
    created = client("POST", "/admin/v1/training", order)
    assert created.status_code == 201, created.text
    episode = client.registry["entries"]["order-train-t1"].params["rl_episode_envs"][version_alias(version)]["episode"]
    assert episode["tools"] == ["functions"]
    assert episode["harness"]["digest"] == NATIVE_V1.digest_for("qwen35")


@needs_sandbox
def test_an_image_env_rl_order_is_refused_by_the_route_before_it_is_declared(monkeypatch, request, rates):  # noqa: F811
    client, order, _ = _openenv_route(monkeypatch, request, _openenv_tasks("see data:image/png;base64,AAAA"))
    refused = client("POST", "/admin/v1/training", order)
    assert refused.status_code == 422 and "image_rl_needs_miles_vision" in refused.text
    assert "order-train-t1" not in client.registry["entries"]


def test_an_rl_order_whose_tasks_are_missing_is_refused(monkeypatch, request, rates):  # noqa: F811
    client, order, _ = _openenv_route(monkeypatch, request, _openenv_tasks(), put=False)
    refused = client("POST", "/admin/v1/training", order)
    assert refused.status_code == 422 and "customer_env_tasks_unavailable" in refused.text
    assert "order-train-t1" not in client.registry["entries"]


def test_an_rl_order_whose_tasks_cannot_be_read_is_refused(monkeypatch, request, rates):  # noqa: F811
    client, order, _ = _openenv_route(monkeypatch, request, _openenv_tasks())

    async def broken(**kw):
        raise ConnectionError("bucket unreachable")

    monkeypatch.setattr(client.bucket, "get_object", broken)
    refused = client("POST", "/admin/v1/training", order)
    assert refused.status_code == 422 and "customer_env_tasks_unavailable" in refused.text
    assert "order-train-t1" not in client.registry["entries"]


def test_an_rl_order_whose_tasks_are_malformed_is_refused(monkeypatch, request, rates):  # noqa: F811
    client, order, _ = _openenv_route(monkeypatch, request, b'{"format": "openenv", "key": "t0"}\nnot json\n')
    refused = client("POST", "/admin/v1/training", order)
    assert refused.status_code == 422 and "customer_env_tasks_unreadable" in refused.text
    assert "order-train-t1" not in client.registry["entries"]


def test_an_rl_order_whose_tasks_are_oversized_is_refused_without_reading_them_whole(monkeypatch, request,
                                                                                     rates):  # noqa: F811
    body = _openenv_tasks()
    client, order, _ = _openenv_route(monkeypatch, request, body)
    monkeypatch.setattr(training, "MAX_VERSION_TASKS_BYTES", len(body) - 1)
    ranges = []
    get_object = client.bucket.get_object

    async def ranged(**kw):
        ranges.append(kw.get("Range"))
        return await get_object(**kw)

    monkeypatch.setattr(client.bucket, "get_object", ranged)
    refused = client("POST", "/admin/v1/training", order)
    assert refused.status_code == 422 and "customer_env_tasks_too_large" in refused.text
    assert ranges == [f"bytes=0-{len(body) - 1}"]
    assert "order-train-t1" not in client.registry["entries"]


def test_a_slow_bucket_is_a_refusal_not_a_hang(monkeypatch):
    import asyncio

    from reliquary.customer_env import env_id

    class Slow:
        async def get_bytes_capped(self, key, max_bytes):
            await asyncio.sleep(60)

    monkeypatch.setattr(training, "VERSION_TASKS_TIMEOUT_S", 0.05)
    with pytest.raises(ValueError, match="customer_env_tasks_unavailable"):
        asyncio.run(training.read_version_source(str(env_id("acct", "g", "a" * 64)), Slow()))


def test_without_its_tasks_read_an_openenv_entry_is_refused(monkeypatch):
    from reliquary.customer_env import env_id

    monkeypatch.setenv("RELIQUARY_NATIVE_HARNESS", "1")
    version = str(env_id("acct", "g", "a" * 64))
    order = training.CreateTraining(**_order(account="acct", environments=[
        {"name": version, "share_bps": 10000, "max_new_tokens": 4096, "max_turns": 16}]))
    from tests.unit.test_customer_env_training import agentic, prices

    with pytest.raises(ValueError, match="customer_env_tasks_unavailable"):
        training.training_entry(order, task_prefix="order-", created_at=1000, price_params=prices(),
                                customer_env=agentic("openenv"), customer_identity=lambda: "x==1+g0123456789abcdef")


@needs_sandbox
def test_the_env_spec_check_runs_off_the_event_loop_once(monkeypatch):
    """The tasks' env spec build (every line) runs in the read's worker thread, never on the admin's event loop;
    the entry reuses its answer."""
    import asyncio
    import hashlib
    import threading

    import reliquary_sandbox.env_spec_build as build

    from reliquary.customer_env import env_id
    from tests.unit.test_customer_env_training import agentic, prices

    monkeypatch.setenv("RELIQUARY_NATIVE_HARNESS", "1")
    body = b"".join(_openenv_tasks(f"Reach {n}.") for n in range(3))
    version = str(env_id("acct", "gridworld", hashlib.sha256(body).hexdigest()))
    calls, real = [], build.build_env_spec_explained

    def spy(declared, **kw):
        calls.append(threading.current_thread() is threading.main_thread())
        return real(declared, **kw)

    monkeypatch.setattr(build, "build_env_spec_explained", spy)

    class Store:
        async def get_bytes(self, key):
            return body

    source = asyncio.run(training.read_version_source(version, Store()))
    assert calls == [False, False, False]
    order = training.CreateTraining(**_order(account="acct", environments=[
        {"name": version, "share_bps": 10000, "max_new_tokens": 4096, "max_turns": 16}]))
    entry = training.training_entry(order, task_prefix="order-", created_at=1000, price_params=prices(),
                                    customer_env=agentic("openenv"), customer_identity=lambda: "x==1+g0123456789abcdef",
                                    customer_source=lambda name: source, trainer_backend="fsdp2")
    assert calls == [False, False, False]
    (block,) = entry.params["rl_episode_envs"].values()
    assert block["episode"]["tools"] == ["functions"]
