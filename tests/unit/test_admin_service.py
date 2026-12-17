"""R4: `reliquary admin serve` — signed routes over the registry, the job
store, the executor registry and the platform bucket."""

from __future__ import annotations

import dataclasses

import asyncio
import hashlib
import json
import logging
import secrets
import time

import pytest
from fastapi.testclient import TestClient

from reliquary.admin.auth import NONCE_HEADER, SIGNATURE_HEADER, TIMESTAMP_HEADER, sign_request
from reliquary.admin.service import create_admin_app
from reliquary.infrastructure import corpus_executor_store as executors
from reliquary.infrastructure import corpus_job_store as job_store
from tests.unit.test_corpus_job_store import _FakeMultiObjectR2
from tests.unit.test_jobs_cli import _rl_entry, registry, stub_source_rows  # noqa: F401

SECRET = b"admin-secret"
MODEL = "Qwen/Qwen3.8-27B"
MODELS = {MODEL: {"revision": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
                  "architecture": "Qwen3_5ForConditionalGeneration",
                  "checkpoint_sha256": "a" * 64, "eos_token_id": 151645}}
SOURCE = "openmathinstruct"


class _Records:
    def __init__(self):
        self.subs, self.verdicts, self.settlement = {}, {}, {}

    async def read_job(self, job_id):
        return await job_store.read_job(job_id)

    async def read_ledgers(self, job_id):
        return await job_store.read_ledgers(job_id)

    async def list_submission_ids(self, job_id):
        return sorted(self.subs)

    async def list_verdict_ids(self, job_id):
        return sorted(self.verdicts)

    async def read_verdict(self, job_id, sid):
        return self.verdicts.get(sid)

    async def read_submission(self, job_id, sid):
        return self.subs.get(sid)

    async def read_settlement(self, job_id):
        return dict(self.settlement), None


@pytest.fixture
def bucket(monkeypatch):
    fake = _FakeMultiObjectR2()
    monkeypatch.setattr(job_store, "get_s3_client", lambda **kw: fake)
    monkeypatch.setattr(executors, "get_s3_client", lambda **kw: fake)
    return fake


@pytest.fixture
def admin(bucket, registry, monkeypatch, tmp_path):  # noqa: F811
    from reliquary.corpus.delivery import LocalDirectorySink
    from reliquary.infrastructure import task_registry_store

    monkeypatch.setattr(task_registry_store, "get_s3_client", lambda **kw: bucket)

    async def read_registry(*, strict=True, **kw):
        admissions, _ = await task_registry_store._read_admissions(**kw)
        return task_registry_store._overlay_admissions(registry["entries"], admissions), registry["etag"]

    monkeypatch.setattr(task_registry_store, "read_registry", read_registry)

    stub_source_rows(monkeypatch, SOURCE, 100_000)
    registry["entries"] = {"default": _rl_entry("default", 0.5)}
    records = _Records()
    app = create_admin_app(secret=SECRET, pool_max=0.3, models=MODELS, records=records,
                           task_prefix="math-",
                           deliveries=LocalDirectorySink(tmp_path / "platform"),
                           current_round=lambda: 777, work_dir=tmp_path / "work")
    client = TestClient(app)
    # One event loop for every request, as uvicorn has: an export outlives its request.
    client.__enter__()

    def call(method, path, body=None, *, timestamp=None, secret=SECRET, raw=None, nonce=None):
        data = raw if raw is not None else (b"" if body is None else json.dumps(body).encode())
        stamp = str(int(timestamp if timestamp is not None else time.time()))
        nonce = nonce or secrets.token_hex(16)
        headers = {TIMESTAMP_HEADER: stamp, NONCE_HEADER: nonce,
                   SIGNATURE_HEADER: sign_request(secret, stamp, nonce, method, path, data),
                   "content-type": "application/json"}
        return client.request(method, path, content=data, headers=headers)

    call.client, call.records, call.registry, call.bucket = client, records, registry, bucket
    call.platform = tmp_path / "platform"
    yield call
    client.__exit__(None, None, None)


def _job(job_id="math-a", cap=0.1, **kw):
    return {"job_id": job_id, "model": MODEL, "env": SOURCE, "prompt_start": 0,
            "prompt_count": 1000, "samples_per_prompt": 4, "cap": cap, **kw}


# --------------------------------------------------------------------------
# Signing
# --------------------------------------------------------------------------


def test_an_unsigned_request_is_refused(admin):
    assert admin.client.get("/admin/v1/executors/pod-1").status_code == 401


def test_signed_pause_resume_is_reversible_and_retirement_cannot_resume(admin):
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    before = admin("GET", "/admin/v1/tasks/math-a").json()["task"]
    path = "/admin/v1/tasks/math-a/admission"
    assert admin.client.post(path, json={"admission": "paused"}).status_code == 401
    assert admin("GET", "/admin/v1/task-catalog").json()["admission_controls_supported"] is True
    for admission in ("paused", "paused", "open"):
        response = admin("POST", path, {"admission": admission})
        assert response.status_code == 200
        assert response.json() == {"task_id": "math-a", "status": "active", "admission": admission}
        after = admin("GET", "/admin/v1/tasks/math-a").json()["task"]
        assert after["admission"] == admission
        assert after["profile_sha256"] == before["profile_sha256"]
        assert {k: v for k, v in after.items() if k != "admission"} == {
            k: v for k, v in before.items() if k != "admission"}
    assert admin("POST", path, {"admission": "open", "cap": 0}).status_code == 422
    assert admin("POST", "/admin/v1/tasks/math-a/retire", {}).status_code == 200
    assert admin("POST", path, {"admission": "open"}).status_code == 409


def test_a_replayed_request_is_refused(admin):
    path = "/admin/v1/executors/pod-1"
    assert admin("GET", path, nonce="ab" * 16).status_code == 404
    replay = admin("GET", path, nonce="ab" * 16)
    assert replay.status_code == 401 and replay.json()["detail"] == "replayed"


def test_two_identical_requests_in_one_second_both_pass_under_their_own_nonces(admin):
    stamp = time.time()
    for _ in range(2):
        assert admin("GET", "/admin/v1/executors/pod-1", timestamp=stamp).status_code == 404


def test_a_request_without_a_nonce_is_refused(admin):
    stamp = str(int(time.time()))
    path = "/admin/v1/executors/pod-1"
    headers = {TIMESTAMP_HEADER: stamp,
               SIGNATURE_HEADER: sign_request(SECRET, stamp, "", "GET", path, b"")}
    response = admin.client.get(path, headers=headers)
    assert response.status_code == 401 and response.json()["detail"] == "missing_signature"


def test_a_stale_timestamp_is_refused(admin):
    response = admin("GET", "/admin/v1/executors/pod-1", timestamp=time.time() - 301)
    assert response.status_code == 401 and response.json()["detail"] == "stale_timestamp"


def test_a_request_signed_with_another_secret_is_refused(admin):
    response = admin("GET", "/admin/v1/executors/pod-1", secret=b"other")
    assert response.status_code == 401 and response.json()["detail"] == "bad_signature"


# --------------------------------------------------------------------------
# Jobs and caps
# --------------------------------------------------------------------------


def test_create_job_writes_the_manifest_and_the_task_entry(admin):
    response = admin("POST", "/admin/v1/jobs", _job(thinking=True))
    assert response.status_code == 201, response.text
    assert response.json() == {"job_id": "math-a", "task_id": "math-a", "created": True,
                               "status": "active", "cap": 0.1}
    entry = admin.registry["entries"]["math-a"]
    assert entry.mechanism == "corpus-generation" and entry.job_id == "math-a"
    assert entry.contract["model_id"] == MODEL
    manifest = json.loads(admin.bucket.objects["reliquary/corpus/jobs/math-a.json"][0])
    assert manifest["renderer_id"] == "chat-template-thinking-v1"
    assert manifest["slots_per_prompt"] == 4 and manifest["checkpoint_repo"] == MODEL


def test_create_job_is_idempotent_on_the_job_id(admin):
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    again = admin("POST", "/admin/v1/jobs", _job())
    assert again.status_code == 200 and again.json()["created"] is False
    other = admin("POST", "/admin/v1/jobs", _job(prompt_count=500))
    assert other.status_code == 409


def test_signed_catalog_and_scoped_task_contracts(admin):
    from reliquary.protocol.release_contract import canonical_sha256

    assert admin.client.get("/admin/v1/task-catalog").status_code == 401
    catalog = admin("GET", "/admin/v1/task-catalog").json()
    assert catalog["schema"] == "subnet-task-catalog/v1"
    assert catalog["zero_cap_supported"] is True
    assert catalog["models"][0] == {"model": MODEL, **MODELS[MODEL]}
    source = next(e for e in catalog["environments"] if e["environment"] == SOURCE)
    assert source["contract_sha256"] == canonical_sha256(source["contract"])
    assert source["legacy_generation_supported"] is True
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    tasks = admin("GET", "/admin/v1/tasks").json()["tasks"]
    assert [e["task_id"] for e in tasks] == ["math-a"]
    task = admin("GET", "/admin/v1/tasks/math-a").json()["task"]
    assert task["profile_sha256"] == canonical_sha256(task["contract"])
    assert admin("GET", "/admin/v1/tasks/default").status_code == 409


def test_task_catalog_keeps_descriptor_but_withholds_an_absent_external_package(admin, monkeypatch):
    import importlib.metadata
    from reliquary.protocol.environment_catalog import environment_body_contract
    from reliquary.protocol.release_contract import canonical_sha256

    environment = "reliquary_science_v1"
    distribution = importlib.metadata.distribution

    def installed(name):
        if name == "reliquary-science":
            raise importlib.metadata.PackageNotFoundError(name)
        return distribution(name)

    monkeypatch.setattr(importlib.metadata, "distribution", installed)
    before = dict(admin.bucket.objects)
    reply = admin("GET", "/admin/v1/task-catalog")
    assert reply.status_code == 200, reply.text
    sources = {row["environment"]: row for row in reply.json()["environments"]}
    source = sources[environment]
    assert source["legacy_generation_supported"] is False
    assert source["qualified_generation_supported"] is False
    assert source["contract"] == environment_body_contract(environment)
    assert source["contract_sha256"] == canonical_sha256(source["contract"])
    assert sources[SOURCE]["legacy_generation_supported"] is True
    assert admin.bucket.objects == before


@pytest.mark.parametrize("error", [None, ValueError("artifact digest mismatch"), PermissionError(),
                                   TypeError("artifact distribution must be an object")])
def test_task_catalog_support_depends_on_verified_external_artifact(admin, monkeypatch, error):
    from reliquary.environment.agentic import external
    from reliquary.environment.registry import ENVIRONMENT_SPECS

    environment = "reliquary_logic_v2"
    checked = []

    def verify(spec):
        checked.append(spec)
        if spec.name == environment and error is not None:
            raise error
        return {}

    monkeypatch.setattr(external, "verify_external_artifact", verify)
    reply = admin("GET", "/admin/v1/task-catalog")
    assert reply.status_code == 200, reply.text
    sources = {row["environment"]: row for row in reply.json()["environments"]}
    assert ENVIRONMENT_SPECS[environment] in checked
    assert all(spec.interaction_mode == "single_turn" for spec in checked)
    assert sources[environment]["legacy_generation_supported"] is (error is None)
    assert sources[environment]["qualified_generation_supported"] is (error is None)
    assert sources[SOURCE]["legacy_generation_supported"] is True
    error = ValueError("artifact digest mismatch") if error is None else None
    reply = admin("GET", "/admin/v1/task-catalog")
    assert reply.status_code == 200, reply.text
    source = next(row for row in reply.json()["environments"] if row["environment"] == environment)
    assert source["legacy_generation_supported"] is (error is None)
    assert source["qualified_generation_supported"] is (error is None)


def test_reviewed_zero_cap_manifest_is_read_only_then_created_and_replayed(admin):
    from reliquary.protocol.release_contract import canonical_sha256

    body = _job(cap=0.0, prompt_count=2, samples_per_prompt=1, max_new_tokens=128)
    before = dict(admin.bucket.objects)
    review = admin("POST", "/admin/v1/jobs/validate", body)
    assert review.status_code == 200, review.text
    contract = review.json()
    assert admin.bucket.objects == before
    assert list(admin.registry["entries"]) == ["default"]
    assert contract["manifest_sha256"] == canonical_sha256(contract["manifest"])
    assert contract["profile_sha256"] == canonical_sha256(contract["task"]["contract"])
    pinned = {**body, "manifest_sha256": contract["manifest_sha256"],
              "profile_sha256": contract["profile_sha256"]}
    assert admin("POST", "/admin/v1/jobs", pinned).status_code == 201
    assert admin("POST", "/admin/v1/jobs", pinned).status_code == 200
    entry = admin.registry["entries"]["math-a"]
    assert entry.params["cap"] == entry.params["floor"] == 0.0
    assert entry.params["min_incentive_share"] == 0.0
    status = admin("GET", "/admin/v1/jobs/math-a/status").json()
    assert status["manifest"] == contract["manifest"]
    assert status["manifest_sha256"] == contract["manifest_sha256"]
    assert status["profile_sha256"] == contract["profile_sha256"]


def test_operator_generation_review_create_and_replay_keep_pinned_scoped_contract(admin):
    from reliquary.protocol.release_contract import canonical_sha256

    job_id = "math-gen-ops-01234567-89ab-4cde-8fab-0123456789ab"
    body = _job(job_id, task_id=job_id, cap=0.0, prompt_count=2,
                samples_per_prompt=1, max_new_tokens=32)
    before = dict(admin.bucket.objects)
    for path in ("/admin/v1/jobs/validate", "/admin/v1/jobs"):
        assert admin.client.post(path, json=body).status_code == 401
    review = admin("POST", "/admin/v1/jobs/validate", body)
    assert review.status_code == 200, review.text
    contract = review.json()
    assert admin.bucket.objects == before
    assert list(admin.registry["entries"]) == ["default"]
    assert contract["manifest"]["submit"] == "scoped"
    assert contract["manifest"]["checkpoint_repo"] == MODEL
    assert contract["manifest"]["checkpoint_revision"] == MODELS[MODEL]["revision"]
    assert contract["manifest"]["checkpoint_sha256"] == MODELS[MODEL]["checkpoint_sha256"]
    assert contract["manifest_sha256"] == canonical_sha256(contract["manifest"])
    pinned = {**body, "manifest_sha256": contract["manifest_sha256"],
              "profile_sha256": contract["profile_sha256"]}
    assert admin("POST", "/admin/v1/jobs", pinned).status_code == 201
    assert admin("POST", "/admin/v1/jobs", pinned).status_code == 200
    stored = asyncio.run(job_store.read_job(job_id))[0]
    assert stored.to_contract() == contract["manifest"]
    assert stored.submit == "scoped"
    assert admin.registry["entries"][job_id].params["cap"] == 0.0
    # Operator work never writes a commercial order or qualification record.
    assert not any("eval" in key for key in admin.bucket.objects)


@pytest.mark.parametrize("path", ["/admin/v1/jobs/validate", "/admin/v1/jobs"])
@pytest.mark.parametrize("change", [
    {"task_id": None},
    {"task_id": "math-gen-other"},
    {"task_id": "math-gen-ops-01234567-89ab-4cde-8fab-0123456789ac"},
    {"job_id": "math-gen-other"},
    {"job_id": "math-gen-ops-fresh", "task_id": "math-gen-ops-fresh"},
    {"job_id": "math-gen-ops-01234567-89ab-1cde-8fab-0123456789ab",
     "task_id": "math-gen-ops-01234567-89ab-1cde-8fab-0123456789ab"},
    {"model": "org/Unknown"},
    {"sampling": {"temperature": 1.0}},
    {"qualification_id": "math-q1"},
    {"cap": None},
])
def test_operator_generation_refuses_other_ids_or_unpinned_fields_before_write(admin, path, change):
    job_id = "math-gen-ops-01234567-89ab-4cde-8fab-0123456789ab"
    body = _job(job_id, task_id=job_id, cap=0.0, prompt_count=2,
                samples_per_prompt=1, max_new_tokens=32)
    before = dict(admin.bucket.objects)
    response = admin("POST", path, {**body, **change})
    assert response.status_code == 422, response.text
    assert admin.bucket.objects == before
    assert list(admin.registry["entries"]) == ["default"]


def test_review_hash_changes_are_refused_before_a_write(admin):
    body = _job(manifest_sha256="0" * 64)
    before = dict(admin.bucket.objects)
    response = admin("POST", "/admin/v1/jobs", body)
    assert response.status_code == 409
    assert response.json()["detail"] == "reviewed_contract_changed"
    assert admin.bucket.objects == before
    assert list(admin.registry["entries"]) == ["default"]


def test_zero_cap_review_and_create_do_not_scan_inherited_retired_jobs(admin, monkeypatch):
    from reliquary.corpus.delivery import LocalDirectorySink
    from reliquary.validator import corpus_job_status

    assert admin("POST", "/admin/v1/jobs", _job("math-old", cap=0.2)).status_code == 201
    assert admin("POST", "/admin/v1/tasks/math-old/retire", {}).status_code == 200
    before = dict(admin.registry["entries"])

    async def forbidden_read(*args, **kwargs):
        raise AssertionError("zero-cap operations must not read historical job counts")

    monkeypatch.setattr(corpus_job_status, "stored_job_counts", forbidden_read)
    app = create_admin_app(secret=SECRET, pool_max=0.0, models=MODELS, records=admin.records,
                           task_prefix="math-", deliveries=LocalDirectorySink(admin.platform))
    body = _job("math-zero", cap=0.0, prompt_count=2, samples_per_prompt=1, max_new_tokens=128)
    with TestClient(app) as client:
        def signed(path, body):
            data = json.dumps(body).encode()
            stamp, nonce = str(int(time.time())), secrets.token_hex(16)
            return client.post(path, content=data, headers={
                TIMESTAMP_HEADER: stamp, NONCE_HEADER: nonce,
                SIGNATURE_HEADER: sign_request(SECRET, stamp, nonce, "POST", path, data),
                "content-type": "application/json"})

        review = signed("/admin/v1/jobs/validate", body)
        assert review.status_code == 200, review.text
        pins = review.json()
        created = signed("/admin/v1/jobs", {**body,
            "manifest_sha256": pins["manifest_sha256"], "profile_sha256": pins["profile_sha256"]})
        assert created.status_code == 201, created.text
        assert signed("/admin/v1/tasks/math-zero/cap", {"cap": 0.0}).status_code == 200
    assert admin.registry["entries"]["default"] == before["default"]
    assert admin.registry["entries"]["math-zero"].params["cap"] == 0.0
    assert admin.registry["entries"]["math-old"] == before["math-old"]


def test_a_paying_create_lists_only_retired_jobs_that_still_carry_a_cap(admin, monkeypatch):
    from reliquary.corpus.delivery import LocalDirectorySink
    from reliquary.validator import corpus_job_status

    for job_id in ("math-old", "math-held"):
        assert admin("POST", "/admin/v1/jobs", _job(job_id, cap=0.1)).status_code == 201
        assert admin("POST", "/admin/v1/tasks/" + job_id + "/retire", {}).status_code == 200
    # Retired, then its cap set to 0 (as operators close a task's pay); math-held keeps its cap.
    old = admin.registry["entries"]["math-old"]
    admin.registry["entries"]["math-old"] = dataclasses.replace(
        old, params={**old.params, "cap": 0.0, **({"floor": 0.0} if "floor" in old.params else {})})
    listed = []

    async def counts(records, job_id):
        listed.append(job_id)
        return {"drained": True}

    monkeypatch.setattr(corpus_job_status, "stored_job_counts", counts)
    app = create_admin_app(secret=SECRET, pool_max=0.5, models=MODELS, records=admin.records,
                           task_prefix="math-", deliveries=LocalDirectorySink(admin.platform))
    with TestClient(app) as client:
        data = json.dumps(_job("math-new", cap=0.2)).encode()
        stamp, nonce = str(int(time.time())), secrets.token_hex(16)
        created = client.post("/admin/v1/jobs", content=data, headers={
            TIMESTAMP_HEADER: stamp, NONCE_HEADER: nonce,
            SIGNATURE_HEADER: sign_request(SECRET, stamp, nonce, "POST", "/admin/v1/jobs", data),
            "content-type": "application/json"})
    assert created.status_code == 201, created.text
    # Only the retired job still holding a cap can count against the pool.
    assert listed == ["math-held"]


def test_a_drained_retired_order_releases_its_cap_and_a_new_one_fits(admin, monkeypatch):
    """The registry counts retired caps toward the pool: finished orders filled it (2026-11-05, 1.0 of retired
    caps refused every new order). Once a retired job has drained (every period settled) its cap goes to 0, its
    earned tail kept as tail_cap; a job still settling keeps its cap."""
    from reliquary.corpus.delivery import LocalDirectorySink
    from reliquary.validator import corpus_job_status

    for job_id in ("math-done", "math-settling"):
        assert admin("POST", "/admin/v1/jobs", _job(job_id, cap=0.2)).status_code == 201
        assert admin("POST", "/admin/v1/tasks/" + job_id + "/retire", {}).status_code == 200
    assert admin.registry["entries"]["math-done"].params.get("settlement") == "period-ema-v1"

    async def counts(records, job_id):
        return {"drained": job_id == "math-done"}

    monkeypatch.setattr(corpus_job_status, "stored_job_counts", counts)
    app = create_admin_app(secret=SECRET, pool_max=0.5, models=MODELS, records=admin.records,
                           task_prefix="math-", deliveries=LocalDirectorySink(admin.platform))
    with TestClient(app) as client:
        data = json.dumps(_job("math-new", cap=0.2)).encode()
        stamp, nonce = str(int(time.time())), secrets.token_hex(16)
        created = client.post("/admin/v1/jobs", content=data, headers={
            TIMESTAMP_HEADER: stamp, NONCE_HEADER: nonce,
            SIGNATURE_HEADER: sign_request(SECRET, stamp, nonce, "POST", "/admin/v1/jobs", data),
            "content-type": "application/json"})
    assert created.status_code == 201, created.text
    done = admin.registry["entries"]["math-done"].params
    assert done["cap"] == 0.0 and done["floor"] == 0.0 and done["tail_cap"] == 0.2
    assert admin.registry["entries"]["math-settling"].params["cap"] == 0.2


def test_only_a_retired_period_task_cap_is_released():
    from reliquary.shared.task_registry import RegistryError, release_cap

    with pytest.raises(RegistryError):
        release_cap({}, "math-x")


def _period_rl(task_id, *, status="retired", cap=0.3, training=True, **params):
    from reliquary.shared.task_registry import SETTLEMENT_PERIOD_EMA

    entry = _rl_entry(task_id, cap)
    extra = {"settlement": SETTLEMENT_PERIOD_EMA, **({"training_order": {"training_id": "t"}} if training else {})}
    return dataclasses.replace(entry, status=status, retired_at=1 if status == "retired" else None,
                               params={**entry.params, **extra, **params})


def test_a_retired_training_order_cap_is_released_with_its_tail_kept():
    from reliquary.shared.task_registry import RL_START_POOL_PARAM, release_cap, validate_registry

    entries = {"default": _rl_entry("default", 0.5),
               "order-train-a": _period_rl("order-train-a", cap=0.3, floor=0.1, **{RL_START_POOL_PARAM: 0.2})}
    released = release_cap(entries, "order-train-a")
    params = released["order-train-a"].params
    assert params["cap"] == 0.0 and params["floor"] == 0.0 and params["tail_cap"] == 0.3
    assert RL_START_POOL_PARAM not in params
    validate_registry(released)
    assert released["default"] == entries["default"]
    # Already released: left as it is, its tail kept.
    assert release_cap(released, "order-train-a") == released


def test_a_task_still_paying_or_not_paid_by_period_keeps_its_cap():
    from reliquary.shared.task_registry import RegistryError, release_cap

    for entry in (_period_rl("order-train-a", status="active"),       # still working
                  _period_rl("order-train-a", training=False),         # not a training order
                  dataclasses.replace(_period_rl("order-train-a"),
                                      params={k: v for k, v in _period_rl("order-train-a").params.items()
                                              if k != "settlement"})):
        with pytest.raises(RegistryError):
            release_cap({"order-train-a": entry}, "order-train-a")


def test_reusing_a_job_id_cannot_silently_change_the_emission_cap(admin):
    assert admin("POST", "/admin/v1/jobs", _job(cap=0.0)).status_code == 201
    response = admin("POST", "/admin/v1/jobs", _job(cap=0.01))
    assert response.status_code == 409
    assert response.json()["detail"] == "task_exists_with_another_contract"
    assert admin.registry["entries"]["math-a"].params["cap"] == 0.0


def test_create_job_resumes_a_declaration_whose_registry_write_was_lost(admin):
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    del admin.registry["entries"]["math-a"]
    again = admin("POST", "/admin/v1/jobs", _job())
    assert again.status_code == 201 and "math-a" in admin.registry["entries"]


def test_an_unqualified_model_or_episode_env_is_refused(admin):
    assert admin("POST", "/admin/v1/jobs", _job(model="org/Unknown")).status_code == 422
    response = admin("POST", "/admin/v1/jobs", _job(env="reliquary_stateful_tools_v1"))
    assert response.status_code == 422


def test_the_corpus_pool_limit_holds_and_keeps_the_manifest(admin):
    assert admin("POST", "/admin/v1/jobs", _job("math-a", cap=0.2)).status_code == 201
    over = admin("POST", "/admin/v1/jobs", _job("math-b", cap=0.15))
    assert over.status_code == 409 and "admin pool" in over.json()["detail"]
    assert "math-b" not in admin.registry["entries"]
    # Never deleted: a racing call's task may name it; an orphan is harmless.
    assert "reliquary/corpus/jobs/math-b.json" in admin.bucket.objects
    status = admin("GET", "/admin/v1/jobs/math-b/status").json()
    assert len(status["manifest_sha256"]) == 64
    assert status["profile_sha256"] is None
    assert status["tasks"] == status["task_contracts"] == []


def test_the_sum_of_active_caps_stays_within_one(admin):
    admin.registry["entries"]["logic"] = _rl_entry("logic", 0.45)
    over = admin("POST", "/admin/v1/jobs", _job("math-a", cap=0.1))
    assert over.status_code == 409


def test_set_cap_honours_the_limits_and_lowering_always_passes(admin):
    assert admin("POST", "/admin/v1/jobs", _job("math-a", cap=0.2)).status_code == 201
    assert admin("POST", "/admin/v1/tasks/math-a/cap", {"cap": 0.35}).status_code == 409
    response = admin("POST", "/admin/v1/tasks/math-a/cap", {"cap": 0.25})
    assert response.status_code == 200
    assert admin.registry["entries"]["math-a"].params["cap"] == 0.25
    assert admin.registry["entries"]["math-a"].params["floor"] == 0.25


def test_retire_stamps_the_current_round_and_is_idempotent(admin):
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    response = admin("POST", "/admin/v1/tasks/math-a/retire", {})
    assert response.json() == {"task_id": "math-a", "status": "retired", "retired_at": 777}
    assert admin.registry["entries"]["math-a"].status == "retired"
    assert admin("POST", "/admin/v1/tasks/math-a/retire", {"retired_at": 9}).json()["retired_at"] == 777
    assert admin("POST", "/admin/v1/tasks/math-nope/retire", {}).status_code == 404


def test_job_status_proxies_the_stored_counts_and_the_manifest(admin):
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    admin.records.subs = {"s1": {}, "s2": {}}
    admin.records.verdicts = {"s1": {"passed": True}}
    admin.records.settlement = {"settled": ["s1"], "pending": None, "last_window": 4}
    status = admin("GET", "/admin/v1/jobs/math-a/status").json()
    assert (status["submissions"], status["verdicts"], status["unaudited"], status["settled"],
            status["drained"], status["last_window"]) == (2, 1, 1, 1, False, 4)
    assert status["manifest"]["job_id"] == "math-a"
    assert status["tasks"] == [{"task_id": "math-a", "status": "active", "cap": 0.1}]
    assert admin("GET", "/admin/v1/jobs/math-ghost/status").status_code == 404


# --------------------------------------------------------------------------
# Executors
# --------------------------------------------------------------------------


def _executor(**kw):
    return {"executor_id": "pod-1", "token_sha256": hashlib.sha256(b"tok").hexdigest(),
            "model_id": MODEL, "model_revision": "r1", "expires_at": time.time() + 3600, **kw}


def test_register_read_and_revoke_an_executor(admin):
    created = admin("POST", "/admin/v1/executors", _executor())
    assert created.status_code == 201 and "token_sha256" not in created.json()
    again = admin("POST", "/admin/v1/executors", _executor(expires_at=created.json()["expires_at"]))
    assert again.status_code == 200
    asyncio.run(executors.record_heartbeat("pod-1", at=1234.0))
    seen = admin("GET", "/admin/v1/executors/pod-1").json()
    assert seen["status"] == "active" and seen["last_heartbeat"] == 1234.0
    revoked = admin("DELETE", "/admin/v1/executors/pod-1")
    assert revoked.status_code == 200 and revoked.json()["status"] == "revoked"
    assert admin("DELETE", "/admin/v1/executors/ghost").status_code == 404
    assert admin("POST", "/admin/v1/executors", _executor(executor_id="../x")).status_code == 422


# --------------------------------------------------------------------------
# Deliveries
# --------------------------------------------------------------------------


def test_a_delivery_runs_beside_the_request_and_returns_its_keys(admin, monkeypatch):
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    from reliquary.validator import corpus_service

    class _Environment:
        def get_problem(self, index):
            return {"prompt": f"canonical question {index}?"}

    monkeypatch.setattr(corpus_service, "prompt_job_for_spec",
                        lambda job: corpus_service.SingleTurnPromptJob(job, _Environment()))
    sid = "1" * 64
    admin.records.verdicts = {sid: {"passed": True}}
    admin.records.subs = {sid: {"prompt_index": 3, "rendered_prompt": "q",
                                "completions": [{"text": "a", "tokens": [1, 151645]}]}}
    admin.records.settlement = {"settled": [sid], "pending": None}
    first = admin("POST", "/admin/v1/jobs/math-a/deliveries", {"delivery_id": "order-1"})
    assert first.status_code == 202 and first.json()["state"] == "running"
    done = None
    for _ in range(100):
        response = admin("POST", "/admin/v1/jobs/math-a/deliveries", {"delivery_id": "order-1"})
        if response.status_code == 200:
            done = response.json()
            break
        time.sleep(0.02)
    assert done is not None and done["state"] == "done" and done["rows"] == 1
    assert "deliveries/order-1/manifest.json" in done["keys"]
    assert (admin.platform / "deliveries" / "order-1" / "report.json").exists()
    assert "deliveries/order-1/instruction-00000.jsonl" in done["keys"]
    instruction = admin.platform / "deliveries" / "order-1" / "instruction-00000.jsonl"
    assert json.loads(instruction.read_text()) == {"prompt": "canonical question 3?",
                                                 "response": "a"}
    # Done stays done, from the bucket.
    again = admin("POST", "/admin/v1/jobs/math-a/deliveries", {"delivery_id": "order-1"})
    assert again.status_code == 200 and again.json()["keys"] == done["keys"]


def test_concurrent_requests_start_one_export_for_a_delivery(admin, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from reliquary.corpus import delivery
    from reliquary.validator import corpus_job_status

    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    counts, export = corpus_job_status.stored_job_counts, delivery.export_delivery
    started = []

    async def slow_counts(*args, **kwargs):
        await asyncio.sleep(0.05)
        return await counts(*args, **kwargs)

    async def observe_export(**kwargs):
        started.append(kwargs["delivery_id"])
        await asyncio.sleep(0.05)
        return await export(**kwargs)

    monkeypatch.setattr(corpus_job_status, "stored_job_counts", slow_counts)
    monkeypatch.setattr(delivery, "export_delivery", observe_export)
    path, body = "/admin/v1/jobs/math-a/deliveries", {"delivery_id": "order-concurrent"}
    together = Barrier(2)

    def request():
        together.wait(timeout=5)
        return admin("POST", path, body)

    with ThreadPoolExecutor(2) as threads:
        calls = [threads.submit(request) for _ in range(2)]
        assert all(call.result(timeout=10).status_code in (200, 202) for call in calls)
    for _ in range(100):
        response = admin("POST", path, body)
        if response.status_code == 200:
            break
        assert response.status_code == 202
        time.sleep(0.01)
    assert response.status_code == 200
    assert started == ["order-concurrent"]


def test_a_failed_export_leaves_its_reason_in_the_log_and_the_next_request_starts_again(
        admin, monkeypatch, caplog):
    from reliquary.corpus import delivery

    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    started = []

    async def failing_export(**kwargs):
        started.append(kwargs["delivery_id"])
        raise TimeoutError("the bucket did not answer")

    monkeypatch.setattr(delivery, "export_delivery", failing_export)
    path, body = "/admin/v1/jobs/math-a/deliveries", {"delivery_id": "order-failed"}
    assert admin("POST", path, body).status_code == 202
    # The module's own logger: importing bittensor may have silenced the root's handlers.
    with caplog.at_level(logging.ERROR, logger="reliquary.admin.service"):
        for _ in range(100):
            response = admin("POST", path, body)
            if response.status_code != 202:
                break
            time.sleep(0.01)
    assert response.status_code == 500
    assert response.json()["detail"] == "delivery failed: the bucket did not answer"
    logged = [r for r in caplog.records if r.name == "reliquary.admin.service"
              and r.getMessage() == "delivery order-failed of job math-a failed"]
    assert len(logged) == 1 and isinstance(logged[0].exc_info[1], TimeoutError)
    # Nothing is kept of the failed export: the same request starts another one.
    assert admin("POST", path, body).status_code == 202
    assert started == ["order-failed", "order-failed"]


def test_a_v3_delivery_runs_on_the_same_route_with_its_options(admin):
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    sid = "2" * 64
    admin.records.verdicts = {sid: {"passed": True}}
    admin.records.subs = {sid: {"prompt_index": 3, "rendered_prompt": "q",
                                "completions": [{"text": "cut", "tokens": [1, 2]}]}}
    admin.records.settlement = {"settled": [sid], "pending": None}
    body = {"delivery_id": "order-v3", "schema_version": 3, "format": "openai_jsonl"}
    assert admin("POST", "/admin/v1/jobs/math-a/deliveries", body).status_code == 202
    done = None
    for _ in range(100):
        response = admin("POST", "/admin/v1/jobs/math-a/deliveries", body)
        if response.status_code == 200:
            done = response.json()
            break
        time.sleep(0.02)
    assert done is not None and done["rows"] == 1
    assert "deliveries/order-v3/output-00000.jsonl" in done["keys"]
    line = json.loads((admin.platform / "deliveries" / "order-v3" / "output-00000.jsonl").read_text())
    # A length-cut answer is a sample: delivered, named as cut.
    assert line["response"]["body"]["choices"][0]["finish_reason"] == "length"
    report = json.loads((admin.platform / "deliveries" / "order-v3" / "report.json").read_text())
    assert report["schema"] == "reliquary/corpus-delivery/v3"
    # The id answers only what it was asked: other options or v2 are refused, not served the v3 files.
    for other in ({**body, "format": "parquet"}, {**body, "include_truncated": False},
                  {"delivery_id": "order-v3"}):
        refused = admin("POST", "/admin/v1/jobs/math-a/deliveries", other)
        assert refused.status_code == 409 and "another_request" in refused.text, other
    assert admin("POST", "/admin/v1/jobs/math-a/deliveries", body).status_code == 200


def test_v3_options_need_schema_version_3_and_a_filter_needs_the_jobs(admin):
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    path = "/admin/v1/jobs/math-a/deliveries"
    assert admin("POST", path, {"format": "openai_jsonl"}).status_code == 422
    assert admin("POST", path, {"schema_version": 3, "keep_rejected": True}).status_code == 422
    sid = "3" * 64
    admin.records.verdicts = {sid: {"passed": True}}
    admin.records.subs = {sid: {"prompt_index": 1, "rendered_prompt": "q",
                                "completions": [{"text": "a", "tokens": [1, 151645]}]}}
    admin.records.settlement = {"settled": [sid], "pending": None}
    refused = admin("POST", path, {"schema_version": 3, "filter": "drop"})
    assert refused.status_code == 422 and "declares none" in refused.json()["detail"]


class _Stop(Exception):
    """The admin process stops right after an upload landed."""


class _BatchDeliveries:
    """The platform's delivery route of one batch order, behind ``HTTPDeliverySink``: an object keeps its first
    bytes (the same bytes again answer 200, others 409 ``delivery_conflict``) and only the manifest and the
    report read back. The admin stops (``_Stop``) right after ``stop_after`` lands, once."""

    def __init__(self, order: str) -> None:
        self.prefix = f"/api/internal/subnet/batch/orders/{order}/deliveries/"
        self.objects: dict[str, bytes] = {}
        self.puts: list[tuple[str, int]] = []
        self.stop_after: str | None = None

    def connection(self):
        return _BatchConnection(self)


class _BatchConnection:
    def __init__(self, platform: _BatchDeliveries) -> None:
        self.platform, self.headers, self.body = platform, {}, bytearray()

    def putrequest(self, method, path):
        self.method, self.path = method, path

    def putheader(self, name, value):
        self.headers[name] = value

    def endheaders(self):
        pass

    def send(self, block):
        self.body += block

    def request(self, method, path, headers):
        self.method, self.path = method, path

    def getresponse(self):
        from types import SimpleNamespace

        platform, name = self.platform, self.path.removeprefix(self.platform.prefix)
        if self.method == "GET":
            body = platform.objects.get(name) if name in ("manifest.json", "report.json") else None
            return SimpleNamespace(status=404 if body is None else 200,
                                   read=lambda limit: (body or b"")[:limit])
        body = bytes(self.body)
        assert hashlib.sha256(body).hexdigest() == self.headers["X-Content-SHA256"]
        if name not in platform.objects:
            platform.objects[name], status = body, 201
        else:
            status = 200 if platform.objects[name] == body else 409
        platform.puts.append((name, status))
        if status != 409 and name == platform.stop_after:
            platform.stop_after = None
            raise _Stop(name)
        return SimpleNamespace(status=status, read=lambda limit: b"{}")

    def close(self):
        pass


def test_a_v3_export_cut_by_an_admin_restart_is_delivered_by_the_next_admin(  # noqa: F811
        bucket, registry, monkeypatch, tmp_path):
    """Two admin processes over one bucket and one create-only platform. The first stops right after its first
    OpenAI shard lands; the next, an hour later, uploads the same bytes again and delivers. The stamp goes
    through the production record store, past one R2 conflict on its create."""
    from reliquary.corpus import delivery
    from reliquary.corpus.delivery import HTTPDeliverySink
    from reliquary.infrastructure import corpus_record_store as record_store
    from reliquary.infrastructure import task_registry_store
    from tests.unit.test_corpus_job_store import _client_error

    for module in (record_store, task_registry_store):
        monkeypatch.setattr(module, "get_s3_client", lambda **kw: bucket)

    async def read_registry(*, strict=True, **kw):
        admissions, _ = await task_registry_store._read_admissions(**kw)
        return task_registry_store._overlay_admissions(registry["entries"], admissions), registry["etag"]

    monkeypatch.setattr(task_registry_store, "read_registry", read_registry)
    stub_source_rows(monkeypatch, SOURCE, 100_000)
    registry["entries"] = {"default": _rl_entry("default", 0.5)}
    monkeypatch.setattr(delivery, "STAMP_RETRY_DELAY_SECONDS", 0.0)
    put, conflicts = bucket.put_object, []

    async def put_object(Bucket, Key, Body, **condition):
        if "/delivery-stamps/" in Key and not conflicts:
            conflicts.append(Key)  # R2's 409: another conditional write to the key has not landed yet
            raise _client_error("ConditionalRequestConflict")
        return await put(Bucket=Bucket, Key=Key, Body=Body, **condition)

    monkeypatch.setattr(bucket, "put_object", put_object)
    order = "12345678-1234-4234-8234-123456789012"
    platform, delivery_id = _BatchDeliveries(order), f"dl-{order}"
    sids = [str(i) * 64 for i in range(1, 4)]
    subs = {sid: {"prompt_index": i, "rendered_prompt": "q",
                  "completions": [{"text": f"answer {i}", "tokens": [1, 151645]}]} for i, sid in enumerate(sids)}
    clients = []

    def boot(now):
        """One admin process: its own exports, record store and clock, over the shared bucket and platform."""
        records, store = _Records(), record_store.BucketRecordStore()
        records.subs, records.verdicts = subs, {sid: {"passed": True} for sid in sids}
        records.settlement = {"settled": sids, "pending": None}
        records.read_delivery_stamp = store.read_delivery_stamp
        records.write_delivery_stamp = store.write_delivery_stamp
        sink = HTTPDeliverySink(url="https://platform.example", secret="s" * 40)
        sink._connection, sink.max_file_bytes = platform.connection, 500  # one OpenAI line per shard
        client = TestClient(create_admin_app(
            secret=SECRET, pool_max=0.3, models=MODELS, records=records, task_prefix="math-", deliveries=sink,
            clock=lambda: now, current_round=lambda: 777, work_dir=tmp_path / "work"))
        client.__enter__()
        clients.append(client)

        def call(method, path, body=None):
            data = b"" if body is None else json.dumps(body).encode()
            stamp, nonce = str(int(now)), secrets.token_hex(16)
            return client.request(method, path, content=data, headers={
                TIMESTAMP_HEADER: stamp, NONCE_HEADER: nonce, "content-type": "application/json",
                SIGNATURE_HEADER: sign_request(SECRET, stamp, nonce, method, path, data)})

        return call

    def deliver(call):
        body = {"delivery_id": delivery_id, "schema_version": 3, "format": "openai_jsonl"}
        for _ in range(500):
            response = call("POST", "/admin/v1/jobs/math-a/deliveries", body)
            if response.status_code != 202:
                return response
            time.sleep(0.01)
        raise AssertionError("the export is still running")

    started = time.time()
    try:
        first = boot(started)
        assert first("POST", "/admin/v1/jobs", _job(prompt_count=3)).status_code == 201
        platform.stop_after = "output-00000.jsonl"
        assert deliver(first).status_code == 500
        assert platform.puts == [("output-00000.jsonl", 201)] and len(conflicts) == 1
        platform.puts.clear()
        done = deliver(boot(started + 3600))  # the next admin process, an hour later
        assert done.status_code == 200, done.text
        assert platform.puts[0] == ("output-00000.jsonl", 200)  # the same bytes again
        assert [name for name, status in platform.puts[1:] if status != 201] == []
        assert [name for name, _ in platform.puts[-2:]] == ["report.json", "manifest.json"]
        shards = sorted(name for name in platform.objects if name.startswith("output-"))
        assert shards == [f"output-0000{i}.jsonl" for i in range(3)]
        lines = [json.loads(platform.objects[name]) for name in shards]
        assert {line["response"]["body"]["created"] for line in lines} == {int(started)}
        assert f"reliquary/corpus/jobs/math-a/delivery-stamps/{delivery_id}.json" in bucket.objects
    finally:
        for client in clients:
            client.__exit__(None, None, None)


def test_a_delivery_of_an_unknown_job_is_404(admin):
    assert admin("POST", "/admin/v1/jobs/math-ghost/deliveries", {}).status_code == 404


def test_a_stored_delivery_cannot_be_returned_for_another_job(admin):
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    root = admin.platform / "deliveries" / "order-existing"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"job_id": "math-other", "keys": [],
                                                   "rows": 0}))
    response = admin("POST", "/admin/v1/jobs/math-a/deliveries",
                     {"delivery_id": "order-existing"})
    assert response.status_code == 409
    assert response.json()["detail"] == "delivery_belongs_to_another_job"


def test_cached_delivery_retry_checks_the_immutable_job_contract(admin, monkeypatch):
    from reliquary.corpus.delivery import LocalDirectorySink, export_delivery
    from reliquary.corpus.job import parse_job
    from reliquary.protocol.release_contract import canonical_sha256

    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    job = parse_job(admin("GET", "/admin/v1/jobs/math-a/status").json()["manifest"])
    pin = canonical_sha256(job.to_contract())
    root = admin.platform / "deliveries" / "order-existing"
    root.mkdir(parents=True)
    sink = LocalDirectorySink(admin.platform)
    for required, fields, accepted in (
        (False, {"job_manifest_sha256": pin}, True),
        (False, {"job_manifest_sha256": "b" * 64}, False),
        (False, {}, True),  # Historical storage exports predate the pin.
        (True, {"job_manifest_sha256": pin}, True),
        (True, {}, False),  # HTTP delivery recovery always requires it.
    ):
        monkeypatch.setattr(LocalDirectorySink, "requires_job_contract_pin", required,
                            raising=False)
        manifest = {"job_id": job.job_id, "keys": [], "rows": 1, **fields}
        (root / "manifest.json").write_text(json.dumps(manifest))
        response = admin("POST", "/admin/v1/jobs/math-a/deliveries",
                         {"delivery_id": "order-existing"})
        retry = export_delivery(job=job, records=None, sink=sink,
                                delivery_id="order-existing")
        if accepted:
            assert response.status_code == 200 and response.json()["state"] == "done"
            assert asyncio.run(retry) == manifest
        else:
            assert response.status_code == 409
            assert response.json()["detail"] == "delivery_belongs_to_another_contract"
            with pytest.raises(ValueError, match="another job contract"):
                asyncio.run(retry)


def test_a_bounded_delivery_sink_refuses_unsupported_namespaces_and_evaluation(admin, monkeypatch):
    from reliquary.corpus.delivery import LocalDirectorySink

    monkeypatch.setattr(LocalDirectorySink, "accepts_delivery_id", lambda self, value: False,
                        raising=False)
    monkeypatch.setattr(LocalDirectorySink, "evaluation_supported", False, raising=False)
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    refused = admin("POST", "/admin/v1/jobs/math-a/deliveries", {"delivery_id": "order-other"})
    assert refused.status_code == 503
    assert refused.json()["detail"] == "delivery_namespace_not_configured"
    grade = admin("POST", "/admin/v1/evaluations/math-a/grade",
                  {"source": "job", "job_id": "math-a", "set_ids": ["math"],
                   "problems_per_set": {"math": 1}, "samples_per_set": {"math": 1}})
    assert grade.status_code == 503
    assert admin("GET", "/admin/v1/evaluations/math-a/files/report.json").status_code == 503


def test_a_missing_raw_source_preserves_the_original_admin_delivery(admin, monkeypatch):
    from reliquary.validator import corpus_service

    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201

    def missing(job):
        raise corpus_service.CorpusPromptSourceError("fixture source not installed")

    monkeypatch.setattr(corpus_service, "prompt_job_for_spec", missing)
    sid = "1" * 64
    admin.records.verdicts = {sid: {"passed": True}}
    admin.records.subs = {sid: {"prompt_index": 3, "rendered_prompt": "q",
                                "completions": [{"text": "a", "tokens": [1, 151645]}]}}
    admin.records.settlement = {"settled": [sid], "pending": None}
    path, body = "/admin/v1/jobs/math-a/deliveries", {"delivery_id": "order-raw-missing"}
    assert admin("POST", path, body).status_code == 202
    for _ in range(100):
        response = admin("POST", path, body)
        if response.status_code == 200:
            break
        time.sleep(0.02)
    assert response.status_code == 200 and response.json()["rows"] == 1
    root = admin.platform / "deliveries" / "order-raw-missing"
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["shards"] and manifest["instruction_shards"] == []
    assert manifest["instruction"]["omitted"] == {"prompt_source_unavailable": 1}


def test_a_bad_pool_is_refused_at_build():
    with pytest.raises(ValueError):
        create_admin_app(secret=SECRET, pool_max=1.5, models={})


def test_admin_serve_refuses_to_start_unconfigured_and_serves_once_configured(
    tmp_path, monkeypatch,
):
    import uvicorn
    from typer.testing import CliRunner

    from reliquary.cli.main import app

    for name in ("RELIQUARY_ADMIN_SECRET", "RELIQUARY_ADMIN_POOL_MAX", "RELIQUARY_ADMIN_MODELS",
                 "RELIQUARY_PLATFORM_BUCKET", "RELIQUARY_PLATFORM_DELIVERY_URL",
                 "RELIQUARY_PLATFORM_DELIVERY_SECRET"):
        monkeypatch.delenv(name, raising=False)
    served = []
    monkeypatch.setattr(uvicorn, "run", lambda application, **kw: served.append((application, kw)))
    result = CliRunner().invoke(app, ["admin", "serve"])
    assert result.exit_code == 1 and "RELIQUARY_ADMIN_SECRET" in result.output
    models = tmp_path / "models.json"
    models.write_text(json.dumps(MODELS))
    monkeypatch.setenv("RELIQUARY_ADMIN_SECRET", "x" * 32)
    monkeypatch.setenv("RELIQUARY_ADMIN_MODELS", str(models))
    result = CliRunner().invoke(app, ["admin", "serve"])
    assert result.exit_code == 1 and "RELIQUARY_ADMIN_POOL_MAX" in result.output
    monkeypatch.setenv("RELIQUARY_ADMIN_POOL_MAX", "0.3")
    result = CliRunner().invoke(app, ["admin", "serve", "--port", "9999"])
    assert result.exit_code == 0, result.output
    assert served and served[0][1]["port"] == 9999


def test_admin_environment_uses_the_bounded_http_delivery_sink(tmp_path, monkeypatch):
    from reliquary.cli import main
    from reliquary.corpus.delivery import HTTPDeliverySink

    models = tmp_path / "models.json"
    models.write_text(json.dumps(MODELS))
    monkeypatch.setenv("RELIQUARY_ADMIN_SECRET", "s" * 32)
    monkeypatch.setenv("RELIQUARY_ADMIN_MODELS", str(models))
    monkeypatch.setenv("RELIQUARY_ADMIN_POOL_MAX", "0")
    monkeypatch.setenv("RELIQUARY_PLATFORM_DELIVERY_URL", "https://example.test")
    monkeypatch.setenv("RELIQUARY_PLATFORM_DELIVERY_SECRET", "s" * 32)
    monkeypatch.setattr("reliquary.admin.service.create_admin_app", lambda **kwargs: kwargs)
    configured = main.build_admin_app_from_environment()
    assert isinstance(configured["deliveries"], HTTPDeliverySink)
    assert configured["deliveries"].max_file_bytes == 64 * 1024 * 1024
    monkeypatch.delenv("RELIQUARY_PLATFORM_DELIVERY_SECRET")
    with pytest.raises(ValueError, match="secret"):
        main.build_admin_app_from_environment()



# --------------------------------------------------------------------------
# Review fixes: I5, I6, I7 and the admin minors
# --------------------------------------------------------------------------


def test_a_create_losing_the_registry_race_answers_the_idempotent_200(admin, monkeypatch):
    """I5: the other call's task now names the job; the manifest stays."""
    from reliquary.infrastructure import task_registry_store as store
    from reliquary.shared.task_registry import RegistryError

    real = store.create_task

    async def raced(entry, **kw):
        await real(entry, **kw)  # the concurrent identical call lands first
        raise RegistryError(f"task {entry.task_id!r} already exists")

    monkeypatch.setattr(store, "create_task", raced)
    response = admin("POST", "/admin/v1/jobs", _job())
    assert response.status_code == 200 and response.json()["created"] is False
    assert "reliquary/corpus/jobs/math-a.json" in admin.bucket.objects


def test_a_create_whose_manifest_write_races_an_identical_one_proceeds(admin, monkeypatch):
    """M6: the create-only manifest write lost to the same bytes is not a 409."""
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    del admin.registry["entries"]["math-a"]
    real = job_store.read_job
    calls = []

    async def stale(job_id, **kw):
        calls.append(job_id)
        if len(calls) == 1:
            return None, None  # read before the other call's write landed
        return await real(job_id, **kw)

    monkeypatch.setattr(job_store, "read_job", stale)
    response = admin("POST", "/admin/v1/jobs", _job())
    assert response.status_code == 201, response.text


@pytest.mark.parametrize("task_id", ["math-rl"])
def test_cap_and_retire_refuse_a_task_that_is_not_a_corpus_task(admin, task_id):
    """I6: the platform reaches its own corpus jobs only."""
    admin.registry["entries"]["math-rl"] = _rl_entry("math-rl", 0.1)
    for path, body in ((f"/admin/v1/tasks/{task_id}/cap", {"cap": 0.0}),
                       (f"/admin/v1/tasks/{task_id}/retire", {})):
        response = admin("POST", path, body)
        assert response.status_code == 409 and response.json()["detail"] == "not_a_corpus_task"
    assert admin.registry["entries"][task_id].status == "active"


def test_a_retired_job_still_draining_holds_its_share_of_the_pool(admin):
    """I7: its cap is still paid until it drains."""
    assert admin("POST", "/admin/v1/jobs", _job("math-a", cap=0.2)).status_code == 201
    assert admin("POST", "/admin/v1/tasks/math-a/retire", {}).status_code == 200
    admin.records.subs = {"s1": {}}  # one submission still unaudited
    assert admin("POST", "/admin/v1/jobs", _job("math-b", cap=0.15)).status_code == 409
    admin.records.subs = {}
    assert admin("POST", "/admin/v1/jobs", _job("math-b", cap=0.15)).status_code == 201


def test_a_second_task_for_one_job_is_refused(admin):
    """M7."""
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    response = admin("POST", "/admin/v1/jobs", _job(task_id="math-a-again"))
    assert response.status_code == 409 and "math-a-again" not in admin.registry["entries"]


def test_a_delivery_of_a_job_not_yet_drained_is_refused(admin):
    """M8: a premature export would freeze a partial dataset under its id."""
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    admin.records.subs = {"s1": {}}
    response = admin("POST", "/admin/v1/jobs/math-a/deliveries", {})
    assert response.status_code == 409 and response.json()["detail"] == "job_not_drained"


def test_a_retire_racing_another_answers_the_stored_stamp(admin, monkeypatch):
    """M9."""
    from dataclasses import replace

    from reliquary.infrastructure import task_registry_store as store
    from reliquary.shared.task_registry import RegistryError

    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201

    async def raced(task_id, retired_at, **kw):
        entries = admin.registry["entries"]
        entries[task_id] = replace(entries[task_id], status="retired", retired_at=555)
        raise RegistryError("lost the race")

    monkeypatch.setattr(store, "retire_task_entry", raced)
    response = admin("POST", "/admin/v1/tasks/math-a/retire", {})
    assert response.status_code == 200 and response.json()["retired_at"] == 555


def test_a_non_ascii_signature_is_a_401_not_a_500(admin):
    """M4."""
    stamp = str(int(time.time()))
    headers = {TIMESTAMP_HEADER: stamp, NONCE_HEADER: "ab" * 16,
               SIGNATURE_HEADER: ("é" * 64).encode("latin-1")}
    response = admin.client.get("/admin/v1/executors/pod-1", headers=headers)
    assert response.status_code == 401


def test_an_oversized_body_is_refused_before_it_is_read(admin):
    """M5."""
    response = admin("POST", "/admin/v1/jobs", raw=b"x" * (1024 * 1024 + 1))
    assert response.status_code == 413



# --------------------------------------------------------------------------
# I6 residual: the admin scope is a task-id prefix
# --------------------------------------------------------------------------


def test_a_job_or_task_outside_the_admin_prefix_cannot_be_created(admin):
    for body in (_job("order-a"), _job("math-a", task_id="corpus-a")):
        response = admin("POST", "/admin/v1/jobs", body)
        assert response.status_code == 422
        assert response.json()["detail"] == "task_id_outside_admin_scope"
    assert set(admin.registry["entries"]) == {"default"}


def test_a_tinker_market_id_cannot_become_a_corpus_order(admin):
    for body in (_job("math-tinker-a"), _job("math-a", task_id="math-tinker-a")):
        response = admin("POST", "/admin/v1/jobs", body)
        assert response.status_code == 422
        assert response.json()["detail"] == "tinker_ids_belong_to_the_tinker_market"
    assert set(admin.registry["entries"]) == {"default"}


@pytest.mark.parametrize("task_id", ["default", "logic", "corpus-code-v1"])
def test_operator_tasks_and_jobs_are_outside_the_admin_scope(admin, task_id):
    from dataclasses import replace

    admin.registry["entries"]["logic"] = _rl_entry("logic", 0.1)
    for method, path, body in (("POST", f"/admin/v1/tasks/{task_id}/cap", {"cap": 0.0}),
                               ("POST", f"/admin/v1/tasks/{task_id}/retire", {}),
                               ("GET", f"/admin/v1/jobs/{task_id}/status", None),
                               ("POST", f"/admin/v1/jobs/{task_id}/deliveries", {})):
        response = admin(method, path, body)
        assert response.status_code == 409, (path, response.text)
        assert response.json()["detail"] == "outside_admin_scope"
    assert admin.registry["entries"]["default"].status == "active"


def test_the_prefix_defaults_to_order_and_comes_from_the_environment(monkeypatch, tmp_path):
    from reliquary.cli.main import build_admin_app_from_environment

    models = tmp_path / "models.json"
    models.write_text(json.dumps(MODELS))
    monkeypatch.setenv("RELIQUARY_ADMIN_SECRET", "x" * 32)
    monkeypatch.setenv("RELIQUARY_ADMIN_MODELS", str(models))
    monkeypatch.setenv("RELIQUARY_ADMIN_POOL_MAX", "0.3")
    monkeypatch.delenv("RELIQUARY_PLATFORM_BUCKET", raising=False)
    monkeypatch.delenv("RELIQUARY_ADMIN_TASK_PREFIX", raising=False)
    assert build_admin_app_from_environment().state.task_prefix == "order-"
    monkeypatch.setenv("RELIQUARY_ADMIN_TASK_PREFIX", "ds-")
    assert build_admin_app_from_environment().state.task_prefix == "ds-"
    monkeypatch.setenv("RELIQUARY_ADMIN_TASK_PREFIX", "")
    with pytest.raises(ValueError):
        build_admin_app_from_environment()


# sha256 of the canonical (manifest, task contract, params) of `_job(thinking=True)`,
# pinned on 7753e5e4 before dataset orders on any model: an operator catalog job
# must stay byte-identical (tests/unit/test_order_settlement_identity.py).
CATALOG_JOB_GOLDEN = "821713d9f8458aaef010f4d70af62c075a39dffa8236afc18120f86ea086caf2"


def test_an_operator_catalog_job_is_declared_byte_identically(admin):
    assert admin("POST", "/admin/v1/jobs", _job(thinking=True)).status_code == 201
    entry = admin.registry["entries"]["math-a"]
    manifest = json.loads(admin.bucket.objects["reliquary/corpus/jobs/math-a.json"][0])
    # Every corpus task is now paid by period: the settlement is the one
    # param added since the pin; manifest, contract and the rest are unchanged.
    assert entry.params["settlement"] == "period-ema-v1"
    params = {k: v for k, v in entry.params.items() if k != "settlement"}
    document = {"manifest": manifest, "contract": entry.contract, "params": params}
    digest = hashlib.sha256(json.dumps(document, sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()
    assert digest == CATALOG_JOB_GOLDEN


def test_keep_rejected_without_a_filter_to_apply_is_refused(admin):
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    sid = "1" * 64
    admin.records.verdicts = {sid: {"passed": True}}
    admin.records.subs = {sid: {"prompt_index": 3, "rendered_prompt": "q",
                                "completions": [{"text": "a", "tokens": [1, 151645]}]}}
    admin.records.settlement = {"settled": [sid], "pending": None}
    response = admin("POST", "/admin/v1/jobs/math-a/deliveries",
                     {"delivery_id": "order-keep", "keep_rejected": True})
    assert response.status_code == 422
    assert "keep_rejected" in response.json()["detail"]
    assert not (admin.platform / "deliveries" / "order-keep").exists()


def test_a_delivery_dedupes_against_a_known_job_in_scope(admin):
    assert admin("POST", "/admin/v1/jobs", _job()).status_code == 201
    path = "/admin/v1/jobs/math-a/deliveries"
    for body, detail in (({"dedupe_against": ["math-a"]}, "dedupe_against_itself"),
                         ({"dedupe_against": ["math-ghost"]}, "dedupe_against_unknown"),
                         ({"dedupe_against": ["other-a"]}, "outside_admin_scope")):
        response = admin("POST", path, {"delivery_id": "order-dedupe", **body})
        assert response.status_code in (409, 422) and detail in response.json()["detail"]
    assert not (admin.platform / "deliveries" / "order-dedupe").exists()


def test_a_token_ceiling_is_refused_on_a_job_that_is_not_an_order(admin):
    refused = admin("POST", "/admin/v1/jobs",
                    _job(max_price_usd_per_mtoken={"input": 0.5, "output": 2.0}))
    assert refused.status_code == 422 and "max_price_usd_per_mtoken" in refused.text
    assert "math-a" not in admin.registry["entries"]


@pytest.fixture
def branch_catalog(monkeypatch):
    """The catalog pins its model by a branch name instead of a commit sha."""
    monkeypatch.setitem(MODELS, MODEL, {**MODELS[MODEL], "revision": "main"})


def test_a_job_on_a_branch_revision_is_refused(branch_catalog, admin):
    response = admin("POST", "/admin/v1/jobs", _job())
    assert response.status_code == 422 and "40-hex commit sha" in response.text
    assert "math-a" not in admin.registry["entries"]
