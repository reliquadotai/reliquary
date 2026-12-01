"""An evaluation on a customer's agentic version: its frozen tasks are the task source of every side (set, job,
miner, validator), its package is never imported, and the gateway serves it as the env "customer"."""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from reliquary.corpus.job import JobError, parse_job
from reliquary.customer_env import env_id
from reliquary.customer_env.episode_source import CustomerEpisodeSource, gateway_split
from reliquary.environment import agentic_swe
from reliquary.eval.episode_jobs import refuse_episode_disagreeing_with_set
from reliquary.eval.sets import build_source_set
from tests.unit.test_corpus_job_episode import _manifest
from tests.unit.test_corpus_job_signed_sandbox import sandbox_spec, signed_episode

SHA = "a" * 64
ENV_ID = str(env_id("acct", "fix", SHA))
SPLIT = f"acct/fix@{SHA}"
IMAGE = "registry.reliqua.ai/customer-envs/acct/fix@sha256:" + "c" * 64
ENV_PACKAGE = "reliquary-sandbox==0.1.0+g0123456789abcdef"


def declaration(index, key=None, prompt=None):
    return {"key": key or f"k{index}", "index": index * 2, "name": None,
            "messages": [{"role": "user", "content": prompt or f"Fix bug {index}."}], "prompt_sha256": "b" * 64,
            "workdir": "/app", "resources": {"cpu": 1.0, "memory": 2.0, "gpu": None, "disk": None},
            "timeout": {"setup": None, "agent": 600.0, "finalize": None, "scoring": 120.0},
            "artifacts": [], "runtime_env": {}, "task_hash": f"h{index}", "content_sha256": "d" * 64}


def frozen(n=4, **record):
    body = b"".join(json.dumps(declaration(i), sort_keys=True).encode() + b"\n" for i in range(n))
    base = {"env_id": ENV_ID, "account": "acct", "name": "fix", "sha256": SHA, "status": "qualified",
            "kind": "agentic", "image_digest": IMAGE, "uses": ["eval"],
            "prompt_set": {"count": n, "sha256": hashlib.sha256(body).hexdigest(), "refused": 0,
                           "file": "tasks.jsonl"}, "qualified_at": 1700000000.5, "created_at": 1.0}
    return {**base, **record}, body


def source(**record):
    rec, body = frozen(**record)
    return CustomerEpisodeSource(ENV_ID, rec, body, env_package=ENV_PACKAGE)


def test_the_source_reads_the_frozen_tasks_by_position():
    s = source()
    assert (len(s), s.split, s.environment, s.image, s.identity) == (4, SPLIT, "customer", IMAGE, ENV_PACKAGE)
    assert s.prompt(2) == "Fix bug 2." and s.instance_id(2) == "k2"
    assert s.options_sha256 is None and s.lock_sha256 is None and s.lock_images == {IMAGE}
    assert s.task_image(3) == IMAGE
    with pytest.raises(IndexError):
        s.prompt(4)
    assert gateway_split(ENV_ID) == SPLIT
    assert len(s.manifest_sha256()) == 64


@pytest.mark.parametrize("record, why", [
    ({"kind": "single_turn"}, "not a qualified agentic"),
    ({"status": "disabled"}, "not a qualified agentic"),
    ({"prompt_set": {"sha256": "0" * 64}}, "not the qualified one"),
    ({"image_digest": "docker.io/x@sha256:" + "c" * 64}, "customer images"),
])
def test_a_version_that_is_not_qualified_or_changed_is_refused(record, why):
    with pytest.raises(ValueError, match=why):
        source(**record)


def test_a_set_on_a_version_holds_references_to_its_tasks(tmp_path):
    s = source()
    card = build_source_set(ENV_ID, out=tmp_path / "set", start=1, count=2, set_id="cust-x-r1-n2",
                            open_bridged=lambda *_: s, clock=lambda: 5.0)
    assert (card["interaction"], card["split"], card["count"], card["env"]) == ("signed_bridged", SPLIT, 2, ENV_ID)
    assert card["customer"] == {"env_id": ENV_ID, "tasks_sha256": s.tasks_sha256, "image": IMAGE,
                                "env_package": ENV_PACKAGE}
    assert "bridge" not in card and card["env_manifest"] == ENV_PACKAGE
    rows = [json.loads(line) for line in (tmp_path / "set" / "grading.jsonl").read_text().splitlines()]
    assert [(r["split"], r["source_index"], r["instance_id"]) for r in rows] == [(SPLIT, 1, "k1"), (SPLIT, 2, "k2")]
    with pytest.raises(ValueError, match="frozen tasks, not through a bridge"):
        build_source_set(ENV_ID, out=tmp_path / "b", bridge={"options": {}, "image_lock_sha256": "1" * 64},
                         open_bridged=lambda *_: s)


def customer_episode(s=None, **overrides):
    s = s or source()
    episode = signed_episode(sandbox=sandbox_spec(env="customer", env_package=ENV_PACKAGE))
    episode["env"] = {"package": "customer", "version": s.tasks_sha256, "split": SPLIT, "num_images": 1}
    episode["customer"] = {"env_id": ENV_ID, "tasks_sha256": s.tasks_sha256, "image": IMAGE}
    episode.update(overrides)
    return episode


EVAL_SOURCE = "eval-set:cust:3:" + "e" * 64


def test_a_customer_eval_job_parses_and_round_trips():
    job = parse_job(_manifest(prompt_source=EVAL_SOURCE, episode=customer_episode()))
    assert job.episode.is_customer and job.episode.is_bridged and job.episode.bridge is None
    assert job.to_contract()["episode"]["customer"]["env_id"] == ENV_ID
    assert parse_job(job.to_contract()) == job


@pytest.mark.parametrize("change, why", [
    (lambda e: e.pop("customer"), "needs episode.customer"),
    (lambda e: e["env"].update(version="0" * 40), "sha256 of its tasks"),
    (lambda e: e["env"].update(split="acct/other@" + SHA), "<account>/<name>@<sha256>"),
    (lambda e: e["customer"].update(tasks_sha256="f" * 64), "must be episode.env.version"),
    (lambda e: e["customer"].update(image="docker.io/x@sha256:" + "c" * 64), "customer registry"),
    (lambda e: e["sandbox"].update(env_package="customer==1+gabc.vfb2"), "customer entry"),
])
def test_a_customer_episode_that_does_not_name_its_version_is_refused(change, why):
    episode = customer_episode()
    change(episode)
    with pytest.raises(JobError, match=why):
        parse_job(_manifest(prompt_source=EVAL_SOURCE, episode=episode))


def test_a_customer_block_is_only_for_package_customer():
    episode = signed_episode()
    episode["customer"] = {"env_id": ENV_ID, "tasks_sha256": SHA, "image": IMAGE}
    with pytest.raises(JobError, match="episode.customer is only for"):
        parse_job(_manifest(episode=episode))


def test_the_episode_must_play_the_version_the_set_was_frozen_from(tmp_path):
    s = source()
    card = build_source_set(ENV_ID, out=tmp_path / "set", set_id="cust-x", open_bridged=lambda *_: s,
                            clock=lambda: 5.0)
    refuse_episode_disagreeing_with_set(card, "cust-x", customer_episode(s), "renderers:x@1")
    other = customer_episode(s)
    other["customer"]["image"] = IMAGE.replace("c" * 64, "e" * 64)
    with pytest.raises(ValueError, match="not the one the set was frozen from"):
        refuse_episode_disagreeing_with_set(card, "cust-x", other, "renderers:x@1")
    moved = customer_episode(s)
    moved["sandbox"]["env_package"] = "reliquary-sandbox==0.2.0+g0123456789abcdef"
    with pytest.raises(ValueError, match="frozen from"):
        refuse_episode_disagreeing_with_set(card, "cust-x", moved, "renderers:x@1")


def test_every_side_reads_the_version_through_its_frozen_tasks(monkeypatch):
    s = source()
    opened = []

    def open_source(env_id_, *, env_package=None, read=None):
        opened.append((env_id_, env_package))
        return s

    monkeypatch.setattr("reliquary.customer_env.episode_source.open_source", open_source)
    job = parse_job(_manifest(prompt_source=EVAL_SOURCE, episode=customer_episode(s)))
    assert agentic_swe.episode_bridged_source(job.episode) is s
    assert opened == [(ENV_ID, ENV_PACKAGE)]
    stale = parse_job(_manifest(prompt_source=EVAL_SOURCE, episode=customer_episode(
        s, customer={"env_id": ENV_ID, "tasks_sha256": s.tasks_sha256,
                     "image": IMAGE.replace("c" * 64, "e" * 64)})))
    with pytest.raises(ValueError, match="not the ones the job pins"):
        agentic_swe.episode_bridged_source(stale.episode)


def test_the_support_check_needs_the_gateway_entry_not_the_customers_package(monkeypatch):
    s = source()
    monkeypatch.setattr("reliquary.customer_env.episode_source.open_source",
                        lambda env_id_, *, env_package=None, read=None: s)
    job = parse_job(_manifest(prompt_source=EVAL_SOURCE, episode=customer_episode(s)))
    monkeypatch.setattr("reliquary.customer_env.episode_source.gateway_env_package", lambda: ENV_PACKAGE)
    assert agentic_swe._customer_support_refusal(job.episode) is None
    monkeypatch.setattr("reliquary.customer_env.episode_source.gateway_env_package",
                        lambda: "reliquary-sandbox==0.2.0+gffffffffffffffff")
    assert "the job pins" in agentic_swe._customer_support_refusal(job.episode)


def test_a_resolved_task_is_the_gateways_own_declaration(monkeypatch):
    pytest.importorskip("reliquary_sandbox_verifiers.customer")
    resolved = asyncio.run(source().resolve(1))
    assert resolved.image == IMAGE and resolved.env_options_sha256 is None


def test_the_admin_publishes_an_agentic_versions_set_once_and_names_what_the_episode_pins(tmp_path, monkeypatch):
    from fastapi import APIRouter, FastAPI
    from fastapi.testclient import TestClient

    from reliquary.customer_env.admin import CustomerEnvs, add_routes
    from reliquary.customer_env.registry import Registry, subnet_key
    from tests.unit.test_customer_env_admin import Bucket

    monkeypatch.setenv("RELIQUARY_CUSTOMER_ENV_PACKAGE", ENV_PACKAGE)
    registry = Registry(str(tmp_path / "envs.sqlite"))
    env = env_id("acct", "fix", SHA)
    registry.submit(env, "customer-envs/x")
    record, body = frozen()
    registry.update(ENV_ID, status="qualified", kind="agentic", uses=["eval"], image_digest=IMAGE,
                    prompt_set=record["prompt_set"])
    store = Bucket({subnet_key(env, "record.json"): json.dumps(registry.get(ENV_ID).execution_view()).encode(),
                    subnet_key(env, "tasks.jsonl"): body})
    router = APIRouter(prefix="/admin/v1")
    add_routes(router, CustomerEnvs(registry, None), deliveries=Bucket(), eval_store=store)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    order = {"env_id": ENV_ID, "account": "acct", "model": "m/x", "revision": "0" * 40, "purpose": "eval",
             "start": 1, "end": 3}
    first = client.post("/admin/v1/customer-envs/order-sets", json=order)
    assert first.status_code == 200, first.text
    answer = first.json()
    assert answer["count"] == 2 and answer["set_id"].startswith("cust-")
    assert answer["episode"]["customer"] == {"env_id": ENV_ID, "tasks_sha256": record["prompt_set"]["sha256"],
                                             "image": IMAGE}
    assert answer["episode"]["sandbox"] == {"env": "customer", "env_package": ENV_PACKAGE}
    assert answer["episode"]["env"]["split"] == SPLIT
    published = {k for k in store.objects if answer["set_id"] in k}
    assert {k.rsplit("/", 1)[1] for k in published} == {"set.json", "prompts.jsonl", "grading.jsonl"}
    assert client.post("/admin/v1/customer-envs/order-sets", json=order).json() == answer  # the same set
    batch = client.post("/admin/v1/customer-envs/order-sets", json={**order, "purpose": "batch"})
    assert batch.status_code == 422 and "not_qualified_for" in batch.text
    out = client.post("/admin/v1/customer-envs/order-sets", json={**order, "end": 9})
    assert out.status_code == 422 and "rows_out_of_range" in out.text


def test_the_admin_hands_an_agentic_versions_frozen_files_to_its_gateways(tmp_path):
    from fastapi import APIRouter, FastAPI
    from fastapi.testclient import TestClient

    from reliquary.customer_env.admin import CustomerEnvs, add_routes
    from reliquary.customer_env.registry import Registry, subnet_key
    from tests.unit.test_customer_env_admin import Bucket

    registry = Registry(str(tmp_path / "envs.sqlite"))
    env = env_id("acct", "fix", SHA)
    registry.submit(env, "customer-envs/x")
    record, body = frozen()
    store = Bucket({subnet_key(env, "tasks.jsonl"): body})
    router = APIRouter(prefix="/admin/v1")
    add_routes(router, CustomerEnvs(registry, None), deliveries=Bucket(), eval_store=store)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    ask = lambda: client.post("/admin/v1/customer-envs/episode-files", json={"env_id": ENV_ID})  # noqa: E731
    assert ask().status_code == 409  # still queued
    registry.update(ENV_ID, status="qualified", kind="agentic", uses=["eval"], image_digest=IMAGE,
                    prompt_set=record["prompt_set"])
    assert ask().status_code == 503  # no record.json in the bucket yet
    store.objects[subnet_key(env, "record.json")] = json.dumps(registry.get(ENV_ID).execution_view()).encode()
    answer = ask().json()
    assert (answer["image"], answer["tasks_sha256"]) == (IMAGE, record["prompt_set"]["sha256"])
    assert answer["tasks_jsonl"].encode() == body and answer["record"]["env_id"] == ENV_ID
    store.objects[subnet_key(env, "tasks.jsonl")] = body + b"{}\n"
    assert ask().status_code == 503
    assert client.post("/admin/v1/customer-envs/episode-files",
                       json={"env_id": str(env_id("acct", "x", "b" * 64))}).status_code == 404


def test_an_evaluation_set_leaves_out_the_tasks_qualification_excluded(monkeypatch):
    from types import SimpleNamespace

    from reliquary.customer_env import admin
    from reliquary.customer_env.registry import subnet_key

    rec, body = frozen(n=6)
    rec["prompt_set"]["excluded"] = {"k2": "qualification: the reference graded 0.0",
                                     "k5": "qualification: an idle agent graded 1.0"}
    monkeypatch.setattr("reliquary.customer_env.episode_source.gateway_env_package", lambda: ENV_PACKAGE)
    from reliquary.customer_env import parse_env_id

    env = parse_env_id(ENV_ID)

    class Store:
        def __init__(self):
            self.objects = {subnet_key(env, "record.json"): json.dumps(rec).encode(),
                            subnet_key(env, "tasks.jsonl"): body}

        async def get_bytes(self, key):
            return self.objects.get(key)

        async def create_bytes(self, key, data):
            if key in self.objects:
                return False
            self.objects[key] = data
            return True

    store = Store()
    record = SimpleNamespace(env_id=ENV_ID, qualified_at=1700000000.5, created_at=1.0, prompt_set=rec["prompt_set"])
    whole = asyncio.run(admin.agentic_order_set(record, store, start=None, end=None))
    assert whole["count"] == 4  # k2 and k5 left out
    card = json.loads(next(v for k, v in store.objects.items() if k.endswith(whole["set_id"] + "/set.json")))
    assert card["selection"]["exclude"] == rec["prompt_set"]["excluded"]
    part = asyncio.run(admin.agentic_order_set(record, store, start=0, end=2))
    assert part["count"] == 2  # an exclusion outside the range is not this set's
