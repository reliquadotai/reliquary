"""Catalog versions: a Harbor dataset the builder imported and qualified, checked and registered by the admin as a
public, listed version of the catalog account."""

import hashlib
import json

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from reliquary.customer_env import parse_env_id
from reliquary.customer_env.admin import CustomerEnvs, add_routes
from reliquary.customer_env.catalog_import import (
    CATALOG_ACCOUNT,
    CatalogRefused,
    CatalogVersion,
    images_of,
    register,
    report_of,
)
from reliquary.customer_env.harbor import tasks_body
from reliquary.customer_env.registry import Registry, subnet_key
from tests.unit.test_customer_env_admin import Bucket
from tests.unit.test_customer_env_harbor import imported

SOURCE = {"hub": "huggingface", "owner": "FineEnvs", "name": "repo2rlenv-swe-smith",
          "url": "https://huggingface.co/datasets/FineEnvs/repo2rlenv-swe-smith", "license": "Apache-2.0"}


class Store:
    def __init__(self, *bodies, name="swe-smith"):
        self.objects = {}
        for body in bodies:  # what the builder wrote first
            self.objects[tasks_key(body, name)] = body.encode()

    def create_bytes(self, key, body):
        assert self.objects.get(key, body) == body
        self.objects[key] = body

    def get_bytes(self, key):
        return self.objects.get(key)


def tasks_key(body, name="swe-smith"):
    sha = hashlib.sha256(body.encode()).hexdigest()
    return subnet_key(parse_env_id(f"customer:{CATALOG_ACCOUNT}/{name}@{sha}"), "tasks.jsonl")


def dataset(tmp_path, n=10):
    lines, _, _ = imported(tmp_path, n=n)
    return lines, tasks_body(lines).decode()


def row(key, *, score=1.0, idle=0.0, error=None, verified=True):
    passed = idle == 0.0 and (score == 1.0 if verified else True)
    return {"key": key, "score": score if verified else None, "idle_score": idle, "error": error, "passed": passed}


def version(tasks_jsonl, report, *, verified=True, **kw):
    sha = hashlib.sha256(tasks_jsonl.encode()).hexdigest()
    return CatalogVersion(name="swe-smith", tasks_sha256=sha, report=report, verified=verified,
                          license="Apache-2.0", source=SOURCE, **kw)


def test_a_qualified_dataset_is_registered_public_listed_and_its_failed_tasks_excluded(tmp_path):
    lines, body = dataset(tmp_path)
    report = [row(f"task-{i}") for i in range(9)] + [row("task-9", score=0.0)]
    registry, store = Registry(str(tmp_path / "envs.sqlite")), Store(body)
    record = register(registry, store, version(body, report), image_exists=lambda ref: True)
    sha = hashlib.sha256(body.encode()).hexdigest()
    assert record.env_id == f"customer:{CATALOG_ACCOUNT}/swe-smith@{sha}"
    assert (record.status, record.kind, record.format, record.uses) == ("qualified", "agentic", "harbor", ["eval"])
    assert record.public and record.listed and record.license == "Apache-2.0"
    assert record.source["owner"] == "FineEnvs" and record.qualified_at
    assert record.prompt_set["verified"] is True and record.prompt_set["count"] == 10
    assert record.prompt_set["excluded"] == {"task-9": "qualification: the reference graded 0.0"}
    env = parse_env_id(record.env_id)
    assert store.objects[subnet_key(env, "tasks.jsonl")] == body.encode()
    assert json.loads(store.objects[subnet_key(env, "record.json")])["public"] is True
    assert registry.catalog()[0].env_id == record.env_id
    again = register(registry, Store(), version(body, report), image_exists=lambda ref: False)
    unwritten = version(body + "\n", report)
    with pytest.raises(CatalogRefused, match="first"):
        register(registry, Store(), unwritten, image_exists=lambda ref: True)
    tampered = Store()
    tampered.objects[tasks_key(body + "\n")] = body.encode()
    with pytest.raises(CatalogRefused, match="does not hash"):
        register(registry, tampered, unwritten, image_exists=lambda ref: True)
    assert again.env_id == record.env_id  # already registered: nothing checked or written again


def test_an_unverified_dataset_is_listed_but_not_orderable(tmp_path):
    _, body = dataset(tmp_path)
    report = [row(f"task-{i}", verified=False) for i in range(10)]
    record = register(Registry(str(tmp_path / "e.sqlite")), Store(body), version(body, report, verified=False),
                      image_exists=lambda ref: True)
    assert record.listed and record.uses == [] and record.prompt_set["verified"] is False


@pytest.mark.parametrize("change, message", [
    ({"report": [row(f"task-{i}", score=0.0) for i in range(4)] + [row(f"task-{i}") for i in range(4, 10)]},
     "60% of 10"),
    ({"report": [row("task-99")]}, "does not hold"),
    ({"report": [row("task-1"), row("task-1")]}, "twice"),
    ({"report": [{**row("task-1"), "passed": False}]}, "does not follow"),
    ({"report": [{**row("task-1"), "score": None}]}, "grades each task's reference"),
    ({"verified": False, "report": [row("task-1")]}, "no reference to grade"),
])
def test_a_version_that_does_not_check_out_is_refused(tmp_path, change, message):
    _, body = dataset(tmp_path)
    fields = {"report": [row(f"task-{i}") for i in range(10)], "verified": True, **change}
    with pytest.raises(CatalogRefused, match=message):
        register(Registry(str(tmp_path / "e.sqlite")), Store(body), version(body, **fields),
                 image_exists=lambda r: True)


def test_every_image_must_be_ours_and_present(tmp_path):
    lines, body = dataset(tmp_path)
    missing = sorted(images_of(lines))[0]
    with pytest.raises(CatalogRefused, match="not in our registry"):
        register(Registry(str(tmp_path / "e.sqlite")), Store(body), version(body, [row("task-1")]),
                 image_exists=lambda ref: ref != missing)
    from reliquary.customer_env.harbor import _canonical

    body0 = {k: v for k, v in lines[0].items() if k != "content_sha256"}
    body0["verifier_image"] = "docker.io/x/verifier@sha256:" + "a" * 64  # a task's own image is checked on read
    foreign = tasks_body([{**body0, "content_sha256": hashlib.sha256(_canonical(body0)).hexdigest()}]).decode()
    with pytest.raises(CatalogRefused, match="outside our registry"):
        register(Registry(str(tmp_path / "f.sqlite")), Store(foreign), version(foreign, [row("task-0")]),
                 image_exists=lambda ref: True)


def test_the_report_is_read_from_the_builders_results(tmp_path):
    out = tmp_path / "out"
    (out / "one").mkdir(parents=True)
    for key, gold, idle in (("a", 1.0, 0.0), ("b", 0.0, 0.0)):
        (out / "one" / f"{key}.json").write_text(json.dumps(
            {"key": key, "has_solution": True, "gold": gold, "idle": idle, "passed": gold == 1.0}))
    report, verified = report_of(out)
    assert verified and [(r["key"], r["score"], r["passed"]) for r in report] == [("a", 1.0, True), ("b", 0.0, False)]


def test_the_builder_writes_the_tasks_at_the_versions_key():
    from reliquary.customer_env.catalog_import import upload_tasks

    class Async:
        def __init__(self):
            self.objects = {}

        async def create_bytes(self, key, body):
            self.objects[key] = body

    body, store = '{"a": 1}\n', Async()
    sha = hashlib.sha256(body.encode()).hexdigest()
    key = upload_tasks(store, parse_env_id(f"customer:{CATALOG_ACCOUNT}/swe-smith@{sha}"), body.encode())
    assert key == tasks_key(body) and store.objects[key] == body.encode()


def test_the_admin_route_registers_a_catalog_version(tmp_path, monkeypatch):
    import reliquary.customer_env.catalog_import as catalog_import

    monkeypatch.setattr(catalog_import, "registry_image_exists", lambda *a, **k: (lambda ref: True))
    registry, subnet = Registry(str(tmp_path / "envs.sqlite")), Bucket()
    router = APIRouter(prefix="/admin/v1")
    add_routes(router, CustomerEnvs(registry, None), deliveries=Bucket(), eval_store=subnet)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    _, body = dataset(tmp_path)
    subnet.objects[tasks_key(body)] = body.encode()
    payload = version(body, [row(f"task-{i}") for i in range(10)]).model_dump()
    answer = client.post("/admin/v1/customer-envs/catalog-versions", json=payload)
    assert answer.status_code == 200, answer.text
    assert answer.json()["public"] and client.get("/admin/v1/customer-envs/catalog").json()["versions"]
    subnet.objects[tasks_key(body, "other")] = body.encode()
    bad = {**payload, "name": "other", "report": [row("task-99")]}
    assert client.post("/admin/v1/customer-envs/catalog-versions", json=bad).status_code == 422
    # Nothing qualifies without a builder: a customer's push answers 503.
    push = {"account": "acct", "name": "e", "object_key": "customer-envs/acct/e/x.tar.gz", "sha256": "a" * 64}
    assert client.post("/admin/v1/customer-envs", json=push).status_code == 503
