"""A version's frozen agentic tasks for miners and validators: read by sha256, never the version's code."""

import hashlib
import json

import pytest

from reliquary.customer_env import env_id
from reliquary.customer_env.frozen import (
    TASKS_HEADER,
    FrozenTasksUnavailable,
    FrozenTaskSource,
    read_tasks,
    tasks_from_controller,
)
from reliquary.customer_env.registry import subnet_key


@pytest.fixture(autouse=True)
def _native_switch_on(monkeypatch):
    monkeypatch.setenv("RELIQUARY_NATIVE_HARNESS", "1")


def _body(fmt="harbor", n=3):
    lines = [{"format": fmt, "key": f"t{i}", "index": i, "image": f"img{i}",
              "messages": [{"role": "user", "content": f"do {i}"}]} for i in range(n)]
    return b"".join(json.dumps(line, sort_keys=True).encode() + b"\n" for line in lines)


def _version(body):
    return str(env_id("reliquary-catalog", "ds", hashlib.sha256(body).hexdigest()))


def test_a_harbor_version_is_played_with_bash_and_edit():
    body = _body()
    source = FrozenTaskSource(_version(body), body)
    assert len(source) == 3 and source.prompt(1) == "do 1" and source.instance_id(2) == "t2"
    assert source.task_image(0) == "img0" and source.tools == ("bash", "edit") and source.harness() is None
    # A model with a native family changes nothing for bash tasks.
    assert source.tools_for("Qwen/Qwen3.8-27B") == ("bash", "edit") and source.harness("Qwen/Qwen3.8-27B") is None


def test_an_openenv_version_is_played_with_step_and_its_harness_without_a_family():
    body = _body("openenv")
    source = FrozenTaskSource(_version(body), body)
    assert source.tools == ("step",) and source.harness() == ("openenv-step", "1")
    assert source.tools_for("ReliquaryForge/teutonic-i-graft-sft-cot-v2") == ("step",)
    assert not source.shows_images()


@pytest.mark.parametrize("model", ["Qwen/Qwen3.8-27B", "Qwen/Qwen3.5-9B"])
def test_an_openenv_version_is_played_with_native_in_its_models_family(model):
    body = _body("openenv")
    source = FrozenTaskSource(_version(body), body)
    assert source.tools_for(model) == ("functions",) and source.harness(model) == ("native", "1")


def test_screenshots_in_an_env_servers_prompts_make_it_an_image_env():
    lines = [{"format": "openenv", "key": "t0", "index": 0, "image": "img0",
              "messages": [{"role": "user", "content": "look ![](data:image/png;base64,AAAA)"}]}]
    body = b"".join(json.dumps(line, sort_keys=True).encode() + b"\n" for line in lines)
    source = FrozenTaskSource(_version(body), body)
    assert source.shows_images() and source.harness() == ("openenv-step-vl", "1")
    assert source.harness("Qwen/Qwen3.5-9B") == ("native", "1")


@pytest.mark.parametrize("value", [None, "0"])
def test_with_the_native_switch_off_an_openenv_version_keeps_its_legacy_harness(monkeypatch, value):
    from reliquary.customer_env.frozen import episode_harness, episode_tools, native_family

    if value is None:
        monkeypatch.delenv("RELIQUARY_NATIVE_HARNESS", raising=False)
    else:
        monkeypatch.setenv("RELIQUARY_NATIVE_HARNESS", value)
    body = _body("openenv")
    source = FrozenTaskSource(_version(body), body)
    for model in ("Qwen/Qwen3.8-27B", "Qwen/Qwen3.5-9B"):
        assert native_family("openenv", model) is None
        assert source.tools_for(model) == ("step",) and source.harness(model) == ("openenv-step", "1")
        assert episode_tools("openenv", model) == ("step",)
        assert episode_harness("openenv", model) == ("openenv-step", "1")
    monkeypatch.setenv("RELIQUARY_NATIVE_HARNESS", "1")
    assert source.harness("Qwen/Qwen3.8-27B") == ("native", "1")


def test_a_versions_task_lines_are_its_frozen_lines_in_order():
    body = _body("openenv")
    source = FrozenTaskSource(_version(body), body)
    assert [line["key"] for line in source.task_lines()] == ["t0", "t1", "t2"]
    source.task_lines()[0]["key"] = "changed"
    assert source.task_lines()[0]["key"] == "t0"


def test_tasks_that_are_not_the_versions_are_refused():
    body = _body()
    with pytest.raises(FrozenTasksUnavailable, match="not the version's"):
        FrozenTaskSource(_version(body), body + b"\n{}")
    mixed = _body() + _body("openenv", 1)
    with pytest.raises(FrozenTasksUnavailable, match="one format"):
        FrozenTaskSource(_version(mixed), mixed)


def test_read_from_the_bucket_and_from_the_controller():
    body = _body()
    version = _version(body)
    key = subnet_key(__import__("reliquary.customer_env", fromlist=["parse_env_id"]).parse_env_id(version),
                     "tasks.jsonl")
    assert read_tasks(version, {key: body}.get) == body
    with pytest.raises(FrozenTasksUnavailable, match="not in the subnet bucket"):
        read_tasks(version, {}.get)

    class Response:
        def __init__(self, status, content, sha):
            self.status_code, self.content, self.headers = status, content, {TASKS_HEADER: sha}

    sha = hashlib.sha256(body).hexdigest()
    assert tasks_from_controller("http://c", version, get=lambda url, params: Response(200, body, sha)) == body
    with pytest.raises(FrozenTasksUnavailable):
        tasks_from_controller("http://c", version, get=lambda url, params: Response(200, body, "0" * 64))
    with pytest.raises(FrozenTasksUnavailable, match="503"):
        tasks_from_controller("http://c", version, get=lambda url, params: Response(503, b"", ""))


def test_the_controller_serves_a_runs_versions_tasks_with_their_digest(monkeypatch):
    from fastapi import APIRouter, FastAPI
    from fastapi.testclient import TestClient

    from reliquary.customer_env import parse_env_id, rl

    body = _body()
    version = _version(body)
    bucket = {subnet_key(parse_env_id(version), "tasks.jsonl"): body}
    monkeypatch.setattr(rl, "_bucket_get", bucket.get)
    monkeypatch.setattr(rl, "task_environments", lambda: [version])
    router = APIRouter()
    rl.mount_rows_routes(router)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    served = client.get("/rl/customer-envs/tasks", params={"env": version})
    assert served.status_code == 200 and served.content == body
    assert served.headers[TASKS_HEADER] == hashlib.sha256(body).hexdigest()
    assert client.get("/rl/customer-envs/tasks", params={"env": "customer:x/y@" + "0" * 64}).status_code == 404
