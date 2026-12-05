"""An eval job on a customer version, mined without the env hub: its frozen tasks come from the order control
serving the job, checked against what the job pins; our hosts keep reading them through the hub."""

import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest

from reliquary.customer_env import env_id, parse_env_id
from reliquary.customer_env import hub as hub_module
from reliquary.customer_env.frozen import TASKS_HEADER, FrozenTaskSource, job_tasks_reader
from reliquary.customer_env.registry import subnet_key
from reliquary.environment import agentic_swe

IDENTITY = "reliquary-sandbox-gateway==0.1.0+g0123456789abcdef"
IMAGE = f"registry.reliqua.ai/customer-envs/acme/smol@sha256:{'b' * 64}"


def _body(fmt="harbor", n=3, image=True):
    return b"".join(json.dumps({"format": fmt, "key": f"t{i}", "index": i,
                                **({"image": f"registry.reliqua.ai/harbor/t{i}@sha256:{'a' * 64}"} if image else {}),
                                "messages": [{"role": "user", "content": f"do {i}"}]}, sort_keys=True).encode()
                    + b"\n" for i in range(n))


def _episode(body, *, image=None, env_package=IDENTITY):
    version = env_id("acme", "smol", hashlib.sha256(body).hexdigest())
    return SimpleNamespace(
        is_customer=True, harness_spec=None,
        customer={"env_id": str(version), "tasks_sha256": version.sha256, "image": image},
        env=SimpleNamespace(package="customer", split=f"{version.account}/{version.name}@{version.sha256}",
                            version=version.sha256),
        sandbox=SimpleNamespace(env_package=env_package))


@pytest.fixture
def no_hub(monkeypatch):
    """A miner's install: no entry point in the hub's group (the hub may be installed in this venv)."""
    hub_module.hub.cache_clear()
    monkeypatch.setattr(hub_module.importlib.metadata, "entry_points", lambda group: [])
    yield
    hub_module.hub.cache_clear()


class _Hub:
    def __init__(self, source=None, identity=IDENTITY):
        self.source, self.identity, self.opened = source, identity, []

    def open_source(self, env, *, env_package=None):
        self.opened.append((env, env_package))
        return self.source

    def gateway_env_package(self):
        return self.identity


@pytest.fixture
def with_hub(monkeypatch):
    def install(fake):
        monkeypatch.setattr(hub_module, "hub", lambda: fake)
        return fake

    return install


def test_a_miner_without_the_hub_passes_the_support_check(no_hub):
    body = _body()
    episode = _episode(body)
    assert agentic_swe._customer_support_refusal(episode, lambda version: body) is None
    # No order control named: refused, never the hub's absence.
    refusal = agentic_swe._customer_support_refusal(episode)
    assert "order control" in refusal and "reliquary-envhub" not in refusal


def test_the_whole_sandbox_check_serves_a_version_without_the_hub(no_hub, monkeypatch):
    monkeypatch.setattr("reliquary.sandbox.require_sandbox", lambda: None)
    monkeypatch.setattr("reliquary.sandbox.sandbox_commit_refusal", lambda pinned: None)
    body = _body()
    episode = _episode(body)
    episode.sandbox.sandbox_commit = "c" * 40
    assert agentic_swe.sandbox_support_refusal(episode, need_bridge=True, read_tasks=lambda v: body) is None


def test_the_miner_builds_the_source_from_the_order_controls_tasks(no_hub):
    body = _body()
    episode = _episode(body)
    asked = []

    class Response:
        status_code = 200
        content = body
        headers = {TASKS_HEADER: hashlib.sha256(body).hexdigest()}

    def get(url, params):
        asked.append((url, params))
        return Response()

    job = SimpleNamespace(job_id="order-eval-c287c222-x-1", episode=episode)
    reader = job_tasks_reader(job.job_id, base_url="https://api.example/", get=get)
    source = agentic_swe.episode_bridged_source(episode, read_tasks=reader)
    assert isinstance(source, FrozenTaskSource) and len(source) == 3 and source.prompt(2) == "do 2"
    assert source.instance_id(1) == "t1" and source.identity == IDENTITY and source.image is None
    assert asked == [("https://api.example/corpus/jobs/order-eval-c287c222-x-1/customer-tasks",
                      {"env": episode.customer["env_id"]})]


def test_job_customer_tasks_reads_the_order_control_mine_agentic_names(monkeypatch):
    body = _body()
    job = SimpleNamespace(job_id="order-eval-1", episode=_episode(body))
    monkeypatch.delenv("RELIQUARY_CUSTOMER_EVAL_CONTROL_URL", raising=False)
    assert agentic_swe.job_customer_tasks(job) is None
    monkeypatch.setenv("RELIQUARY_CUSTOMER_EVAL_CONTROL_URL", "https://api.example")
    assert callable(agentic_swe.job_customer_tasks(job))
    assert agentic_swe.job_customer_tasks(SimpleNamespace(job_id="j", episode=SimpleNamespace())) is None


def test_tampered_tasks_are_refused(no_hub):
    body = _body()
    episode = _episode(body)
    tampered = body.replace(b"do 1", b"do 9")
    with pytest.raises(ValueError, match="not the version's"):
        agentic_swe.customer_episode_source(episode, read_tasks=lambda v: tampered)
    assert "cannot be served" in agentic_swe._customer_support_refusal(episode, lambda v: tampered)

    class Response:
        status_code = 200
        content = body
        headers = {TASKS_HEADER: "0" * 64}  # the served digest is not the body's

    reader = job_tasks_reader("order-eval-1", base_url="https://api.example", get=lambda url, params: Response())
    with pytest.raises(ValueError, match="not the version's"):
        agentic_swe.customer_episode_source(episode, read_tasks=reader)


def test_a_tampered_image_is_refused(no_hub):
    # Harbor tasks name their own images: a job pinning one is not the version.
    body = _body()
    with pytest.raises(ValueError, match="image"):
        agentic_swe.customer_episode_source(_episode(body, image=IMAGE), read_tasks=lambda v: body)
    # A verifiers version runs the version's image: a job pinning none is not it.
    plain = _body("verifiers", image=False)
    with pytest.raises(ValueError, match="image"):
        agentic_swe.customer_episode_source(_episode(plain), read_tasks=lambda v: plain)
    assert agentic_swe.customer_episode_source(_episode(plain, image=IMAGE), read_tasks=lambda v: plain).image \
        == IMAGE
    # Harbor tasks missing an image.
    bare = _body(image=False)
    with pytest.raises(ValueError, match="image"):
        agentic_swe.customer_episode_source(_episode(bare), read_tasks=lambda v: bare)


def test_a_job_on_another_split_is_refused(no_hub):
    body = _body()
    episode = _episode(body)
    episode.env.split = "acme/other@" + episode.customer["tasks_sha256"]
    with pytest.raises(ValueError, match="not the ones the job pins"):
        agentic_swe.customer_episode_source(episode, read_tasks=lambda v: body)


def test_our_hosts_keep_the_hub(with_hub):
    """With the hub installed, its source and its gateway identity decide, whatever reader is passed."""
    body = _body()
    episode = _episode(body)
    hub_source = FrozenTaskSource(episode.customer["env_id"], body, identity=IDENTITY, image=None)
    fake = with_hub(_Hub(hub_source))
    never = []
    assert agentic_swe.customer_episode_source(episode, read_tasks=never.append) is hub_source
    assert agentic_swe._customer_support_refusal(episode, never.append) is None
    assert never == [] and fake.opened[0] == (episode.customer["env_id"], IDENTITY)
    # The gateway identity is still compared on our hosts.
    with_hub(_Hub(hub_source, identity="reliquary-sandbox-gateway==0.2.0+gffffffffffffffff"))
    assert "0.2.0+gffffffffffffffff is installed" in agentic_swe._customer_support_refusal(episode, never.append)
    # The hub's record image is still compared to the job's.
    with_hub(_Hub(FrozenTaskSource(episode.customer["env_id"], body, identity=IDENTITY, image=IMAGE)))
    with pytest.raises(ValueError, match="not the ones the job pins"):
        agentic_swe.customer_episode_source(episode)


def test_a_host_without_the_hub_or_an_order_control_refuses(no_hub):
    body = _body()
    with pytest.raises(ValueError, match="without the env hub"):
        agentic_swe.customer_episode_source(_episode(body))


def test_the_order_control_serves_a_jobs_version_tasks_checked_through_the_hub(with_hub):
    from fastapi import HTTPException

    from reliquary.validator.eval_control import customer_tasks_response

    body = _body()
    episode = _episode(body)
    key = subnet_key(parse_env_id(episode.customer["env_id"]), "tasks.jsonl")
    with_hub(_Hub(FrozenTaskSource(episode.customer["env_id"], body, identity=IDENTITY, image=None)))
    response = asyncio.run(customer_tasks_response(episode, read={key: body}.get))
    assert response.status_code == 200 and response.body == body
    assert response.headers[TASKS_HEADER] == hashlib.sha256(body).hexdigest()
    with pytest.raises(HTTPException):
        asyncio.run(customer_tasks_response(episode, "acme/other:" + "0" * 64, read={key: body}.get))
    with pytest.raises(HTTPException):
        asyncio.run(customer_tasks_response(SimpleNamespace(is_customer=False), read={key: body}.get))
    # The hub's record does not match the job: nothing is served.
    with_hub(_Hub(FrozenTaskSource(episode.customer["env_id"], body, identity=IDENTITY, image=IMAGE)))
    assert asyncio.run(customer_tasks_response(episode, read={key: body}.get)).status_code == 503
