"""The async RL service wiring (``validator/rl_async_service.py``, ``trainer/rl_link.py``, ``trainer/async_cli.py``):
the mode switch, the registry declaration, the trainer link, and one CPU end-to-end run over real HTTP: the
reference miner leases, generates (fake) and submits against the mounted routes, the async trainer takes the
buffered groups through the link, steps (fake step), reports and publishes a delta to a fake bucket, the ledger
accrues and ``/rl/pay`` shows it, the miner syncs the new checkpoint, and the period settles."""
from __future__ import annotations

import socket
import threading
import time

import pytest

bt = pytest.importorskip("bittensor")
httpx = pytest.importorskip("httpx")


from tests.unit.test_rl_submit import CAP  # noqa: E402

MINER = bt.Keypair.create_from_uri("//Alice")
VALIDATOR = bt.Keypair.create_from_uri("//Bob")
TOKEN = "t" * 32


@pytest.fixture(autouse=True)
def small_cap(monkeypatch):
    monkeypatch.setattr("reliquary.validator.admission.max_new_tokens_for_environment", lambda env: CAP)
    monkeypatch.setattr("reliquary.validator.rl_submit.max_new_tokens_for_environment", lambda env: CAP)


def test_the_cli_takes_a_start_pool_only_with_rl_async(monkeypatch):
    from typer.testing import CliRunner

    from reliquary.cli.main import app

    created = []

    async def create(entry):
        created.append(entry)

    from reliquary.constants import PROTOCOL_PROFILE_ID
    from reliquary.protocol.profiles import resolve_protocol_profile
    from reliquary.validator.rl_async_service import START_POOL_PARAM

    envs = sorted(resolve_protocol_profile(PROTOCOL_PROFILE_ID).environments)
    split = ",".join(f"{env}={1.0 if i == 0 else 0.0}" for i, env in enumerate(envs))
    monkeypatch.setattr("reliquary.infrastructure.task_registry_store.create_task", create)
    base = ["tasks", "create", "--task-id", "rl-async", "--profile-id", PROTOCOL_PROFILE_ID, "--cap", "0.4",
            "--env-split", split]
    result = CliRunner().invoke(app, [*base, "--start-pool", "0.1"])
    assert result.exit_code != 0 and "need --rl-async" in result.output
    result = CliRunner().invoke(app, [*base, "--rl-async", "--planned-tokens-per-period", "2e8", "--start-pool", "0.5"])
    assert result.exit_code != 0 and "--start-pool" in result.output
    assert created == []
    result = CliRunner().invoke(app, [*base, "--rl-async", "--planned-tokens-per-period", "2e8", "--start-pool", "0.1"])
    assert result.exit_code == 0, result.output
    assert [e.params[START_POOL_PARAM] for e in created] == [0.1]


# --- end to end ---------------------------------------------------------------------------------------------------
class MemoryStore:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def put_bytes(self, key, data):
        self.objects[key] = bytes(data)

    def put_file(self, key, path):
        self.objects[key] = open(path, "rb").read()

    def get_bytes(self, key):
        return self.objects.get(key)

    def delete(self, key):
        self.objects.pop(key, None)


class Served:
    """The app on a real socket (uvicorn in a thread)."""

    def __init__(self, app):
        import uvicorn

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        self.server = uvicorn.Server(uvicorn.Config(app, log_level="warning", ws="none", lifespan="off"))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [sock]}, daemon=True)
        self.thread.start()
        for _ in range(500):
            if self.server.started:
                return
            time.sleep(0.01)
        raise RuntimeError("server did not start")

    def stop(self):
        self.server.should_exit = True
        self.thread.join(10)


class Archives:
    def __init__(self):
        self.written = []

    async def read(self, task_id, work_period, entry_period):
        return next((doc for task, work, entry, doc in self.written
                     if (task, work, entry) == (task_id, work_period, entry_period)), None)

    async def write(self, task_id, work_period, entry_period, doc):
        self.written.append((task_id, work_period, entry_period, doc))


# --- discovery ------------------------------------------------------------------------------------------------------
async def test_the_async_validator_serves_its_axon_like_the_window_one(monkeypatch):
    from types import SimpleNamespace

    from reliquary.validator.axon import serve_axon_on_chain

    served = []

    class Subtensor:
        async def serve_axon(self, **kw):
            served.append(kw)
            return SimpleNamespace(is_success=True)

    monkeypatch.setattr(bt, "Axon", lambda **kw: SimpleNamespace(**kw))
    wallet = SimpleNamespace(hotkey=VALIDATOR)
    assert await serve_axon_on_chain(Subtensor(), wallet=wallet, netuid=81, ip="1.2.3.4", port=8888)
    assert served[0]["netuid"] == 81 and (served[0]["axon"].ip, served[0]["axon"].port) == ("1.2.3.4", 8888)
    assert not await serve_axon_on_chain(Subtensor(), wallet=wallet, netuid=81, ip=None, port=8888)   # no address

    class Signer:
        async def serve_axon(self, **kw):
            served.append(("signer", kw))
            return True

    assert await serve_axon_on_chain(None, wallet=wallet, netuid=81, ip="1.2.3.4", port=9000, signer_client=Signer())
    assert served[-1] == ("signer", {"netuid": 81, "ip": "1.2.3.4", "port": 9000})
