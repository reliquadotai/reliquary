"""The managed loop supervisor (``reliquary rl lora-loops``): one loop per order, restarts, give-up, status."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from reliquary.lora_rl import supervisor as sup
from reliquary.lora_rl.keys import loop_key, secret_fingerprint
from reliquary.lora_rl.status import RUNNER_STATUS_KEY, LoopStatus, loop_key_path

SECRET = b"s" * 32
GATEWAY = "https://gw.example"
DAPO = "reliquary_dapo_math_v1"


def _registry(*names: str) -> dict:
    return {"schema": "reliquary/env-catalog/v1", "environments": [
        {"name": n, "version": f"customer:reliquary/{n}@" + "a" * 64, "kind": "single_turn", "rows": []}
        for n in names]}


@pytest.fixture(autouse=True)
def served_registry(tmp_path, monkeypatch):
    """The host serves the env registry (mandatory for managed loops)."""
    path = tmp_path / "env-catalog.json"
    path.write_text(json.dumps(_registry(DAPO)))
    monkeypatch.setenv("RELIQUARY_ENV_CATALOG_FILE", str(path))
    return path


def _row(task_id: str) -> dict:
    return {"task_id": task_id, "model": "Qwen/Qwen3-8B", "model_revision": "a" * 40, "account": "acct",
            "deadline_at": 1e9, "max_tokens": 10_000_000, "loop_stop_requested_at": None,
            "lora": {"gateway_url": GATEWAY, "renderer": "qwen3",
                     "environments": [{"name": "reliquary_dapo_math_v1", "share_bps": 10000,
                                       "max_new_tokens": 4096}],
                     "training": {"group_size": 8, "groups_per_batch": 16, "learning_rate": 1e-5,
                                  "lora_rank": 32, "max_completion_tokens": 4096, "temperature": 1.0}}}


class FakeAdmin:
    def __init__(self, *task_ids: str) -> None:
        self.task_ids = list(task_ids)
        self.stops: dict[str, float] = {}           # task -> loop_stop_requested_at

    def json(self, method: str, path: str, body=None) -> dict:
        assert (method, path) == ("GET", "/admin/v1/training/lora")
        return {"orders": [{**_row(t), "loop_stop_requested_at": self.stops.get(t)} for t in self.task_ids]}


class FakeProc:
    def __init__(self) -> None:
        self.code: int | None = None
        self.terminated = self.killed = False

    def poll(self):
        return self.code

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


class FakeSpawn:
    def __init__(self, clock) -> None:
        self.clock, self.calls = clock, []

    def __call__(self, spec_path: Path, key: str) -> FakeProc:
        proc = FakeProc()
        self.calls.append((self.clock(), Path(spec_path), key, proc))
        return proc

    @property
    def last(self) -> FakeProc:
        return self.calls[-1][3]


class Clock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class Bucket:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    async def put(self, key, body, content_type, cache_control) -> None:
        self.objects[key] = body

    async def get(self, key):
        return self.objects.get(key)

    def json(self, key):
        return json.loads(self.objects[key])


class Rig:
    def __init__(self, tmp_path: Path, *task_ids: str, gateway: bool = True, secret: bytes | None = SECRET) -> None:
        self.tmp = tmp_path
        self.clock = Clock()
        self.admin = FakeAdmin(*task_ids)
        self.spawn = FakeSpawn(self.clock)
        self.bucket = Bucket()
        self.gateway = gateway
        self.socket = tmp_path / "grader.sock"
        self.state = tmp_path / "state"
        self.batch = 0
        self.step_key = "progress/batch"
        self.sup = sup.LoraLoopSupervisor(
            self.admin, self.spawn, state_dir=self.state, secret=secret, admin_url="http://127.0.0.1:8790",
            admin_secret="a" * 32, put=self.bucket.put, get=self.bucket.get,
            gateway_ok=lambda url: self.gateway, grader_socket=self.socket, clock=self.clock)

    def tick(self, at: float) -> None:
        self.clock.now = at
        self.sup.tick()

    def row(self, task_id: str, sampled: int | None = None, batch: int | None = None) -> None:
        log = self.state / task_id
        log.mkdir(parents=True, exist_ok=True)
        row = {self.step_key: self.batch if batch is None else batch, "env/all/reward/total": 0.5}
        if sampled is not None:
            row["tokens/cumulative/sampled"] = sampled
        if batch is None:
            self.batch += 1
        with open(log / "metrics.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    def checkpoint(self, task_id: str, sampled: int) -> None:
        log = self.state / task_id
        log.mkdir(parents=True, exist_ok=True)
        record = {"name": f"{self.batch:06d}", "batch": self.batch, "state_path": "tinker://x/state",
                  "cumulative_tokens": {"sampled": sampled}}
        with open(log / "checkpoints.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")

    def status(self, task_id: str) -> LoopStatus:
        return LoopStatus.from_document(self.bucket.json(loop_key_path(task_id)))


def test_starts_one_loop_per_listed_order(tmp_path):
    rig = Rig(tmp_path, "order-tinker-a", "order-tinker-b")
    rig.tick(0)
    assert sorted(p.parent.name for _, p, _, _ in rig.spawn.calls) == ["order-tinker-a", "order-tinker-b"]
    assert {k for _, _, k, _ in rig.spawn.calls} == {loop_key(SECRET, "order-tinker-a"),
                                                     loop_key(SECRET, "order-tinker-b")}
    rig.tick(15)
    assert len(rig.spawn.calls) == 2
    assert rig.status("order-tinker-a").state == "starting"


def test_pod_loss_then_resume_not_counted(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.row(task)
    rig.tick(30)
    assert rig.status(task).state == "running"
    rig.row(task)
    rig.gateway = False
    rig.spawn.last.code = 1
    for t in range(100, 400, 30):
        rig.tick(t)
        assert len(rig.spawn.calls) == 1
    assert rig.status(task).state == "waiting_gateway"
    rig.gateway = True
    rig.tick(400)
    assert len(rig.spawn.calls) == 2 and rig.spawn.calls[1][0] >= 400
    rig.tick(430)
    rig.row(task)
    rig.tick(470)
    status = rig.status(task)
    assert status.failures == []
    assert status.restarts == [100.0]
    assert status.outages == [(100.0, 470.0)]
    assert status.state == "running"
    assert len(rig.spawn.calls) == 2


def test_waiting_gateway_never_gives_up(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task, gateway=False)
    for t in range(0, 3001, 30):
        rig.tick(t)
    status = rig.status(task)
    assert status.state == "waiting_gateway"
    assert rig.spawn.calls == []
    assert status.failures == []


def _fail_attempts(rig: Rig, task: str, starts: list[float]) -> None:
    for start in starts:
        rig.tick(start)
        if rig.spawn.calls and rig.spawn.last.code is None:
            rig.spawn.last.code = 1
            rig.tick(start + 30)


def test_gives_up_after_three_failed_restarts(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    _fail_attempts(rig, task, [0, 600, 1200])
    status = rig.status(task)
    assert len(rig.spawn.calls) == 3
    assert status.state == "gave_up" and status.reason == "restarts"
    rig.tick(5000)
    assert len(rig.spawn.calls) == 3

    other = Rig(tmp_path / "other", task)
    _fail_attempts(other, task, [0, 600, 3700])
    assert len(other.spawn.calls) == 3
    assert other.status(task).state != "gave_up"
    assert len(other.status(task).failures) == 3


def test_crash_after_progress_not_counted(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.row(task)
    rig.spawn.last.code = 1
    rig.tick(30)
    status = rig.status(task)
    assert status.failures == [] and status.restarts == [30.0]
    assert len(rig.spawn.calls) == 1
    rig.tick(45)
    assert len(rig.spawn.calls) == 1
    rig.tick(60)
    assert len(rig.spawn.calls) == 2


def test_replayed_tokens_from_records(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.checkpoint(task, 100_000)
    rig.row(task, sampled=120_000)
    rig.spawn.last.code = 1
    rig.tick(30)
    assert rig.status(task).replayed_tokens == 20_000


def test_replay_not_counted_twice_for_the_same_rows(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.checkpoint(task, 100_000)
    rig.row(task, sampled=120_000)
    rig.spawn.last.code = 1
    rig.tick(30)
    rig.tick(60)
    rig.spawn.last.code = 1                  # the resumed attempt dies before a row of its own
    rig.tick(90)
    assert rig.status(task).replayed_tokens == 20_000


def test_done_on_exit_zero(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.spawn.last.code = 0
    rig.tick(30)
    assert rig.status(task).state == "done"
    rig.tick(1000)
    assert len(rig.spawn.calls) == 1


def test_final_save_failed_is_done_with_reason(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.spawn.last.code = 3
    rig.tick(30)
    status = rig.status(task)
    assert (status.state, status.reason) == ("done", "final_save_failed")
    rig.tick(1000)
    assert len(rig.spawn.calls) == 1


def test_runner_status_reflects_socket(tmp_path):
    rig = Rig(tmp_path, "order-tinker-a")
    rig.socket.write_text("")
    rig.tick(0)
    runner = rig.bucket.json(RUNNER_STATUS_KEY)
    assert runner["grader_socket"] is True
    assert runner["running"] == 1 and runner["limit"] == 4
    assert runner["available"] is True and runner["written_at"] == 0
    assert runner["key_fingerprint"] == secret_fingerprint(SECRET)       # the markets compare theirs to it
    rig.socket.unlink()
    rig.tick(15)
    assert rig.bucket.json(RUNNER_STATUS_KEY)["grader_socket"] is False


def test_runner_status_reports_the_sandbox(tmp_path):
    rig = Rig(tmp_path, "order-tinker-a")
    rig.tick(0)
    assert rig.bucket.json(RUNNER_STATUS_KEY)["sandbox"] is False
    on = sup.LoraLoopSupervisor(
        rig.admin, rig.spawn, state_dir=rig.state, secret=SECRET, admin_url="http://127.0.0.1:8790",
        admin_secret="a" * 32, put=rig.bucket.put, get=rig.bucket.get, gateway_ok=lambda url: True,
        grader_socket=rig.socket, clock=rig.clock, sandbox=True)
    on.tick()
    assert rig.bucket.json(RUNNER_STATUS_KEY)["sandbox"] is True


def test_sandbox_ready_needs_the_key_and_the_hub(monkeypatch):
    from reliquary.customer_env import hub

    import importlib.util

    monkeypatch.setattr("reliquary.sandbox.orchestrator.key_problem", lambda environ: None)
    monkeypatch.setattr(hub, "hub", lambda: object())
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(importlib, "import_module", lambda name: object())
    assert sup.sandbox_ready({"RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE": "/k"}) is True
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "reliquary_sandbox" else object())
    assert sup.sandbox_ready({"RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE": "/k"}) is False
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert sup.sandbox_ready({}) is False
    monkeypatch.setattr(hub, "hub", lambda: None)
    assert sup.sandbox_ready({"RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE": "/k"}) is False


def test_sandbox_ready_needs_the_hub_s_task_resolvers(monkeypatch):
    import importlib
    import importlib.util

    from reliquary.customer_env import hub

    monkeypatch.setattr("reliquary.sandbox.orchestrator.key_problem", lambda environ: None)
    monkeypatch.setattr(hub, "hub", lambda: object())
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert set(sup.SANDBOX_RESOLVERS) == {
        "reliquary_sandbox_verifiers.customer_harbor", "reliquary_sandbox_verifiers.customer",
        "reliquary_sandbox_verifiers.customer_openenv", "reliquary_sandbox.customer_versions"}
    keyed = {"RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE": "/k"}
    for missing in sup.SANDBOX_RESOLVERS:
        def import_module(name, missing=missing):
            if name == missing:
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return object()

        monkeypatch.setattr(importlib, "import_module", import_module)
        reason = sup.sandbox_refusal(keyed)
        assert reason is not None and missing in reason
        assert sup.sandbox_ready(keyed) is False
    monkeypatch.setattr(importlib, "import_module", lambda name: object())
    assert sup.sandbox_refusal(keyed) is None
    assert "RELIQUARY_SANDBOX_VALIDATOR_KEY" in sup.sandbox_refusal({})
    monkeypatch.setattr(hub, "hub", lambda: None)
    assert "envhub" in sup.sandbox_refusal(keyed)


def test_runner_status_says_why_the_sandbox_is_off(tmp_path):
    rig = Rig(tmp_path, "order-tinker-a")
    off = sup.LoraLoopSupervisor(
        rig.admin, rig.spawn, state_dir=rig.state, secret=SECRET, admin_url="http://127.0.0.1:8790",
        admin_secret="a" * 32, put=rig.bucket.put, get=rig.bucket.get, gateway_ok=lambda url: True,
        grader_socket=rig.socket, clock=rig.clock, sandbox=False,
        sandbox_reason="reliquary_sandbox_verifiers.customer_harbor is not importable")
    off.tick()
    runner = rig.bucket.json(RUNNER_STATUS_KEY)
    assert runner["sandbox"] is False and "customer_harbor" in runner["sandbox_reason"]


def test_split_sessions_fills_the_small_needs_first():
    assert sup.split_sessions(96, {"a": 32, "b": 512}) == {"a": 32, "b": 64}
    assert sup.split_sessions(96, {"a": 512, "b": 512}) == {"a": 48, "b": 48}
    assert sup.split_sessions(96, {"a": 10}) == {"a": 10}
    assert sup.split_sessions(96, {}) == {}


AGENTIC = "customer:acct/tools@" + "c" * 64


class AgenticAdmin(FakeAdmin):
    def __init__(self, *task_ids, agentic=()):
        super().__init__(*task_ids)
        self.agentic = set(agentic)

    def json(self, method, path, body=None):
        answer = super().json(method, path, body)
        for row in answer["orders"]:
            if row["task_id"] in self.agentic:
                row["lora"] = {**row["lora"], "environments": [
                    {"name": AGENTIC, "share_bps": 10000, "max_new_tokens": 1024, "max_turns": 8,
                     "episode": {"episode": {"max_turns": 8, "max_tokens_per_turn": 1024,
                                             "max_episode_tokens": 8192}}}]}
        return answer


def test_supervisor_splits_the_session_budget_across_agentic_loops(tmp_path):
    rig = Rig(tmp_path)
    admin = AgenticAdmin("order-tinker-a", "order-tinker-b", "order-tinker-c",
                         agentic=("order-tinker-a", "order-tinker-b"))
    s = sup.LoraLoopSupervisor(
        admin, rig.spawn, state_dir=rig.state, secret=SECRET, admin_url="http://127.0.0.1:8790",
        admin_secret="a" * 32, put=rig.bucket.put, get=rig.bucket.get, gateway_ok=lambda url: True,
        grader_socket=rig.socket, clock=rig.clock, sandbox=True, sessions_max=96)
    s.tick()

    def cap(task):
        return json.loads((rig.state / task / sup.SESSIONS_FILE).read_text())["cap"]

    assert cap("order-tinker-a") == cap("order-tinker-b") == 48        # each needs 2 x 16 x 8
    assert not (rig.state / "order-tinker-c" / sup.SESSIONS_FILE).exists()
    admin.task_ids.remove("order-tinker-a")
    rig.clock.now = 100
    s.tick()
    rig.clock.now = 200
    for _, path, _, proc in rig.spawn.calls:
        if path.parent.name == "order-tinker-a":
            proc.code = 0
    s.tick()
    assert cap("order-tinker-b") == 96


def test_no_secret_runs_nothing_and_says_so(tmp_path):
    rig = Rig(tmp_path, "order-tinker-a", secret=None)
    rig.tick(0)
    runner = rig.bucket.json(RUNNER_STATUS_KEY)
    assert runner["available"] is False and runner["reason"] == "loop_key_secret_unset"
    assert runner["key_fingerprint"] is None
    assert rig.spawn.calls == []


def test_key_not_written_to_disk(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.row(task)
    rig.tick(15)
    key = loop_key(SECRET, task).encode()
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files and not any(key in p.read_bytes() for p in files)
    spec = rig.state / task / "spec.json"
    assert stat.S_IMODE(os.stat(spec).st_mode) == 0o600


def test_unlisted_order_is_terminated_then_killed(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    proc = rig.spawn.last
    rig.admin.task_ids = []
    rig.tick(15)
    assert proc.terminated and not proc.killed
    assert rig.status(task).state == "stopping"
    rig.tick(74)
    assert not proc.killed
    rig.tick(75)
    assert proc.killed
    proc.code = -9
    rig.tick(90)
    rig.tick(105)
    assert len(rig.spawn.calls) == 1


def test_admin_unreachable_keeps_loops(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)

    def down(method, path, body=None):
        raise OSError("admin down")

    rig.admin.json = down
    rig.tick(15)
    assert not rig.spawn.last.terminated


def test_restart_of_the_supervisor_keeps_the_record(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.checkpoint(task, 100)
    rig.row(task, sampled=150)
    rig.spawn.last.code = 1
    rig.tick(30)
    again = sup.LoraLoopSupervisor(
        rig.admin, rig.spawn, state_dir=rig.state, secret=SECRET, admin_url="http://127.0.0.1:8790",
        admin_secret="a" * 32, put=rig.bucket.put, get=rig.bucket.get, gateway_ok=lambda url: True,
        grader_socket=rig.socket, clock=rig.clock)
    rig.clock.now = 100
    again.tick()
    status = rig.status(task)
    assert status.restarts == [30.0] and status.replayed_tokens == 50
    assert status.outages == [(30.0, 100.0)]                  # still open: published up to now
    rig.row(task)
    rig.clock.now = 130
    again.tick()
    assert rig.status(task).outages == [(30.0, 130.0)] and rig.status(task).state == "running"


def test_subprocess_spawn_passes_the_key_in_env_only(tmp_path, monkeypatch):
    seen = {}

    class Popen:
        def __init__(self, argv, env, **kwargs):
            seen["argv"], seen["env"] = argv, env

    monkeypatch.setattr(sup.subprocess, "Popen", Popen)
    spawn = sup.subprocess_spawn(tmp_path, {"PATH": "/bin", "RELIQUARY_LORA_LOOP_KEY_SECRET": "x" * 32,
                                            "RELIQUARY_ADMIN_SECRET": "y" * 32})
    spec = tmp_path / "order-tinker-a" / "spec.json"
    spec.parent.mkdir()
    spawn(spec, "tml-key")
    assert seen["argv"][1:] == ["-m", "reliquary.lora_rl.loop", "--spec", str(spec)]
    assert seen["env"]["TINKER_API_KEY"] == "tml-key"
    assert "RELIQUARY_LORA_LOOP_KEY_SECRET" not in seen["env"] and "RELIQUARY_ADMIN_SECRET" not in seen["env"]
    assert (tmp_path / "order-tinker-a.log").exists()


@pytest.mark.parametrize("code, ok", [(200, True), (503, False), (None, False)])
def test_http_gateway_ok(monkeypatch, code, ok):
    import httpx

    def get(url, timeout):
        assert url == "https://gw.example/api/v1/healthz"
        if code is None:
            raise httpx.ConnectError("down")
        return httpx.Response(code)

    monkeypatch.setattr(sup.httpx, "get", get)
    assert sup.http_gateway_ok("https://gw.example/") is ok


def test_resume_that_only_redoes_logged_batches_is_a_failed_restart(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    for _ in range(3):
        rig.row(task, sampled=1000)
    rig.checkpoint(task, 800)               # at batch 3
    rig.row(task, sampled=1300)             # batch 3
    rig.spawn.last.code = 1
    rig.tick(30)
    assert rig.status(task).failures == []  # the first attempt moved the run on
    for start in (60, 150, 300):
        rig.tick(start)
        rig.row(task, sampled=1300, batch=3)          # the resume re-does batch 3, then dies again
        rig.spawn.last.code = 1
        rig.tick(start + 30)
    status = rig.status(task)
    assert status.failures == [90.0, 180.0, 330.0]
    assert (status.state, status.reason) == ("gave_up", "restarts")
    rig.tick(2000)
    assert len(rig.spawn.calls) == 4


def test_resume_with_a_new_checkpoint_is_progress(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.row(task)
    rig.row(task)
    rig.spawn.last.code = 1
    rig.tick(30)
    rig.tick(60)
    rig.row(task, batch=1)                  # re-done ...
    rig.checkpoint(task, 10)                # ... and saved
    rig.spawn.last.code = 1
    rig.tick(90)
    assert rig.status(task).failures == []


def test_supervisor_restart_credits_the_running_loop_it_killed(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.checkpoint(task, 100)
    rig.row(task, sampled=150)
    rig.tick(30)
    assert rig.status(task).state == "running"
    again = sup.LoraLoopSupervisor(
        rig.admin, rig.spawn, state_dir=rig.state, secret=SECRET, admin_url="http://127.0.0.1:8790",
        admin_secret="a" * 32, put=rig.bucket.put, get=rig.bucket.get, gateway_ok=lambda url: True,
        grader_socket=rig.socket, clock=rig.clock)
    rig.clock.now = 100
    again.tick()
    status = rig.status(task)
    assert len(rig.spawn.calls) == 2
    assert status.restarts == [30.0] and status.replayed_tokens == 50 and status.failures == []
    assert status.outages == [(30.0, 100.0)]
    rig.row(task, sampled=160)
    rig.clock.now = 130
    again.tick()
    status = rig.status(task)
    assert status.outages == [(30.0, 130.0)] and status.state == "running" and status.replayed_tokens == 50


def test_live_loop_killed_when_its_gateway_is_lost(tmp_path):
    # the SDK retries a lost pod's requests for up to 2 h: the supervisor ends the stuck loop itself
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.row(task)
    rig.tick(15)
    proc = rig.spawn.last
    assert rig.status(task).state == "running"
    rig.gateway = False
    rig.tick(100)                                # first failed probe: the loss
    rig.tick(115)
    assert not proc.terminated
    rig.tick(130)                                # 30 s down: killed, the outage open since the loss
    assert proc.terminated and not proc.killed
    status = rig.status(task)
    assert status.state == "waiting_gateway"
    assert status.outages == [(100.0, 130.0)]
    proc.code = -15
    rig.tick(145)
    status = rig.status(task)
    assert status.failures == [] and status.restarts == [145.0]
    for t in range(160, 600, 15):
        rig.tick(t)
    assert len(rig.spawn.calls) == 1
    rig.gateway = True
    rig.tick(600)
    assert len(rig.spawn.calls) == 2
    rig.row(task)
    rig.tick(615)
    status = rig.status(task)
    assert status.outages == [(100.0, 615.0)] and status.failures == [] and status.state == "running"


def test_a_short_gateway_blip_leaves_the_loop(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.row(task)
    rig.tick(15)
    rig.gateway = False
    rig.tick(30)
    rig.tick(45)
    rig.gateway = True
    rig.tick(60)
    rig.gateway = False
    rig.tick(75)
    rig.tick(90)                                 # down 15 s since the last loss: not yet
    assert not rig.spawn.last.terminated
    assert rig.status(task).outages == [] and rig.status(task).state == "running"


def test_a_loop_killed_for_a_lost_gateway_is_not_a_failed_restart(tmp_path):
    # the gateway is back when the exit is read, and the attempt never progressed: still not counted
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.gateway = False
    rig.tick(15)
    rig.tick(45)
    assert rig.spawn.last.terminated
    rig.gateway = True
    rig.spawn.last.code = -15
    rig.tick(60)
    status = rig.status(task)
    assert status.failures == [] and status.restarts == [60.0]
    assert status.outages == [(15.0, 60.0)]


def test_a_lost_loop_that_ignores_sigterm_is_killed(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.gateway = False
    rig.tick(15)
    rig.tick(45)
    proc = rig.spawn.last
    assert proc.terminated and not proc.killed
    rig.gateway = True                           # back, but the kill is already under way
    rig.tick(90)
    assert not proc.killed
    rig.tick(45 + sup.KILL_AFTER_S)
    assert proc.killed


def test_a_stop_requested_before_the_start_never_starts_the_loop(tmp_path):
    """2026-12-15: an order cancelled before its loop started still got one (it ran a step before stopping)."""
    rig = Rig(tmp_path, "order-tinker-a", "order-tinker-b")
    rig.admin.stops["order-tinker-a"] = 1.0
    rig.tick(0)
    rig.tick(15)
    assert [p.parent.name for _, p, _, _ in rig.spawn.calls] == ["order-tinker-b"]
    status = rig.status("order-tinker-a")
    assert status.state == "done" and status.reason == "stopped_before_start"
    # A restarted supervisor keeps it stopped.
    again = Rig(tmp_path, "order-tinker-a")
    again.bucket, again.state = rig.bucket, rig.state
    again.sup._get, again.sup._put = rig.bucket.get, rig.bucket.put
    again.admin.stops["order-tinker-a"] = 1.0
    again.tick(30)
    assert again.spawn.calls == [] and again.status("order-tinker-a").state == "done"


def test_a_stop_requested_during_a_restart_backoff_is_not_restarted(tmp_path):
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.tick(0)
    rig.spawn.last.code = 1
    rig.tick(15)                                     # exited: a restart is due after the backoff
    assert rig.status(task).state == "starting"
    rig.admin.stops[task] = 20.0
    rig.tick(30)
    rig.tick(600)
    assert len(rig.spawn.calls) == 1
    status = rig.status(task)
    assert status.state == "done" and status.reason == "stopped_before_start"
    assert status.outages == [(15.0, 30.0)]          # its outage closed at the stop


def test_async_step_zero_then_final_save_without_new_metrics(tmp_path):
    from reliquary.lora_rl.loop import _resume_batch
    from reliquary.shared.training_outputs import metrics_key

    task = "order-tinker-async"
    rig = Rig(tmp_path, task)
    rig.tick(1)
    directory = rig.state / task
    (directory / "metrics.jsonl").write_text(
        '{"step":7}\n{"training_client/step":0,"env/all/reward/total":0}\n{"step":18}\n')
    rig.tick(20)
    assert rig.status(task).state == "running"
    assert _resume_batch(directory) == 1
    assert rig.bucket.json(metrics_key(task))["metrics"][0]["values"]["train/reward"] == 0
    records = [{"batch": 99, "sampler_path": "private"},
               {"batch": 1, "state_path": "private"}, {"batch": 1, "final": True, "state_path": "private"}]
    (directory / "checkpoints.jsonl").write_text("\n".join(map(json.dumps, records)))
    rig.tick(35)
    result = rig.bucket.json(metrics_key(task))
    assert result["adapter_saves"] == [{"batch": 1, "final": True}]
    assert "private" not in json.dumps(result)


def test_no_served_registry_starts_no_loop_and_says_so(tmp_path, served_registry, monkeypatch, caplog):
    caplog.set_level("INFO", logger=sup.__name__)
    monkeypatch.delenv("RELIQUARY_ENV_CATALOG_FILE")
    rig = Rig(tmp_path, "order-tinker-a")
    rig.tick(0)
    rig.tick(15)
    assert rig.spawn.calls == []
    runner = rig.bucket.json(RUNNER_STATUS_KEY)
    assert runner["available"] is False and runner["reason"] == "registry_unavailable"
    assert caplog.text.count("no managed loop starts") == 1              # logged once, not each tick
    rig.admin.stops["order-tinker-a"] = 20.0                               # a stop is still honoured
    rig.admin.task_ids.append("order-tinker-b")
    rig.tick(20)
    assert rig.status("order-tinker-a").state == "done" and rig.spawn.calls == []
    served_registry.write_text("not json")                                # unreadable: the same
    monkeypatch.setenv("RELIQUARY_ENV_CATALOG_FILE", str(served_registry))
    rig.tick(30)
    assert rig.spawn.calls == []
    served_registry.write_text(json.dumps(_registry(DAPO)))
    rig.tick(45)
    assert [p.parent.name for _, p, _, _ in rig.spawn.calls] == ["order-tinker-b"]
    assert rig.bucket.json(RUNNER_STATUS_KEY)["available"] is True


def test_an_order_on_an_env_the_registry_does_not_serve_is_not_started(tmp_path, served_registry, caplog):
    caplog.set_level("INFO", logger=sup.__name__)
    served_registry.write_text(json.dumps(_registry("reliquary_code_v1")))
    rig = Rig(tmp_path, "order-tinker-a")
    rig.tick(0)
    rig.tick(15)
    assert rig.spawn.calls == []
    status = rig.status("order-tinker-a")
    assert status.state == "starting" and status.reason == "environment_not_in_registry"
    assert caplog.text.count(DAPO) == 1                                   # named once in the log
    assert rig.bucket.json(RUNNER_STATUS_KEY)["available"] is True        # other orders still run
    served_registry.write_text(json.dumps(_registry(DAPO)))               # the next sync serves it
    rig.tick(30)
    assert len(rig.spawn.calls) == 1 and rig.status("order-tinker-a").reason is None


def test_customer_versions_need_no_catalog_entry(tmp_path, served_registry):
    served_registry.write_text(json.dumps(_registry()))
    rig = Rig(tmp_path)
    admin = AgenticAdmin("order-tinker-a", agentic=("order-tinker-a",))
    s = sup.LoraLoopSupervisor(
        admin, rig.spawn, state_dir=rig.state, secret=SECRET, admin_url="http://127.0.0.1:8790",
        admin_secret="a" * 32, put=rig.bucket.put, get=rig.bucket.get, gateway_ok=lambda url: True,
        grader_socket=rig.socket, clock=rig.clock, sandbox=True)
    s.tick()
    assert len(rig.spawn.calls) == 1


def test_cookbook_rows_logged_as_step_count_as_progress(tmp_path):
    # The async loop logs ``training_client/step``, not ``progress/batch``: a loop that trains is running, not starting.
    task = "order-tinker-a"
    rig = Rig(tmp_path, task)
    rig.step_key = "training_client/step"
    rig.tick(0)
    rig.row(task)
    rig.row(task)
    rig.tick(30)
    status = rig.status(task)
    assert (status.state, status.step, status.outages) == ("running", 1, [])
    rig.spawn.last.code = 1                                   # it exits: the exit is noted with its step
    rig.tick(60)
    exits = [json.loads(line) for line in (rig.state / task / sup.EXITS_FILE).read_text().splitlines()]
    assert exits == [{"at": 60.0, "code": 1, "cause": "exit", "step": 1}]
