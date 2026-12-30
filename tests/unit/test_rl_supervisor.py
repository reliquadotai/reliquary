"""The controller supervisor: one RL controller per training task, and the map file the front reads."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from reliquary.validator.rl_supervisor import Supervisor, subprocess_spawn  # noqa: F401


class Proc:
    def __init__(self) -> None:
        self.code: int | None = None
        self.signals: list[str] = []

    def poll(self):
        return self.code

    def terminate(self) -> None:
        self.signals.append("term")

    def kill(self) -> None:
        self.signals.append("kill")
        self.code = -9


class Rig:
    def __init__(self, tmp_path, **kwargs) -> None:
        self.now = 1000.0
        self.entries: dict = {}
        self.final: set[str] = set()
        self.spawned: list[tuple[str, int]] = []
        self.procs: dict[str, Proc] = {}
        self.map_path = tmp_path / "map.json"
        self.sup = Supervisor(lambda: self.entries, self.spawn, ports=range(9100, 9103), map_path=self.map_path,
                              clock=lambda: self.now, final_of=lambda entry: entry.task_id in self.final, **kwargs)

    def spawn(self, task_id: str, port: int, entry=None) -> Proc:
        self.spawned.append((task_id, port))
        self.procs[task_id] = Proc()
        return self.procs[task_id]

    def add(self, task_id: str, *, status: str = "active", training: bool = True) -> None:
        self.entries[task_id] = SimpleNamespace(task_id=task_id, status=status,
                                                params={"training_order": {}} if training else {})

    def map(self) -> dict:
        return json.loads(self.map_path.read_text())


def test_a_second_supervisor_on_the_same_state_dir_is_refused(tmp_path):
    from reliquary.validator.rl_supervisor import StateLocked, lock_state_dir

    first = lock_state_dir(tmp_path)
    with pytest.raises(StateLocked):
        lock_state_dir(tmp_path)
    first.close()
    lock_state_dir(tmp_path).close()


GUMBEL = "qwen35-4b-reliquary-suite-v10-gumbel-dev1"


def _spawned(monkeypatch, tmp_path, entry, env=None):
    seen = {}
    monkeypatch.setattr("subprocess.Popen", lambda cmd, **kw: seen.update(cmd=cmd, env=kw["env"]) or Proc())
    base = {"PATH": "/bin", "RELIQUARY_RL_TRAINER_TOKEN": "s" * 32, "RELIQUARY_RL_TRAINER_BIND": "127.0.0.1:8889",
            "RELIQUARY_STATE_DIR": "/root/shared", **(env or {})}
    subprocess_spawn(["reliquary", "validate"], tmp_path, base)(entry.task_id, 9100, entry)
    return seen


def _entry(task_id, profile_id=GUMBEL, contract=None):
    return SimpleNamespace(task_id=task_id, status="active", params={"training_order": {}}, profile_id=profile_id,
                           contract=contract)


# ---- LoRA market phase 1: one market process per base --------------------------------------------------------

def _q4(entry):
    return "base:Q4@r" if entry.task_id.startswith("q4") else None


def test_supervisor_stops_base_process_when_no_task_left(tmp_path):
    rig = Rig(tmp_path, base_market_of=_q4)
    rig.add("q4-a")
    rig.add("q4-b")
    rig.sup.tick()
    rig.add("q4-a", status="retired")
    rig.final.add("q4-a")
    rig.sup.tick()
    assert rig.procs["base:Q4@r"].signals == [] and set(rig.map()["tasks"]) == {"q4-b"}
    rig.add("q4-b", status="retired")
    rig.final.add("q4-b")
    rig.sup.tick()
    assert rig.procs["base:Q4@r"].signals == ["term"] and rig.map()["tasks"] == {}


def test_base_process_restarts_after_death(tmp_path):
    rig = Rig(tmp_path, base_market_of=_q4)
    rig.add("q4-a")
    rig.sup.tick()
    rig.procs["base:Q4@r"].code = 1
    rig.sup.tick()
    rig.now += 3600
    rig.sup.tick()
    assert [s for s in rig.spawned if s[0] == "base:Q4@r"] == [("base:Q4@r", 9100), ("base:Q4@r", 9100)]


def test_base_market_command(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr("subprocess.Popen", lambda cmd, **kw: seen.update(cmd=cmd, env=kw["env"]) or Proc())
    subprocess_spawn(["reliquary", "validate", "--wallet-name", "w"], tmp_path, {"PATH": "/bin"})(
        "base:Qwen/Qwen4-35B-A3B@c93e", 9100, None)
    cmd = seen["cmd"]
    assert cmd[1:4] == ["-m", "reliquary.base_market", "serve"]
    assert cmd[cmd.index("--model-id") + 1] == "Qwen/Qwen4-35B-A3B" and cmd[cmd.index("--revision") + 1] == "c93e"
    assert cmd[cmd.index("--port") + 1] == "9100" and cmd[cmd.index("--wallet-name") + 1] == "w"


def test_only_a_listed_bases_market_may_open_sandbox_sessions(tmp_path, monkeypatch):
    """A base off the list has a market only to close its retired orders' bills: it plays no episode."""
    from reliquary.sandbox.orchestrator import orchestrator_status

    env = {"RELIQUARY_BASE_MARKETS": "Qwen/Qwen4-35B-A3B", "RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE": "/keys/sandbox.pem",
           "RELIQUARY_SANDBOX_VALIDATOR_KEY_ID": "k1", "R2_BUCKET_ID": "bucket"}
    given = {}
    for base in ("Qwen/Qwen4-35B-A3B@c93e", "Qwen/Qwen3-8B@b968"):
        monkeypatch.setattr("subprocess.Popen", lambda cmd, **kw: given.update({base: kw["env"]}) or Proc())
        subprocess_spawn(["reliquary", "validate"], tmp_path, env)(f"base:{base}", 9100, None)
    listed, unlisted = given.values()
    assert listed == env
    assert unlisted["R2_BUCKET_ID"] == "bucket", "all it settles with"
    assert orchestrator_status(unlisted, hotkey="5V") == (None, {"enabled": False, "reason": "no sandbox key settings"})


def test_the_default_task_is_an_active_one_before_a_retired_one_still_closing(tmp_path):
    rig = Rig(tmp_path, standing_bases=("base:Q4@r",),
              base_market_of=lambda e: "base:old@r" if e.task_id.startswith("old") else "base:Q4@r")
    rig.add("old", status="retired")           # the first task seen, closing: its base has left the list
    rig.add("other", status="retired")         # closing too, on a served base
    rig.add("today")
    rig.add("tomorrow")
    rig.sup.tick()
    assert rig.map()["default"] == "today" and "old" in rig.map()["tasks"]
    rig.add("today", status="retired")
    rig.sup.tick()
    assert rig.map()["default"] == "today", "kept while it closes"
    rig.final.add("today")
    rig.sup.tick()
    assert rig.map()["default"] == "tomorrow"
    rig.add("tomorrow", status="retired")
    rig.final.add("tomorrow")
    rig.sup.tick()
    assert set(rig.map()["tasks"]) == {"old", "other"}
    assert rig.map()["default"] == "other", "none active: a served base's first"


def test_base_markets_from_env_only_lists_named_bases():
    from reliquary.tinker_market.task import build_tinker_task_entry
    from reliquary.validator.rl_supervisor import base_market_from_env

    q4 = build_tinker_task_entry(task_id="order-tinker-a", job_id="order-tinker-a", model_id="Qwen/Qwen4-35B-A3B",
                                 model_revision="c93e", cap=0.05)
    q8 = build_tinker_task_entry(task_id="order-tinker-b", job_id="order-tinker-b", model_id="Qwen/Qwen3-8B",
                                 model_revision="b968", cap=0.05)
    of = base_market_from_env({"RELIQUARY_BASE_MARKETS": "Qwen/Qwen4-35B-A3B"})
    assert of(q4) == "base:Qwen/Qwen4-35B-A3B@c93e" and of(q8) is None
    assert base_market_from_env({})(q4) is None


@pytest.mark.parametrize("listed", ["Qwen/Qwen4-35B-A3B", ""])
@pytest.mark.parametrize("kind", ["tinker", "market"])
def test_a_retired_order_keeps_its_market_until_its_bill_is_final_though_its_base_left_the_list(
        tmp_path, monkeypatch, listed, kind):
    # Without it nobody writes the order's spend summary any more: its bill never turns final, and what its
    # customer reserved stays held.
    from dataclasses import replace

    from reliquary.tinker_market.task import build_tinker_task_entry
    from reliquary.validator import rl_supervisor
    from reliquary.validator.rl_supervisor import base_market_from_env

    rig = Rig(tmp_path, base_market_of=base_market_from_env({"RELIQUARY_BASE_MARKETS": listed}))
    task_id, key = f"order-{kind}-a", "base:Qwen/Qwen3-8B@b968"
    if kind == "tinker":
        entry = build_tinker_task_entry(task_id=task_id, job_id=task_id, model_id="Qwen/Qwen3-8B",
                                        model_revision="b968", cap=0.05)
        rig.entries[task_id] = replace(entry, params={**entry.params, "training_order": {}})
    else:
        monkeypatch.setattr(rl_supervisor, "task_model", lambda e: getattr(e, "model", None))
        rig.add(task_id, training=False)
        rig.entries[task_id].params["base_market"] = True
        rig.entries[task_id].model = {"id": "Qwen/Qwen3-8B", "revision": "b968"}
    rig.sup.tick()
    assert rig.spawned == [], "an active order runs on a listed base only"
    rig.entries[task_id] = (replace(rig.entries[task_id], status="retired") if kind == "tinker"
                            else SimpleNamespace(**{**vars(rig.entries[task_id]), "status": "retired"}))
    rig.sup.tick()
    rig.sup.tick()
    assert rig.spawned == [(key, 9100)] and rig.map()["tasks"][task_id]["port"] == 9100
    assert rig.procs[key].signals == [], "its bill is not final yet"
    rig.final.add(task_id)
    rig.sup.tick()
    assert rig.procs[key].signals == ["term"] and rig.map()["tasks"] == {}
    rig.procs[key].code = 0
    rig.now += 3600
    rig.sup.tick()
    assert len(rig.spawned) == 1, "a final bill starts nothing"


def test_a_bill_still_open_a_day_after_the_order_retired_is_logged_every_hour(tmp_path, caplog):
    # bittensor's import leaves loggers that exist then at CRITICAL (shared/log_levels.py): ask for ERROR here.
    caplog.set_level("ERROR", logger="reliquary.validator.rl_supervisor")
    rig = Rig(tmp_path, base_market_of=lambda e: _q4(e) or ("base:Q4@r" if e.task_id == "old" else None),
              retired_time=lambda e: e.retired)
    for task_id, hours in (("q4-recent", 2), ("old", 30), ("off-market", 48)):
        rig.add(task_id, status="retired")
        rig.entries[task_id].retired = rig.now - hours * 3600
    rig.add("q4-running")

    def alerts():
        said = [r.getMessage() for r in caplog.records if "its bill is still not final" in r.getMessage()]
        caplog.clear()
        return said

    rig.sup.tick()
    first = alerts()
    assert [m.split()[2] for m in first] == ["off-market", "old"], "on a market or not; a recent one is only closing"
    assert "retired 30 h ago" in first[1]
    rig.now += 60
    rig.sup.tick()
    assert alerts() == []
    rig.now += 3600
    rig.final.add("old")
    rig.sup.tick()
    assert [m.split()[2] for m in alerts()] == ["off-market"], "a final bill is no longer logged"
    rig.now += 23 * 3600
    rig.sup.tick()
    assert [m.split()[2] for m in alerts()] == ["off-market", "q4-recent"]


def test_a_market_order_alone_starts_its_base_market(tmp_path, monkeypatch):
    from reliquary.validator import rl_supervisor
    from reliquary.validator.rl_supervisor import base_market_from_env

    monkeypatch.setattr(rl_supervisor, "task_model", lambda e: getattr(e, "model", None))
    rig = Rig(tmp_path, base_market_of=base_market_from_env({"RELIQUARY_BASE_MARKETS": "Qwen/Qwen4-35B-A3B"}))
    for task_id, model in (("order-eval-a", "Qwen/Qwen4-35B-A3B"), ("order-eval-b", "Qwen/Qwen3-8B")):
        rig.add(task_id, training=False)
        rig.entries[task_id].params["base_market"] = True
        rig.entries[task_id].model = {"id": model, "revision": "c93e"}
    rig.add("order-gen-plain", training=False)
    rig.sup.tick()
    rig.sup.tick()
    assert rig.spawned == [("base:Qwen/Qwen4-35B-A3B@c93e", 9100)], "an unlisted base's order starts nothing"
    assert {t: v["port"] for t, v in rig.map()["tasks"].items()} == {"order-eval-a": 9100}


def test_a_listed_base_market_runs_with_no_order_and_is_never_stopped_for_lack_of_one(tmp_path):
    # An adapter uploaded on a base with no live order is load-tested by the base's market: it must run.
    rig = Rig(tmp_path, base_market_of=_q4, standing_bases=("base:Q4@r",))
    rig.sup.tick()
    assert rig.spawned == [("base:Q4@r", 9100)] and rig.map()["tasks"] == {}
    rig.add("q4-a")
    rig.sup.tick()
    assert rig.spawned == [("base:Q4@r", 9100)] and rig.map()["tasks"]["q4-a"]["port"] == 9100
    rig.add("q4-a", status="retired")
    rig.final.add("q4-a")
    rig.sup.tick()
    assert rig.procs["base:Q4@r"].signals == [] and rig.map()["tasks"] == {}


def test_standing_bases_from_env_take_the_registry_revision():
    from reliquary.validator.rl_supervisor import standing_bases_from_env

    assert standing_bases_from_env({"RELIQUARY_BASE_MARKETS": "Qwen/Qwen4-35B-A3B, Org/Unknown"}) == (
        "base:Qwen/Qwen4-35B-A3B@c93e56b88723044caa5fb44d752795e41f7a0cc8",)
    assert standing_bases_from_env({}) == ()


class _Drain:
    """A market order's record store as ``stored_job_counts`` lists it."""

    def __init__(self):
        self.drained = False

    async def read_job(self, job_id):
        return None, None

    async def read_ledgers(self, job_id):
        return None, None

    async def list_submission_ids(self, job_id):
        return ["s1"]

    async def list_verdict_ids(self, job_id):
        return ["s1"] if self.drained else []

    async def read_settlement(self, job_id):
        return ({"settled": ["s1"]} if self.drained else {}), None


def test_a_retired_market_order_turns_final_once_its_job_drained(tmp_path, monkeypatch):
    from reliquary.validator import rl_supervisor
    from reliquary.validator.rl_supervisor import admin_final

    monkeypatch.setattr(rl_supervisor, "task_model", lambda e: getattr(e, "model", None))
    records = _Drain()
    rig = Rig(tmp_path, base_market_of=lambda e: "base:Q4@r")
    rig.sup._final_of = lambda entry: admin_final(entry, records=records)
    rig.add("order-eval-a", training=False)
    entry = rig.entries["order-eval-a"]
    entry.params["base_market"] = True
    entry.job_id, entry.retired_at, entry.model = "order-eval-a", None, {"id": "Q4", "revision": "r"}
    rig.sup.tick()
    assert rig.map()["tasks"]["order-eval-a"]["port"] == 9100
    entry.status, entry.retired_at = "retired", 1000
    assert admin_final(entry, records=records) is False, "no spend summary is asked of a market order"
    rig.sup.tick()
    assert rig.procs["base:Q4@r"].signals == [], "retired, not drained: runs on"
    records.drained = True
    rig.sup.tick()
    assert rig.procs["base:Q4@r"].signals == ["term"] and rig.map()["tasks"] == {}


def test_the_map_lists_every_running_base_even_a_standing_one_with_no_task(tmp_path):
    rig = Rig(tmp_path, base_market_of=_q4, standing_bases=("base:Qwen/Qwen4-35B-A3B@c93e",))
    rig.sup.tick()
    assert rig.map()["tasks"] == {}
    assert rig.map()["bases"] == {"Qwen/Qwen4-35B-A3B@c93e": {"port": 9100, "model": "Qwen/Qwen4-35B-A3B",
                                                              "revision": "c93e"}}


def test_a_retired_market_orders_address_stays_routed_and_unlisted_for_its_leases(tmp_path):
    from reliquary.validator.rl_supervisor import RETIRED_ROUTE_S

    rig = Rig(tmp_path, base_market_of=_q4)
    rig.add("q4-a")
    rig.add("q4-b")
    rig.sup.tick()
    rig.add("q4-a", status="retired")
    rig.final.add("q4-a")
    rig.sup.tick()
    assert set(rig.map()["tasks"]) == {"q4-b"}, "no longer listed"
    assert rig.map()["retired"] == {"q4-a": {"port": 9100}}, "its miners' leases are the market's: still routed"
    del rig.entries["q4-a"]                                      # gone from the registry: the same
    rig.now += RETIRED_ROUTE_S - 1
    rig.sup.tick()
    assert rig.map()["retired"] == {"q4-a": {"port": 9100}}
    rig.now += 2
    rig.sup.tick()
    assert rig.map()["retired"] == {}


def test_a_retired_address_ends_with_its_base_market(tmp_path):
    rig = Rig(tmp_path, base_market_of=_q4)
    rig.add("q4-a")
    rig.sup.tick()
    rig.add("q4-a", status="retired")
    rig.final.add("q4-a")
    rig.sup.tick()
    assert rig.procs["base:Q4@r"].signals == ["term"] and rig.map()["retired"] == {}


def test_a_new_order_is_routed_before_the_old_retired_ones_are_checked(tmp_path, monkeypatch):
    from reliquary.validator import rl_supervisor

    rig = Rig(tmp_path, base_market_of=_q4)
    rig.map_path.write_text(json.dumps({"tasks": {"q4-draining": {"port": 9100}}}))
    rig.sup = Supervisor(lambda: rig.entries, rig.spawn, ports=range(9100, 9103), map_path=rig.map_path,
                         clock=lambda: rig.now, final_of=lambda e: check(e.task_id), base_market_of=_q4)
    for n in range(3):
        rig.add(f"q4-a-old{n}", status="retired")
    rig.add("q4-draining", status="retired")
    rig.add("q4-new")
    elapsed, checks = [0.0], []
    monkeypatch.setattr(rl_supervisor.time, "monotonic", lambda: elapsed[0])

    def check(task_id):
        if task_id != "q4-draining":
            assert set(rig.map()["tasks"]) == {"q4-new", "q4-draining"}, "both routed before any old order's check"
            checks.append(task_id)
            elapsed[0] += rl_supervisor.FINAL_CHECKS_S
        return task_id != "q4-draining"

    for n in range(3):
        rig.sup.tick()
        assert len(checks) == n + 1, "one slow check ends the tick's budget"
    rig.sup.tick()
    assert len(checks) == 3, "an order known final is not checked again"
    assert set(rig.map()["tasks"]) == {"q4-new", "q4-draining"}


class _Checked:
    """A supervisor on kept state: ``checks`` lists the bills it read, and each read takes a whole tick's budget."""

    def __init__(self, tmp_path, monkeypatch) -> None:
        from reliquary.validator import rl_supervisor

        self.rig, self.path, self.checks = Rig(tmp_path), tmp_path / "final-bills.json", []
        self.elapsed, self.ago = 0.0, {}
        monkeypatch.setattr(rl_supervisor.time, "monotonic", lambda: self.elapsed)
        self.restart()

    def restart(self) -> None:
        self.rig.sup = Supervisor(lambda: self.rig.entries, self.rig.spawn, ports=range(9100, 9103),
                                  map_path=self.rig.map_path, clock=lambda: self.rig.now, final_of=self.final_of,
                                  base_market_of=_q4, final_path=self.path,
                                  retired_time=lambda e: self.rig.now - self.ago[e.task_id])
        self.checks.clear()

    def final_of(self, entry) -> bool:
        from reliquary.validator.rl_supervisor import FINAL_CHECKS_S

        self.checks.append(entry.task_id)
        self.elapsed += FINAL_CHECKS_S
        if entry.task_id == "q4-unreadable":
            raise OSError("storage down")
        return entry.task_id in self.rig.final

    def retire(self, task_id: str, retired_at: int | None, *, final: bool = True, training: bool = False,
               ago_s: float = 24 * 3600.0) -> None:
        self.rig.add(task_id, status="retired")
        self.rig.entries[task_id].retired_at, self.ago[task_id] = retired_at, ago_s
        self.rig.entries[task_id].params = {"training_order": {}} if training else {"base_market": True}
        (self.rig.final.add if final else self.rig.final.discard)(task_id)

    def ticks(self, n: int) -> list[str]:
        self.checks.clear()
        for _ in range(n):
            self.rig.sup.tick()
        return list(self.checks)


def test_a_restarted_supervisor_reaches_an_open_bill_without_checking_the_final_ones_again(tmp_path, monkeypatch):
    c = _Checked(tmp_path, monkeypatch)
    for n in range(4):
        c.retire(f"q4-old{n}", 100 + n)
    assert c.ticks(5) == [f"q4-old{n}" for n in range(4)], "one slow check a tick, each made once"
    c.retire("q4-open", 200, final=False)                  # retired while no supervisor ran
    c.restart()
    assert c.ticks(1) == ["q4-open"] and c.rig.map()["tasks"]["q4-open"]["port"] == 9100
    c.rig.final.add("q4-open")
    c.ticks(1)
    c.restart()
    assert c.ticks(2) == [] and c.rig.map()["tasks"] == {}


def test_only_a_bill_seen_final_at_its_retirement_is_kept(tmp_path, monkeypatch):
    c = _Checked(tmp_path, monkeypatch)
    c.retire("q4-final", 100)
    c.retire("q4-open", 101, final=False)
    c.retire("q4-undated", None)
    c.retire("q4-unreadable", 102)
    c.ticks(5)
    assert json.loads(c.path.read_text()) == {"q4-final": 100}
    c.retire("q4-final", 300, final=False)                 # active again since, then retired at another round
    c.restart()
    assert set(c.ticks(5)) == {"q4-final", "q4-open", "q4-undated", "q4-unreadable"}
    assert "q4-final" in c.rig.map()["tasks"], "its new bill is open"


@pytest.mark.parametrize("why", [{"training": True}, {"ago_s": 24 * 3600.0 - 1}])
def test_a_final_bill_that_may_open_again_is_checked_at_each_start(tmp_path, monkeypatch, why):
    c = _Checked(tmp_path, monkeypatch)
    c.retire("q4-old", 100, **why)
    assert c.ticks(3) == ["q4-old"] and not c.path.exists()
    c.restart()
    c.rig.final.clear()                                    # a job held until then has been delivered, for example
    c.ticks(1)
    assert "q4-old" in c.rig.map()["tasks"], "its bill is open again"


@pytest.mark.parametrize("body", ["", "[1]", "null", '{"q4-old": "x"}', '{"q4-old": null}', '{"q4-old": 1e999}',
                                  "[" * 200_000])
def test_unreadable_kept_bills_are_all_checked_again(tmp_path, monkeypatch, caplog, body):
    # bittensor's import leaves loggers that exist then at CRITICAL (shared/log_levels.py): ask for WARNING here.
    caplog.set_level("WARNING", logger="reliquary.validator.rl_supervisor")
    (tmp_path / "final-bills.json").write_text(body)
    c = _Checked(tmp_path, monkeypatch)
    assert "every bill is checked again" in caplog.text
    c.retire("q4-old", 100)
    assert c.ticks(2) == ["q4-old"]
    assert json.loads(c.path.read_text()) == {"q4-old": 100}


def test_kept_bills_that_cannot_be_written_stop_nothing(tmp_path, monkeypatch):
    c = _Checked(tmp_path, monkeypatch)
    c.path.mkdir()                                         # a rename onto a directory fails
    c.retire("q4-old", 100)
    c.rig.add("q4-new")
    assert c.ticks(3) == ["q4-old"] and set(c.rig.map()["tasks"]) == {"q4-new"}
    c.path.rmdir()
    c.ticks(1)
    assert json.loads(c.path.read_text()) == {"q4-old": 100}, "written at the next tick that can"


def test_a_retired_order_not_checked_yet_is_not_delivered(tmp_path, monkeypatch):
    from reliquary.validator import rl_supervisor

    offered: list[str] = []
    rig = Rig(tmp_path, deliveries=SimpleNamespace(offer=lambda e: offered.append(e.task_id)))
    rig.add("old", status="retired")
    rig.final.add("old")
    monkeypatch.setattr(rl_supervisor, "FINAL_CHECKS_S", 0.0)
    rig.sup.tick()
    assert offered == []
    monkeypatch.setattr(rl_supervisor, "FINAL_CHECKS_S", 20.0)
    rig.sup.tick()
    assert offered == ["old"]


def test_a_dead_base_market_restarts_for_a_retired_order_still_draining(tmp_path):
    rig = Rig(tmp_path, base_market_of=_q4)
    rig.add("q4-a")
    rig.sup.tick()
    rig.add("q4-a", status="retired")
    rig.procs["base:Q4@r"].code = 1
    rig.sup.tick()
    rig.now += 31
    rig.sup.tick()
    assert len(rig.spawned) == 2


def test_a_shutdown_waits_for_the_markets_then_kills_what_is_left(tmp_path):
    from reliquary.validator import rl_supervisor as sup

    clock = [0.0]
    s = sup.Supervisor(dict, lambda *a: None, ports=range(1, 9), map_path=tmp_path / "map.json",
                       clock=lambda: clock[0], final_of=lambda e: False)
    ending, stuck, leaving = Proc(), Proc(), Proc()
    s._running = {"base:a": sup._Running(ending, 1, 0.0), "base:b": sup._Running(stuck, 2, 0.0)}
    s._stopping = {"base:c": (sup._Running(leaving, 3, 0.0), 5.0)}

    def sleep(seconds):
        clock[0] += seconds
        leaving.code = 0
        if clock[0] > 47:
            ending.code = 0

    s.shutdown(sleep=sleep)
    assert ending.signals == ["term"] and leaving.signals == [] and stuck.signals == ["term", "kill"]
    assert clock[0] >= sup.KILL_AFTER_S > 47


def test_the_supervisor_told_to_stop_lets_its_market_end(tmp_path):
    """``docker stop`` told only the supervisor, which did not listen: the market was killed with its episodes open."""
    import signal
    import subprocess
    import sys
    import time

    child = ("import signal,sys,time\n"
             "def end(*a):\n    time.sleep(0.5); open(sys.argv[1], 'w').write('ended'); sys.exit(0)\n"
             "signal.signal(signal.SIGTERM, end); open(sys.argv[2], 'w').write('up')\nwhile True: time.sleep(1)\n")
    code = ("import subprocess, sys, pathlib\n"
            "from reliquary.validator import rl_supervisor as sup\n"
            f"s = sup.Supervisor(dict, None, ports=range(1, 9), map_path=pathlib.Path({str(tmp_path / 'm')!r}), "
            "final_of=lambda e: False)\n"
            f"p = subprocess.Popen([sys.executable, '-c', {child!r}, {str(tmp_path / 'end')!r}, "
            f"{str(tmp_path / 'up')!r}])\n"
            "s._running['base:x'] = sup._Running(p, 1, 0.0); s.tick = lambda: None\n"
            "sup.run_until_stopped(s)\n")
    main = subprocess.Popen([sys.executable, "-c", code])
    until = time.monotonic() + 30
    while not (tmp_path / "up").exists() and time.monotonic() < until:
        time.sleep(0.05)
    time.sleep(0.3)
    main.send_signal(signal.SIGTERM)
    assert main.wait(20) == 0
    assert (tmp_path / "end").read_text() == "ended"
