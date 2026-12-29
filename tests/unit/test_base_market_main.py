"""The base market's process wiring: which registry entries it serves and its base parameters."""
from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from reliquary.base_market.__main__ import base_params, base_tasks
from reliquary.tinker_market.task import build_tinker_task_entry


def _entry(task_id, model="Qwen/Qwen4-35B-A3B", rev="c93e", status="active", usd=None):
    e = build_tinker_task_entry(task_id=task_id, job_id=task_id, model_id=model, model_revision=rev, cap=0.05)
    params = dict(e.params)
    if usd is not None:
        params["training_order"] = {"max_price_usd_per_mtoken": usd, "usd_per_alpha": 2.0}
        params["max_price_miner_alpha_per_period"] = 7200.0
    return replace(e, status=status, params=params)


def test_base_tasks_keeps_its_base_and_live_entries():
    entries = {"order-tinker-a": _entry("order-tinker-a"), "order-tinker-b": _entry("order-tinker-b", rev="other"),
               "order-tinker-c": _entry("order-tinker-c", model="Qwen/Qwen3-8B"),
               "order-tinker-d": _entry("order-tinker-d", status="retired"),
               "order-tinker-e": _entry("order-tinker-e", status="draft")}
    got = base_tasks(entries, "Qwen/Qwen4-35B-A3B", "c93e")
    assert sorted(got) == ["order-tinker-a", "order-tinker-d"]


def test_base_params_env_first_then_orders():
    t = base_tasks({"order-tinker-a": _entry("order-tinker-a", usd=0.4)}, "Qwen/Qwen4-35B-A3B", "c93e")
    p = base_params(t, {})
    assert p["ceiling_usd"] == 0.4 and p["usd_per_alpha"] == 2.0 and p["pay_mode"] == "shadow"
    p = base_params(t, {"RELIQUARY_BASE_MARKET_CEILING_USD": "0.3", "RELIQUARY_BASE_MARKET_PAY": "on",
                        "RELIQUARY_BASE_MARKET_COMPAT_UNTIL": "1800000000"})
    assert p["ceiling_usd"] == 0.3 and p["pay_mode"] == "on" and p["compat_until"] == 1_800_000_000.0


def test_parse_factors():
    from reliquary.base_market.__main__ import parse_factors

    f = parse_factors("8192,32768,65536:1,2.05,3.06,5.45:0.076")
    assert f.edges == (8192, 32768, 65536) and f.f == (1.0, 2.05, 3.06, 5.45) and f.g == 0.076


def test_lab_task_is_one_open_order():
    from types import SimpleNamespace

    from reliquary.base_market.__main__ import lab_task

    t = lab_task(SimpleNamespace(lab_task="tinker-lab", model_id="Qwen/Qwen3.5-9B", revision="c202"))
    assert t.task_id == "tinker-lab" and t.open and t.model_id == "Qwen/Qwen3.5-9B" and t.max_lora_rank == 32


def test_base_params_trust_start_from_env():
    t = base_tasks({"order-tinker-a": _entry("order-tinker-a", usd=0.4)}, "Qwen/Qwen4-35B-A3B", "c93e")
    assert base_params(t, {})["trust_start"] == 1_500_000.0
    assert base_params(t, {"RELIQUARY_BASE_MARKET_TRUST_START": "1e6"})["trust_start"] == 1e6


def test_base_params_batch_limit_is_on_unless_the_env_says_otherwise():
    t = base_tasks({"order-tinker-a": _entry("order-tinker-a", usd=0.4)}, "Qwen/Qwen4-35B-A3B", "c93e")
    assert base_params(t, {})["batch_limit"] == "enforce"
    assert base_params(t, {"RELIQUARY_BASE_MARKET_BATCH_LIMIT": ""})["batch_limit"] == "enforce"
    assert base_params(t, {"RELIQUARY_BASE_MARKET_BATCH_LIMIT": " Observe "})["batch_limit"] == "observe"


def test_base_tasks_takes_its_market_orders(monkeypatch):
    from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION, SETTLEMENT_PERIOD_EMA, TaskEntry
    from reliquary.validator import rl_supervisor

    def order(task_id, base_market=True, model="Qwen/Qwen4-35B-A3B"):
        params = {"cap": 0.05, "settlement": SETTLEMENT_PERIOD_EMA, "audit_q": 0.2,
                  **({"base_market": True, "deadline_at": 2e9} if base_market else {})}
        return TaskEntry(task_id=task_id, profile_id=task_id, profile_sha256="0" * 64,
                         mechanism=MECHANISM_CORPUS_GENERATION, params=params, status="active", retired_at=None,
                         contract={"model": model}, job_id=task_id)

    monkeypatch.setattr(rl_supervisor, "task_model",
                        lambda e: {"id": e.contract["model"], "revision": "c93e"} if e.contract else None)
    entries = {"order-eval-a": order("order-eval-a"), "order-gen-b": order("order-gen-b", base_market=False),
               "order-gen-c": order("order-gen-c", model="Qwen/Qwen3-8B"), "order-tinker-t": _entry("order-tinker-t")}
    got = base_tasks(entries, "Qwen/Qwen4-35B-A3B", "c93e")
    assert sorted(got) == ["order-eval-a", "order-tinker-t"]
    task = got["order-eval-a"]
    assert task.params["base_market"] is True and task.deadline_at is None and task.audit_params == {"audit_q": 0.2}


def test_every_name_the_process_imports_exists():
    """The process imports inside its functions: a renamed name fails only at start, so each is checked here."""
    import ast
    import importlib
    import importlib.util
    import inspect

    import reliquary.base_market.__main__ as main

    missing = []
    for node in ast.walk(ast.parse(inspect.getsource(main))):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("reliquary"):
            try:
                module = importlib.import_module(node.module)
            except ImportError as exc:      # the harness or sandbox client this venv lacks (or holds older)
                if (exc.name or "").startswith(("reliquary_sandbox", "reliquary_harness")):
                    continue
                raise
            missing += [f"{node.module}.{a.name}" for a in node.names if not hasattr(module, a.name) and not (
                hasattr(module, "__path__") and importlib.util.find_spec(f"{node.module}.{a.name}"))]
    assert missing == []


def _market_entry(task_id, price=True, model="Qwen/Qwen4-35B-A3B", usd=0.6):
    from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION, SETTLEMENT_PERIOD_EMA, TaskEntry
    from reliquary.validator import corpus_periods as cp

    params = {"cap": 0.05, "settlement": SETTLEMENT_PERIOD_EMA, "audit_q": 0.2, "base_market": True,
              "deadline_at": 2e9}
    if price:
        params.update(cp.usd_price_params(usd_per_mtoken_input=0.0, usd_per_mtoken_output=usd, alpha_usd=3.0,
                                          tao_usd=400.0, miner_alpha_per_period=5000.0, set_at=1.0))
    return TaskEntry(task_id=task_id, profile_id=task_id, profile_sha256="0" * 64,
                     mechanism=MECHANISM_CORPUS_GENERATION, params=params, status="active", retired_at=None,
                     contract={"model": model}, job_id=task_id)


def _patch_model(monkeypatch):
    from reliquary.validator import rl_supervisor

    monkeypatch.setattr(rl_supervisor, "task_model",
                        lambda e: {"id": e.contract["model"], "revision": "c93e"} if e.contract else None)


def test_a_market_only_base_takes_its_ceiling_and_rates_from_its_orders(monkeypatch):
    _patch_model(monkeypatch)
    t = base_tasks({"order-eval-a": _market_entry("order-eval-a", usd=0.6),
                    "order-eval-b": _market_entry("order-eval-b", usd=0.5)}, "Qwen/Qwen4-35B-A3B", "c93e")
    p = base_params(t, {"RELIQUARY_BASE_MARKET_PAY": "on"})
    assert p["ceiling_usd"] == 0.5 and p["usd_per_alpha"] == 3.0 and p["miner_alpha_per_period"] == 5000.0
    assert p["pay_mode"] == "on"


def test_pay_on_without_a_derivable_ceiling_or_rate_stays_shadow(monkeypatch, caplog):
    _patch_model(monkeypatch)
    caplog.set_level("ERROR", logger="reliquary.base_market")
    t = base_tasks({"order-eval-a": _market_entry("order-eval-a", price=False)}, "Qwen/Qwen4-35B-A3B", "c93e")
    p = base_params(t, {"RELIQUARY_BASE_MARKET_PAY": "on"})
    assert p["pay_mode"] == "shadow" and "stays shadow" in caplog.text
    p = base_params(t, {"RELIQUARY_BASE_MARKET_PAY": "on", "RELIQUARY_BASE_MARKET_CEILING_USD": "0.4"})
    assert p["pay_mode"] == "shadow", "a ceiling without a rate is not enough"
    assert base_params({}, {"RELIQUARY_BASE_MARKET_PAY": "on"})["pay_mode"] == "shadow"


def test_no_orchestrator_without_the_key_and_no_sandbox_import(monkeypatch):
    # A host without the sandbox client (every base market without agentic orders) starts: nothing is imported.
    import builtins
    import sys

    from reliquary.base_market.__main__ import orchestrator_sessions

    real = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.startswith(("reliquary_sandbox", "reliquary.validator.sandbox_wiring", "reliquary.sandbox")):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real(name, *args, **kwargs)

    for mod in [m for m in sys.modules if m.startswith(("reliquary.validator.sandbox_wiring", "reliquary.sandbox"))]:
        monkeypatch.delitem(sys.modules, mod)
    monkeypatch.setattr(builtins, "__import__", guarded)
    assert orchestrator_sessions({}, hotkey="5V") is None


def test_pay_on_switches_on_once_the_orders_make_it_derivable(monkeypatch, tmp_path, caplog):
    """A base deployed before its first order starts shadow; ``on`` is applied at the refresh that brings the
    params, from the next whole period, and never drops back on its own."""
    import asyncio

    from reliquary.base_market.__main__ import refresh_params
    from reliquary.base_market.runtime import BaseMarket, OrderRuntime
    from reliquary.models.spec import MarketFactors
    from reliquary.validator import corpus_periods as cp

    _patch_model(monkeypatch)
    caplog.set_level("INFO", logger="reliquary.base_market")
    caplog.set_level("INFO", logger="reliquary.base_market.runtime")
    env = {"RELIQUARY_BASE_MARKET_PAY": "on"}
    registry: dict = {}
    t = 1_900_000_000.0

    async def read_tasks():
        tasks = base_tasks(registry, "Qwen/Qwen4-35B-A3B", "c93e")
        refresh_params(market, tasks, env)
        return tasks

    p = base_params({}, env)
    market = BaseMarket("Qwen/Qwen4-35B-A3B", "c93e", state_dir=tmp_path, read_tasks=read_tasks,
                        make_order=lambda task: OrderRuntime(task=task, auth=None, pay=None, checkpoints=None),
                        factors=MarketFactors((8192,), (1.0, 2.0), 0.1), vocab_size=100,
                        ceiling_usd=p["ceiling_usd"], usd_per_alpha=p["usd_per_alpha"],
                        miner_alpha_per_period=p["miner_alpha_per_period"], pay_mode=p["pay_mode"], family=None,
                        clock=lambda: t)
    asyncio.run(market.refresh())
    assert market.pricing.applied is False and market.pay_on_from_period is None

    registry["order-eval-a"] = _market_entry("order-eval-a", usd=0.5)
    asyncio.run(market.refresh())
    assert market.pricing.applied is True
    assert market.pay_on_from_period == cp.period_of(t, cp.PERIOD_EPOCH) + 1
    assert market.admission.ceiling_usd == 0.5 and market.usd_per_alpha == 3.0
    assert caplog.text.count("pay switched on") == 1

    registry["order-eval-a"] = _market_entry("order-eval-a", price=False)
    asyncio.run(market.refresh())
    assert market.pricing.applied is True and caplog.text.count("pay switched on") == 1
    assert market.usd_per_alpha == 3.0, "rates the orders no longer give keep their last derived values"
    assert json_period(tmp_path) == market.pay_on_from_period


def json_period(state_dir):
    import json

    return json.loads((state_dir / "base-market.json").read_text())["pay_on_from_period"]


def test_the_orders_of_a_market_share_one_record_store_and_leave_the_collector_before_it_serves(monkeypatch, tmp_path):
    """A store per order was a storage client per order, each rebuilt every ten minutes; the orders loaded at start
    were gone through at every full pass of the collector, with the loop stopped."""
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    import uvicorn

    import reliquary.base_market.__main__ as main
    from reliquary.base_market import runtime
    from reliquary.infrastructure import corpus_record_store, storage, task_registry_store
    from reliquary.rl_orders import pod_delivery
    from reliquary.tinker_market import __main__ as tinker_main

    stores, orders, steps = [], [], []

    class Store:
        def __init__(self, **kwargs):
            stores.append(kwargs)

    class Market:
        pricing, ledger, clock, reveals = SimpleNamespace(applied=True), None, None, None

        def __init__(self, *args, read_tasks, make_order, **kwargs):
            self.read_tasks, self.make_order = read_tasks, make_order

        async def refresh(self):
            orders.extend(self.make_order(task) for task in (await self.read_tasks()).values())
            steps.append("loaded")

    async def read_registry(**kwargs):
        entries = {name: _market_entry(name) for name in ("order-eval-a", "order-gen-b")}
        return entries | {"order-tinker-c": _entry("order-tinker-c", usd=0.4)}, None

    _patch_model(monkeypatch)
    monkeypatch.setattr(corpus_record_store, "BucketRecordStore", Store)
    monkeypatch.setattr(task_registry_store, "read_registry", read_registry)
    monkeypatch.setattr(storage, "public_checkpoint_client", lambda: None)
    monkeypatch.setattr(runtime, "BaseMarket", Market)
    monkeypatch.setattr(runtime, "build_base_app", lambda *args, **kwargs: None)
    monkeypatch.setattr(tinker_main, "unmute_logs", lambda: None)
    monkeypatch.setattr(main, "refresh_params", lambda *args: None)
    monkeypatch.setattr(main, "market_audit", lambda market: None)
    monkeypatch.setattr(main, "orchestrator_status", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(pod_delivery, "private_client", lambda: None)
    monkeypatch.setattr(main.gc, "collect", lambda: steps.append("collected"))
    monkeypatch.setattr(main.gc, "freeze", lambda: steps.append("frozen"))
    served = []
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: (served.append(kwargs), steps.append(
        f"served by {kwargs['loop']}")))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    main.main(["serve", "--model-id", "Qwen/Qwen4-35B-A3B", "--revision", "c93e", "--validator-hotkey", "validator",
               "--state-dir", str(tmp_path)])
    assert steps == ["loaded", "collected", "frozen", "served by asyncio"]
    assert "port" not in served[0] and Path(served[0]["uds"]).parent.stat().st_mode & 0o777 == 0o700, \
        "its fronts hold the port"
    assert len(orders) == 3 and len({id(order.pay.records) for order in orders}) == 1
    assert all(order.pay.settler._pay_as_bid for order in orders), "eval, batch and training orders alike"
    assert stores == [{"max_pool_connections": main.STORE_CONNECTIONS}]


@pytest.mark.parametrize("seen_stopping", [True, False])
def test_a_market_makes_the_bill_of_a_retired_order_it_never_ran_final_from_the_orders_records(
        monkeypatch, tmp_path, seen_stopping):
    """The supervisor starts a base's market again for a retired order whose bill is open. It may hold no state of
    that order: every period must come from the order's records, and nothing may stay pending. An order whose last
    summary says when it stopped is billed at once (or stays so); one nobody saw stop waits for a pay period."""
    import asyncio
    import json
    import time

    import uvicorn

    import reliquary.base_market.__main__ as main
    from reliquary.admin.training import training_spend
    from reliquary.base_market import runtime
    from reliquary.infrastructure import corpus_record_store, storage, task_registry_store
    from reliquary.rl_orders import pod_delivery
    from reliquary.tinker_market import __main__ as tinker_main
    from reliquary.validator import corpus_periods as cp
    from reliquary.validator.rl_spend import spend_key
    from tests.unit.test_tinker_market_checkpoints import FakeS3, _Err
    from tests.unit.test_tinker_market_ledger import Records

    order = replace(_entry("order-tinker-a", usd=0.4, status="retired"), retired_at=1)
    public, records = FakeS3(), Records()
    public.exceptions = SimpleNamespace(NoSuchKey=_Err)
    stopped_at = time.time() - 11 * cp.PERIOD_SECONDS
    if seen_stopping:
        public.put_object(Bucket="", Key=spend_key("order-tinker-a"), Body=json.dumps(
            {"stopped": True, "stopped_at": stopped_at, "pending": {"open_jobs": 8, "unwritten": 0}}).encode())
    records.docs["settlement"] = {"settled": [], "pending": None, "period_paid": {"100": 0.01, "101": 0.02},
                                  "period_tokens": {"100": 1_000_000, "101": 2_000_000}}
    bills = []

    def bill():
        summary = json.loads(public.objects[spend_key("order-tinker-a")][0])
        return training_spend(order, summary, retired_time=time.time() - 10 * cp.PERIOD_SECONDS)

    def run(market, **kwargs):
        asyncio.run(market.upkeep_once())
        asyncio.run(market.settle_once())
        bills.append(bill())
        market.orders["order-tinker-a"].spend.clock = lambda: time.time() + 2 * cp.PERIOD_SECONDS
        asyncio.run(market.settle_once())
        bills.append(bill())
        market.close()

    async def read_registry(**kwargs):
        return {"order-tinker-a": order}, None

    _patch_model(monkeypatch)
    monkeypatch.setattr(corpus_record_store, "BucketRecordStore", lambda **kwargs: records)
    monkeypatch.setattr(task_registry_store, "read_registry", read_registry)
    monkeypatch.setattr(storage, "public_checkpoint_client", lambda: public)
    monkeypatch.setattr(pod_delivery, "private_client", FakeS3)
    monkeypatch.setattr(runtime, "build_base_app", lambda market, **kwargs: market)
    monkeypatch.setattr(tinker_main, "unmute_logs", lambda: None)
    monkeypatch.setattr(main, "market_audit", lambda market: None)
    monkeypatch.setattr(uvicorn, "run", run)
    main.main(["serve", "--model-id", "Qwen/Qwen4-35B-A3B", "--revision", "c93e", "--validator-hotkey", "validator",
               "--state-dir", str(tmp_path)])
    first, last = bills
    assert first["final"] is seen_stopping, "stopped just now, its period has not closed"
    assert (last["stopped_at"] == stopped_at) is seen_stopping
    assert last["final"] is True and last["pending"] == {"open_jobs": 0, "unwritten": 0}
    assert [(p["period"], p["settled"], p["paid_alpha"]) for p in last["periods"]] == [
        (100, True, 72.0), (101, True, 144.0)]
    assert [n for p in last["periods"] for _, n in p["buckets"]["tinker"]] == [1_000_000.0, 2_000_000.0]


def test_a_market_that_dies_in_native_code_says_where_its_threads_were():
    died = subprocess.run([sys.executable, "-c", """
import os
from reliquary.base_market import __main__ as market

def serve(args):
    os.abort()

market.serve = serve
market.main(["serve", "--model-id", "m", "--revision", "r"])
"""], capture_output=True, text=True, timeout=120)
    assert died.returncode < 0
    assert "Fatal Python error: Aborted" in died.stderr and "in serve" in died.stderr


def test_the_registry_says_which_periods_the_collector_pays():
    from types import SimpleNamespace

    from reliquary.base_market.__main__ import market_settler_kw

    def kw(params, applied=True):
        return market_settler_kw(SimpleNamespace(params=params), SimpleNamespace(
            pricing=SimpleNamespace(applied=applied)))

    on_rail = {"payout_rail": "collector", "payout_rail_from": 100}
    assert kw(on_rail) == {"pay_as_bid": True, "collector_from": 100, "residual": dict}
    assert kw({})["collector_from"] is None, "an order the weights pay is never the collector's"
    assert kw(on_rail, applied=False) is None
