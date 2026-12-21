"""End to end: the base plan on the Qwen4 market (LoRA market phase 2b). The admin creates the shard's base order
as a market order, the market serves it as background work to two miners, audits it at q 0.02, settles it with the
base settler, the fixed share pays the miners by output tokens from those archives, and the drained shard is
retired so the admin creates the next one.

Real: the admin app (plan, supply, market intake), the base market (board, admission, order source, audit
coordinator, reveal book, ledger, settler), the record and job stores over one fake bucket, the weight setter's
fixed-share split. Faked: the bucket, the clock, the drand round, the miners, the audit executor's scores."""
from __future__ import annotations

import asyncio
import time
from dataclasses import replace

from fastapi.testclient import TestClient

from reliquary.admin.service import token_sha256
from reliquary.base_market.audit import HOLD_S, trust_doc_id
from reliquary.base_market.runtime import OrderRuntime, build_base_app
from reliquary.base_market.trust import TrustRamp
from reliquary.infrastructure import corpus_executor_store as executors
from reliquary.infrastructure import corpus_record_store as record_store
from reliquary.validator import corpus_periods as cp
from tests.unit.test_admin_base_supply import FIRST, SECOND, _publish
from tests.unit.test_admin_eval_jobs import admin  # noqa: F401
from tests.unit.test_base_market_phase2_e2e import (
    GOOD, OFFERS, QWEN4, RAND, RATE, REV, TOKEN, Bridge, Miners, _executor, world)  # noqa: F401
from tests.unit.test_corpus_settlement import _Archives
from tests.unit.test_jobs_cli import registry  # noqa: F401
from tests.unit.test_order_pinned import pins  # noqa: F401

BASE_ORDER = f"order-gen-{FIRST}"


def _plan():
    return {"model": QWEN4, "revision": REV, "max_new_tokens": 16384, "thinking": True,
            "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "shards": [FIRST, SECOND]}


def _market(world, archives, retired):  # noqa: F811
    from reliquary.base_market.__main__ import base_tasks, make_market_order, market_audit
    from reliquary.base_market.runtime import BaseMarket
    from reliquary.infrastructure import task_registry_store
    from reliquary.infrastructure.corpus_job_store import BucketJobStore
    from reliquary.models.registry import family_for_repo

    jobs = BucketJobStore()
    holder = world.holder

    async def read_tasks():
        entries, _ = await task_registry_store.read_registry(strict=False)
        return base_tasks(entries, QWEN4, REV)

    async def decoder(eos):
        return lambda tokens: " ".join(map(str, tokens))

    async def retire(task_id, job_id):
        retired.append((task_id, job_id))

    def make_order(task) -> OrderRuntime:
        return make_market_order(task, market=holder["market"], jobs=jobs, decoder=decoder, registry=world.adapters,
                                 archives=lambda task: archives, retire=retire)

    market = BaseMarket(QWEN4, REV, state_dir=world.root / "market", read_tasks=read_tasks, make_order=make_order,
                        factors=family_for_repo(QWEN4).market_factors, vocab_size=152_000, ceiling_usd=0.50,
                        pay_mode="on", trust=TrustRamp(start_units=1e9), clock=world.clock, **RATE)
    holder["market"] = market
    market_audit(market, registry=world.adapters, randomness=lambda received_at: RAND)
    asyncio.run(market.refresh())
    return market


def test_the_base_plan_runs_on_the_market_and_the_fixed_share_pays_it(world, admin, pins, monkeypatch):  # noqa: F811
    from reliquary.infrastructure.corpus_record_store import BucketRecordStore
    from reliquary.validator.weight_only import WeightOnlyValidator

    monkeypatch.setattr(record_store, "get_s3_client", lambda **kw: admin.bucket)
    _publish(FIRST, count=3, n=4)
    _publish(SECOND, count=2, n=1)
    archives, retired = _Archives(), []
    market = _market(world, archives, retired)              # its signals quote the intake
    assert admin("PUT", "/admin/v1/base/plan", _plan()).status_code == 200
    assert asyncio.run(admin.app.state.base_supply_once()) == BASE_ORDER
    asyncio.run(market.refresh())
    runtime = market.orders[BASE_ORDER]
    assert runtime.background and runtime.pay.settler._base and not runtime.pay.settler._pay_as_bid
    assert market.audit.params_of(BASE_ORDER).q == 0.02, "the base task's audit share"
    client = TestClient(build_base_app(market, validator_hotkey="5V", verify=False))
    executor = _executor(world, Bridge(admin.client, client))
    asyncio.run(executors.register_executor(
        executor_id="exec1", token_sha256=token_sha256(TOKEN), model_id=QWEN4, model_revision=REV,
        expires_at=time.time() + 3600, now=time.time(), scope="corpus"))
    executor._score = lambda lease: [{"status": "ok", "chunks": [], "draw": GOOD,
                                      "routing": {"cells_over": 0, "cells": 400}} for _ in lease.items]

    asyncio.run(market.upkeep_once())
    queued = list(market.board._jobs.values())
    assert sorted((j.job_class, j.num_samples, j.max_tokens) for j in queued) == [("background", 4, 16384)] * 3
    assert BASE_ORDER not in market.paces()

    # Two miners past their probation, neither admitted (no client work): the base task still runs.
    records = BucketRecordStore()
    asyncio.run(records.write_miners(trust_doc_id(f"{QWEN4}@{REV}"), {hk: {"audited_passed": 20} for hk in OFFERS},
                                     None))
    miners = Miners(client)
    miners.ask()
    market.tick()
    assert all(market.admission.allowance(hk) == 0 for hk in OFFERS)
    for _ in range(5):
        for hk in OFFERS:
            miners.work(hk, 1)
    assert not market.board._jobs and all(miners.jobs.values())

    def audit_round():
        asyncio.run(market.upkeep_once())
        miners.reveal()
        asyncio.run(market.upkeep_once())
        while asyncio.run(executor.step()):
            pass
        asyncio.run(market.upkeep_once())

    audit_round()
    world.clock.t += HOLD_S + 1                               # the undrawn sequences pass after the hold
    audit_round()
    verdicts = [asyncio.run(records.read_verdict(BASE_ORDER, sid))
                for sid in asyncio.run(records.list_verdict_ids(BASE_ORDER))]
    assert len(verdicts) == 12 and all(v["passed"] for v in verdicts)
    assert all(v["token_count"] == 3 and "lease_price" not in v for v in verdicts), "output tokens, no price"
    assert retired == [(BASE_ORDER, BASE_ORDER)], "drained: retired once"

    # The base settler archives the tokens per hotkey; the fixed share splits on them.
    world.clock.t += 2 * cp.PERIOD_SECONDS
    asyncio.run(market.settle_once())
    [archive] = archives.docs.values()
    tokens = {hk: 3 * 4 * len(jobs) for hk, jobs in miners.jobs.items()}
    assert archive["tokens_by_hotkey"] == tokens and set(archive["rewards_by_hotkey"].values()) == {0.0}
    entries = admin.registry["entries"]
    split = asyncio.run(WeightOnlyValidator._fixed_share_split(
        {BASE_ORDER: entries[BASE_ORDER]}, share=0.1, archives=archives, now=world.clock.t + cp.PERIOD_SECONDS,
        genesis=cp.PERIOD_EPOCH))
    assert [{hk: round(v, 9) for hk, v in d["rewards_by_hotkey"].items()} for d in split] == [
        {hk: round(0.1 * n / 36, 9) for hk, n in tokens.items()}]

    # Retired, the plan's next shard is created on the market; the first is never made again.
    entries[BASE_ORDER] = replace(entries[BASE_ORDER], status="retired", retired_at=1)
    assert asyncio.run(admin.app.state.base_supply_once()) == f"order-gen-{SECOND}"
    asyncio.run(market.refresh())
    assert market.orders[BASE_ORDER].stopped_at is not None
    assert market.orders[f"order-gen-{SECOND}"].background
    client.close()
    market.close()
