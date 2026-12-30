"""One market process per base (LoRA market phase 1): orders attached from the registry, routed by the RL front's
forwarded prefix, one board, one admission."""
from __future__ import annotations

import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from reliquary.base_market.runtime import CURRENT_ORDER, BaseMarket, OrderRuntime, build_base_app
from reliquary.models.spec import MarketFactors
from reliquary.tinker_market.task import TinkerTask

F = MarketFactors((8192,), (1.0, 2.0), 0.1)
MODEL, REV = "Qwen/Qwen4-35B-A3B", "c93e"


class Clock:
    def __init__(self):
        self.t = time.time()

    def __call__(self):
        return self.t


def _task(task_id, active=True):
    return TinkerTask(task_id=task_id, job_id=task_id, model_id=MODEL, model_revision=REV, cap=0.1, max_price=None,
                      audit_params={}, active=active, admitting=True, max_tokens=1_000_000,
                      deadline_at=time.time() + 3600)


def _auth(token):
    async def auth(given):
        return given == token
    return auth


def _make_order(task):
    return OrderRuntime(task=task, auth=_auth(f"tok-{task.task_id}"), pay=None, checkpoints=None)


def _market(tmp_path, tasks, clock=None, mode="shadow"):
    async def read_tasks():
        return {t.task_id: t for t in tasks.values()}

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks, make_order=_make_order, factors=F,
                   vocab_size=100, ceiling_usd=0.50, usd_per_alpha=1.0, miner_alpha_per_period=100.0,
                   pay_mode=mode, family=None, clock=clock or time.time)
    asyncio.run(m.refresh())
    return m


def _client(market):
    return TestClient(build_base_app(market, validator_hotkey="5V", verify=False))


def _gw(order):
    return {"Authorization": f"Bearer tok-{order}", "x-forwarded-prefix": f"/rl/{order}"}


def _job(job_id):
    return {"job_id": job_id, "prompt_tokens": [1, 2], "num_samples": 1, "max_tokens": 4, "temperature": 1.0,
            "adapter": None, "nonce": "cd" * 16}


def _miner(hk="5Miner", **kw):
    return {"miner_hotkey": hk, "at": int(time.time()), "signature": "00"} | kw


SEQ = [{"tokens": [5, 6], "logprobs": [-0.1, -0.2], "stop_reason": "stop"}]


def test_two_orders_share_one_board(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1"), "o2": _task("o2")})
    c = _client(m)
    assert c.post("/rl/trainer/tinker/jobs", json=_job("a"), headers=_gw("o1")).json() == {"ok": True}
    assert c.post("/rl/trainer/tinker/jobs", json=_job("b"), headers=_gw("o2")).json() == {"ok": True}
    jobs = c.post("/rl/tinker/lease", json=_miner(max_jobs=4), headers={"x-forwarded-prefix": "/rl/o1"}).json()["jobs"]
    assert sorted((j["job_id"], j["order_id"]) for j in jobs) == [("a", "o1"), ("b", "o2")]


def test_gateway_route_resolves_order_from_forwarded_prefix(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1"), "o2": _task("o2")})
    c = _client(m)
    assert c.get("/rl/trainer/tinker/config", headers=_gw("o2")).json()["task_id"] == "o2"
    wrong = {"Authorization": "Bearer tok-o1", "x-forwarded-prefix": "/rl/o2"}
    assert c.get("/rl/trainer/tinker/config", headers=wrong).status_code == 401
    c.post("/rl/trainer/tinker/jobs", json=_job("a"), headers=_gw("o1"))
    assert c.get("/rl/trainer/tinker/jobs/a/result", headers=_gw("o2")).status_code == 404


def test_unknown_task_prefix_is_404(tmp_path):
    c = _client(_market(tmp_path, {"o1": _task("o1")}))
    assert c.get("/rl/trainer/tinker/config", headers=_gw("nope")).status_code == 404
    assert c.get("/rl/trainer/tinker/config", headers={"Authorization": "Bearer tok-o1"}).status_code == 404


def test_detached_order_fails_queued_keeps_leased(tmp_path):
    tasks = {"o1": _task("o1"), "o2": _task("o2")}
    m = _market(tmp_path, tasks)
    c = _client(m)
    c.post("/rl/trainer/tinker/jobs", json=_job("a"), headers=_gw("o1"))
    [leased] = c.post("/rl/tinker/lease", json=_miner(max_jobs=1)).json()["jobs"]
    c.post("/rl/trainer/tinker/jobs", json=_job("b"), headers=_gw("o1"))
    tasks.pop("o1")
    asyncio.run(m.refresh())
    async def read_as_o1():
        CURRENT_ORDER.set("o1")
        return await m.board.result("b", 0.01)

    assert m.board.job("b") is None and asyncio.run(read_as_o1()) == "order_closed"
    assert c.post("/rl/tinker/submit", json=_miner(job_id=leased["job_id"], sequences=SEQ)).json() == {"ok": True}
    assert c.post("/rl/trainer/tinker/jobs", json=_job("c"), headers=_gw("o1")).status_code == 400   # no new jobs


def test_a_retired_order_with_no_state_here_keeps_the_stop_it_had(tmp_path, monkeypatch, caplog):
    """Its bill was final: stopped at this market's start instead, it would open again for a pay period."""
    caplog.set_level("ERROR", logger="reliquary.base_market.runtime")
    asked = []

    def make_order(task):
        async def past_stop():
            asked.append(task.task_id)
            if task.task_id == "unreadable":
                raise OSError("storage down")
            return {"known": 1000.0}.get(task.task_id)

        return OrderRuntime(task=task, auth=_auth("t"), past_stop=past_stop)

    monkeypatch.setitem(globals(), "_make_order", make_order)
    clock = Clock()
    names = ("known", "never-seen-stopping", "unreadable", "running")
    m = _market(tmp_path, {n: _task(n, active=n == "running") for n in names}, clock=clock)
    assert {n: o.stopped_at for n, o in m.orders.items()} == {
        "known": 1000.0, "never-seen-stopping": clock.t, "unreadable": clock.t, "running": None}
    assert asked == ["known", "never-seen-stopping", "unreadable"], "nothing is read for a running order"
    assert "order unreadable: its past stop is unreadable" in caplog.text
    m.save()
    m.close()
    clock.t += 3600
    again = _market(tmp_path, {n: _task(n, active=False) for n in names}, clock=clock)
    assert asked[3:] == ["running"], "the stops of its own state come first"
    assert again.orders["known"].stopped_at == 1000.0
    assert again.orders["never-seen-stopping"].stopped_at == clock.t - 3600


def test_a_job_whose_lease_runs_out_after_its_order_stopped_is_failed_not_queued_for_ever(tmp_path):
    # Taken before the stop and never delivered, it goes back to a queue no miner may take from: left there, it
    # counts as open work and the order's bill never turns final.
    clock = Clock()
    tasks = {"o1": _task("o1"), "o2": _task("o2")}
    m = _market(tmp_path, tasks, clock=clock)
    c = _client(m)
    c.post("/rl/trainer/tinker/jobs", json=_job("a"), headers=_gw("o1"))
    [leased] = c.post("/rl/tinker/lease", json=_miner(max_jobs=1)).json()["jobs"]
    tasks["o1"] = _task("o1", active=False)
    asyncio.run(m.refresh())
    assert m.board.job(leased["job_id"]).leased_by == "5Miner", "its miner may still deliver it"
    clock.t += 3600
    m.board.sweep()
    asyncio.run(m.refresh())
    assert m.board.job(leased["job_id"]) is None


def test_restart_keeps_orders_jobs_and_offers(tmp_path):
    tasks = {"o1": _task("o1")}
    m = _market(tmp_path, tasks)
    m.admission.post("5Miner", 0.20)
    _client(m).post("/rl/trainer/tinker/jobs", json=_job("a"), headers=_gw("o1"))
    m.save()
    m.close()
    again = _market(tmp_path, tasks)
    assert again.admission.offer_of("5Miner") == 0.20
    assert again.board.job("a") is not None and again.board.job("a").order_id == "o1"


def test_allocation_is_per_base_not_per_task_url(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1"), "o2": _task("o2")}, mode="on")
    m.admission.trust.start_units = 10.0                 # one 4-token job at f=1 is 4 units; allowance 10
    m.admission.post("5Miner", 0.20)
    m.tick()
    c = _client(m)
    for i in range(6):
        c.post("/rl/trainer/tinker/jobs", json=_job(f"j{i}"), headers=_gw("o1" if i % 2 else "o2"))
    got = []
    for prefix in ("/rl/o1", "/rl/o2"):
        got += c.post("/rl/tinker/lease", json=_miner(max_jobs=8), headers={"x-forwarded-prefix": prefix}).json()["jobs"]
    assert sum(m.board.job(j["job_id"]).units for j in got) <= 10.0 + 6.0     # one job past the line at most
    assert len(got) < 6


def test_after_a_failure_an_offer_keeps_its_falling_allowance(tmp_path):
    """The trust is back to its start at once, the allowance of an admitted offer falls step by step."""
    m = _market(tmp_path, {"o1": _task("o1")}, mode="on")
    m.admission.trust.start_units = 1.0                  # under one job
    m.admission.allowance = {"5Offer": 100.0}.get
    m.admission.post("5Offer", 0.20)
    for name in "abcd":
        job, where = _customers_job(name)
        m.board.submit(job, **where)
    assert [len(m.board.lease("5Offer", max_jobs=1)) for _ in range(2)] == [1, 1]
    m.admission.allowance = lambda hotkey: 0.0
    assert [len(m.board.lease("5New", max_jobs=1)) for _ in range(2)] == [1, 0]
    assert m.board.refusal == "not_admitted"


def test_shadow_mode_serves_a_miner_without_offer(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1")})
    c = _client(m)
    c.post("/rl/trainer/tinker/jobs", json=_job("a"), headers=_gw("o1"))
    assert len(c.post("/rl/tinker/lease", json=_miner(max_jobs=1)).json()["jobs"]) == 1


def test_delivery_records_units_and_order(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1")}, mode="on")
    m.admission.post("5Miner", 0.20)
    m.tick()
    c = _client(m)
    c.post("/rl/trainer/tinker/jobs", json=_job("a"), headers=_gw("o1"))
    [j] = c.post("/rl/tinker/lease", json=_miner(max_jobs=1)).json()["jobs"]
    c.post("/rl/tinker/submit", json=_miner(job_id="a", sequences=SEQ))
    row = m.ledger.db.execute("SELECT units, order_id, price FROM deliveries WHERE job_id='a'").fetchone()
    assert row[1] == "o1" and row[0] == 2 * 1.0 + 2 * 0.1 and row[2] == 0.20 / 1e6 / 1.0 / 100.0


def test_on_mode_bounds_each_settler_by_the_ceiling_per_unit(tmp_path):
    from types import SimpleNamespace

    seen = []
    settler = SimpleNamespace(set_max_price=seen.append)
    pay = SimpleNamespace(settler=settler, update=lambda task: None, stop_reason=lambda now: None)

    def make(task):
        return OrderRuntime(task=task, auth=_auth("x"), pay=pay)

    async def read_tasks():
        return {"o1": _task("o1")}

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks, make_order=make, factors=F,
                   vocab_size=100, ceiling_usd=0.50, usd_per_alpha=2.0, miner_alpha_per_period=100.0,
                   pay_mode="on", family=None)
    asyncio.run(m.refresh())
    assert seen and seen[-1] == 0.50 / 1e6 / 2.0 / 100.0


def test_on_mode_never_cuts_a_market_order_below_its_own_ceiling(tmp_path):
    from types import SimpleNamespace

    seen: dict[str, list] = {}

    def make(task):
        settler = SimpleNamespace(set_max_price=seen.setdefault(task.task_id, []).append)
        pay = SimpleNamespace(settler=settler, update=lambda task: None, stop_reason=lambda now: None)
        return OrderRuntime(task=task, auth=_auth("x"), pay=pay, kind="order" if task.task_id != "o-lora" else "tinker")

    base = 0.50 / 1e6 / 2.0 / 100.0
    lora = TinkerTask(task_id="o-lora", job_id="o-lora", model_id=MODEL, model_revision=REV, cap=0.1,
                      max_price=base * 5, audit_params={}, active=True, admitting=True)
    high = TinkerTask(task_id="o-high", job_id="o-high", model_id=MODEL, model_revision=REV, cap=0.1,
                      max_price=base * 3, audit_params={}, active=True, admitting=True)
    low = TinkerTask(task_id="o-low", job_id="o-low", model_id=MODEL, model_revision=REV, cap=0.1,
                     max_price=base / 3, audit_params={}, active=True, admitting=True)

    async def read_tasks():
        return {"o-high": high, "o-low": low, "o-lora": lora}

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks, make_order=make, factors=F,
                   vocab_size=100, ceiling_usd=0.50, usd_per_alpha=2.0, miner_alpha_per_period=100.0,
                   pay_mode="on", family=None)
    asyncio.run(m.refresh())
    assert seen["o-high"][-1] == base * 3, "its own ceiling kept"
    assert seen["o-low"][-1] == base, "the base's ceiling per unit as the bound"
    assert seen["o-lora"][-1] == base * 5, "a LoRA order keeps its own ceiling: its archives name its price"


def test_board_refuses_adapter_rank_over_base_max(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1")})
    c = _client(m)
    job = _job("a") | {"adapter": {"sha256": "a" * 64, "url": "u", "rank": 64}}
    assert c.post("/rl/trainer/tinker/jobs", json=job, headers=_gw("o1")).status_code == 400


def _customers_job(name, job_class="elastic", **kw):
    from reliquary.tinker_market.jobs import SampleJob

    return SampleJob(name, (1, 2), 1, 4, 1.0, (), None, "cd" * 16, **kw), {"order": "o1", "job_class": job_class}


def test_from_the_date_an_orders_question_goes_first_to_the_cheapest_offers(tmp_path):
    clock = Clock()
    m = _market(tmp_path, {"o1": _task("o1")}, clock=clock, mode="on")
    m.compat_until = clock.t + 10
    for hotkey, usd in (("5Cheap", 0.10), ("5Dear", 0.40)):      # the first covers the demand on paper
        m.admission.post(hotkey, usd)
        m.admission.trust.verified(hotkey)

    def put(*names):
        for name in names:
            job, where = _customers_job(name)
            m.board.submit(job, **where)

    def paid(hotkey):                                 # USD per million units of the job it gets, if any
        got = [m.board._jobs[j["job_id"]].offer for j in m.board.lease(hotkey, max_jobs=1)]
        assert m.board.refusal is None, "told why it gets nothing, a miner stays away for a while"
        return got

    put("a", "b")
    m.tick()
    assert m.admission.view()["admitted"] == 1
    assert (paid("5Old"), paid("5Dear")) == ([0.50], [0.40]), "until the date nobody waits: own offer, or the ceiling"
    clock.t += 10
    put("c", "d", "e")
    m.board.lease("5Cheap", max_jobs=0)               # in contact
    m.tick()
    assert paid("5Cheap") == [0.10]
    clock.t += 50.0
    assert (paid("5Old"), paid("5Dear")) == ([], []), "kept as long as the order is in time"
    clock.t += 61.0
    assert (paid("5Old"), paid("5Dear")) == ([0.50], [0.40]), "the cheap one is gone"


@pytest.mark.parametrize("job_class, kw", [("pressed", {}), ("elastic", {"episode_id": "e1", "turn": 0})])
def test_what_somebody_waits_for_is_open_to_all_at_once(tmp_path, job_class, kw):
    """A training step's sampling, an agent's turn: kept for the offers, it would slow the run or hold the sandbox."""
    m = _market(tmp_path, {"o1": _task("o1")}, mode="on")
    m.compat_until = 0.0
    m.admission.post("5Cheap", 0.10)
    m.admission.trust.verified("5Cheap")
    job, where = _customers_job("waited for", job_class, **kw)
    m.board.submit(job, **where)
    m.tick()
    assert not m.admission.first("5Old")
    [got] = m.board.lease("5Old", max_jobs=1)
    assert m.board._jobs[got["job_id"]].offer == 0.50


def test_the_base_task_stays_open_to_all_while_a_job_is_kept(tmp_path):
    """In a steady flow there is always a job kept: without the base task the miners it is kept from would be idle."""
    clock = Clock()
    m = _market(tmp_path, {"o1": _task("o1")}, clock=clock, mode="on")
    m.compat_until = clock.t
    m.board.lease("5Cheap", max_jobs=0)
    m.admission.post("5Cheap", 0.10)
    m.admission.trust.verified("5Cheap")
    for name, job_class in (("base1", "background"), ("base2", "background"), ("a", "elastic")):
        job, where = _customers_job(name, job_class)
        m.board.submit(job, **where)
    m.tick()
    assert [j["job_id"] for j in m.board.lease("5Old", max_jobs=1)] == ["base1"]
    clock.t += 61.0                                    # 5Cheap is gone
    assert [j["job_id"] for j in m.board.lease("5Old", max_jobs=1)] == ["a"], "a customer's job before the base task"


def test_the_next_turn_goes_to_its_miner_with_or_without_an_offer(tmp_path):
    clock = Clock()
    m = _market(tmp_path, {"o1": _task("o1")}, clock=clock, mode="on")
    m.compat_until = clock.t
    m.admission.post("5Cheap", 0.10)
    m.admission.trust.verified("5Cheap")
    job, where = _customers_job("a", "pressed", episode_id="e1", turn=1, prev_miner="5Old")
    m.board.submit(job, **where)
    m.tick()
    assert m.board.lease("5Cheap", max_jobs=1) == [], "it does not hold the context"
    assert len(m.board.lease("5Old", max_jobs=1)) == 1


@pytest.mark.parametrize("mode, offer, verified", [("on", False, False), ("on", True, False), ("shadow", True, True)])
def test_nobody_waits_without_an_offer_to_wait_for(tmp_path, mode, offer, verified):
    """No offer; one with no verified work behind it; or a market that does not pay by offer yet."""
    m = _market(tmp_path, {"o1": _task("o1")}, mode=mode)
    m.compat_until = 0.0
    if offer:
        m.admission.post("5Cheap", 0.10)
    if verified:
        m.admission.trust.verified("5Cheap")
    job, where = _customers_job("a")
    m.board.submit(job, **where)
    m.tick()
    assert len(m.board.lease("5Old", max_jobs=1)) == 1


# ---- final review fixes ---------------------------------------------------------------------------------------

def test_verdict_from_another_order_is_ignored(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1"), "o2": _task("o2")}, mode="on")
    m.admission.post("5Miner", 0.20)
    m.tick()
    c = _client(m)
    c.post("/rl/trainer/tinker/jobs", json=_job("b"), headers=_gw("o2"))
    c.post("/rl/tinker/lease", json=_miner(max_jobs=1))
    c.post("/rl/tinker/submit", json=_miner(job_id="b", sequences=SEQ))
    verdict = {"sample_id": "b-0", "meta": {"job_id": "b", "index": 0}, "admitted": True, "paid": True}
    got = c.post("/rl/trainer/tinker/verdicts", json={"verdicts": [verdict]}, headers=_gw("o1")).json()
    assert got["paid"] == 0 and got["ignored"] == 1
    got = c.post("/rl/trainer/tinker/verdicts", json={"verdicts": [verdict]}, headers=_gw("o2")).json()
    assert got["paid"] == 1


def test_job_id_of_another_orders_delivery_is_refused(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1"), "o2": _task("o2")})
    c = _client(m)
    c.post("/rl/trainer/tinker/jobs", json=_job("same"), headers=_gw("o1"))
    c.post("/rl/tinker/lease", json=_miner(max_jobs=1))
    c.post("/rl/tinker/submit", json=_miner(job_id="same", sequences=SEQ))
    c.get("/rl/trainer/tinker/jobs/same/result", headers=_gw("o1"))           # read: owner cleared
    assert c.post("/rl/trainer/tinker/jobs", json=_job("same"), headers=_gw("o2")).status_code == 400


def test_on_mode_keeps_the_date_an_earlier_version_reads(tmp_path):
    from reliquary.validator import corpus_periods as cp

    clock = Clock()
    m = _market(tmp_path, {"o1": _task("o1")}, clock=clock, mode="on")
    start = cp.period_of(clock.t, cp.PERIOD_EPOCH) + 1
    assert m.pay_on_from_period == start
    m.save()
    m.close()
    clock.t += 10 * cp.PERIOD_SECONDS
    again = _market(tmp_path, {"o1": _task("o1")}, clock=clock, mode="on")
    assert again.pay_on_from_period == start


def test_offer_over_a_lowered_ceiling_is_not_admitted(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1")}, mode="on")
    m.admission.post("5Miner", 0.40)
    m.tick()
    assert m.admission.allowance("5Miner") > 0
    m.admission.ceiling_usd = 0.30
    m.tick()
    assert m.admission.allowance("5Miner") == 0 and m.admission.offer_of("5Miner") is None


def test_detached_order_still_takes_verdicts_for_its_leased_jobs(tmp_path):
    tasks = {"o1": _task("o1"), "o2": _task("o2")}
    m = _market(tmp_path, tasks)
    c = _client(m)
    c.post("/rl/trainer/tinker/jobs", json=_job("a"), headers=_gw("o1"))
    c.post("/rl/tinker/lease", json=_miner(max_jobs=1))
    tasks.pop("o1")
    asyncio.run(m.refresh())
    c.post("/rl/tinker/submit", json=_miner(job_id="a", sequences=SEQ))
    verdict = {"sample_id": "a-0", "meta": {"job_id": "a", "index": 0}, "admitted": True, "paid": True}
    assert c.post("/rl/trainer/tinker/verdicts", json={"verdicts": [verdict]}, headers=_gw("o1")).status_code == 200
    assert c.post("/rl/trainer/tinker/jobs", json=_job("new"), headers=_gw("o1")).status_code == 400


def test_a_returning_order_reuses_its_runtime(tmp_path):
    tasks = {"o1": _task("o1"), "o2": _task("o2")}
    m = _market(tmp_path, tasks)
    first = m.orders["o1"]
    saved = tasks.pop("o1")
    asyncio.run(m.refresh())
    tasks["o1"] = saved
    asyncio.run(m.refresh())
    assert m.orders["o1"] is first and "o1" not in m.detached


def test_an_empty_registry_read_detaches_nothing(tmp_path):
    tasks = {"o1": _task("o1")}
    m = _market(tmp_path, tasks)
    tasks.clear()
    asyncio.run(m.refresh())
    assert "o1" in m.orders


def test_big_job_goes_to_an_idle_miner(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1")})
    c = _client(m)
    c.post("/rl/trainer/tinker/jobs", json=_job("big") | {"max_tokens": 50_000}, headers=_gw("o1"))
    assert len(c.post("/rl/tinker/lease", json=_miner(max_jobs=1, free_tokens=1000)).json()["jobs"]) == 1


def _replay_market(tmp_path, pay):
    async def read_tasks():
        return {"o1": _task("o1")}

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks, factors=F, vocab_size=1 << 20,
                   make_order=lambda task: OrderRuntime(task=task, auth=_auth("x"), pay=pay),
                   ceiling_usd=0.50, usd_per_alpha=1.0, miner_alpha_per_period=100.0)
    asyncio.run(m.refresh())
    return m


def _pay_recorder(struck):
    from types import SimpleNamespace

    async def strike(hotkey, failure_id=None):
        struck.append((hotkey, failure_id))

    async def no(hk):
        return False

    async def write(*a):
        pass

    return SimpleNamespace(strike=strike, is_banned=no, banned_now=lambda hk: False, update=lambda task: None, stop_reason=lambda now: None,
                           records=SimpleNamespace(write_verdict=write), job_id="job-o1",
                           settler=SimpleNamespace(set_max_price=lambda p: None, observe=lambda *a: None))


def test_persisted_routing_strikes_are_drained_with_their_id(tmp_path):
    struck = []
    m = _replay_market(tmp_path, _pay_recorder(struck))
    assert m.misses is not None
    m.misses.queue_strike("5X", m.family.id, "f-1")
    m.admission.trust.verified("5X")
    asyncio.run(m.strike_pending())
    assert struck == [("5X", "f-1")] and list(m.misses.strikes()) == []
    assert m.admission.trust.allowance("5X", 1e9) == m.admission.trust.start_units


def test_downtime_gap_extends_reveal_deadlines(tmp_path):
    m = _replay_market(tmp_path, _pay_recorder([]))
    gaps = []
    m.reveals.extend = gaps.append
    m.board.note_alive = lambda: 42.0
    asyncio.run(m.upkeep_once())
    assert gaps == [42.0]


def test_a_new_offer_is_leasable_at_once(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1")}, mode="on")
    c = _client(m)
    c.post("/rl/trainer/tinker/jobs", json=_job("a"), headers=_gw("o1"))
    assert c.post("/rl/tinker/ask", json=_miner(micro_usd_per_munits=200_000)).json()["accepted"]
    assert len(c.post("/rl/tinker/lease", json=_miner(max_jobs=1, free_tokens=10_000)).json()["jobs"]) == 1


def test_an_offer_in_alpha_is_refused_with_the_option_to_use(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1")}, mode="on")
    r = _client(m).post("/rl/tinker/ask", json=_miner(micro_alpha_per_mtoken=400_000, capacity=16))
    assert r.status_code == 409 and "--usd-per-munits" in r.json()["error"]


def test_the_tick_leaves_a_silent_miner_out_of_the_admission(tmp_path):
    from reliquary.tinker_market.jobs import MINER_SILENT_S

    clock = Clock()
    m = _market(tmp_path, {"o1": _task("o1")}, clock=clock, mode="on")
    for hk, usd in (("5A", 0.10), ("5B", 0.20)):
        m.admission.post(hk, usd)
        m.board.note_contact(hk, heartbeat=True)
    m.tick()
    assert m.admission.allowance("5A") > 0 and m.admission.allowance("5B") == 0
    clock.t += MINER_SILENT_S + 1
    m.board.note_contact("5B", heartbeat=True)
    m.tick()
    assert m.admission.allowance("5B") > 0, "a cheaper miner gone silent keeps nobody out"


def _turn(job_id, prompt):
    return _job(job_id) | {"prompt_tokens": prompt}


def _deliver(c, hk, job_id, tokens):
    [j] = c.post("/rl/tinker/lease", json=_miner(hk, max_jobs=1)).json()["jobs"]
    assert j["job_id"] == job_id
    seq = [{"tokens": tokens, "logprobs": [-0.1] * len(tokens), "stop_reason": "stop"}]
    assert c.post("/rl/tinker/submit", json=_miner(hk, job_id=job_id, sequences=seq)).json() == {"ok": True}


def test_a_gateway_turn_extending_a_delivered_sequence_waits_for_its_miner_and_pays_new_input(tmp_path):
    clock = Clock()
    m = _market(tmp_path, {"o1": _task("o1")}, clock=clock, mode="on")
    for hk in ("5A", "5B"):
        m.admission.post(hk, 0.20)
    m.tick()
    c = _client(m)
    c.post("/rl/trainer/tinker/jobs", json=_turn("t0", [1, 2]), headers=_gw("o1"))
    _deliver(c, "5A", "t0", [5, 6])
    c.post("/rl/trainer/tinker/jobs", json=_turn("t1", [1, 2, 5, 6, 7, 8, 9]), headers=_gw("o1"))
    job = m.board.job("t1")
    assert (job.turn, job.prev_miner, job.prev_context_len, job.episode_id) == (1, "5A", 4, "")
    m.tick()                                          # both miners admitted on the queued demand
    clock.t += 30
    assert c.post("/rl/tinker/lease", json=_miner("5B", max_jobs=1)).json() == {"jobs": []}
    _deliver(c, "5A", "t1", [3])
    [units] = m.ledger.db.execute("SELECT units FROM deliveries WHERE job_id='t1'").fetchone()
    assert units == 1 * 1.0 + (7 - 4) * 0.1
    c.post("/rl/trainer/tinker/jobs", json=_turn("t2", [1, 2, 5, 6, 7, 8, 9, 3, 4]), headers=_gw("o1"))
    assert (m.board.job("t2").turn, m.board.job("t2").prev_context_len) == (2, 8)


def test_a_gateway_turn_with_another_adapter_or_taken_by_another_miner_pays_its_whole_prompt(tmp_path):
    clock = Clock()
    m = _market(tmp_path, {"o1": _task("o1")}, clock=clock, mode="on")
    for hk in ("5A", "5B"):
        m.admission.post(hk, 0.20)
    m.tick()
    c = _client(m)
    c.post("/rl/trainer/tinker/jobs", json=_turn("t0", [1, 2]), headers=_gw("o1"))
    _deliver(c, "5A", "t0", [5, 6])
    other = _turn("u1", [1, 2, 5, 6, 7]) | {"adapter": {"sha256": "ab" * 32, "url": "https://x/a", "rank": 8}}
    c.post("/rl/trainer/tinker/jobs", json=other, headers=_gw("o1"))
    assert (m.board.job("u1").turn, m.board.job("u1").prev_miner) == (0, None)
    c.post("/rl/trainer/tinker/jobs", json=_turn("t1", [1, 2, 5, 6, 7]), headers=_gw("o1"))
    assert m.board.job("t1").prev_miner == "5A"
    m.board.cancel("u1", order="o1")
    clock.t += 61                                     # the wait for 5A is over
    m.tick()
    _deliver(c, "5B", "t1", [3])
    [units] = m.ledger.db.execute("SELECT units FROM deliveries WHERE job_id='t1'").fetchone()
    assert units == 1 * 1.0 + 5 * 0.1


def test_a_reveal_is_forgiven_only_when_asked_after_its_order_stopped(tmp_path):
    from reliquary.tinker_market.store import Commitment

    m = _replay_market(tmp_path, _pay_recorder([]))
    m.board._owner["j"] = "o1"
    count = lambda: m.misses.db.execute("SELECT COUNT(*) FROM requests").fetchone()[0]  # noqa: E731
    book, now = m.reveals, time.time()

    def missed(idx, asked_at):
        book._now = lambda: asked_at
        book.request("j", idx, Commitment("5X", "ab" * 32, 3, 4, asked_at))
        book._now = lambda: asked_at + 10_000
        book.sweep()

    missed(0, now)
    assert count() == 1
    m.orders["o1"].stopped_at = now + 100
    missed(1, now + 50)                                     # asked before the stop: the miner knew it was audited
    assert len(list(m.misses.strikes())) == 1, "two misses: a confirmed failure"
    before = count()
    missed(2, now + 150)                                    # asked after it: not the miner's
    assert count() == before
    m.detached["o1"] = m.orders.pop("o1")
    missed(3, now + 160)
    assert count() == before, "a detached order keeps its stop"



def test_a_slow_upkeep_is_not_downtime(tmp_path, monkeypatch):
    """Liveness beats on its own: an upkeep awaiting the bucket for a minute (the base task's verdicts) is not
    the market down, so leases are not extended for it."""
    import reliquary.base_market.runtime as runtime

    monkeypatch.setattr(runtime, "ALIVE_EVERY_S", 0.02)
    m = _market(tmp_path, {"o1": _task("o1")})
    beats = []
    m.note_alive = lambda: beats.append(time.monotonic()) or 0.0

    async def slow_upkeep():
        await asyncio.sleep(10)

    m.upkeep_once = slow_upkeep

    async def run():
        task = asyncio.create_task(m.run_forever())
        await asyncio.sleep(0.3)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(run())
    assert len(beats) >= 5, "liveness noted while the upkeep is still awaiting"


def test_verdicts_finish_on_their_own_task_one_at_a_time(tmp_path):
    """The upkeep decides and leaves the verdicts to one finishing task: a long batch never holds the upkeep (its
    lease sweep, its records), and a second turn does not start another while one runs."""
    m = _market(tmp_path, {"o1": _task("o1")})
    calls = {"sweep": [], "finish": 0, "saved": 0}
    gate = None

    class Audit:
        async def sweep(self, *, finish=True):
            calls["sweep"].append(finish)

        async def finish_pending(self):
            calls["finish"] += 1
            await gate.wait()

        async def save_beside(self):
            calls["saved"] += 1

    m.audit = Audit()

    async def run():
        nonlocal gate
        gate = asyncio.Event()
        await asyncio.wait_for(m.upkeep_once(), 5)
        await asyncio.sleep(0)
        await asyncio.wait_for(m.upkeep_once(), 5)
        await asyncio.sleep(0)
        assert calls["finish"] == 1, "one finishing task in flight"
        gate.set()
        await m._finish_task
        saved = calls["saved"]
        await asyncio.wait_for(m.upkeep_once(), 5)
        await asyncio.sleep(0)
        assert calls["finish"] == 2
        gate.set()
        await m._finish_task
        assert calls["saved"] > saved

    asyncio.run(run())
    assert calls["sweep"] == [False, False, False]


def test_a_retired_order_writes_its_closing_once_settled_for_good(tmp_path):
    # The payer holds a retired contract order's pay until its closing: a market order (pay as bid, no contract
    # debts) writes it, a measured zero, once its verdicts are written and no period is open.
    from types import SimpleNamespace

    closings, open_periods = [], {"24300": {}}

    async def write_closing():
        closings.append("o1")
        return True

    async def settle():
        return None

    settler = SimpleNamespace(set_max_price=lambda v: None, settle_once=settle, write_closing=write_closing,
                              open_periods=open_periods)
    pay = SimpleNamespace(settler=settler, update=lambda task: None, stop_reason=lambda now: None, records=None,
                          job_id="o1")
    tasks = {"o1": _task("o1"), "o2": _task("o2")}        # an empty registry read detaches nothing

    async def read_tasks():
        return dict(tasks)

    def make(task):
        return OrderRuntime(task=task, auth=_auth("x"), pay=pay if task.task_id == "o1" else None, kind="order")

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks, make_order=make,
                   factors=F, vocab_size=100, ceiling_usd=0.50, usd_per_alpha=2.0, miner_alpha_per_period=100.0,
                   pay_mode="on", family=None)
    asyncio.run(m.refresh())
    asyncio.run(m.settle_once())
    assert closings == [], "a running order writes no closing"
    tasks["o1"] = _task("o1", active=False)                 # retired: listed until its bill is final
    asyncio.run(m.refresh())
    asyncio.run(m.settle_once())
    assert closings == [], "a period still open: not yet"
    open_periods.clear()
    asyncio.run(m.settle_once())
    asyncio.run(m.settle_once())
    assert closings == ["o1"]


def test_a_client_job_status_runs_open_full_retired_then_drained(tmp_path):
    # The platform polls the order control's status form; final counts are the settled totals (the admin's).
    from types import SimpleNamespace

    counts = {"prompts_full": 1, "prompts_complete": 1, "prompts_exhausted": 0, "submissions_accepted": 3,
              "audited": 3, "passed": 2, "complete": False}
    state = {"quiet": False}
    source = SimpleNamespace(job=SimpleNamespace(prompts={0: [1], 1: [2]}), status_counts=lambda: dict(counts),
                             quiet=lambda: state["quiet"])
    settler = SimpleNamespace(set_max_price=lambda v: None, open_periods={"24300": {}}, settled_count=2,
                              totals={"verdicts": 2, "passed": 2, "verified_tokens": 40, "complete": True})
    pay = SimpleNamespace(settler=settler, update=lambda task: None, stop_reason=lambda now: None)
    tasks = {"o1": _task("o1")}

    async def read_tasks():
        return dict(tasks)

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks,
                   make_order=lambda task: OrderRuntime(task=task, auth=_auth("x"), pay=pay, kind="order",
                                                        source=source),
                   factors=F, vocab_size=100, ceiling_usd=0.50, usd_per_alpha=2.0, miner_alpha_per_period=100.0,
                   pay_mode="on", family=None)
    asyncio.run(m.refresh())
    assert m.job_status("o2") is None
    doc = m.job_status("o1")
    assert (doc["state"], doc["prompts_total"], doc["audited"], doc["counts_complete"]) == ("open", 2, 3, False)
    counts["complete"] = True
    assert m.job_status("o1")["state"] == "full"
    tasks["o1"] = _task("o1", active=False)
    asyncio.run(m.refresh())
    assert m.job_status("o1")["state"] == "retired", "a job still in flight"
    state["quiet"] = True
    assert m.job_status("o1")["state"] == "retired", "a period still open"
    settler.open_periods = {}
    counts["complete"] = False                               # cut before the end: final all the same
    doc = m.job_status("o1")
    assert (doc["state"], doc["counts_complete"], doc["audited"], doc["verified_tokens"]) == ("drained", True, 2, 40)


def test_a_retired_orders_counts_are_final_before_its_last_period_is_paid(tmp_path):
    from types import SimpleNamespace

    counts = {"prompts_full": 2, "prompts_complete": 1, "prompts_exhausted": 1, "submissions_accepted": 5,
              "audited": 5, "passed": 4, "complete": True}
    source = SimpleNamespace(job=SimpleNamespace(prompts={0: [1], 1: [2]}), status_counts=lambda: dict(counts),
                             quiet=lambda: True)
    row = {"verdicts": 3, "passed": 2, "verified_tokens": 30}
    settler = SimpleNamespace(set_max_price=lambda v: None, open_periods={"24300": row}, settled_count=2,
                              totals={"verdicts": 2, "passed": 2, "verified_tokens": 40, "complete": True})
    pay = SimpleNamespace(settler=settler, update=lambda task: None, stop_reason=lambda now: None)
    tasks = {"o1": _task("o1")}

    async def read_tasks():
        return dict(tasks)

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks,
                   make_order=lambda task: OrderRuntime(task=task, auth=_auth("x"), pay=pay, kind="order",
                                                        source=source),
                   factors=F, vocab_size=100, ceiling_usd=0.50, usd_per_alpha=2.0, miner_alpha_per_period=100.0,
                   pay_mode="on", family=None)
    asyncio.run(m.refresh())
    assert m.job_status("o1")["counts_complete"] is False, "still running"
    tasks["o1"] = _task("o1", active=False)
    asyncio.run(m.refresh())
    doc = m.job_status("o1")
    assert (doc["state"], doc["counts_complete"], doc["audited"], doc["passed"], doc["verified_tokens"]) == (
        "retired", True, 5, 4, 70), "delivered before pay, never drained before it"
    settler.open_periods = {"24300": {**row, "verdicts": 2}}
    assert m.job_status("o1")["counts_complete"] is False, "a pass older than the last verdict"
    settler.open_periods = {"24300": row}
    settler.totals = {"verdicts": 5, "passed": 4, "verified_tokens": 70, "complete": True}
    assert m.job_status("o1")["counts_complete"] is False, "paid, its open period not removed yet: never twice"
    settler.open_periods = {}
    doc = m.job_status("o1")
    assert (doc["state"], doc["verified_tokens"]) == ("drained", 70)


def _episode_market(tmp_path, settle):
    """A market with one retired agentic order ``o1``: 3 episodes judged, their turns' pay in an open period."""
    from types import SimpleNamespace

    counts = {"prompts_full": 2, "prompts_complete": 2, "prompts_exhausted": 0, "submissions_accepted": 3,
              "audited": 3, "passed": 2, "complete": True}
    source = SimpleNamespace(job=SimpleNamespace(prompts={0: [1], 1: [2]}), status_counts=lambda: dict(counts),
                             quiet=lambda: True, episodic=True, on_job_failed=lambda job, reason: None)
    settler = SimpleNamespace(set_max_price=lambda v: None, settle_once=settle, observe=lambda sid, doc: None,
                              open_periods=None, open_periods_at=None, settled_count=10,
                              totals={"verdicts": 10, "passed": 10, "verified_tokens": 400, "complete": True})
    pay = SimpleNamespace(settler=settler, update=lambda task: None, stop_reason=lambda now: None, records=None,
                          job_id="o1")

    async def read_tasks():
        return {"o1": _task("o1", active=False)}

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks,
                   make_order=lambda task: OrderRuntime(task=task, auth=_auth("x"), pay=pay, kind="order",
                                                        source=source),
                   factors=F, vocab_size=100, ceiling_usd=0.50, usd_per_alpha=2.0, miner_alpha_per_period=100.0,
                   pay_mode="on", family=None)
    asyncio.run(m.refresh())
    return m, settler


def _counting(settler_of, passes):
    async def settle():
        passes.append(1)
        settler_of().open_periods = {"24300": {"verdicts": 30, "passed": 28, "verified_tokens": 500}}
        settler_of().open_periods_at = float(len(passes))
    return settle


def test_an_agentic_orders_counts_are_final_before_its_last_period_is_paid(tmp_path):
    m, settler = _episode_market(tmp_path, _counting(lambda: settler, []))
    assert m.job_status("o1")["counts_complete"] is False, "no settle pass counted its open periods yet"
    asyncio.run(m.settle_once())
    doc = m.job_status("o1")
    assert (doc["state"], doc["counts_complete"], doc["audited"], doc["passed"], doc["verified_tokens"]) == (
        "retired", True, 3, 2, 900), "per episode, its tokens the turns'"
    m._observer("o1", m.orders["o1"])("s1", {})             # a turn's pay document written since
    assert m.job_status("o1")["counts_complete"] is False
    asyncio.run(m.settle_once())
    assert m.job_status("o1")["counts_complete"] is True


def test_an_agentic_orders_counts_are_not_read_during_or_after_a_broken_settle_pass(tmp_path):
    passes, seen = [], []

    async def settle():
        seen.append(m.job_status("o1")["counts_complete"])
        await _counting(lambda: settler, passes)()
        if len(passes) == 2:
            raise RuntimeError("store down after a payment")

    m, settler = _episode_market(tmp_path, settle)
    asyncio.run(m.settle_once())
    assert m.job_status("o1")["counts_complete"] is True
    asyncio.run(m.settle_once())
    assert m.job_status("o1")["counts_complete"] is False, "a period may be both paid and still open"
    asyncio.run(m.settle_once())
    assert seen == [False, False, False] and m.job_status("o1")["counts_complete"] is True


def test_an_agentic_order_waits_for_the_turns_the_audit_still_holds(tmp_path):
    from types import SimpleNamespace

    m, settler = _episode_market(tmp_path, _counting(lambda: settler, []))
    asyncio.run(m.settle_once())
    held = {"o1"}
    m.audit = SimpleNamespace(holds_order=lambda order: order in held)
    assert m.job_status("o1")["counts_complete"] is False, "an abandoned episode's turns are still to be paid"
    held.clear()
    assert m.job_status("o1")["counts_complete"] is True


def test_an_orders_board_slots_refill_apart_from_the_upkeep(tmp_path):
    # A delivered job's slot is refilled by its own loop (refill_once), not after a whole upkeep pass.
    from types import SimpleNamespace

    from reliquary.tinker_market.jobs import SampleJob

    issued = []

    def pending_jobs(n):
        out = [SampleJob(f"o1-j{len(issued) + i}", (1, 2), 1, 8, 1.0, (), None, "ab" * 8, order_id="o1")
               for i in range(n)]
        issued.extend(out)
        return out

    source = SimpleNamespace(window_jobs=4, pending_jobs=pending_jobs, drained=lambda: False, snapshot=lambda: {},
                             on_job_failed=lambda job, reason: None)
    tasks = {"o1": _task("o1")}

    async def read_tasks():
        return dict(tasks)

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks,
                   make_order=lambda task: OrderRuntime(task=task, auth=_auth("x"), kind="order", source=source),
                   factors=F, vocab_size=100, ceiling_usd=0.50, usd_per_alpha=2.0, miner_alpha_per_period=100.0,
                   family=None)
    asyncio.run(m.refresh())
    assert m.refill_once() == 4 and m.refill_once() == 0, "up to the window"
    m.board._jobs.pop(issued[0].job_id)                   # one delivered: its slot is free
    assert m.refill_once() == 1 and len([j for j in m.board._jobs.values() if j.order_id == "o1"]) == 4
    tasks["o1"] = _task("o1", active=False)
    asyncio.run(m.refresh())
    m.board._jobs.pop(issued[1].job_id, None)
    assert m.refill_once() == 0, "a closed order is not refilled"


def test_an_episode_orders_final_counts_stay_per_episode(tmp_path):
    # Its settled totals also count turn pay: the platform checks audited against the admin's per-episode verdicts.
    from types import SimpleNamespace

    counts = {"prompts_full": 2, "prompts_complete": 2, "prompts_exhausted": 0, "submissions_accepted": 3,
              "audited": 3, "passed": 2, "complete": True}
    source = SimpleNamespace(job=SimpleNamespace(prompts={0: [1], 1: [2]}), status_counts=lambda: dict(counts),
                             quiet=lambda: True, episodic=True, on_job_failed=lambda job, reason: None)
    settler = SimpleNamespace(set_max_price=lambda v: None, open_periods={}, settled_count=40,
                              totals={"verdicts": 40, "passed": 38, "verified_tokens": 900, "complete": True})
    pay = SimpleNamespace(settler=settler, update=lambda task: None, stop_reason=lambda now: None)
    tasks = {"o1": _task("o1", active=False)}

    async def read_tasks():
        return dict(tasks)

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks,
                   make_order=lambda task: OrderRuntime(task=task, auth=_auth("x"), pay=pay, kind="order",
                                                        source=source),
                   factors=F, vocab_size=100, ceiling_usd=0.50, usd_per_alpha=2.0, miner_alpha_per_period=100.0,
                   pay_mode="on", family=None)
    asyncio.run(m.refresh())
    doc = m.job_status("o1")
    assert (doc["state"], doc["audited"], doc["passed"], doc["verified_tokens"]) == ("drained", 3, 2, 900)


def test_admit_survives_an_order_added_while_it_awaits(tmp_path):
    """A registry sync that attaches an order while admit awaits a ban check must not break the lease."""
    tasks = {"a": _task("a")}
    m = _market(tmp_path, tasks)

    class Pay:
        def banned_now(self, hotkey):
            return None

        async def is_banned(self, hotkey):
            m.orders["b"] = _make_order(_task("b"))
            return False

    m.orders["a"].pay = Pay()
    assert asyncio.run(m.admit("5Miner")) is True


def test_a_slow_read_of_the_bans_holds_no_miners_call(tmp_path):
    """2026-12-27: each call read them again, one order after the other, and every miner's waited 10 to 20 s."""
    from reliquary.corpus.audit_policy import AuditParams, MinerState
    from reliquary.tinker_market.__main__ import BAN_STALE_S, Pay
    from reliquary.validator.corpus_miner_states import MinerStates
    from reliquary.validator.corpus_validator import ban_check

    clock, documents, gate = Clock(), {"a": {}, "b": {}}, asyncio.Event()
    gate.set()

    class Records:
        async def read_miners(self, job_id):
            await gate.wait()
            return documents[job_id], None

        async def write_miners(self, job_id, document, etag):
            documents[job_id] = document

    def pay(job_id):
        p = Pay.__new__(Pay)
        p.clock, p.params, p.miner_states = clock, AuditParams(), MinerStates(Records(), job_id, clock=clock)
        p.is_banned = ban_check(p.miner_states, p.params, clock=clock)
        return p

    m = _market(tmp_path, {"a": _task("a"), "b": _task("b")})
    for key in ("a", "b"):
        m.orders[key].pay = pay(key)

    async def run():
        assert await m.admit("5Miner") is True, "nothing read yet: it reads"
        gate.clear()
        clock.t += BAN_STALE_S - 1
        reads = asyncio.create_task(m.bans_forever())
        await asyncio.sleep(0)
        assert await asyncio.wait_for(m.admit("5Miner"), 1.0) is True, "the reads are held, not the miners"
        documents["b"] = {"5Miner": MinerState(banned_until=clock.t + 1e6).to_dict()}
        gate.set()
        await asyncio.sleep(0.05)
        assert await m.admit("5Miner") == "banned"
        reads.cancel()
        gate.clear()
        clock.t += BAN_STALE_S + 1
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(m.admit("5Other"), 0.05)     # too old to answer from

    asyncio.run(run())


def _settled_market(tmp_path, clock, settle):
    """A market with one retired order ``o1`` whose settler's pass is ``settle``; its closings."""
    from types import SimpleNamespace

    closings = []

    async def write_closing():
        closings.append("o1")
        return True

    settler = SimpleNamespace(set_max_price=lambda v: None, settle_once=settle, write_closing=write_closing,
                              observe=lambda sid, doc: None, open_periods={})
    pay = SimpleNamespace(settler=settler, update=lambda task: None, stop_reason=lambda now: None, records=None,
                          job_id="o1")

    async def read_tasks():
        return {"o1": _task("o1", active=False)}

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks,
                   make_order=lambda task: OrderRuntime(task=task, auth=_auth("x"), pay=pay, kind="order"),
                   factors=F, vocab_size=100, ceiling_usd=0.50, usd_per_alpha=2.0, miner_alpha_per_period=100.0,
                   pay_mode="on", family=None, clock=clock)
    asyncio.run(m.refresh())
    return m, closings


def test_a_closed_order_is_read_again_only_after_a_new_document_or_an_hour(tmp_path):
    from reliquary.base_market.runtime import SETTLED_RECHECK_S

    now, passes = [1_000_000.0], []

    async def settle():
        passes.append(now[0])

    m, closings = _settled_market(tmp_path, lambda: now[0], settle)
    for _ in range(3):
        asyncio.run(m.settle_once())
        now[0] += 60
    assert len(passes) == 1 and closings == ["o1"]
    m._observer("o1", m.orders["o1"])("s1", {})             # a late pay document flushed
    asyncio.run(m.settle_once())
    assert len(passes) == 2
    now[0] += SETTLED_RECHECK_S
    asyncio.run(m.settle_once())
    assert len(passes) == 3


def test_a_document_flushed_during_the_settle_pass_holds_the_closing(tmp_path):
    late = [True]

    async def settle():
        if late:                                           # after this pass listed the verdicts
            late.clear()
            m._observer("o1", m.orders["o1"])("s1", {})

    m, closings = _settled_market(tmp_path, lambda: 1_000_000.0, settle)
    asyncio.run(m.settle_once())
    assert closings == [], "the pass did not read that document"
    asyncio.run(m.settle_once())
    assert closings == ["o1"]


def test_the_upkeep_does_not_wait_for_a_settle_pass(tmp_path, monkeypatch):
    from reliquary.base_market import runtime as rt

    monkeypatch.setattr(rt, "UPKEEP_EVERY_S", 0.01)

    async def settle():
        await asyncio.sleep(3600)

    m, _ = _settled_market(tmp_path, lambda: 1_000_000.0, settle)
    beats = []

    async def upkeep(**_):
        beats.append(m._settling)

    m.upkeep_once = upkeep

    async def run():
        loops = asyncio.create_task(m.run_forever())
        await asyncio.sleep(0.3)
        loops.cancel()
        await asyncio.gather(loops, return_exceptions=True)

    asyncio.run(run())
    assert beats.count("o1") >= 3


def test_verdicts_are_written_beside_a_long_upkeep_and_one_order_failing_does_not_stop_the_others(tmp_path,
                                                                                                  monkeypatch):
    import types

    from reliquary.base_market import runtime as rt

    monkeypatch.setattr(rt, "UPKEEP_EVERY_S", 0.01)
    m = _market(tmp_path, {"o1": _task("o1"), "o2": _task("o2")})
    flushed, pruned = [], []

    async def flush(records, job_id, observe, *, only_order, held, limit):
        flushed.append(only_order)
        if only_order == "o1":
            raise OSError("bucket down")
        return 0

    async def upkeep(**_):
        await asyncio.sleep(3600)

    for order in m.orders.values():
        order.pay = types.SimpleNamespace(records=None, job_id="j")
    m.ledger.flush, m.upkeep_once = flush, upkeep
    m.reveals = types.SimpleNamespace(prune=lambda: pruned.append(1) or 0, extend=lambda gap: None)

    async def run():
        loops = asyncio.gather(asyncio.create_task(m.pay_forever()), asyncio.create_task(m.prune_forever()),
                               asyncio.create_task(m.upkeep_once()))
        await asyncio.sleep(0.2)
        loops.cancel()
        await asyncio.gather(loops, return_exceptions=True)

    asyncio.run(run())
    assert flushed.count("o1") >= 2 and flushed.count("o2") >= 2 and len(pruned) >= 2


def test_dropping_expired_routings_leaves_the_book_free_most_of_the_time(tmp_path, monkeypatch):
    """The book is locked while one is dropped: on 2026-12-29 every reveal waited behind the clean-up."""
    import time
    import types

    from reliquary.base_market import runtime as rt

    m = _market(tmp_path, {"o1": _task("o1")})
    spans = []

    def prune():
        began = time.monotonic()
        time.sleep(0.02)
        spans.append((began, time.monotonic()))
        return 1

    m.reveals = types.SimpleNamespace(prune=prune)

    async def run():
        loop = asyncio.create_task(m.prune_forever())
        await asyncio.sleep(0.7)
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)

    asyncio.run(run())
    assert len(spans) >= 2
    for (began, ended), (after, _) in zip(spans, spans[1:]):
        assert after - ended >= (ended - began) * (1 / rt.PRUNE_SHARE - 1) * 0.9


def test_an_orders_long_record_write_does_not_hold_the_others_upkeep(tmp_path):
    """2026-12-29: no episode started for 7 minutes, behind the records of a burst."""
    import types

    m = _market(tmp_path, {"o1": _task("o1"), "o2": _task("o2")})
    started, flushing = [], []

    async def run():
        release = asyncio.Event()

        async def slow():
            flushing.append("o1")
            await release.wait()

        async def failing():
            flushing.append("o2")
            raise OSError("bucket down")

        async def upkeep():
            started.append(1)

        m.save_source = lambda *_a, **_k: None
        m._drop_orphan_turns = lambda *_a, **_k: None
        m.orders["o1"].source = types.SimpleNamespace(flush=slow, episodic=True, settle=lambda: None,
                                                      upkeep=upkeep, running=set)
        m.orders["o2"].source = types.SimpleNamespace(flush=failing, episodic=True, settle=lambda: None,
                                                      upkeep=upkeep, running=set)
        for _ in range(3):
            await asyncio.wait_for(m._source_upkeep(alone=False), 1.0)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        assert len(started) == 6, "each order's episodes start at every pass"
        assert flushing.count("o1") == 1, "one write at a time an order"
        assert flushing.count("o2") >= 2, "a failed one is tried again"
        release.set()
        await asyncio.gather(*m._flushes.values())
        await m._source_upkeep(alone=False)
        await asyncio.sleep(0)
        assert flushing.count("o1") == 2
        await asyncio.gather(*m._flushes.values())

    asyncio.run(run())


def test_a_stop_ends_the_running_episodes_although_a_miner_keeps_a_call_open(tmp_path, monkeypatch):
    """Killed after a minute behind open calls, the market never ended them: their boxes kept 30 of a gateway's 32
    places (2026-12-29)."""
    import inspect
    import socket
    import time
    import types

    import uvicorn

    from reliquary.base_market import __main__ as serve
    from reliquary.base_market import runtime as rt
    from reliquary.base_market.runtime import build_base_app

    monkeypatch.setattr(rt, "STOP_EPISODES_S", 0.5)

    text = inspect.getsource(serve)
    assert text.count("uvicorn.run(") == text.count("timeout_graceful_shutdown=SHUTDOWN_REQUESTS_S") == 2
    m = _market(tmp_path, {"o1": _task("o1"), "o2": _task("o2"), "o3": _task("o3")})
    ended, saved = [], []

    async def forever():
        await asyncio.sleep(3600)

    def source(name, fails):
        async def stop():
            ended.append(name)
            if fails:
                raise OSError("gateway down")
            if name == "o3":
                await asyncio.sleep(3600)
        return types.SimpleNamespace(episodic=True, stop=stop)

    m.run_forever = forever
    m.save = lambda: saved.append(len(ended))
    app = build_base_app(m, validator_hotkey="5V", verify=False)

    @app.get("/held")
    async def held():
        await asyncio.sleep(3600)

    async def run():
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error",
                                               timeout_graceful_shutdown=1))
        serving = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        for name in m.orders:
            m.orders[name].source = source(name, name == "o1")
        saved.clear()
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"GET /held HTTP/1.1\r\nHost: x\r\n\r\n")
        await writer.drain()
        await asyncio.sleep(0.2)
        began = time.monotonic()
        server.should_exit = True
        await asyncio.wait_for(serving, 10)
        writer.close()
        return time.monotonic() - began

    assert asyncio.run(run()) < 5
    assert sorted(ended) == ["o1", "o2", "o3"], "one that fails or lasts does not keep the others"
    assert saved and saved[-1] == 3, "the state is written after them"


def test_a_routing_is_dropped_once_no_audit_reads_it_and_that_is_saved(tmp_path, monkeypatch):
    """Kept four hours whatever their audit, the routings filled the disk (2026-12-30)."""
    import types

    from reliquary.base_market import runtime as rt

    m = _market(tmp_path, {"o1": _task("o1")})
    now, asked, dropped = [10_000.0], [], []
    m.clock = lambda: now[0]
    rows = [(1, "judged", 0), (2, "waiting", 0), (3, "judged", 1)]
    m.reveals = types.SimpleNamespace(
        closed_before=lambda when: asked.append(when) or [r for r in rows if r[0] not in dropped],
        drop=lambda ids: dropped.extend(ids) or len(ids))
    m.audit = types.SimpleNamespace(saved=0, needed_routings=lambda: ({("waiting", 0)}, 5))
    prune = lambda: asyncio.run(m._prune_reveals())
    assert prune() == 0 and dropped == [], "the state on the disk still names them"
    m.audit.saved = 5
    assert [prune() for _ in range(3)] == [1, 1, 0] and dropped == [1, 3]
    assert asked == [10_000.0 - rt.REVEAL_KEPT_S], "not listed again at every pass"
    m._useless_next = 0.0
    m.audit.needed_routings = lambda: (set(), 6)
    m.audit.saved = 6
    assert prune() == 1 and dropped == [1, 3, 2]
