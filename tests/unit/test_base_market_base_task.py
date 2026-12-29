"""The base task as background work on a base market (LoRA market phase 2b, design section 7): a base order (pricing
``base``) the admin gave the market is served in class ``background``, only on the space client jobs leave, never
counted as committed work, recorded in output tokens at no price, paid by the fixed share through its archives, and
retired by the market once complete so the plan's next shard can start."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from reliquary.base_market.orders import CorpusJobView, OrderSource
from reliquary.base_market.runtime import BaseMarket, OrderRuntime
from reliquary.tinker_market.task import TinkerTask
from tests.unit.test_base_market_orders import DRAW, F, MODEL, REV, Clock, Records, _seqs

BASE_ORDER, CLIENT = "order-gen-base-s7-verifiable-0000", "order-gen-p1"
BASE_PARAMS = {"base_market": True, "pricing": "base", "cap": 0.0, "audit_q": 0.02, "audit_hold_seconds": 1800}


def _view(job_id, *, prompts, samples, max_new, job_class="elastic", kind="gen"):
    return CorpusJobView(job_id=job_id, prompts={i: (1, 2, 3 + i) for i in range(prompts)},
                         samples_per_prompt=samples, max_new_tokens=max_new, draw=dict(DRAW), seed=None, eos_ids=(2,),
                         kind=kind, audit_q=0.02 if job_class == "background" else 0.2, prompt_start=0,
                         prompt_count=prompts, deadline_at=2_000_000.0, job_class=job_class)


def _task(task_id, params, active=True):
    return TinkerTask(task_id=task_id, job_id=task_id, model_id=MODEL, model_revision=REV, cap=float(params.get(
        "cap", 0.1)), max_price=None, audit_params={k: v for k, v in params.items() if k.startswith("audit_")},
        active=active, admitting=True, params=dict(params))


def _market(tmp_path, records, *, clock=None, base_prompts=8, client_prompts=0, base_window=64, mode="shadow",
            retired=None, active=None):
    """A market with the base task (and a client batch order when ``client_prompts``)."""
    from reliquary.base_market.base_task import is_base_task

    active = active if active is not None else {"base": True}

    async def read_tasks():
        tasks = {BASE_ORDER: _task(BASE_ORDER, BASE_PARAMS, active=active["base"])}
        if client_prompts and active.get("client", True):
            tasks[CLIENT] = _task(CLIENT, {"base_market": True})
        return tasks

    def make_order(task):
        background = is_base_task(task)

        async def factory():
            if background:
                view = _view(task.job_id, prompts=base_prompts, samples=4, max_new=1000, job_class="background")
                return OrderSource(view, records=records, adapter=None, factors=F, clock=m.clock,
                                   window_jobs=base_window, order_id=task.task_id)
            view = _view(task.job_id, prompts=client_prompts, samples=1, max_new=100)
            return OrderSource(view, records=records, adapter=None, factors=F, clock=m.clock, order_id=task.task_id)

        async def no_gateway(token):
            return False

        async def finish():
            retired.append(task.task_id)
            active["base"] = False

        return OrderRuntime(task=task, auth=no_gateway, kind="order", source_factory=factory, background=background,
                            finish=finish if background and retired is not None else None)

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks, make_order=make_order, factors=F,
                   vocab_size=100, ceiling_usd=0.50, usd_per_alpha=1.0, miner_alpha_per_period=100.0,
                   family=None, clock=clock or time.time, pay_mode=mode)
    asyncio.run(m.refresh())
    return m


def _size(job):
    return len(job.prompt_tokens) + job.max_tokens * job.num_samples


def test_the_base_task_is_queued_as_background_work(tmp_path):
    m = _market(tmp_path, Records())
    asyncio.run(m.upkeep_once())
    queued = list(m.board._jobs.values())
    assert len(queued) == 8 and {j.job_class for j in queued} == {"background"}
    assert {j.order_id for j in queued} == {BASE_ORDER} and {j.num_samples for j in queued} == {4}
    m.close()


def test_no_background_job_is_given_while_a_client_job_waits(tmp_path):
    m = _market(tmp_path, Records(), client_prompts=6)
    asyncio.run(m.upkeep_once())

    def lease(**kw):
        return [m.board._jobs[j["job_id"]].job_class for j in m.board.lease("5Miner", **kw)]

    assert lease(max_jobs=4, free_tokens=1_000_000) == ["elastic"] * 4
    assert lease(max_jobs=100, free_tokens=1) == [], "a client job is waiting for room: the space stays free"
    assert lease(max_jobs=100, free_tokens=1_000_000) == ["elastic"] * 2, "the last client jobs, no background with them"
    assert set(lease(max_jobs=100, free_tokens=20_000)) == {"background"}, "no client job left: the base task"
    m.close()


def test_background_fills_the_free_space_when_no_client_waits(tmp_path):
    m = _market(tmp_path, Records())
    asyncio.run(m.upkeep_once())
    leased = m.board.lease("5Miner", max_jobs=100, free_tokens=12_010)
    sizes = [_size(m.board._jobs[j["job_id"]]) for j in leased]
    assert len(leased) == 3 and sum(sizes) <= 12_010 < sum(sizes) + sizes[0], "as much as the space holds"
    m.close()


def test_background_work_is_never_committed_work(tmp_path):
    m = _market(tmp_path, Records(), client_prompts=2)
    asyncio.run(m.upkeep_once())
    assert set(m.paces()) == {CLIENT}, "no floor, no deadline: the base task is not paced"
    signals = m.signals()
    assert set(signals["committed"]) == {CLIENT} and signals["queued_units"]["background"] > 0
    client_only = m.paces()[CLIENT].remaining_units
    elastic = m.quote(0.0, "elastic")
    assert elastic == client_only + signals["queued_units"]["elastic"]
    seen = []
    m.admission.tick = lambda demand, *a, **k: seen.append(demand)
    m.tick()
    from reliquary.base_market.runtime import DRAIN_S
    from reliquary.base_market.schedule import floors

    queued_client = sum(j.units for j in m.board._jobs.values() if j.job_class != "background")
    assert seen == [sum(floors(m.paces(), m.clock()).values()) + queued_client / DRAIN_S]
    m.close()


def test_leases_share_one_count_of_an_orders_remaining_work(tmp_path, monkeypatch):
    from reliquary.base_market import runtime

    m = _market(tmp_path, Records(), client_prompts=6)
    asyncio.run(m.upkeep_once())
    source, counts = m.orders[CLIENT].source, []
    real = source.progress
    monkeypatch.setattr(source, "progress", lambda: counts.append(1) or real())
    m._lease_remaining.clear()
    for _ in range(5):
        m.board.lease("5Miner", max_jobs=1, free_tokens=20_000)
    assert len(counts) == 1, "a lease call does not count every slot again"
    m.paces()
    assert len(counts) == 2, "the admission and the signals read the exact count"
    monkeypatch.setattr(runtime, "LEASE_PACE_STALE_S", -1.0)
    m.board.lease("5Miner", max_jobs=1, free_tokens=20_000)
    assert len(counts) == 3, "an old count is read again"
    m.close()


def test_a_background_delivery_is_recorded_in_output_tokens_at_no_price(tmp_path):
    m = _market(tmp_path, Records(), mode="on")
    asyncio.run(m.upkeep_once())
    m.admission.trust.allowance = lambda hk, held: 1e12      # served at the ceiling (compat): a priced lease
    [lease] = m.board.lease("5Miner", max_jobs=1, free_tokens=100_000)
    assert m.board._jobs[lease["job_id"]].price is not None
    m.board.submit_result("5Miner", lease["job_id"], _seqs(4))
    for k in range(4):
        delivered = m.ledger.delivery(lease["job_id"], k)
        assert delivered["price"] is None and delivered["units"] is None and delivered["tokens"] == 2, delivered
    assert m.orders[BASE_ORDER].source.awaiting(), "its sequences await the audit"
    m.close()


@pytest.mark.parametrize("hotkey", ["5Dear", "5NoOffer"])
def test_the_base_task_is_for_all_after_the_customers_jobs(tmp_path, hotkey):
    clock = Clock()
    m = _market(tmp_path, Records(), clock=clock, mode="on", client_prompts=1)
    m.compat_until = 0.0
    asyncio.run(m.upkeep_once())
    m.admission.post("5Cheap", 0.10)
    m.admission.trust.verified("5Cheap")
    m.admission.post("5Dear", 0.40)
    m.board.lease("5Cheap", max_jobs=0, free_tokens=100_000)
    m.tick()

    def ask():
        [job] = [m.board._jobs[j["job_id"]] for j in m.board.lease(hotkey, max_jobs=1, free_tokens=100_000)]
        return job.job_class, job.price

    assert ask() == ("background", 0.0), "the client's job is kept for the offer: it does not wait idle"
    clock.t += 30.0
    assert ask() == ("background", 0.0), "as long as the order is in time"
    m.targets._at[CLIENT] = clock.t - 1.0
    m.tick()
    assert m.targets.late(CLIENT)
    assert ask()[0] == "elastic"
    assert ask() == ("background", 0.0), "no client's job is waiting"
    m.admission.trust.allowance = lambda hk, inflight: inflight    # its trust is all in flight
    assert (m.board.lease(hotkey, max_jobs=1, free_tokens=100_000), m.board.refusal) == ([], "not_admitted")
    m.close()


def _offer_first(tmp_path):
    """A market from the cut-off date on, with one miner served first, 5Cheap, and one with a dearer offer, 5Dear; the
    client order's jobs counted after a refill."""
    clock = Clock()
    m = _market(tmp_path, Records(), clock=clock, mode="on", client_prompts=1000)
    m.batches.mode = "off"              # what it runs does not bound it here (test_base_market_batch.py)
    m.compat_until = 0.0
    for hotkey, usd in (("5Cheap", 0.10), ("5Dear", 0.40)):
        m.admission.post(hotkey, usd)
        m.admission.trust.verified(hotkey)

    def on_board():
        m.refill_once()
        return sum(1 for j in m.board._jobs.values() if j.order_id == CLIENT)

    def take(hotkey, n):
        assert len(m.board.lease(hotkey, max_jobs=n, free_tokens=10**7)) == n

    return m, clock, on_board, take


def test_from_the_date_an_orders_queue_is_kept_full_whatever_is_leased(tmp_path):
    from reliquary.base_market.runtime import ORDER_QUEUE

    m, clock, on_board, take = _offer_first(tmp_path)
    m.board.lease("5Cheap", max_jobs=0, free_tokens=10**7)
    m.tick()
    for taken in (0, 1, 2):
        assert on_board() == ORDER_QUEUE + 64 * taken
        take("5Cheap", 64)
    m.close()


def test_before_the_date_whoever_holds_an_orders_jobs_they_fill_its_window(tmp_path):
    m, clock, on_board, take = _offer_first(tmp_path)
    m.compat_until = clock.t + 60.0
    m.tick()
    assert on_board() == 64
    take("5Cheap", 40)
    assert m.admission.first("5Cheap") and on_board() == 64
    m.close()


def test_background_in_flight_never_holds_back_a_client_job(tmp_path):
    clock, active = Clock(), {"base": True, "client": False}
    m = _market(tmp_path, Records(), clock=clock, mode="on", client_prompts=2, active=active)
    m.compat_until = 0.0
    asyncio.run(m.upkeep_once())
    m.admission.post("5Miner", 0.10)
    leased = m.board.lease("5Miner", max_jobs=10, free_tokens=100_000)
    background = sum(m.board._jobs[j["job_id"]].units for j in leased)
    assert background > 0
    m.admission.allowance = lambda hk: background / 2               # its client allowance, under its background
    active["client"] = True
    asyncio.run(m.refresh())
    asyncio.run(m.upkeep_once())
    [lease] = m.board.lease("5Miner", max_jobs=1, free_tokens=100_000)
    assert m.board._jobs[lease["job_id"]].order_id == CLIENT, "the client job is leased beside the base task"
    m.close()


def test_the_ceiling_never_prices_the_base_task(tmp_path):
    from reliquary.base_market.base_task import base_task_pay

    records = SimpleNamespace(read_settlement=None)
    m = _market(tmp_path, Records(), mode="on")
    task = m.orders[BASE_ORDER].task
    pay = base_task_pay(task, records=records, archives=None, oldest_pending=lambda: None, clock=m.clock)
    assert pay.settler._base and not pay.settler._pay_as_bid and pay.settler._max_price is None
    m.orders[BASE_ORDER].pay = pay
    asyncio.run(m.refresh())
    assert pay.settler._max_price is None, "the base's ceiling bounds client orders only"
    m.close()


def test_the_base_task_retires_once_complete_and_drained(tmp_path):
    clock, retired = Clock(), []
    m = _market(tmp_path, Records(), clock=clock, base_prompts=2, retired=retired)
    asyncio.run(m.upkeep_once())
    leases = m.board.lease("5Miner", max_jobs=10, free_tokens=100_000)
    assert len(leases) == 2
    for lease in leases:
        m.board.submit_result("5Miner", lease["job_id"], _seqs(4))
    source = m.orders[BASE_ORDER].source
    sids = list(source.awaiting())
    for sid in sids[:-1]:
        m.on_order_verdict(BASE_ORDER, sid, True)
    asyncio.run(m.upkeep_once())
    assert retired == [], "a sequence still awaits its verdict"
    m.on_order_verdict(BASE_ORDER, sids[-1], True)
    asyncio.run(m.upkeep_once())
    assert retired == [BASE_ORDER]
    asyncio.run(m.upkeep_once())
    assert retired == [BASE_ORDER], "retired once"
    asyncio.run(m.refresh())
    assert m.orders[BASE_ORDER].stopped_at is not None and m.orders[BASE_ORDER].stop_reason == "retired"
    m.close()


def test_a_restart_resumes_the_shard_without_issuing_a_slot_twice(tmp_path):
    records = Records()
    m = _market(tmp_path, records, base_prompts=3, base_window=2)
    asyncio.run(m.upkeep_once())
    [lease] = m.board.lease("5Miner", max_jobs=1, free_tokens=100_000)
    m.board.submit_result("5Miner", lease["job_id"], _seqs(4))
    asyncio.run(m.upkeep_once())
    issued = {j.job_id for j in m.board._jobs.values()}
    m.save()
    m.close()
    again = _market(tmp_path, records, base_prompts=3, base_window=2)
    asyncio.run(again.upkeep_once())
    assert {j.job_id for j in again.board._jobs.values()} == issued
    prompt_of = {job_id.split(":")[1] for job_id in issued}
    assert lease["job_id"].split(":")[1] not in prompt_of, "the delivered prompt is not issued again"
    assert len(records.subs[BASE_ORDER]) == 4
    again.close()


def test_a_market_without_a_base_task_serves_no_background(tmp_path):
    from reliquary.base_market.__main__ import base_tasks

    def entry(task_id, params, model=MODEL):
        return SimpleNamespace(task_id=task_id, job_id=task_id, status="active", mechanism="corpus-generation",
                               params={"settlement": "period-ema-v1", "cap": 0.0, **params}, contract=None,
                               admission="open", model={"id": model, "revision": REV})

    from reliquary.validator import rl_supervisor

    orig = rl_supervisor.task_model
    try:
        rl_supervisor.task_model = lambda e: e.model
        entries = {"on-control": entry("on-control", {"pricing": "base"}),
                   "elsewhere": entry("elsewhere", BASE_PARAMS, model="Qwen/Qwen3.8-27B")}
        assert base_tasks(entries, MODEL, REV) == {}, "an order-control base order or another base's: not here"
        entries["here"] = entry("here", BASE_PARAMS)
        assert list(base_tasks(entries, MODEL, REV)) == ["here"]
    finally:
        rl_supervisor.task_model = orig


def test_a_large_shard_snapshot_stays_small_and_restores(tmp_path):
    from reliquary.base_market.orders import PASSED

    view = _view(BASE_ORDER, prompts=5000, samples=4, max_new=1000, job_class="background")
    src = OrderSource(view, records=Records(), adapter=None, factors=F, clock=time.time)
    jobs = src.pending_jobs(4999)
    for job in jobs:
        from reliquary.tinker_market.jobs import JobResult

        for sid in src.on_delivered(job, JobResult(job.job_id, "5M", _seqs(4), 1.0)):
            src.on_verdict(sid, True)
    src._outbox.clear()
    doc = json.loads(json.dumps(src.snapshot()))
    assert len(json.dumps(doc)) < 200_000
    again = OrderSource(view, records=Records(), adapter=None, factors=F, clock=time.time)
    again.restore(doc)
    assert again._slots.keys() == src._slots.keys() and all(
        (a.status, a.attempts, a.failures, a.refused) == (b.status, b.attempts, b.failures, b.refused)
        for a, b in zip((again._slots[k] for k in src._slots), src._slots.values()))
    assert again._slots[(0, 0)].status == PASSED
    assert [j.job_id for j in again.pending_jobs(5)] == [f"{BASE_ORDER}:4999:0"]
    assert not again.complete


# ---- the source journal: no full state save on the delivery path ---------------------------------------------------

def _drive(src, rounds=3):
    """Issue, deliver, judge and fail a few jobs: every kind of mutation."""
    from reliquary.tinker_market.jobs import JobResult, SampleJob

    for r in range(rounds):
        jobs = src.pending_jobs(3)
        for k, job in enumerate(jobs):
            if k == 2:
                src.on_job_failed(SampleJob(job.job_id, (), 1, 1, 1.0, (), None, "", refused_by={"5Lapsed"}),
                                  "no miner completed the job")
                continue
            sids = src.on_delivered(job, JobResult(job.job_id, f"5M{r}", _seqs(job.num_samples), 10.0 + r))
            for i, sid in enumerate(sids):
                src.on_verdict(sid, i != 1, charged=i == 1)


def _state(src):
    return json.loads(json.dumps(src.snapshot(), sort_keys=True))


def test_a_snapshot_and_its_journal_rebuild_the_source_exactly():
    from reliquary.base_market.orders import replay_journal

    view = _view(BASE_ORDER, prompts=6, samples=4, max_new=1000, job_class="background")
    lines = []
    src = OrderSource(view, records=Records(), adapter=None, factors=F, clock=time.time)
    _drive(src, rounds=1)
    base = src.snapshot()
    src.journal = lambda op: lines.append(json.dumps(op))
    _drive(src, rounds=3)
    assert lines and {json.loads(x)["op"] for x in lines} == {"issue", "delivered", "verdict", "failed"}
    again = OrderSource(view, records=Records(), adapter=None, factors=F, clock=time.time)
    again.restore(json.loads(json.dumps(base)))
    assert replay_journal(again, lines + ['{"op": "deliv']) == len(lines), "a torn last line is ignored"
    assert _state(again) == _state(src)
    assert replay_journal(again, lines) == 0, "lines the snapshot covers are skipped"


def test_deliveries_append_to_the_journal_and_a_crash_loses_nothing(tmp_path, monkeypatch):
    from reliquary.base_market import runtime as rt

    records = Records()
    m = _market(tmp_path, records, base_prompts=6, base_window=4)
    asyncio.run(m.upkeep_once())
    source = m.orders[BASE_ORDER].source
    saved = []
    real = source.snapshot
    source.snapshot = lambda: saved.append(1) or real()
    leases = m.board.lease("5Miner", max_jobs=2, free_tokens=100_000)
    for lease in leases:
        m.board.submit_result("5Miner", lease["job_id"], _seqs(4))
    [sid, *_] = source.awaiting()
    m.on_order_verdict(BASE_ORDER, sid, True)
    asyncio.run(m.upkeep_once())
    assert saved == [], "no full state save within the compaction interval"
    queued = {j.job_id for j in m.board._jobs.values() if j.leased_by is None}
    state = _state(source)
    m.board._store.close()                                  # the crash: no save, no compaction
    m.ledger.close()
    again = _market(tmp_path, records, base_prompts=6, base_window=4)
    restored = again.orders[BASE_ORDER].source
    assert _state(restored) | {"outbox": {}} == state | {"outbox": {}}
    asyncio.run(again.upkeep_once())
    assert {j.job_id for j in again.board._jobs.values()} >= queued
    delivered = {lease["job_id"] for lease in leases}
    assert not delivered & {j.job_id for j in again.board._jobs.values()}, "a delivered job is never issued again"
    assert len(records.subs[BASE_ORDER]) == 8
    # Past the interval the state is compacted and the journal starts over.
    monkeypatch.setattr(rt, "JOURNAL_COMPACT_S", 0.0)
    asyncio.run(again.upkeep_once())
    assert again._journal_path(BASE_ORDER).stat().st_size == 0
    again.close()


def test_a_miners_share_reads_the_board_once_and_counts_what_each_other_holds(tmp_path, monkeypatch):
    """2026-12-29: a pass over the board for each miner in contact, on every lease call, took half of the loop."""
    m = _market(tmp_path, Records(), base_prompts=400)
    asyncio.run(m.upkeep_once())
    miners = [f"5M{i:02d}" for i in range(8)]
    m.admission.trust.restore({hk: 1e15 for hk in miners})
    for hk in miners:
        m.board.lease(hk, max_jobs=0, free_tokens=10**9)
    for k, hk in enumerate(miners[:6]):
        assert len(m.board.lease(hk, max_jobs=k + 1, free_tokens=10**9)) == k + 1
    held = {hk: m.board.held_by(hk) for hk in miners}
    assert len(set(held.values())) == 7, "six different loads, and none"
    allowed = m.admission.trust.allowance
    monkeypatch.setattr(m.board, "held_by", lambda *_a, **_k: pytest.fail("a pass over the whole board"))
    share = m._share(miners[0], m._in_hand())
    assert {hk: o.units for hk, o in share._by.items()} == {hk: allowed(hk, held[hk]) - held[hk] for hk in miners[1:]}
    m.close()


def test_a_state_slow_to_write_is_written_less_often(tmp_path):
    """2026-12-29: 1.8 GB written whole every minute held the loop until the bucket's calls timed out."""
    from reliquary.base_market import runtime as rt

    m = _market(tmp_path, Records(), base_prompts=2)
    journal = m._journals[BASE_ORDER]
    at = journal.compacted_at
    assert not journal.due(at + 59) and journal.due(at + 60)
    journal.write_s = 30.0
    assert not journal.due(at + 1499) and journal.due(at + 1500), "2 % of the time at most"
    journal.size = lambda: rt.JOURNAL_COMPACT_BYTES
    assert journal.due(at)
    journal.state_bytes = 2 * rt.JOURNAL_COMPACT_BYTES
    assert not journal.due(at), "a journal still smaller than the state waits"
    m.save_source(BASE_ORDER, force=True)
    journal = m._journals[BASE_ORDER]
    assert journal.write_s > 0 and journal.state_bytes == m._source_path(BASE_ORDER).stat().st_size
    m.close()


# ---- pre-deploy review: window, journal failures, idle journals, final shards ------------------------------------

@pytest.mark.parametrize("offer", [False, True])
def test_a_trusted_miner_takes_all_the_base_jobs_its_space_fits_and_the_queue_refills_for_the_others(tmp_path, offer):
    from reliquary.base_market.runtime import BACKGROUND_QUEUED_PER_MINER, BACKGROUND_WINDOW_MIN

    miners = [f"5M{i:02d}" for i in range(10)]
    m = _market(tmp_path, Records(), base_prompts=2000, mode="on" if offer else "shadow")
    m.batches.mode = "off"              # what it runs does not bound it here (test_base_market_batch.py)
    asyncio.run(m.upkeep_once())
    assert len(m.board._jobs) == BACKGROUND_WINDOW_MIN, "the floor before any miner is seen"
    for hk in miners:
        m.board.note_contact(hk, heartbeat=True)
    m.admission.trust.restore({hk: 1e15 for hk in miners})
    if offer:                                          # served first from the cut-off date on: the same base task
        m.compat_until = 0.0
        m.admission.post(miners[0], 0.10)
        m.admission.trust.verified(miners[0])
        m.tick()
        assert m.admission.first(miners[0]) and not m.admission.first(miners[1])
    asyncio.run(m.upkeep_once())
    queued = len(miners) * BACKGROUND_QUEUED_PER_MINER
    assert len(m.board._jobs) == queued
    big = m.board.lease(miners[0], max_jobs=1000, free_tokens=10**9)
    assert len(big) == queued, "its space and its trust bound it"
    asyncio.run(m.upkeep_once())
    free = [j for j in m.board._jobs.values() if j.leased_by is None]
    assert len(free) == queued, "what is leased does not take the others' room"
    assert len(m.board.lease(miners[1], max_jobs=1000, free_tokens=10**9)) == queued
    m.close()


def test_a_new_hotkey_takes_base_jobs_only_within_its_trust_in_shadow_too(tmp_path):
    m = _market(tmp_path, Records(), base_prompts=400)
    m.board.note_contact("5New", heartbeat=True)
    asyncio.run(m.upkeep_once())
    unit = next(iter(m.board._jobs.values())).units
    m.admission.trust.start_units = 3 * unit
    leased = m.board.lease("5New", max_jobs=1000, free_tokens=10**9)
    assert len(leased) == 3
    assert m.board.lease("5New", max_jobs=1000, free_tokens=10**9) == []
    assert m.board.refusal == "not_admitted"
    m.close()


def test_a_failed_journal_write_changes_nothing():
    from reliquary.tinker_market.jobs import JobResult, SampleJob

    view = _view(BASE_ORDER, prompts=3, samples=2, max_new=100, job_class="background")
    src = OrderSource(view, records=Records(), adapter=None, factors=F, clock=time.time)
    [job, other] = src.pending_jobs(2)
    [sid, _] = src.on_delivered(other, JobResult(other.job_id, "5M", _seqs(2), 1.0))

    def full(op):
        raise OSError(28, "No space left on device")

    src.journal = full
    before = _state(src)
    for call in (lambda: src.on_delivered(job, JobResult(job.job_id, "5M", _seqs(2), 1.0)),
                 lambda: src.on_verdict(sid, True),
                 lambda: src.on_job_failed(SampleJob(job.job_id, (), 1, 1, 1.0, (), None, ""), "x"),
                 lambda: src.pending_jobs(5)):
        try:
            call()
        except OSError:
            pass
        else:
            raise AssertionError("the write error is raised")
        assert _state(src) == before


def test_a_broken_journal_line_is_accepted_only_last():
    from reliquary.base_market.orders import replay_journal

    view = _view(BASE_ORDER, prompts=3, samples=2, max_new=100, job_class="background")
    lines = []
    src = OrderSource(view, records=Records(), adapter=None, factors=F, clock=time.time)
    src.journal = lambda op: lines.append(json.dumps(op))
    src.pending_jobs(3)
    fresh = OrderSource(view, records=Records(), adapter=None, factors=F, clock=time.time)
    import pytest

    with pytest.raises(ValueError, match="broken"):
        replay_journal(fresh, [lines[0], '{"op": "iss', *lines[1:]])
    fresh = OrderSource(view, records=Records(), adapter=None, factors=F, clock=time.time)
    assert replay_journal(fresh, [*lines, '{"op": "iss', ""]) == len(lines)


def test_a_journal_write_failure_on_the_market_recovers_without_a_torn_line(tmp_path):
    records = Records()
    m = _market(tmp_path, records, base_prompts=4, base_window=4)
    asyncio.run(m.upkeep_once())
    journal = m._journals[BASE_ORDER]
    real, failing = journal.handle, [True]

    class Torn:
        def __getattr__(self, name):
            return getattr(real, name)

        def write(self, text):
            if failing[0]:
                real.write(text[: len(text) // 2])         # a partial write, then the disk is full
                real.flush()
                raise OSError(28, "No space left on device")
            return real.write(text)

    journal.handle = Torn()
    [lease] = m.board.lease("5Miner", max_jobs=1, free_tokens=100_000)
    try:
        m.board.submit_result("5Miner", lease["job_id"], _seqs(4))
    except OSError:
        pass
    source = m.orders[BASE_ORDER].source
    assert lease["job_id"] in source.outstanding(), "nothing applied"
    failing[0] = False
    asyncio.run(m.upkeep_once())                           # space again: the result the board kept is delivered
    assert lease["job_id"] not in source.outstanding() and len(source.awaiting()) == 4
    text = m._journal_path(BASE_ORDER).read_text()
    assert all(json.loads(line) for line in text.splitlines()), "no torn line left in the journal"
    m.close()


def test_a_corrupt_journal_leaves_the_order_unattached_and_the_journal_untouched(tmp_path):
    records = Records()
    m = _market(tmp_path, records, base_prompts=4, base_window=2)
    asyncio.run(m.upkeep_once())
    [lease] = m.board.lease("5Miner", max_jobs=1, free_tokens=100_000)
    m.board.submit_result("5Miner", lease["job_id"], _seqs(4))
    path = m._journal_path(BASE_ORDER)
    lines = path.read_text().splitlines()
    m.board._store.close()
    m.ledger.close()
    path.write_text("\n".join([lines[0], '{"op": "deliv', *lines[1:]]) + "\n")
    body = path.read_text()
    again = _market(tmp_path, records, base_prompts=4, base_window=2)
    assert again.orders[BASE_ORDER].source is None and path.read_text() == body
    again.board._store.close()
    again.ledger.close()


def test_an_idle_journal_is_not_compacted_and_a_drained_or_detached_one_is_closed(tmp_path, monkeypatch):
    from reliquary.base_market import runtime as rt

    clock, active = Clock(), {"base": True, "client": True}
    m = _market(tmp_path, Records(), clock=clock, base_prompts=1, client_prompts=1, active=active)
    asyncio.run(m.upkeep_once())
    monkeypatch.setattr(rt, "JOURNAL_COMPACT_S", 0.0)
    asyncio.run(m.upkeep_once())                           # compacts what changed
    saved = []
    for runtime in m.orders.values():
        real = runtime.source.snapshot
        runtime.source.snapshot = lambda real=real: saved.append(1) or real()
    asyncio.run(m.upkeep_once())
    assert saved == [], "nothing changed: no compaction"
    [base_job] = [j for j in m.board._jobs.values() if j.order_id == BASE_ORDER]
    for _ in range(2):                                     # the client job, then the base task
        m.board.lease("5Miner", max_jobs=10, free_tokens=100_000)
    m.board.submit_result("5Miner", base_job.job_id, _seqs(4))
    for sid in list(m.orders[BASE_ORDER].source.awaiting()):
        m.on_order_verdict(BASE_ORDER, sid, True)
    asyncio.run(m.upkeep_once())
    assert BASE_ORDER not in m._journals, "drained: its journal closed"
    active["client"] = False
    asyncio.run(m.refresh())
    assert CLIENT in m.detached and CLIENT not in m._journals, "detached: its journal closed"
    m.close()


def test_a_retired_base_shard_turns_final_once_settled_and_is_never_reloaded(tmp_path):
    clock, retired, active = Clock(), [], {"base": True}
    records = Records()
    m = _market(tmp_path, records, clock=clock, base_prompts=1, retired=retired, active=active)
    asyncio.run(m.upkeep_once())
    [lease] = m.board.lease("5Miner", max_jobs=1, free_tokens=100_000)
    m.board.submit_result("5Miner", lease["job_id"], _seqs(4))
    for sid in list(m.orders[BASE_ORDER].source.awaiting()):
        m.on_order_verdict(BASE_ORDER, sid, True)
    asyncio.run(m.upkeep_once())
    assert retired == [BASE_ORDER]
    asyncio.run(m.refresh())                               # the registry now says retired
    asyncio.run(m.settle_once())
    assert BASE_ORDER not in m.orders and BASE_ORDER not in m.detached, "final: let go"
    asyncio.run(m.refresh())
    assert BASE_ORDER not in m.orders, "a retired entry that is final is not attached again"
    m.close()
    again = _market(tmp_path, records, clock=clock, base_prompts=1, retired=retired, active=active)
    assert BASE_ORDER not in again.orders, "nor after a restart"
    again.close()


# ---- a shard's last jobs never keep the engines waiting -----------------------------------------------------------

def _let_go(m, clock, job_id, miner):
    """``miner`` let ``job_id`` go: its lease ran out."""
    m.board.job(job_id).lease_expires = clock.t - 1.0
    m.board.note_contact(miner, clock.t, heartbeat=True)
    m.board.sweep(clock.t)


def _verdicts(m):
    for sid in list(m.orders[BASE_ORDER].source.awaiting()):
        m.on_order_verdict(BASE_ORDER, sid, True)


def test_a_shards_last_job_a_miner_let_go_is_given_up_and_the_next_shard_starts(tmp_path):
    clock, retired = Clock(), []
    m = _market(tmp_path, Records(), clock=clock, base_prompts=2, retired=retired)
    asyncio.run(m.upkeep_once())
    first, last = (j["job_id"] for j in m.board.lease("5Miner", max_jobs=10, free_tokens=100_000))
    m.board.submit_result("5Miner", first, _seqs(4))
    _let_go(m, clock, last, "5Miner")
    assert [j["job_id"] for j in m.board.lease("5Other", max_jobs=10, free_tokens=100_000)] == [last]
    asyncio.run(m.upkeep_once())
    assert m.board.job(last) is None, "let go once, its shard has nothing more to issue: given up while leased"
    _verdicts(m)
    asyncio.run(m.upkeep_once())
    assert retired == [BASE_ORDER]
    m.close()


def test_a_shards_last_jobs_in_hand_are_waited_for_until_let_go(tmp_path):
    clock, retired = Clock(), []
    m = _market(tmp_path, Records(), clock=clock, base_prompts=2, retired=retired)
    asyncio.run(m.upkeep_once())
    leases = [j["job_id"] for j in m.board.lease("5Miner", max_jobs=10, free_tokens=100_000)]
    asyncio.run(m.upkeep_once())
    assert all(m.board.job(job_id) is not None for job_id in leases), "never let go: they should come"
    m.close()


def test_a_job_let_go_is_not_given_up_while_its_shard_has_more_to_issue(tmp_path):
    clock = Clock()
    m = _market(tmp_path, Records(), clock=clock, base_prompts=80)      # more than a window (64)
    asyncio.run(m.upkeep_once())
    [job_id] = [j["job_id"] for j in m.board.lease("5Miner", max_jobs=1, free_tokens=100_000)]
    _let_go(m, clock, job_id, "5Miner")
    asyncio.run(m.upkeep_once())
    assert m.orders[BASE_ORDER].source.to_issue()
    assert m.board.job(job_id) is not None and m.board.job(job_id).let_go
    m.close()


def test_a_shards_last_job_no_engine_takes_is_given_up_in_the_end(tmp_path):
    from reliquary.base_market.orders import UNSERVED_SPEND_S

    clock, retired = Clock(), []
    m = _market(tmp_path, Records(), clock=clock, base_prompts=2, retired=retired)
    asyncio.run(m.upkeep_once())
    first, last = sorted(m.board._jobs)
    [lease] = m.board.lease("5Miner", max_jobs=1, free_tokens=100_000)
    m.board.submit_result("5Miner", lease["job_id"], _seqs(4))
    left = last if lease["job_id"] == first else first
    asyncio.run(m.upkeep_once())
    assert m.board.job(left) is not None, "queued a while only"
    clock.t += UNSERVED_SPEND_S
    asyncio.run(m.upkeep_once())
    assert m.board.job(left) is None
    _verdicts(m)
    asyncio.run(m.upkeep_once())
    assert retired == [BASE_ORDER]
    m.close()
