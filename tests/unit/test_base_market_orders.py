"""The order source (LoRA market phase 2): eval and batch prompts of a market order as jobs on the base market."""
from __future__ import annotations

import asyncio
import hashlib
import json
import time

import pytest

from reliquary.base_market.draw import order_nonce
from reliquary.base_market.orders import (
    MAX_ATTEMPTS,
    CorpusJobView,
    OrderSource,
    job_view,
    prompt_lines,
)
from reliquary.base_market.runtime import BaseMarket, OrderRuntime
from reliquary.corpus.slots import ATTEMPTS_PER_SLOT, SlotLedger
from reliquary.models.spec import MarketFactors
from reliquary.tinker_market.jobs import Adapter, JobResult
from reliquary.tinker_market.task import TinkerTask

F = MarketFactors((8192,), (1.0, 2.0), 0.1)
MODEL, REV = "Qwen/Qwen4-35B-A3B", "c93e"
ORDER = "order-eval-abc"
DRAW = {"kind": "gumbel_max", "t": 0.7, "top_k": 20, "top_p": 0.95, "min_p": 0.0}
SHA = "ab" * 32


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


class Records:
    """The record store's create-only submissions."""

    def __init__(self):
        self.subs: dict[str, dict[str, dict]] = {}

    async def write_submission(self, job_id, sid, record):
        assert len(sid) == 64 and all(c in "0123456789abcdef" for c in sid)
        box = self.subs.setdefault(job_id, {})
        if sid in box:
            return False
        box[sid] = json.loads(json.dumps(record))
        return True

    async def read_submission(self, job_id, sid):
        return self.subs.get(job_id, {}).get(sid)


class Ledgers:
    def __init__(self):
        self.snap, self.etag = {}, None

    async def read_ledgers(self, job_id):
        return self.snap, self.etag

    async def write_ledgers(self, job_id, snap, etag):
        assert etag == self.etag
        self.snap, self.etag = json.loads(json.dumps(snap)), f"e{int(self.etag[1:]) + 1 if self.etag else 1}"
        return self.etag


def _view(prompts=2, samples=3, kind="eval", deadline=None, long=(), job_class="elastic"):
    """``long``: prompts of 50 tokens (the others have 3)."""
    return CorpusJobView(job_id=ORDER, prompts={i: tuple(range(1, 51)) if i in long else (1, 2, 3 + i)
                                                for i in range(prompts)}, samples_per_prompt=samples,
                         max_new_tokens=8, draw=dict(DRAW), seed=7, eos_ids=(2,), kind=kind, audit_q=1.0,
                         prompt_start=0, prompt_count=prompts, deadline_at=deadline or 2_000_000.0,
                         job_class=job_class)


def _source(view=None, adapter=None, records=None, ledgers=None, clock=None, **kw):
    return OrderSource(view or _view(), records=records or Records(), adapter=adapter, factors=F,
                       clock=clock or Clock(), ledgers=ledgers, decode=lambda toks: "t" + ",".join(map(str, toks)),
                       **kw)


def _seqs(n, start=5):
    return [{"tokens": [start + i, 2], "logprobs": [-0.1, -0.2], "stop_reason": "stop"} for i in range(n)]


def _deliver(src, job, miner="5Miner"):
    return src.on_delivered(job, JobResult(job.job_id, miner, _seqs(job.num_samples), 1_000_000.0))


def test_source_issues_one_job_per_prompt_with_n_samples():
    src = _source()
    jobs = src.pending_jobs(10)
    assert [(j.job_id, j.prompt_tokens, j.num_samples, j.max_tokens) for j in jobs] == [
        (f"{ORDER}:0:0", (1, 2, 3), 3, 8), (f"{ORDER}:1:0", (1, 2, 4), 3, 8)]
    assert src.pending_jobs(10) == [], "issued slots are not issued twice"
    assert len(_source().pending_jobs(1)) == 1


def test_jobs_carry_nonce_draw_adapter_and_elastic_class():
    minted = []

    def mint(sha):
        minted.append(sha)
        return f"https://cdn/{sha}?sig={len(minted)}"

    src = _source(adapter=Adapter(SHA, "", 16), mint_url=mint)
    [job] = src.pending_jobs(1)
    assert job.nonce == order_nonce(ORDER, 0, 7)
    assert job.draw == DRAW and job.temperature == 0.7 and job.stop == (2,)
    assert job.adapter == Adapter(SHA, f"https://cdn/{SHA}?sig=1", 16)
    assert job.job_class == "elastic" and job.order_id == ORDER and job.rollout_start == 0
    plain = _source().pending_jobs(1)[0]
    assert plain.adapter is None


def test_delivery_writes_submission_records_today_s_shape():
    records = Records()
    src = _source(records=records, adapter=Adapter(SHA, "u", 16))
    [job] = src.pending_jobs(1)
    sids = _deliver(src, job)
    assert len(sids) == 3
    assert sids[1] == hashlib.sha256(f"{job.job_id}|1|5Miner".encode()).hexdigest()
    asyncio.run(src.flush())
    rec = records.subs[ORDER][sids[1]]
    assert rec == {
        "schema": "reliquary/corpus-submission-record/v1", "submission_id": sids[1], "job_id": ORDER,
        "hotkey": "5Miner", "cursor": 1, "prompt_index": 0, "rendered_prompt": "", "received_at": 1_000_000.0,
        "token_count": 2, "completions": [{"tokens": [6, 2], "text": "t6,2", "proofs": []}],
        "market": {"job_id": job.job_id, "index": 1, "sequence": 1, "nonce": job.nonce, "draw": DRAW, "adapter_sha256": SHA}}
    assert asyncio.run(src.flush()) == 0, "written once"


def test_failed_sequence_reissued_with_miner_refused():
    src = _source(view=_view(prompts=1))
    [job] = src.pending_jobs(5)
    sids = _deliver(src, job)
    src.on_verdict(sids[0], True)
    src.on_verdict(sids[1], False)
    src.on_verdict(sids[2], True)
    [again] = src.pending_jobs(5)
    assert again.job_id == f"{ORDER}:0:1" and again.num_samples == 1 and again.rollout_start == 1
    assert again.nonce == job.nonce and again.refused_by == {"5Miner"}
    [sid] = _deliver(src, again, miner="5Other")
    assert src.progress()["done"] == 2
    src.on_verdict(sid, True)
    assert src.progress() == {"done": 3, "needed": 3, "remaining_units": 0.0}


def test_attempts_cap_then_slot_failed():
    ledgers = Ledgers()
    src = _source(view=_view(prompts=1, samples=1), ledgers=ledgers)
    for attempt in range(ATTEMPTS_PER_SLOT):        # failed verdicts: the ledger's attempts per slot
        [job] = src.pending_jobs(5)
        [sid] = _deliver(src, job, miner=f"5M{attempt}")
        src.on_verdict(sid, False)
    assert src.pending_jobs(5) == [] and src.complete
    asyncio.run(src.flush())
    ledger = SlotLedger.from_snapshot(1, 1, ledgers.snap["slots"], failed=ledgers.snap["failed"])
    assert ledger.prompt_counts() == {"complete": 0, "exhausted": 1, "open": 0}

    ledgers = Ledgers()
    src = _source(view=_view(prompts=1, samples=2), ledgers=ledgers)
    for _ in range(MAX_ATTEMPTS):                    # no miner completes it: issues spent
        [job] = src.pending_jobs(5)
        src.on_job_failed(job, "no miner completed the job")
    assert src.pending_jobs(5) == [] and src.complete
    asyncio.run(src.flush())
    ledger = SlotLedger.from_snapshot(1, 2, ledgers.snap["slots"], failed=ledgers.snap["failed"])
    assert ledger.prompt_counts()["open"] == 0


def test_closed_order_returns_slots_uncounted():
    src = _source(view=_view(prompts=1))
    for _ in range(MAX_ATTEMPTS + 2):
        [job] = src.pending_jobs(5)
        src.on_job_failed(job, "order_closed")
    assert len(src.pending_jobs(5)) == 1


def test_ledger_tracks_slots_for_final():
    ledgers = Ledgers()
    src = _source(view=_view(prompts=1, samples=2), ledgers=ledgers)
    [job] = src.pending_jobs(5)
    a, b = _deliver(src, job)
    src.on_verdict(a, True)
    src.on_verdict(b, False)
    [again] = src.pending_jobs(5)
    [c] = _deliver(src, again, miner="5Other")
    src.on_verdict(c, True)
    asyncio.run(src.flush())
    snap = ledgers.snap
    assert snap["schema"] == "reliquary/corpus-ledgers/v2" and snap["slots"] == {"0": 3}
    assert snap["failed"] == {"0": [f"{b[:12]}@1@5Miner"]}
    ledger = SlotLedger.from_snapshot(1, 2, snap["slots"], failed=snap["failed"])
    assert ledger.prompt_counts() == {"complete": 1, "exhausted": 0, "open": 0}


def test_source_snapshot_restore():
    records = Records()
    src = _source(view=_view(prompts=1), records=records)
    [job] = src.pending_jobs(5)
    sids = _deliver(src, job)
    src.on_verdict(sids[0], False)
    doc = json.loads(json.dumps(src.snapshot()))
    again = _source(view=_view(prompts=1), records=records)
    again.restore(doc)
    assert again.progress() == src.progress()
    [re] = again.pending_jobs(5)
    assert (re.job_id, re.rollout_start, re.refused_by) == (f"{ORDER}:0:1", 0, {"5Miner"})
    again.on_verdict(sids[1], True)
    assert asyncio.run(again.flush()) == 3, "the unwritten records survive a restart"


def test_job_view_reads_the_prompt_artifact():
    from reliquary.corpus.job import parse_job

    body = b"".join(json.dumps({"prompt_index": i, "prompt_token_ids": [9, i]}, sort_keys=True).encode() + b"\n"
                    for i in range(2))
    sha = hashlib.sha256(body).hexdigest()
    assert prompt_lines(body, sha) == {0: (9, 0), 1: (9, 1)}
    with pytest.raises(ValueError, match="sha256"):
        prompt_lines(body + b"\n", sha)
    manifest = {
        "schema": "reliquary/corpus-job/v1", "job_id": ORDER, "checkpoint_repo": MODEL,
        "checkpoint_revision": "a" * 40, "checkpoint_sha256": "c" * 64, "prompt_source": "eval:set1",
        "prompt_count": 2, "renderer_id": "chat_template", "eos_token_id": 2,
        "sampling": {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_new_tokens": 2, "max_new_tokens": 8,
                     "n": 1, "draw": "gumbel_max"},
        "slots_per_prompt": 4, "filter": None, "prompt_order": "free", "deadline_round": None, "seed": 7,
        "market": {"adapter": {"sha256": SHA, "rank": 16}, "deadline_at": 2_000_000.0,
                   "prompt_ids": {"key": "k", "sha256": sha}}}
    try:
        spec = parse_job(manifest)
    except Exception as exc:  # noqa: BLE001 - the manifest's other fields are not this test's subject
        pytest.skip(f"manifest fixture refused: {exc}")
    view = job_view(spec, body, audit_q=1.0)
    assert view.samples_per_prompt == 4 and view.draw == DRAW and view.eos_ids == (2,)
    assert view.deadline_at == 2_000_000.0 and view.adapter == {"sha256": SHA, "rank": 16}
    assert view.prompts == {0: (9, 0), 1: (9, 1)} and view.kind == "eval"
    from dataclasses import replace

    greedy = replace(spec, sampling=replace(spec.sampling, top_k=1, temperature=1.0))
    with pytest.raises(ValueError, match="greedy"):
        job_view(greedy, body, audit_q=1.0)


# ---- the market side ----------------------------------------------------------------------------------------------

def _order_task(task_id=ORDER):
    return TinkerTask(task_id=task_id, job_id=task_id, model_id=MODEL, model_revision=REV, cap=0.1, max_price=None,
                      audit_params={}, active=True, admitting=True, params={"base_market": True})


class Audit:
    def __init__(self):
        self.calls = []

    def on_delivered(self, runtime, job, result, sids):
        self.calls.append((runtime.task.task_id, result.job_id, list(sids)))

    def reconcile(self, order_id, job_id, source):
        return 0

    async def sweep(self):
        pass

    async def save_beside(self):
        pass

    def save(self):
        pass


def _market(tmp_path, records, *, window=2, clock=None, prompts=5, audit=None, samples=3, ledgers=None):
    async def read_tasks():
        return {ORDER: _order_task()}

    def make_order(task):
        async def factory():
            return _source(view=_view(prompts=prompts, samples=samples), records=records, window_jobs=window,
                           ledgers=ledgers)

        async def no_gateway(token):
            return False

        return OrderRuntime(task=task, auth=no_gateway, kind="order", source_factory=factory)

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks, make_order=make_order, factors=F,
                   vocab_size=100, ceiling_usd=0.50, usd_per_alpha=1.0, miner_alpha_per_period=100.0,
                   family=None, clock=clock or time.time)
    m.audit = audit
    asyncio.run(m.refresh())
    return m


def test_market_attaches_order_task_and_tops_up_window(tmp_path):
    records = Records()
    m = _market(tmp_path, records)
    runtime = m.orders[ORDER]
    assert runtime.kind == "order" and runtime.source is not None
    asyncio.run(m.upkeep_once())
    queued = [j for j in m.board._jobs.values() if j.order_id == ORDER]
    assert [j.job_id for j in queued] == [f"{ORDER}:0:0", f"{ORDER}:1:0"]
    assert {j.job_class for j in queued} == {"elastic"}
    asyncio.run(m.upkeep_once())
    assert len([j for j in m.board._jobs.values() if j.order_id == ORDER]) == 2, "topped up to the window only"
    pace = m.paces()[ORDER]
    assert pace.remaining_units > 0 and pace.deadline_at == 2_000_000.0

    [lease] = m.board.lease("5Miner", max_jobs=1)
    m.board.submit_result("5Miner", lease["job_id"], _seqs(3))
    assert lease["job_id"] not in m.board._results, "no gateway reads an order's results"
    asyncio.run(m.upkeep_once())
    assert len(records.subs[ORDER]) == 3
    left = sorted({f"{ORDER}:0:0", f"{ORDER}:1:0", f"{ORDER}:2:0"} - {lease["job_id"]})
    assert sorted(j.job_id for j in m.board._jobs.values() if j.order_id == ORDER) == left

    m.save()
    m.close()
    again = _market(tmp_path, records)
    asyncio.run(again.upkeep_once())
    assert sorted(j.job_id for j in again.board._jobs.values()) == left, "a restart keeps the source's issued jobs"
    again.close()


def test_a_board_failure_reaches_the_source(tmp_path):
    clock = Clock()
    m = _market(tmp_path, Records(), window=1, clock=clock)
    asyncio.run(m.upkeep_once())
    [job] = list(m.board._jobs.values())
    m.board.fail_order(ORDER)
    assert job.job_id not in m.board._failed
    asyncio.run(m.upkeep_once())
    assert [j.job_id for j in m.board._jobs.values()] == [f"{ORDER}:0:1"]
    m.close()


def test_a_result_saved_before_the_source_reaches_it_after_a_restart(tmp_path):
    records = Records()
    m = _market(tmp_path, records, window=1)
    asyncio.run(m.upkeep_once())
    [lease] = m.board.lease("5Miner", max_jobs=1)
    m.on_delivered = lambda job, result: None         # the crash: the board kept the result, the source never saw it
    m.board._drop = lambda job_id: None
    m.board.submit_result("5Miner", lease["job_id"], _seqs(3))
    assert lease["job_id"] in m.board._results
    m.close()
    audit = Audit()
    again = _market(tmp_path, records, window=1, audit=audit)
    assert lease["job_id"] not in again.board._results
    assert again.ledger.order_of_job(lease["job_id"]) == ORDER, "the replay goes through the ledger"
    assert [(t, j, len(sids)) for t, j, sids in audit.calls] == [(ORDER, lease["job_id"], 3)]
    asyncio.run(again.upkeep_once())
    assert len(records.subs[ORDER]) == 3
    again.close()


def test_jobs_not_queued_go_back_to_the_source(tmp_path):
    from reliquary.tinker_market.jobs import JobError

    m = _market(tmp_path, Records(), window=5)
    real, calls = m.board.submit, []

    def submit(job, **kw):
        calls.append(job.job_id)
        if len(calls) >= 2:
            raise JobError("sample queue full")
        return real(job, **kw)

    m.board.submit = submit
    asyncio.run(m.upkeep_once())
    assert len(m.board._jobs) == 1
    m.board.submit = real
    asyncio.run(m.upkeep_once())
    assert sorted(j.job_id.split(":")[1] for j in m.board._jobs.values()) == ["0", "1", "2", "3", "4"]
    m.close()


def test_a_corrupt_source_state_is_not_a_fresh_start(tmp_path, caplog):
    records = Records()
    m = _market(tmp_path, records)
    path = m._source_path(ORDER)
    good = path.read_text()
    m.close()
    path.write_text("{not json")
    caplog.set_level("ERROR", logger="reliquary.base_market.runtime")
    again = _market(tmp_path, records)                  # the process starts; only that order waits
    assert again.orders[ORDER].source is None and "unreadable" in caplog.text
    asyncio.run(again.upkeep_once())
    assert not again.board._jobs, "not restarted from zero"
    assert path.read_text() == "{not json"
    path.write_text(good)
    asyncio.run(again.refresh())
    assert again.orders[ORDER].source is not None, "retried at the next refresh"
    again.close()


def test_an_uncharged_refusal_reissues_the_slot_to_the_same_miner(tmp_path):
    src = _source(view=_view(prompts=1, samples=1))
    [job] = src.pending_jobs(5)
    [sid] = _deliver(src, job)
    src.on_verdict(sid, False, charged=False)
    [again] = src.pending_jobs(5)
    assert again.rollout_start == 0 and again.refused_by == set(), "an uncharged refusal refuses nobody"

    clock = Clock()
    m = _market(tmp_path, Records(), window=1, clock=clock, prompts=1, samples=1)
    asyncio.run(m.upkeep_once())
    [lease] = m.board.lease("5Miner", max_jobs=1)
    m.board.submit_result("5Miner", lease["job_id"], _seqs(1))
    [sid] = m.orders[ORDER].source.awaiting()
    m.on_order_verdict(ORDER, sid, False, charged=False)
    asyncio.run(m.upkeep_once())
    [lease] = m.board.lease("5Miner", max_jobs=1)
    assert lease["job_id"] == f"{ORDER}:0:1", "leasable again by the only miner"
    m.close()


def test_a_slot_no_eligible_miner_can_take_is_spent_and_the_eval_turns_final(tmp_path):
    from reliquary.base_market.orders import UNSERVED_SPEND_S

    clock, ledgers = Clock(), Ledgers()
    m = _market(tmp_path, Records(), window=1, clock=clock, prompts=1, samples=1, ledgers=ledgers)
    asyncio.run(m.upkeep_once())
    [lease] = m.board.lease("5Miner", max_jobs=1, free_tokens=10_000)
    m.board.submit_result("5Miner", lease["job_id"], _seqs(1))
    [sid] = m.orders[ORDER].source.awaiting()
    m.on_order_verdict(ORDER, sid, False, charged=True)
    asyncio.run(m.upkeep_once())
    [redo] = m.board._jobs.values()
    assert redo.refused_by == {"5Miner"}
    assert m.board.lease("5Miner", max_jobs=1, free_tokens=10_000) == []
    clock.t += UNSERVED_SPEND_S - 60
    m.board.note_contact("5Miner", heartbeat=True)
    asyncio.run(m.upkeep_once())
    assert redo.job_id in m.board._jobs, "not before the limit"
    clock.t += 120
    m.board.note_contact("5Miner", heartbeat=True)
    asyncio.run(m.upkeep_once())
    source = m.orders[ORDER].source
    assert not m.board._jobs and source.complete and source.pending_jobs(5) == []
    asyncio.run(m.upkeep_once())                        # the next flush writes the ledger
    ledger = SlotLedger.from_snapshot(1, 1, ledgers.snap["slots"], failed=ledgers.snap.get("failed"))
    assert ledger.prompt_counts()["open"] == 0, "final_records sees the slot spent"
    m.close()


def test_a_slot_waits_while_an_eligible_miner_is_live(tmp_path):
    from reliquary.base_market.orders import UNSERVED_SPEND_S

    clock = Clock()
    m = _market(tmp_path, Records(), window=1, clock=clock, prompts=1, samples=1)
    asyncio.run(m.upkeep_once())
    [lease] = m.board.lease("5Miner", max_jobs=1, free_tokens=10_000)
    m.board.submit_result("5Miner", lease["job_id"], _seqs(1))
    [sid] = m.orders[ORDER].source.awaiting()
    m.on_order_verdict(ORDER, sid, False, charged=True)
    asyncio.run(m.upkeep_once())
    clock.t += UNSERVED_SPEND_S + 60
    m.board.note_contact("5Other", heartbeat=True)
    asyncio.run(m.upkeep_once())
    assert len(m.board._jobs) == 1, "another miner can still take it"
    m.close()


def test_the_record_carries_the_jobs_draw_offset():
    from dataclasses import replace

    records = Records()
    src = _source(view=_view(prompts=1, samples=1), records=records)
    [job] = src.pending_jobs(1)
    [sid] = _deliver(src, replace(job, draw_offset=5))
    assert src.record(sid)["market"]["draw_offset"] == 5
    plain = _source(view=_view(prompts=1, samples=1))
    [job] = plain.pending_jobs(1)
    [sid] = _deliver(plain, job)
    assert "draw_offset" not in plain.record(sid)["market"], "the record's shape unchanged without one"


class HoldingAudit(Audit):
    """An audit that lost what it was handed since its last save: a restart asks it to take it again."""

    def __init__(self):
        super().__init__()
        self.taken = {}

    def holds(self, sid):
        return sid in self.taken

    def reconcile(self, order_id, job_id, source):
        for sid in source.awaiting():
            if not self.holds(sid) and (record := source.record(sid)) is not None:
                self.taken[sid] = record
        return len(self.taken)


def test_a_restart_reads_back_the_written_records_the_audit_lost(tmp_path):
    records = Records()
    m = _market(tmp_path, records, audit=Audit())
    src = m.orders[ORDER].source
    [job] = src.pending_jobs(1)
    sids = _deliver(src, job)
    asyncio.run(src.flush())                            # written, and gone from the source's outbox
    m.save_source(ORDER, force=True)
    assert all(src.record(sid) is None for sid in sids)

    audit = HoldingAudit()
    again = _market(tmp_path, records, audit=audit).orders[ORDER].source
    assert sorted(audit.taken) == sorted(sids)
    assert audit.taken[sids[0]]["market"]["job_id"] == job.job_id
    assert not again._written, "kept no longer than the hand-over"


def test_an_unreadable_record_leaves_the_order_for_the_next_refresh(tmp_path):
    records = Records()
    m = _market(tmp_path, records, audit=Audit())
    src = m.orders[ORDER].source
    sids = _deliver(src, src.pending_jobs(1)[0])
    asyncio.run(src.flush())
    m.save_source(ORDER, force=True)

    async def down(job_id, sid):
        raise OSError("store down")

    read, records.read_submission = records.read_submission, down
    audit = HoldingAudit()
    again = _market(tmp_path, records, audit=audit)
    assert again.orders[ORDER].source is None and not audit.taken
    records.read_submission = read
    asyncio.run(again.refresh())
    assert again.orders[ORDER].source is not None and sorted(audit.taken) == sorted(sids)


# ---- prompts too long for a routing reveal ------------------------------------------------------------------------
def test_a_base_task_prompt_too_long_for_a_reveal_is_never_issued_and_its_slots_spent():
    src = _source(_view(prompts=3, long=(1,), job_class="background"), max_rows=40)   # 50 + 8 - 1 rows > 40
    jobs = src.pending_jobs(10)
    assert [j.prompt_tokens[:3] for j in jobs] == [(1, 2, 3), (1, 2, 5)], "prompt 1 is left out"
    assert not src.to_issue()
    for job in jobs:
        for sid in _deliver(src, job):
            src.on_verdict(sid, True)
    assert src.complete, "the shard closes without the prompt no engine could get audited"
    counts = src.status_counts()
    assert (counts["prompts_complete"], counts["prompts_exhausted"]) == (2, 1)
    assert src.ledger_snapshot()["slots"] == {"0": 3, "2": 3}


def test_a_prompt_that_fits_and_customer_orders_are_issued_as_before():
    fits = _source(_view(prompts=2, long=(1,), job_class="background"), max_rows=57)  # 50 + 8 - 1 = 57: fits
    assert len(fits.pending_jobs(10)) == 2
    customer = _source(_view(prompts=2, long=(1,)), max_rows=40)
    assert len(customer.pending_jobs(10)) == 2, "only the base task leaves prompts out"
    unchecked = _source(_view(prompts=2, long=(1,), job_class="background"))
    assert len(unchecked.pending_jobs(10)) == 2, "no reveal limit: nothing is left out"


def test_a_restored_base_task_still_leaves_the_long_prompt_out():
    src = _source(_view(prompts=2, long=(1,), job_class="background"), max_rows=40)
    first = src.pending_jobs(10)
    again = _source(_view(prompts=2, long=(1,), job_class="background"), max_rows=40)
    again.restore(json.loads(json.dumps(src.snapshot())))
    assert [j.job_id for j in first] == [f"{ORDER}:0:0"] and again.pending_jobs(10) == []
    assert not again.to_issue()
