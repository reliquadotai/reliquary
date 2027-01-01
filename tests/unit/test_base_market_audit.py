"""The audit coordinator of a base market's eval and batch orders (LoRA market phase 2, task 6)."""
from __future__ import annotations

import asyncio
import json
import math
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from reliquary.base_market.audit import (
    HOLD_S,
    SPARE_S,
    AuditCoordinator,
    LeaseRefused,
    market_audit_params,
    trust_doc_id,
)
from reliquary.base_market.audit_pool import AuditPool
from reliquary.base_market.draw import audit_spec
from reliquary.base_market.orders import CorpusJobView, OrderSource
from reliquary.base_market.trust import TrustRamp
from reliquary.corpus.audit_policy import drawn
from reliquary.infrastructure.corpus_job_store import CorpusStoreConflict
from reliquary.models.spec import MarketFactors
from reliquary.tinker_market.jobs import Adapter, JobResult
from reliquary.tinker_market.ledger import TinkerLedger
from reliquary.validator.corpus_audit_protocol import (
    AUDIT_IMAGES,
    AUDIT_PROTOCOL_V3,
    AUDIT_SPAN_DRAWS,
    AuditLease,
    AuditResult,
    ClaimRequest,
)

F = MarketFactors((8192,), (1.0, 2.0), 0.1)
MODEL, REV = "Qwen/Qwen4-35B-A3B", "c93e"
BASE = f"{MODEL}@{REV}"
ORDER = "order-eval-abc"
JOB = "order-eval-1"
DRAW = {"kind": "gumbel_max", "t": 0.7, "top_k": 20, "top_p": 0.95, "min_p": 0.0}
SHA = "ab" * 32
RAND = "5e" * 32
GOOD = {"positions": 100, "stochastic": 50, "exact": 100, "max_miss": 0.0, "last_miss": 0.0}
CHEAT = {"positions": 100, "stochastic": 50, "exact": 50, "max_miss": 0.9, "last_miss": 0.0}   # another model
DRIFT = {"positions": 100, "stochastic": 50, "exact": 90, "max_miss": 0.5, "last_miss": 0.0}   # over the floor


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


class Records:
    """The order's record store: create-only submissions and verdicts, CAS miners documents, the slot ledger."""

    def __init__(self, job=None):
        self.job = job
        self.subs: dict[str, dict] = {}
        self.verdicts: dict[str, dict] = {}
        self.miners: dict[str, tuple[dict, str | None]] = {}
        self.snap, self.etag = {}, None

    async def write_submission(self, job_id, sid, record):
        if sid in self.subs:
            return False
        self.subs[sid] = json.loads(json.dumps(record))
        return True

    async def read_submission(self, job_id, sid):
        return self.subs.get(sid)

    async def write_verdict(self, job_id, sid, verdict):
        assert job_id == JOB and len(sid) == 64
        if sid in self.verdicts:
            return False
        self.verdicts[sid] = json.loads(json.dumps(verdict))
        return True

    async def read_verdict(self, job_id, sid):
        return self.verdicts.get(sid)

    async def list_verdict_ids(self, job_id):
        return list(self.verdicts)

    async def list_submission_ids(self, job_id):
        return list(self.subs)

    async def read_settlement(self, job_id):
        return {"settled": [], "pending": None}, None

    async def read_job(self, job_id):
        return self.job, "e-job"

    async def read_miners(self, job_id):
        return self.miners.get(job_id, ({}, None))

    async def write_miners(self, job_id, doc, etag):
        if self.miners.get(job_id, ({}, None))[1] != etag:
            raise CorpusStoreConflict(job_id)
        tag = f"m{len(self.miners)}-{id(doc)}"
        self.miners[job_id] = (json.loads(json.dumps(doc)), tag)
        return tag

    async def read_ledgers(self, job_id):
        return self.snap, self.etag

    async def write_ledgers(self, job_id, snap, etag):
        assert etag == self.etag
        self.snap, self.etag = json.loads(json.dumps(snap)), f"l{int(self.etag[1:]) + 1 if self.etag else 1}"
        return self.etag

    def miner(self, hotkey, doc=JOB):
        return self.miners.get(doc, ({}, None))[0].get(hotkey, {})


class Reveals:
    """A replay base's reveal book: requests and their state."""

    def __init__(self):
        self.requested, self.states, self.routings = [], {}, {}

    def request(self, job_id, index, commitment):
        self.requested.append((job_id, index, commitment.miner))
        self.states.setdefault((job_id, index), "pending")

    def state(self, job_id, index):
        return self.states.get((job_id, index))

    def routing(self, job_id, index):
        return self.routings.get((job_id, index))


class Env:
    def __init__(self, tmp_path, *, kind="eval", prompts=1, samples=2, adapter=SHA, audit_params=None,
                 reveals=None, priced=True, records=None, randomness=None, name="a"):
        self.tmp, self.clock = tmp_path, Clock()
        self.records = records or Records()
        self.kind, self.priced = kind, priced
        self.ledger = TinkerLedger(tmp_path / f"ledger-{name}.sqlite3", clock=self.clock)
        view = CorpusJobView(job_id=JOB, prompts={i: (1, 2, 3 + i) for i in range(prompts)},
                             samples_per_prompt=samples, max_new_tokens=8, draw=dict(DRAW), seed=7, eos_ids=(2,),
                             kind=kind, audit_q=0.2, prompt_start=0, prompt_count=prompts, deadline_at=2_000_000.0)
        self.source = OrderSource(view, records=self.records, adapter=Adapter(adapter, "u", 16) if adapter else None,
                                  factors=F, clock=self.clock, ledgers=self.records, order_id=ORDER)
        self.runtime = SimpleNamespace(task=SimpleNamespace(task_id=ORDER, job_id=JOB), source=self.source)
        self.verdicts: list[tuple[str, bool]] = []
        self.charged: list[bool] = []
        self.trust = TrustRamp(start_units=100.0)
        self.params = market_audit_params(audit_params or {}, kind)
        self.reveals = reveals
        self.randomness = randomness or (lambda received_at: RAND)
        self.coord = self.make()

    def make(self):
        def on_verdict(order, sid, passed, charged=True):
            assert order == ORDER
            self.verdicts.append((sid, passed))
            self.charged.append(charged)
            self.source.on_verdict(sid, passed, charged=charged)

        return AuditCoordinator(
            base=BASE, model_id=MODEL, model_revision=REV, records_of=lambda o: self.records,
            params_of=lambda o: self.params, judge_of=lambda o: None, randomness=self.randomness,
            ledger=self.ledger, on_verdict=on_verdict, trust=self.trust, adapter_url=lambda sha: f"https://r2/{sha}",
            reveals=self.reveals,
            commitment_of=(lambda job_id, idx: SimpleNamespace(miner="5Miner")) if self.reveals else None,
            clock=self.clock, state_path=self.tmp / "audit.json")

    def deliver(self, miner="5Miner", limit=50):
        out = []
        for job in self.source.pending_jobs(limit):
            seqs = [{"tokens": [10 + i, 11 + i, 2]} for i in range(job.num_samples)]
            result = JobResult(job.job_id, miner, seqs, self.clock.t)
            counts = [len(s["tokens"]) for s in seqs]
            self.ledger.deliver(job.job_id, miner, counts, order_id=ORDER, price=0.5 if self.priced else None,
                                units=[c * 10.0 for c in counts] if self.priced else None)
            sids = self.source.on_delivered(job, result)
            self.coord.on_delivered(self.runtime, job, result, sids)
            out.append((job, sids))
        return out

    def claim(self, protocols=(AUDIT_PROTOCOL_V3,)):
        return self.coord.claim(ClaimRequest(executor_id="ex1", model_id=MODEL, model_revision=REV,
                                             protocols=list(protocols)))

    def score(self, lease, diags):
        diags = diags if isinstance(diags, list) else [diags] * len(lease.items)
        body = AuditResult(scores=[{"status": "ok", "draw": d} for d in diags])
        return asyncio.run(self.coord.result(lease.lease_id, body))

    def sweep(self):
        asyncio.run(self.coord.sweep())

    def flush(self):
        asyncio.run(self.source.flush())
        asyncio.run(self.ledger.flush(self.records, JOB))

    def sampled(self, hotkey="5Miner", passes=20):
        """``hotkey`` past its probation on this base."""
        self.records.miners[trust_doc_id(BASE)] = ({hotkey: {"audited_passed": passes}}, "seed")


def test_eval_audited_in_probation(tmp_path):
    env = Env(tmp_path, kind="eval", prompts=1, samples=3, audit_params={"audit_q": 1.0})
    [(job, sids)] = env.deliver()
    env.sweep()
    lease = env.claim()
    assert lease is not None and len(lease.items) == 3, "probation: every eval sequence"
    for k, item in enumerate(lease.items):
        assert item.tokens == [1, 2, 3, 10 + k, 11 + k, 2] and item.prompt_len == 3 and item.proofs == []
        assert item.draw == audit_spec(job.nonce, k, DRAW, 0.7).to_wire()
        assert item.adapter == {"sha256": SHA, "url": f"https://r2/{SHA}"}
    assert env.claim() is None


def test_eval_drawn_at_q_then_held_like_batch(tmp_path):
    env = Env(tmp_path, kind="eval", prompts=12, samples=2, audit_params={"audit_q": 1.0})
    env.sampled()
    delivered = [sid for _, sids in env.deliver() for sid in sids]
    env.sweep()
    drawn_ids = {sid for sid in delivered if drawn(RAND, sid, 0.2)}
    assert 0 < len(drawn_ids) < len(delivered), "the eval's own audit_q 1.0 is not the market's q"
    assert {i["sid"] for i in env.coord._items.values() if i["state"] == "queued"} == drawn_ids
    assert env.coord.backlog()["items"] == len(drawn_ids)
    env.clock.t += HOLD_S + 1
    env.sweep()
    assert sorted(sid for sid, ok in env.verdicts if ok) == sorted(set(delivered) - drawn_ids)


def test_batch_probation_then_drawn_at_q(tmp_path):
    env = Env(tmp_path, kind="gen", prompts=1, samples=4)
    env.deliver()
    env.sweep()
    assert len(env.claim().items) == 4, "probation: every sequence"

    (tmp_path / "b").mkdir()
    env2 = Env(tmp_path / "b", kind="gen", prompts=12, samples=2)
    env2.sampled()
    delivered = [sid for _, sids in env2.deliver() for sid in sids]
    env2.sweep()
    drawn_ids = {sid for sid in delivered if drawn(RAND, sid, 0.2)}
    assert 0 < len(drawn_ids) < len(delivered)
    queued = {i["sid"] for i in env2.coord._items.values() if i["state"] == "queued"}
    held = {i["sid"] for i in env2.coord._items.values() if i["state"] == "held"}
    assert queued == drawn_ids and held == set(delivered) - drawn_ids
    assert env2.coord.backlog()["items"] == len(drawn_ids)


def test_batch_waits_for_the_round_after_its_receipt(tmp_path):
    out = {"value": None}

    def randomness(received_at):
        if out["value"] is None:
            raise LookupError("not out")
        return out["value"]

    env = Env(tmp_path, kind="gen", prompts=6, samples=1, randomness=randomness)
    env.sampled()
    env.deliver()
    env.sweep()
    assert {i["state"] for i in env.coord._items.values()} == {"undecided"}
    out["value"] = RAND
    env.sweep()
    assert "undecided" not in {i["state"] for i in env.coord._items.values()}


def test_pass_writes_verdict_and_pays(tmp_path):
    env = Env(tmp_path, kind="eval", samples=1)
    [(job, [sid])] = env.deliver()
    env.sweep()
    level = env.trust._level.get("5Miner", env.trust.start_units)
    assert env.score(env.claim(), GOOD) == {"passed": 1, "refused": 0, "requeued": 0}
    assert env.verdicts == [(sid, True)]
    env.flush()
    v = env.records.verdicts[sid]
    assert v["schema"] == "reliquary/corpus-verdict/v1" and v["submission_id"] == sid and v["hotkey"] == "5Miner"
    assert v["passed"] is True and v["audited"] is True and v["reason"] is None
    assert v["forced_draw"]["match"] == 1.0 and v["adapter_sha256"] == SHA
    assert v["lease_price"] == 0.5 and v["token_count"] == 30, "paid in units at the miner's offer"
    assert env.records.miner("5Miner")["audited_passed"] == 1
    assert env.records.miner("5Miner", trust_doc_id(BASE))["audited_passed"] == 1, "probation shared on the base"
    assert env.trust._level["5Miner"] > level
    assert env.source.progress()["done"] == 1 and env.source.complete
    assert env.ledger.unwritten() == 0


def test_fail_writes_verdict_strikes_and_reissues(tmp_path, caplog):
    env = Env(tmp_path, kind="eval", samples=2)
    [(job, sids)] = env.deliver()
    env.trust.verified("5Miner")
    env.sweep()
    with caplog.at_level("INFO", logger="reliquary.base_market.audit"):
        assert env.score(env.claim(), [GOOD, CHEAT]) == {"passed": 1, "refused": 1, "requeued": 0}
    [line] = [r.getMessage() for r in caplog.records if "card ex1" in r.getMessage()]
    assert "1 passed, 1 refused, 0 requeued" in line, "two cards' verdicts are compared from the log"
    assert env.verdicts == [(sids[0], True), (sids[1], False)]
    v = env.records.verdicts[sids[1]]
    assert v["passed"] is False and v["audited"] is True and v["reason"] == "draw_mismatch"
    assert v["forced_draw"]["penalty"] is True and "penalty" not in v
    assert "lease_price" not in v, "a refusal is never paid"
    state = env.records.miner("5Miner")
    assert state["suspect_until"] is not None and state["failure_ids"] == [sids[1]]
    assert "5Miner" not in env.trust._level, "trust ramp reset"
    assert env.trust.allowance("5Miner", 1e12) == env.trust.start_units and not env.trust.proven("5Miner")
    assert env.ledger.has_verdict(job.job_id, 1)
    [again] = env.source.pending_jobs(5)
    assert (again.rollout_start, again.num_samples, again.refused_by) == (1, 1, {"5Miner"})
    assert env.charged == [False, True]
    assert again.nonce == job.nonce


def test_drift_refusal_is_reissued_uncharged(tmp_path):
    env = Env(tmp_path, kind="eval", samples=1)
    [(_, [sid])] = env.deliver()
    env.sweep()
    env.score(env.claim(), DRIFT)
    v = env.records.verdicts[sid]
    assert v["passed"] is False and v["penalty"] is False
    assert env.records.miner("5Miner") == {}, "never charged"
    assert env.verdicts == [(sid, False)] and env.charged == [False]
    [again] = env.source.pending_jobs(5)
    assert again.refused_by == set(), "an uncharged refusal leaves the slot to the same miner"


def test_failed_eval_sequence_is_reissued_then_final(tmp_path):
    from reliquary.validator.corpus_job_status import stored_job_counts
    from tests.unit.test_eval_prompt_source import _job

    spec = replace(_job("eval-set:s:1:" + "0" * 64, count=1), slots_per_prompt=2)
    assert spec.job_id == JOB
    env = Env(tmp_path, kind="eval", prompts=1, samples=2, records=Records(spec))
    [(_, sids)] = env.deliver()
    env.sweep()
    env.score(env.claim(), [GOOD, CHEAT])
    env.flush()
    counts = asyncio.run(stored_job_counts(env.records, JOB, with_final=True))
    assert counts["unaudited"] == 0 and counts["final"] is False, "slot 1 re-issued, not passed yet"

    [(job, [redo])] = env.deliver(miner="5Other")
    assert job.rollout_start == 1
    env.sweep()
    lease = env.claim()
    assert lease.items[0].draw == audit_spec(job.nonce, 1, DRAW, 0.7).to_wire(), "same draw slot"
    env.score(lease, GOOD)
    env.flush()
    counts = asyncio.run(stored_job_counts(env.records, JOB, with_final=True))
    assert counts["submissions"] == counts["verdicts"] == 3 and counts["final"] is True


def test_unaudited_batch_sequence_passes_after_hold(tmp_path):
    env = Env(tmp_path, kind="gen", prompts=12, samples=1)
    env.sampled()
    delivered = [sid for _, sids in env.deliver() for sid in sids]
    env.sweep()
    held = [sid for sid in delivered if not drawn(RAND, sid, 0.2)]
    assert held
    env.clock.t += HOLD_S - 1
    env.sweep()
    assert not env.verdicts
    env.clock.t += 2
    env.sweep()
    assert sorted(sid for sid, ok in env.verdicts if ok) == sorted(held)
    env.flush()
    v = env.records.verdicts[held[0]]
    assert v["passed"] is True and v["audited"] is False and v["lease_price"] == 0.5
    assert env.records.miner("5Miner").get("audited_passed", 0) == 0, "an unaudited pass is not a probation pass"


def _with_a_card(env, *, units_s=1000.0, customers=lambda order: True):
    env.coord.pool, env.coord.customers = AuditPool(clock=env.clock, default_card_units_s=units_s), customers
    env.coord.pool.seen("ex1")


def test_an_idle_card_audits_what_is_held_and_asks_for_no_other(tmp_path):
    env = Env(tmp_path, kind="gen", prompts=12, samples=1)
    env.sampled()
    _with_a_card(env)
    delivered = [sid for _, sids in env.deliver() for sid in sids]
    env.sweep()
    drawn_ids = {sid for sid in delivered if drawn(RAND, sid, 0.2)}
    assert env.coord.backlog()["items"] == len(drawn_ids), "the held ones are no demand for cards"
    lease = env.claim()
    assert len(lease.items) == 12
    first = [ref[0] for ref in env.coord._leases[lease.lease_id]["refs"]][:len(drawn_ids)]
    assert set(first) == drawn_ids, "the drawn ones before them"
    env.score(lease, GOOD)
    assert sorted(sid for sid, ok in env.verdicts if ok) == sorted(delivered), "no wait for the hold"
    assert env.coord.pool._done_units == 6 * len(drawn_ids)


def test_a_busy_card_leaves_the_held_ones_to_their_hold(tmp_path):
    env = Env(tmp_path, kind="gen", prompts=12, samples=1)
    env.sampled()
    _with_a_card(env, units_s=6 * 5 / SPARE_S)              # five sequences of work in all
    delivered = [sid for _, sids in env.deliver() for sid in sids]
    env.sweep()
    drawn_ids = {sid for sid in delivered if drawn(RAND, sid, 0.2)}
    queued = [i for i in env.coord._items.values() if i["state"] == "queued"]
    assert len(queued) == max(5, len(drawn_ids))
    env.clock.t += HOLD_S + 1
    env.sweep()
    env.sweep()
    assert sorted(sid for sid, ok in env.verdicts if ok) == sorted(set(delivered) - drawn_ids), "none waits longer"


@pytest.mark.parametrize("known", [True, False])
def test_a_held_sequence_whose_routing_cannot_be_asked_for_stays_held(tmp_path, known):
    env = Env(tmp_path, kind="gen", prompts=12, samples=1, reveals=Reveals())
    env.sampled()
    _with_a_card(env)
    delivered = [sid for _, sids in env.deliver() for sid in sids]
    drawn_ids = {sid for sid in delivered if drawn(RAND, sid, 0.2)}
    if not known:
        env.coord.commitment_of = lambda job, seq: None
    env.sweep()
    states = {sid: env.coord._items[sid]["state"] for sid in delivered if sid not in drawn_ids}
    assert set(states.values()) == {"reveal" if known else "held"}


def test_the_base_tasks_held_sequences_take_no_card(tmp_path):
    env = Env(tmp_path, kind="gen", prompts=12, samples=1)
    env.sampled()
    _with_a_card(env, customers=lambda order: False)
    delivered = [sid for _, sids in env.deliver() for sid in sids]
    env.sweep()
    assert len(env.claim().items) == sum(drawn(RAND, sid, 0.2) for sid in delivered)


def test_customers_are_audited_before_the_base_task_unless_it_has_waited_long(tmp_path):
    env = Env(tmp_path)
    env.coord.customers = lambda order: order != "base"
    now, turn = env.clock.t, env.coord._turn
    base, late, client = ({"order": o, "received_at": now - waited}
                          for o, waited in (("base", 60.0), ("base", HOLD_S), ("client", 1.0)))
    assert sorted([base, client, late], key=lambda i: turn(i, now)) == [late, client, base]


def test_held_sequence_of_a_miner_caught_meanwhile_is_not_paid(tmp_path):
    env = Env(tmp_path, kind="gen", prompts=12, samples=1)
    env.sampled()
    delivered = [sid for _, sids in env.deliver() for sid in sids]
    env.sweep()
    env.score(env.claim(), CHEAT)                     # a drawn one fails: the held ones are forfeited
    env.clock.t += HOLD_S + 1
    env.sweep()
    assert all(not ok for _, ok in env.verdicts) and len(env.verdicts) == len(delivered)
    reasons = {env.records.verdicts[sid]["reason"] for sid in delivered if not drawn(RAND, sid, 0.2)}
    assert reasons <= {"forfeited", "draw_mismatch"} and env.ledger.unwritten() == 0


def test_claim_groups_one_adapter(tmp_path):
    env = Env(tmp_path, kind="eval")
    other = "cd" * 32
    for n, adapter in enumerate([SHA, other, SHA, None, other]):
        sid = f"{n:x}" * 64
        env.coord.deliver(ORDER, sid, {"job_id": JOB, "board_job": f"{ORDER}:{n}:0", "seq": 0, "slot": 0,
                                       "tokens": [1, 2, 3, 4], "prompt_len": 2,
                                       "draw": audit_spec("0" * 32, 0, DRAW, 0.7).to_wire(), "adapter": adapter,
                                       "hotkey": "5Miner", "received_at": env.clock.t + n, "kind": "eval",
                                       "routing": None})
    env.sweep()
    leases = [env.claim() for _ in range(3)]
    assert [len(lease.items) for lease in leases] == [2, 2, 1]
    assert [{(i.adapter or {}).get("sha256") for i in lease.items} for lease in leases] == [{SHA}, {other}, {None}]
    assert env.claim() is None
    env.coord.token_budget = 4
    env.clock.t += 1000
    env.sweep()                                        # the leases expired: their items back in the queue
    assert [len(env.claim().items) for _ in range(2)] == [1, 1], "one lease stays within its token budget"
    with pytest.raises(LeaseRefused):
        env.coord.claim(ClaimRequest(executor_id="ex1", model_id="other/model", model_revision=REV,
                                     protocols=[AUDIT_PROTOCOL_V3]))


def test_a_card_that_heartbeats_does_not_keep_a_lease_whose_result_was_lost(tmp_path):
    """2027-01-01: the backlog stood still for hours with its one card up, holding a lease and giving no result."""
    from reliquary.base_market.audit import AUDIT_LEASE_S

    env = Env(tmp_path, kind="eval", samples=3)
    env.deliver()
    env.sweep()
    lost = env.claim()
    assert len(lost.items) == 3
    for _ in range(int(AUDIT_LEASE_S / 20) + 1):
        env.clock.t += 20
        env.coord.heartbeat("ex1")
        env.sweep()
    assert env.coord.leased_by() == set()
    for _ in range(3):                                 # each alone: the one that killed its card would be known
        lease = env.claim()
        assert len(lease.items) == 1
        env.score(lease, GOOD)
    assert [ok for _, ok in env.verdicts] == [True] * 3 and env.coord.backlog()["items"] == 0
    with pytest.raises(LeaseRefused, match="unknown_lease"):
        env.score(lost, GOOD)


def test_a_heartbeat_keeps_the_leases_it_names(tmp_path):
    env = Env(tmp_path, kind="eval", samples=1)
    env.deliver()
    env.sweep()
    lease = env.claim()
    for _ in range(40):
        env.clock.t += 20
        env.coord.heartbeat("ex1", [lease.lease_id, "0" * 32])
        env.coord.heartbeat("ex2", [lease.lease_id])
        env.sweep()
    assert env.score(lease, GOOD)["passed"] == 1


def test_an_item_that_kills_its_card_is_refused_uncharged_and_holds_no_other(tmp_path):
    from reliquary.base_market.audit import AUDIT_LEASE_S, MAX_ITEM_ERRORS

    env = Env(tmp_path, kind="eval", prompts=1, samples=3)
    [(_, sids)] = env.deliver()
    env.sweep()
    killer, leases = [10, 11, 2], []                   # the first sequence's answer
    while (lease := env.claim()) is not None:
        leases.append([i.tokens[3:] for i in lease.items])
        if killer in leases[-1]:
            env.clock.t += AUDIT_LEASE_S + 1           # the card dies: no result
            env.sweep()
        else:
            env.score(lease, GOOD)
    assert [len(x) for x in leases] == [3] + [1] * (2 + MAX_ITEM_ERRORS)
    assert leases[1] == [killer] and {tuple(x[0]) for x in leases[2:4]} == {(11, 12, 2), (12, 13, 2)}, \
        "the others go on between its tries"
    assert dict(env.verdicts) == {sids[0]: False, sids[1]: True, sids[2]: True}
    verdict = env.records.verdicts[sids[0]]
    assert verdict["reason"] == "audit_error" and env.records.miner("5Miner").get("failure_ids", []) == []


def test_load_test_goes_first_and_alone(tmp_path):
    env = Env(tmp_path, kind="eval", samples=1)
    env.coord.load_tests = lambda: ["ef" * 32]
    env.deliver()
    env.sweep()
    first = env.claim()
    assert [i.load_test for i in first.items] == [True]
    assert first.items[0].adapter == {"sha256": "ef" * 32, "url": f"https://r2/{'ef' * 32}"}
    assert asyncio.run(env.coord.result(first.lease_id, AuditResult(scores=[{"status": "ok"}]))) == {
        "load_test": "ef" * 32}
    assert env.claim().items[0].load_test is None, "handed once per retry window"


def test_restart_keeps_order_progress_and_pending_audits(tmp_path):
    env = Env(tmp_path, kind="eval", prompts=2, samples=1)
    delivered = [sid for _, sids in env.deliver() for sid in sids]
    env.sweep()
    lease = env.claim()
    assert len(lease.items) == 2
    source_doc = json.loads(json.dumps(env.source.snapshot()))
    env.coord.save()

    env.coord = env.make()                             # the restart: the lease is gone, its items queued again
    with pytest.raises(LeaseRefused):
        env.score(lease, GOOD)
    assert env.coord.backlog()["items"] == 2
    again = env.claim()
    assert sorted(i.tokens[-3] for i in again.items) == [10, 10]
    env.score(again, GOOD)
    assert sorted(sid for sid, _ in env.verdicts) == sorted(delivered)

    # a delivery the coordinator never saved: rebuilt from the source's unwritten record
    (tmp_path / "c").mkdir()
    env2 = Env(tmp_path / "c", kind="eval", prompts=1, samples=1)
    [(job, [late])] = env2.deliver()
    env2.coord = env2.make()
    assert env2.coord.backlog()["items"] == 0
    assert env2.coord.reconcile(ORDER, JOB, env2.source) == 1
    assert env2.coord.reconcile(ORDER, JOB, env2.source) == 0
    env2.sweep()
    [item] = env2.claim().items
    assert item.tokens == [1, 2, 3, 10, 11, 2] and item.draw == audit_spec(job.nonce, 0, DRAW, 0.7).to_wire()
    assert late in env2.coord._items


def test_replay_item_waits_for_reveal_and_miss_is_unpaid(tmp_path):
    from reliquary.moe.routing import encode_routing

    reveals = Reveals()
    env = Env(tmp_path, kind="eval", samples=2, reveals=reveals)
    [(job, sids)] = env.deliver()
    env.sweep()
    assert reveals.requested == [(job.job_id, 0, "5Miner"), (job.job_id, 1, "5Miner")]
    assert env.claim() is None, "waits for its reveal"
    reveals.states[(job.job_id, 0)] = "revealed"
    reveals.routings[(job.job_id, 0)] = b"\x01\x02\x03"
    reveals.states[(job.job_id, 1)] = "missed"
    env.sweep()
    lease = env.claim()
    assert [i.routing for i in lease.items] == [encode_routing(b"\x01\x02\x03")]
    assert env.verdicts == [(sids[1], False)]
    v = env.records.verdicts[sids[1]]
    assert (v["passed"], v["audited"], v["reason"]) == (False, False, "routing_missed")
    assert env.records.miner("5Miner") == {} and env.ledger.unwritten() == 0, "unpaid, uncharged"


def test_executor_routes_need_the_bearer(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from reliquary.base_market.audit import for_market
    from reliquary.base_market.runtime import BaseMarket, build_base_app

    async def read_tasks():
        return {}

    market = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks, make_order=None, factors=F,
                        vocab_size=100, ceiling_usd=0.5, usd_per_alpha=1.0, miner_alpha_per_period=100.0,
                        family=None)
    for_market(market, records_of=lambda o: Records(), params_of=lambda o: market_audit_params({}, "eval"),
               judge_of=lambda o: None, randomness=lambda t: RAND)
    monkeypatch.setenv("RELIQUARY_AUDIT_EXECUTOR_TOKEN", "s3cret")
    client = TestClient(build_base_app(market, validator_hotkey="5V"))
    body = {"executor_id": "ex1", "model_id": MODEL, "model_revision": REV, "protocols": [AUDIT_PROTOCOL_V3]}
    assert client.post("/rl/internal/audit/claim", json=body).status_code == 401
    ok = {"authorization": "Bearer s3cret"}
    assert client.post("/rl/internal/audit/claim", json=body, headers=ok).status_code == 204
    assert client.post("/rl/internal/audit/claim", json=body | {"model_id": "x/y"}, headers=ok).status_code == 409
    assert client.post("/rl/internal/audit/heartbeat", json={"executor_id": "ex1"}, headers=ok).status_code == 200
    r = client.post(f"/rl/internal/audit/{'0' * 32}/result", json={"scores": [{"status": "ok"}]}, headers=ok)
    assert r.status_code == 409
    market.close()


def test_validating_adapter_in_the_registry_gets_a_load_test(tmp_path):
    from reliquary.adapters.registry import AdapterEntry, AdapterRegistry, MemoryBlobs
    from reliquary.base_market.audit import validating_lister

    registry = AdapterRegistry(MemoryBlobs())

    def add(sha, status, family="qwen4-35b-a3b"):
        registry.add(b"t", sha, AdapterEntry(sha, family, MODEL, REV, 8, ("q",), "acct", "private", "uploaded",
                                             status, None, 1.0))

    add("e1" * 32, "validating")
    add("e2" * 32, "ready")
    add("e3" * 32, "validating", family="qwen3-8b")
    env = Env(tmp_path, kind="eval")
    env.coord.load_tests = validating_lister(registry, "qwen4-35b-a3b", clock=env.clock)
    listed, main = [], threading.get_ident()
    real = registry.list
    registry.list = lambda status: listed.append(threading.get_ident()) or real(status)
    env.coord.load_tests()
    env.coord.load_tests.wait()
    lease = env.claim()
    assert [(i.load_test, i.adapter["sha256"]) for i in lease.items] == [(True, "e1" * 32)]
    add("e4" * 32, "validating")
    assert env.claim() is None, "listed again only after its cache"
    env.clock.t += 61
    env.coord.load_tests()
    env.coord.load_tests.wait()
    assert len(listed) == 2 and main not in listed, "read beside the market's loop, one adapter after the other"
    assert env.claim().items[0].adapter["sha256"] == "e4" * 32


def test_pass_after_the_ledger_forgot_its_delivery_is_paid_as_delivered(tmp_path):
    env = Env(tmp_path, kind="eval", samples=1)
    [(job, [sid])] = env.deliver()
    env.sweep()
    lease = env.claim()
    env.clock.t += env.ledger.config.delivery_ttl_s + 10
    env.ledger.prune()
    env.score(lease, GOOD)
    env.flush()
    v = env.records.verdicts[sid]
    assert v["passed"] is True and v["token_count"] == 30 and v["lease_price"] == 0.5
    assert env.ledger.delivery(job.job_id, 0) is None and env.ledger.has_verdict(job.job_id, 0)
    assert not env.ledger.pay_pruned(job.job_id, 0, {"miner": "5Miner", "tokens": 3}, sid=sid, doc={}), \
        "a retry pays nothing twice"
    assert env.verdicts == [(sid, True)]


def test_restore_does_not_audit_again_what_the_ledger_decided(tmp_path):
    env = Env(tmp_path, kind="eval", samples=1)
    [(job, [sid])] = env.deliver()
    env.sweep()
    env.coord.save()                                   # saved queued; the verdict lands after the save
    env.score(env.claim(), GOOD)
    env.verdicts.clear()
    env.coord = env.make()
    assert env.claim() is None, "not audited again"
    env.sweep()
    assert env.verdicts == [(sid, True)] and env.coord.backlog()["items"] == 0
    assert sid in env.coord._done


def test_upkeep_saves_the_audit_even_when_its_sweep_fails(tmp_path):
    from reliquary.base_market.audit import for_market
    from reliquary.base_market.runtime import BaseMarket

    async def read_tasks():
        return {}

    market = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks, make_order=None, factors=F,
                        vocab_size=100, ceiling_usd=0.5, usd_per_alpha=1.0, miner_alpha_per_period=100.0,
                        family=None)
    coord = for_market(market, records_of=lambda o: Records(), params_of=lambda o: market_audit_params({}, "eval"),
                       judge_of=lambda o: None, randomness=lambda t: RAND)
    coord.deliver(ORDER, "a" * 64, {"job_id": JOB, "board_job": f"{ORDER}:0:0", "seq": 0, "slot": 0,
                                    "tokens": [1, 2, 3, 4], "prompt_len": 2,
                                    "draw": audit_spec("0" * 32, 0, DRAW, 0.7).to_wire(), "adapter": None,
                                    "hotkey": "5Miner", "received_at": 1.0, "kind": "eval", "routing": None})

    async def broken(now):
        raise RuntimeError("store down")

    coord._decide = broken
    asyncio.run(market.upkeep_once())
    saved = json.loads((tmp_path / "audit.json").read_text())
    assert [i["sid"] for i in saved["items"]] == ["a" * 64]
    market.close()


LONG = {"positions": 1000, "stochastic": 500, "exact": 960, "max_miss": 0.5, "last_miss": 0.0}


def _replay_env(tmp_path, floor=0.95):
    reveals = Reveals()
    env = Env(tmp_path, kind="eval", samples=1, reveals=reveals)
    env.coord.replay_floor = floor
    env.stats = []
    env.coord.on_routing_stats = lambda *a: env.stats.append(a)
    [(job, sids)] = env.deliver()
    env.sweep()
    reveals.states[(job.job_id, 0)] = "revealed"
    reveals.routings[(job.job_id, 0)] = b"\x01\x02\x03"
    env.sweep()
    return env, job, sids


def _score_routing(env, lease, diag, routing):
    body = AuditResult(scores=[{"status": "ok", "draw": diag, **({"routing": routing} if routing else {})}])
    return asyncio.run(env.coord.result(lease.lease_id, body))


def test_replay_item_feeds_routing_stats_and_uses_the_family_floor(tmp_path):
    env, job, sids = _replay_env(tmp_path)
    lease = env.claim()
    out = _score_routing(env, lease, LONG, {"cells_over": 2, "cells": 400})
    assert out == {"passed": 1, "refused": 0, "requeued": 0}, "960/1000 passes the 0.95 floor"
    assert env.stats == [("5Miner", job.job_id, 0, 2, 400, 2)], "first row: the prompt's last token"
    (tmp_path / "p").mkdir()
    plain = Env(tmp_path / "p", kind="eval", samples=1)
    plain.deliver()
    plain.sweep()
    assert plain.score(plain.claim(), LONG) == {"passed": 0, "refused": 1, "requeued": 0}, "0.98 floor elsewhere"


@pytest.mark.parametrize("adapter, exact, gap, passed", [
    (None, 945, 6.0, 1), (None, 935, 0.5, 0), (None, 945, 9.0, 0),            # the base judge: 0.94, 8
    ("a" * 64, 945, 0.5, 0), ("a" * 64, 960, 6.0, 0), ("a" * 64, 960, 0.5, 1),   # with an adapter: 0.95, 4
])
def test_a_sequence_without_an_adapter_takes_the_base_judge(tmp_path, adapter, exact, gap, passed):
    env, _, _ = _replay_env(tmp_path)
    env.coord.base_floor, env.coord.base_gap = 0.94, 8.0
    lease = env.claim()
    for item in env.coord._items.values():
        item["adapter"] = adapter
    out = _score_routing(env, lease, {**LONG, "exact": exact, "max_miss": 1 - math.exp(-gap)},
                         {"cells_over": 2, "cells": 400})
    assert (out["passed"], out["refused"]) == (passed, 1 - passed)


def test_a_routing_stays_in_the_book_until_its_lease_and_its_verdict(tmp_path):
    """54,000 revealed routings copied into the items were 25 GB of memory and as much disk (2026-12-30)."""
    from reliquary.moe.routing import encode_routing

    reveals, threads = Reveals(), set()
    env = Env(tmp_path, kind="eval", prompts=4, samples=1, reveals=reveals)
    jobs = [job for job, _ in env.deliver()]
    env.sweep()
    known = reveals.routing
    reveals.routing = lambda job, seq: (threads.add(threading.get_ident()), known(job, seq))[1]
    for k, job in enumerate(jobs):
        reveals.states[(job.job_id, 0)] = "missed" if k == 0 else "revealed"
        reveals.routings[(job.job_id, 0)] = bytes([k + 1])
    asyncio.run(env.coord._reveal_step())
    items = {i["board_job"]: i for i in env.coord._items.values()}
    assert [items[j.job_id]["state"] for j in jobs] == ["verdict"] + ["queued"] * 3
    assert not threads and not any(i.get("routing") for i in items.values())
    needed, save = env.coord.needed_routings()
    assert needed == {(j.job_id, 0) for j in jobs[1:]} and env.coord.saved < save
    env.coord.save()
    assert env.coord.saved == save
    again = env.make()                              # a restart: still read from the book
    assert again.needed_routings()[0] == needed
    lease = json.loads(asyncio.run(again.claim_json(ClaimRequest(
        executor_id="ex1", model_id=MODEL, model_revision=REV, protocols=[AUDIT_PROTOCOL_V3]))))
    assert sorted(i["routing"] for i in lease["items"]) == sorted(encode_routing(bytes([k])) for k in (2, 3, 4))
    assert threads and threading.get_ident() not in threads
    assert again.needed_routings()[0] == needed, "a lease that runs out is read again"


def test_a_failed_save_is_not_counted_as_saved(tmp_path):
    env = Env(tmp_path, kind="eval", samples=1, reveals=Reveals())
    env.deliver()
    _, save = env.coord.needed_routings()
    payloads = env.coord._payloads
    real, payloads.write = payloads.write, lambda *a: (_ for _ in ()).throw(OSError("disk full"))
    for _ in range(2):
        with pytest.raises(OSError):
            env.coord.save()
        env.coord._dirty = True
    assert env.coord.saved < save
    payloads.write = real
    env.coord.save()
    assert env.coord.saved >= save
    _, idle = env.coord.needed_routings()
    env.coord.save()                                # nothing changed: what is on the disk is already the state
    assert env.coord.saved >= idle


def test_a_burst_asks_each_drand_round_once(monkeypatch):
    import time

    from reliquary.base_market import __main__ as serve
    from reliquary.validator import corpus_validator

    asked, answers = [], [None, "ab", "cd"]
    monkeypatch.setattr(corpus_validator, "LazyRoundAt", lambda: lambda t: int(t // 3))
    monkeypatch.setattr(corpus_validator, "drand_beacon", lambda n: (asked.append(n), answers.pop(0))[1])
    randomness, old = serve.drand_randomness(), (time.time() - 600) // 3 * 3

    async def burst():
        return [await randomness(old + d) for d in (0, 1, 2, 3, 0)]

    assert asyncio.run(burst()) == [None, "ab", "ab", "cd", "ab"], "a failed read is not kept"
    assert len(asked) == 3 and asked[0] == asked[1] == asked[2] - 1


@pytest.mark.parametrize("adapter, passed", [(None, 1), ("a" * 64, 0)])
def test_the_base_judges_far_rate_never_reaches_a_sequence_with_an_adapter(tmp_path, adapter, passed):
    env, _, _ = _replay_env(tmp_path)
    env.coord.base_floor, env.coord.base_gap, env.coord.base_far_rate = 0.93, 20.0, 0.002
    lease = env.claim()
    for item in env.coord._items.values():
        item["adapter"] = adapter
    policy = env.coord._policy(next(iter(env.coord._items.values()))["order"], True, adapter)
    assert policy.far_rate == (0.002 if adapter is None else 0.0)
    out = _score_routing(env, lease, {**LONG, "exact": 990, "max_miss": 1 - math.exp(-3.5), "far_misses": 2},
                         {"cells_over": 2, "cells": 400})
    assert (out["passed"], out["refused"]) == (passed, 1 - passed)


def test_replay_item_without_routing_stats_is_requeued(tmp_path):
    env, job, sids = _replay_env(tmp_path)
    out = _score_routing(env, env.claim(), GOOD, None)
    assert out == {"passed": 0, "refused": 0, "requeued": 1} and env.stats == []


def test_trust_doc_id_is_a_record_store_job_id():
    from reliquary.corpus.job import JOB_ID_RE

    other = trust_doc_id(f"{MODEL}@{'c93e56b88723044caa5fb44d752795e41f7a0cc8'}")
    assert JOB_ID_RE.match(trust_doc_id(BASE)) and JOB_ID_RE.match(other)
    assert trust_doc_id(BASE) != other and trust_doc_id(BASE) == trust_doc_id(BASE)


def test_reconcile_takes_a_record_already_written(tmp_path):
    env = Env(tmp_path, kind="eval", prompts=1, samples=1)
    [(job, [late])] = env.deliver()
    asyncio.run(env.source.flush())
    env.coord = env.make()                             # restarted before its save, after the source's flush
    assert env.coord.reconcile(ORDER, JOB, env.source) == 0
    assert asyncio.run(env.source.load_written(env.coord.holds)) == 1
    assert env.coord.reconcile(ORDER, JOB, env.source) == 1
    env.sweep()
    [item] = env.claim().items
    assert item.tokens == [1, 2, 3, 10, 11, 2] and item.draw == audit_spec(job.nonce, 0, DRAW, 0.7).to_wire()
    assert asyncio.run(env.source.load_written(env.coord.holds)) == 0 and late in env.coord._items


def test_reconcile_keeps_the_items_draw_offset(tmp_path):
    env = Env(tmp_path, kind="eval", prompts=1, samples=1)
    [job] = env.source.pending_jobs(1)
    job = replace(job, draw_offset=4)
    result = JobResult(job.job_id, "5Miner", [{"tokens": [10, 11, 2]}], env.clock.t)
    env.source.on_delivered(job, result)
    assert env.coord.reconcile(ORDER, JOB, env.source) == 1
    env.sweep()
    [item] = env.claim().items
    assert item.draw == audit_spec(job.nonce, 0, DRAW, 0.7, 4).to_wire()


# ---- episodes (phase 3): one item per episode, each turn judged with its own draw and miner ----------------------
NONCE = "c4" * 16
KEY = "5Orchestrator"


class Episodes:
    """An agentic order's episodes for the coordinator: turn deliveries in the ledger, items as the source hands
    them, and the verdicts the source gets (with the miners refused for the slot)."""

    def __init__(self, env, kind="eval"):
        self.env, self.kind, self.calls = env, kind, []
        env.coord.on_verdict = lambda order, sid, passed, charged=True, refuse=(): self.calls.append(
            (sid, passed, charged, tuple(refuse)))

    def item(self, turns, *, episode="e1", prompt=3, obs=2, deliver=True):
        """``turns``: (miner, completion length) per turn; spans absolute, observations of ``obs`` tokens."""
        tokens, spans, offset = list(range(100, 100 + prompt)), [], 0
        for k, (miner, n) in enumerate(turns):
            if k:
                tokens += [40] * obs
            board_job = f"{ORDER}:ep:{episode}:{k}"
            spans.append({"start": len(tokens), "end": len(tokens) + n, "miner": miner, "board_job": board_job,
                          "draw_offset": offset})
            if deliver:
                self.env.ledger.deliver(board_job, miner, [n], order_id=ORDER, price=0.5, units=[n * 10.0])
            tokens += [7] * n
            offset += n
        return {"job_id": JOB, "episode_id": episode, "slot": 0, "tokens": tokens, "prompt_len": prompt,
                "nonce": NONCE, "draw": dict(DRAW), "temperature": DRAW["t"], "adapter": SHA, "hotkey": KEY,
                "received_at": self.env.clock.t, "kind": self.kind, "spans": spans}

    def deliver(self, turns, sid="e" * 64, **kw):
        item = self.item(turns, **kw)
        self.env.coord.deliver_episode(ORDER, sid, item)
        return sid, item

    def claim(self):
        return self.env.claim(protocols=(AUDIT_PROTOCOL_V3, AUDIT_SPAN_DRAWS))

    def score(self, lease, per_item, routing=None):
        """``per_item``: each lease item's span diagnostics."""
        body = AuditResult(scores=[{"status": "ok", "span_draws": d,
                                    **({"routing": {"cells_over": 0, "cells": 1},
                                        "span_routing": routing[k]} if routing else {})}
                                   for k, d in enumerate(per_item)])
        return asyncio.run(self.env.coord.result(lease.lease_id, body))

    def outbox(self):
        rows = self.env.ledger.db.execute("SELECT doc FROM outbox").fetchall()
        return [json.loads(r[0]) for r in rows]


def test_episode_spans_judged_each_with_its_draw(tmp_path):
    env = Env(tmp_path, kind="eval")
    ep = Episodes(env)
    sid, item = ep.deliver([("5A", 4), ("5B", 3)])
    env.sweep()
    lease = ep.claim()
    [wire] = lease.items
    assert wire.tokens == item["tokens"] and wire.prompt_len == 3
    assert wire.spans == [(3, 7), (9, 12)] and wire.adapter["sha256"] == SHA
    assert wire.span_draws == [audit_spec(NONCE, 0, DRAW, 0.7, 0).to_wire(),
                               audit_spec(NONCE, 0, DRAW, 0.7, 4).to_wire()]
    assert wire.draw == wire.span_draws[0]
    assert ep.score(lease, [[GOOD, GOOD]]) == {"passed": 1, "refused": 0, "requeued": 0}
    v = env.records.verdicts[sid]
    assert (v["passed"], v["audited"], v["hotkey"], v["token_count"]) == (True, True, KEY, 0), \
        "the episode's document pays nobody: its turns do"
    assert [(t["job_id"], t["miner"], t["passed"]) for t in v["turns"]] == [
        (s["board_job"], s["miner"], True) for s in item["spans"]]
    paid = sorted((d["hotkey"], d["token_count"], d["episode"]) for d in ep.outbox())
    assert paid == [("5A", 40, sid), ("5B", 30, sid)], "each turn paid to its miner, in its units"
    assert all(env.ledger.verdict_of(s["board_job"], 0) is True for s in item["spans"])
    assert ep.calls == [(sid, True, False, ())]
    assert env.records.miner("5A")["audited_passed"] == 1 and env.records.miner("5B")["audited_passed"] == 1


def test_an_episode_part_lost_with_its_card_every_time_ends_as_an_audit_error(tmp_path):
    from reliquary.base_market.audit import AUDIT_LEASE_S, MAX_ITEM_ERRORS

    env = Env(tmp_path, kind="eval")
    ep = Episodes(env)
    sid, _ = ep.deliver([("5A", 4), ("5B", 3)])
    env.sweep()
    for _ in range(MAX_ITEM_ERRORS):
        assert len(ep.claim().items) == 1
        env.clock.t += AUDIT_LEASE_S + 1
        env.sweep()
    assert ep.claim() is None
    assert [t["reason"] for t in env.records.verdicts[sid]["turns"]] == ["audit_error"] * 2
    assert ep.calls == [(sid, False, False, ())], "nobody is charged, the slot runs again"


def test_failed_span_strikes_its_miner_pays_the_others_and_reruns(tmp_path):
    env = Env(tmp_path, kind="eval")
    ep = Episodes(env)
    env.trust.verified("5B")
    sid, item = ep.deliver([("5A", 4), ("5B", 3), ("5C", 2)])
    env.sweep()
    assert ep.score(ep.claim(), [[GOOD, CHEAT, GOOD]]) == {"passed": 0, "refused": 1, "requeued": 0}
    v = env.records.verdicts[sid]
    assert v["passed"] is False and v["reason"] == "draw_mismatch" and "penalty" not in v
    assert [t["passed"] for t in v["turns"]] == [True, False, True]
    assert sorted(d["hotkey"] for d in ep.outbox()) == ["5A", "5C"], "the honest turns are paid"
    assert env.ledger.verdict_of(item["spans"][1]["board_job"], 0) is False
    failed = env.records.miner("5B")
    assert failed["suspect_until"] is not None and len(failed["failure_ids"]) == 1
    assert env.records.miner("5A").get("failure_ids", []) == [] and env.records.miner("5C")["audited_passed"] == 1
    assert "5B" not in env.trust._level and env.trust.allowance("5B", 1e12) == env.trust.start_units
    assert ep.calls == [(sid, False, True, ("5B",))], "the slot re-runs with the failing miner refused"


def test_a_struck_miner_forfeits_its_every_turn_of_the_episode_whatever_its_place(tmp_path):
    """The charge is taken before any pass is paid: the failing miner's earlier turn is forfeited like its later one,
    the other miner's turn is paid."""
    env = Env(tmp_path, kind="eval")
    ep = Episodes(env)
    sid, item = ep.deliver([("5A", 4), ("5B", 3), ("5A", 2), ("5A", 2)])
    env.sweep()
    ep.score(ep.claim(), [[GOOD, GOOD, CHEAT, GOOD]])
    v = env.records.verdicts[sid]
    assert [(t["passed"], t["reason"]) for t in v["turns"]] == [
        (False, "forfeited"), (True, None), (False, "draw_mismatch"), (False, "forfeited")]
    assert [d["hotkey"] for d in ep.outbox()] == ["5B"]
    assert ep.calls == [(sid, False, True, ("5A",))]


def test_a_struck_miners_episodes_received_by_its_failure_are_forfeited_the_later_ones_paid(tmp_path):
    env = Env(tmp_path, kind="eval")
    ep = Episodes(env)
    first, _ = ep.deliver([("5A", 4), ("5A", 3)], sid="1" * 64, episode="e1")
    same, _ = ep.deliver([("5A", 4), ("5A", 3)], sid="2" * 64, episode="e2")
    env.clock.t += 1
    later, _ = ep.deliver([("5A", 4), ("5A", 3)], sid="3" * 64, episode="e3")
    env.sweep()
    lease = ep.claim()
    ep.score(lease, [[GOOD, CHEAT], [GOOD, GOOD], [GOOD, GOOD]])
    assert [t["reason"] for t in env.records.verdicts[same]["turns"]] == ["forfeited", "forfeited"]
    assert env.records.verdicts[later]["passed"] is True
    assert ep.calls == [(first, False, True, ("5A",)), (same, False, False, ()), (later, True, False, ())]


def test_episode_restart_finishes_from_the_ledger_and_never_pays_twice(tmp_path):
    env = Env(tmp_path, kind="eval")
    ep = Episodes(env)
    sid, item = ep.deliver([("5A", 4), ("5B", 3)])
    env.sweep()
    env.coord.save()
    saved = (tmp_path / "audit.json").read_text()
    ep.score(ep.claim(), [[GOOD, GOOD]])
    assert len(ep.outbox()) == 2
    (tmp_path / "audit.json").write_text(saved)          # a crash after the pay, before the next save
    env.records.verdicts.clear()
    again = env.make()
    ep2 = Episodes(SimpleNamespace(coord=again, ledger=env.ledger, clock=env.clock))
    assert again._items[sid]["state"] == "verdict", "the ledger decided every turn: not audited again"
    asyncio.run(again.sweep())
    assert len(ep.outbox()) == 2 and sid in env.records.verdicts and ep2.calls == [(sid, True, False, ())]
    again.deliver_episode(ORDER, sid, item)
    assert not again._items and again.holds(sid)


def test_episode_restart_mid_finish_still_refuses_the_struck_miner(tmp_path):
    """A crash after the turns were settled, before the save: the restored episode re-runs its slot with the
    charged miner refused (its charge read back from its state), not uncharged."""
    env = Env(tmp_path, kind="eval")
    ep = Episodes(env)
    sid, item = ep.deliver([("5A", 4), ("5B", 3)])
    env.sweep()
    env.coord.save()
    saved = (tmp_path / "audit.json").read_text()
    ep.score(ep.claim(), [[GOOD, CHEAT]])
    assert ep.calls == [(sid, False, True, ("5B",))]
    (tmp_path / "audit.json").write_text(saved)
    env.records.verdicts.clear()
    again = env.make()
    ep2 = Episodes(SimpleNamespace(coord=again, ledger=env.ledger, clock=env.clock))
    asyncio.run(again.sweep())
    assert ep2.calls == [(sid, False, True, ("5B",))]
    assert [d["hotkey"] for d in ep.outbox()] == ["5A"], "never paid twice"
    assert len(env.records.miner("5B")["failure_ids"]) == 1, "charged once"


def test_unrecorded_turns_are_saved_at_once(tmp_path):
    from reliquary.base_market.episodes import episode_sid

    env = Env(tmp_path, kind="eval")
    ep = Episodes(env)
    item = ep.item([("5A", 4)], episode="e9")
    env.coord.on_unrecorded_turns(ORDER, "e9", {**item, "unrecorded": True})
    saved = json.loads((tmp_path / "audit.json").read_text())
    assert [i["sid"] for i in saved["items"]] == [episode_sid(ORDER, "e9")]


def test_long_episode_split_into_items(tmp_path, monkeypatch):
    from reliquary.base_market import audit

    monkeypatch.setattr(audit, "EPISODE_WINDOW_TOKENS", 12)
    env = Env(tmp_path, kind="eval")
    ep = Episodes(env)
    sid, item = ep.deliver([("5A", 4), ("5B", 4), ("5C", 4), ("5D", 4)])   # ends at 7, 13, 19, 25
    env.sweep()
    lease = ep.claim()
    assert [(w.spans, len(w.tokens)) for w in lease.items] == [([(3, 7)], 7), ([(9, 13), (15, 19)], 19),
                                                               ([(21, 25)], 25)]
    assert all(w.tokens == item["tokens"][:len(w.tokens)] for w in lease.items), "each with its whole prefix"
    assert lease.items[1].span_draws == [audit_spec(NONCE, 0, DRAW, 0.7, 4).to_wire(),
                                         audit_spec(NONCE, 0, DRAW, 0.7, 8).to_wire()]
    assert ep.score(lease, [[GOOD], [GOOD, GOOD], [CHEAT]]) == {"passed": 0, "refused": 1, "requeued": 0}
    v = env.records.verdicts[sid]
    assert v["passed"] is False and [t["passed"] for t in v["turns"]] == [True, True, True, False]
    assert ep.calls == [(sid, False, True, ("5D",))]


def test_split_episode_waits_for_every_item(tmp_path, monkeypatch):
    from reliquary.base_market import audit

    monkeypatch.setattr(audit, "EPISODE_WINDOW_TOKENS", 10)
    env = Env(tmp_path, kind="eval")
    env.coord.token_budget = 8                                          # one part per lease
    ep = Episodes(env)
    sid, _ = ep.deliver([("5A", 4), ("5B", 4)])                         # parts end at 7 and 13
    env.sweep()
    first = ep.claim()
    second = ep.claim()
    assert [len(first.items), len(second.items)] == [1, 1] and ep.claim() is None
    assert ep.score(second, [[GOOD]]) == {"passed": 0, "refused": 0, "requeued": 0}
    assert not env.records.verdicts and not ep.outbox(), "no verdict, no pay, before every part is in"
    env.clock.t += audit.AUDIT_LEASE_S + 1
    env.sweep()                                                         # the first part's lease lapsed
    assert ep.score(ep.claim(), [[GOOD]]) == {"passed": 1, "refused": 0, "requeued": 0}
    assert env.records.verdicts[sid]["passed"] is True and len(ep.outbox()) == 2


def test_unrecorded_episode_turns_judged_and_paid_without_a_verdict_document(tmp_path):
    from reliquary.base_market.episodes import episode_sid

    env = Env(tmp_path, kind="eval")
    ep = Episodes(env)
    item = ep.item([("5A", 4), ("5B", 3)], episode="e9")
    env.ledger.deliver(f"{ORDER}:ep:e9:2", "5C", [5], order_id=ORDER, price=0.5, units=[50.0])
    env.coord.on_unrecorded_turns(ORDER, "e9", {**item, "unrecorded": True,
                                                "unplaced": [{"board_job": f"{ORDER}:ep:e9:2", "miner": "5C"}]})
    sid = episode_sid(ORDER, "e9")
    assert env.coord.holds(sid)
    env.sweep()
    ep.score(ep.claim(), [[GOOD, CHEAT]])
    assert sorted(d["hotkey"] for d in ep.outbox()) == ["5A"], "the passed turn is paid"
    assert env.records.miner("5B")["failure_ids"], "the failing turn's miner is charged"
    assert env.ledger.verdict_of(f"{ORDER}:ep:e9:2", 0) is False, "a turn not in its tokens is refused"
    assert env.records.miner("5C") == {}, "uncharged"
    assert not env.records.verdicts and ep.calls == [], "no record, no slot: its slot already re-runs"
    assert not env.coord._items and env.coord.holds(sid)


def test_batch_episode_audited_when_any_turn_miner_is_in_probation(tmp_path):
    env = Env(tmp_path, kind="gen")
    env.sampled("5A")
    ep = Episodes(env, kind="gen")
    sid, _ = ep.deliver([("5A", 4), ("5B", 3)])
    env.sweep()
    assert env.coord._items[sid]["state"] == "queued", "5B is in probation: the whole episode is audited"


def test_replay_episode_takes_each_turns_routing_and_skips_a_missed_one(tmp_path):
    from reliquary.moe.routing import encode_routing

    reveals = Reveals()
    env = Env(tmp_path, kind="eval", reveals=reveals)
    env.stats = []
    env.coord.on_routing_stats = lambda *a: env.stats.append(a)
    ep = Episodes(env)
    sid, item = ep.deliver([("5A", 4), ("5B", 3), ("5C", 2)])           # spans end at 7, 12, 16
    jobs = [s["board_job"] for s in item["spans"]]
    env.sweep()
    assert [r[:2] for r in reveals.requested] == [(j, 0) for j in jobs] and ep.claim() is None
    rb = 2                                                              # bytes per row (layers x top_k)
    reveals.states.update({(jobs[0], 0): "missed", (jobs[1], 0): "revealed", (jobs[2], 0): "revealed"})
    reveals.routings[(jobs[1], 0)] = bytes([1]) * (11 * rb)             # rows 0..10, its prefill and turn
    reveals.routings[(jobs[2], 0)] = bytes([2]) * (15 * rb)
    env.sweep()
    lease = ep.claim()
    assert [w.spans for w in lease.items] == [[(9, 12)], [(14, 16)]], "the turn without its reveal is not judged"
    assert [w.routing for w in lease.items] == [encode_routing(bytes([1]) * (11 * rb)),
                                                encode_routing(bytes([2]) * (15 * rb))], "each on its own reveal"
    ep.score(lease, [[GOOD], [GOOD]], routing=[[{"cells_over": 1, "cells": 6}], [{"cells_over": 0, "cells": 4}]])
    assert env.stats == [("5B", jobs[1], 0, 1, 6, 8), ("5C", jobs[2], 0, 0, 4, 13)]
    v = env.records.verdicts[sid]
    assert [(t["passed"], t["reason"]) for t in v["turns"]] == [(False, "routing_missed"), (True, None),
                                                                (True, None)]
    assert sorted(d["hotkey"] for d in ep.outbox()) == ["5B", "5C"] and env.records.miner("5A") == {}
    assert ep.calls == [(sid, False, False, ())], "re-run, nobody refused"


def test_the_route_builds_a_lease_off_the_event_loop(tmp_path):
    import threading

    from reliquary.moe.routing import encode_routing

    reveals = Reveals()
    env = Env(tmp_path, kind="eval", reveals=reveals)
    ep = Episodes(env)
    sid, item = ep.deliver([("5A", 4), ("5B", 3)])
    jobs = [s["board_job"] for s in item["spans"]]
    env.sweep()
    reveals.states.update({(j, 0): "revealed" for j in jobs})
    reveals.routings[(jobs[0], 0)] = bytes([1]) * 12
    reveals.routings[(jobs[1], 0)] = bytes([2]) * 22
    env.sweep()
    threads = []
    read = reveals.routing
    reveals.routing = lambda *a: threads.append(threading.current_thread()) or read(*a)
    req = ClaimRequest(executor_id="ex1", model_id=MODEL, model_revision=REV,
                       protocols=[AUDIT_PROTOCOL_V3, AUDIT_SPAN_DRAWS])
    body = asyncio.run(env.coord.claim_json(req))
    lease = AuditLease.model_validate_json(body)
    assert threads and threading.main_thread() not in threads, "reveals read and encoded in a thread"
    assert [w.routing for w in lease.items][-1] == encode_routing(bytes([2]) * 22)
    assert env.coord.leased_by() == {"ex1"} and asyncio.run(env.coord.claim_json(req)) is None


def test_episode_items_go_only_to_executors_that_score_span_draws(tmp_path):
    env = Env(tmp_path, kind="eval", samples=1)
    ep = Episodes(env)
    ep.deliver([("5A", 4), ("5B", 3)])
    [(job, [sid])] = env.deliver()
    env.sweep()
    old = env.claim()                                   # an executor that predates span draws
    assert [w.span_draws for w in old.items] == [None], "the sequence alone, never bundled with the episode"
    [wire] = ep.claim().items
    assert wire.span_draws is not None and ep.claim() is None


def test_a_part_out_of_errors_keeps_the_spans_other_parts_passed(tmp_path, monkeypatch):
    from reliquary.base_market import audit

    monkeypatch.setattr(audit, "EPISODE_WINDOW_TOKENS", 10)
    env = Env(tmp_path, kind="eval")
    env.coord.token_budget = 8                                          # one part per lease
    ep = Episodes(env)
    sid, _ = ep.deliver([("5A", 4), ("5B", 4)])                         # parts end at 7 and 13
    env.sweep()
    first, second = ep.claim(), ep.claim()
    ep.score(second, [[GOOD]])
    lease = first
    for _ in range(audit.MAX_ITEM_ERRORS):
        out = asyncio.run(env.coord.result(lease.lease_id, AuditResult(scores=[{"status": "error"}])))
        lease = ep.claim()
    assert out == {"passed": 0, "refused": 1, "requeued": 0} and lease is None
    v = env.records.verdicts[sid]
    assert [(t["passed"], t["reason"]) for t in v["turns"]] == [(False, "audit_error"), (True, None)]
    assert [d["hotkey"] for d in ep.outbox()] == ["5B"], "the turn another part passed is paid"
    assert env.records.miner("5A") == {} and ep.calls == [(sid, False, False, ())]


def test_a_draining_card_gets_no_lease_and_a_result_measures_the_cards_speed(tmp_path):
    from reliquary.base_market.audit_pool import AuditPool

    env = Env(tmp_path, kind="eval", prompts=1, samples=2)
    env.coord.pool = pool = AuditPool(clock=env.clock)
    env.deliver()
    env.sweep()
    pool._draining.add("ex1")
    assert env.claim() is None, "a card to be released gets no new lease"
    pool._draining.clear()
    lease = env.claim()
    assert env.coord.leased_by() == {"ex1"}
    env.clock.t += 4
    env.score(lease, GOOD)
    tokens = sum(len(i.tokens) for i in lease.items)
    assert pool.live() == ["ex1"] and pool.card_units_s() == tokens / 4


class SlowRecords(Records):
    """The bucket's round trips: every miners document read and write yields to the loop; conflicts counted."""

    def __init__(self, job=None):
        super().__init__(job)
        self.conflicts, self.reads = 0, 0

    async def read_miners(self, job_id):
        self.reads += 1
        await asyncio.sleep(0.001)
        return await super().read_miners(job_id)

    async def write_miners(self, job_id, doc, etag):
        await asyncio.sleep(0.001)
        try:
            return await super().write_miners(job_id, doc, etag)
        except CorpusStoreConflict:
            self.conflicts += 1
            raise


def test_a_result_and_a_sweep_do_not_race_on_the_miners_document(tmp_path):
    """A result finishes its verdicts one by one while the upkeep's sweep picks up the rest of the same batch:
    the two never write the order's miners document against each other (2026-12-19: six conflicts, a verdict
    left for the next sweep)."""
    records = SlowRecords()
    env = Env(tmp_path, kind="eval", samples=8, audit_params={"audit_q": 1.0}, records=records)
    [(_, sids)] = env.deliver()
    env.sweep()
    lease = env.claim()
    assert len(lease.items) == 8
    body = AuditResult(scores=[{"status": "ok", "draw": GOOD}] * 8)

    async def both():
        await asyncio.gather(env.coord.result(lease.lease_id, body), env.coord.sweep())

    asyncio.run(both())
    assert records.conflicts == 0
    assert sorted(sid for sid, ok in env.verdicts if ok) == sorted(sids)
    assert env.records.miner("5Miner")["audited_passed"] == 8


def test_held_verdicts_do_not_read_the_miners_document_each(tmp_path):
    """The ban check of a verdict reads the miners document at most every few seconds, not once per sequence:
    serial reads were half a second a verdict, the base task's upkeep a minute long."""
    records = SlowRecords()
    env = Env(tmp_path, kind="gen", prompts=24, samples=2, records=records)
    env.sampled()
    delivered = [sid for _, sids in env.deliver() for sid in sids]
    env.sweep()
    held = [i["sid"] for i in env.coord._items.values() if i["state"] == "held"]
    assert len(held) > 10
    env.clock.t += HOLD_S + 1
    before = records.reads
    env.sweep()
    assert sorted(sid for sid, ok in env.verdicts if ok) == sorted(held)
    assert records.reads - before <= 4, "one read for the decisions, one for the verdicts (and their trust docs)"
    assert set(held) <= set(delivered)


class LatentRecords(Records):
    """The bucket at its measured latency (2026-12-19, ctrl-01 to R2: ~90 ms a call); writes in flight counted;
    ``fail`` names submission ids whose write raises (once)."""

    def __init__(self, latency=0.09, job=None):
        super().__init__(job)
        self.latency, self.in_flight, self.peak, self.fail = latency, 0, 0, set()

    async def _trip(self):
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(self.latency)
        finally:
            self.in_flight -= 1

    async def write_submission(self, job_id, sid, record):
        await self._trip()
        if sid in self.fail:
            self.fail.discard(sid)
            raise OSError("bucket down")
        return await super().write_submission(job_id, sid, record)

    async def write_verdict(self, job_id, sid, verdict):
        await self._trip()
        if sid in self.fail:
            self.fail.discard(sid)
            raise OSError("bucket down")
        return await super().write_verdict(job_id, sid, verdict)

    async def read_miners(self, job_id):
        await self._trip()
        return await super().read_miners(job_id)

    async def write_miners(self, job_id, doc, etag):
        await self._trip()
        return await super().write_miners(job_id, doc, etag)

    async def read_ledgers(self, job_id):
        await self._trip()
        return await super().read_ledgers(job_id)

    async def write_ledgers(self, job_id, snap, etag):
        await self._trip()
        return await super().write_ledgers(job_id, snap, etag)


def test_record_writes_go_out_in_parallel_and_a_failed_one_stays_queued(tmp_path):
    from reliquary.tinker_market.ledger import WRITE_CONCURRENCY

    records = LatentRecords(latency=0.02)
    env = Env(tmp_path, kind="gen", prompts=32, samples=2, records=records)
    delivered = [sid for _, sids in env.deliver() for sid in sids]
    records.fail = {delivered[5]}
    with pytest.raises(OSError):
        asyncio.run(env.source.flush())
    assert 1 < records.peak <= WRITE_CONCURRENCY
    assert set(records.subs) == set(delivered) - {delivered[5]}
    assert list(env.source._outbox) == [delivered[5]], "never lost: written at the next flush"
    asyncio.run(env.source.flush())
    assert set(records.subs) == set(delivered) and not env.source._outbox


def test_verdict_writes_go_out_in_parallel_and_a_failed_one_stays_in_the_outbox(tmp_path):
    from reliquary.tinker_market.ledger import WRITE_CONCURRENCY

    records = LatentRecords(latency=0.0)
    env = Env(tmp_path, kind="gen", prompts=24, samples=2, records=records)
    env.sampled()
    env.deliver()
    env.sweep()
    env.clock.t += HOLD_S + 1
    env.sweep()
    pending = env.ledger.unwritten()
    assert pending > 10
    records.latency = 0.02
    first = env.ledger.db.execute("SELECT submission_id FROM outbox ORDER BY received_at").fetchone()[0]
    from reliquary.tinker_market.ledger import store_id
    records.fail = {store_id(first)}
    with pytest.raises(OSError):
        asyncio.run(env.ledger.flush(records, JOB))
    assert 1 < records.peak <= WRITE_CONCURRENCY
    assert env.ledger.unwritten() == 1 and len(records.verdicts) == pending - 1
    asyncio.run(env.ledger.flush(records, JOB))
    assert env.ledger.unwritten() == 0 and len(records.verdicts) == pending


def test_a_verdict_waits_for_its_record_and_a_flush_takes_the_oldest_first(tmp_path):
    records = LatentRecords(latency=0.0)
    env = Env(tmp_path, kind="gen", prompts=24, samples=2, records=records)
    env.sampled()
    env.deliver()
    env.sweep()
    env.clock.t += HOLD_S + 1
    env.sweep()
    sids = [s for (s,) in env.ledger.db.execute("SELECT submission_id FROM outbox ORDER BY received_at")]
    outbox = env.source._outbox
    assert len(sids) > 10 and set(sids) <= set(outbox), "no record written yet"
    held = outbox.__contains__
    assert asyncio.run(env.ledger.flush(records, JOB, held=held)) == 0 and not set(records.verdicts) & set(sids)
    for sid in sids[1:8]:
        del outbox[sid]
    assert asyncio.run(env.ledger.flush(records, JOB, held=held, limit=5)) == 5
    assert set(records.verdicts) & set(sids) == set(sids[1:6])
    assert asyncio.run(env.ledger.flush(records, JOB, held=held)) == 2
    assert env.ledger.unwritten() == len(sids) - 7


def test_base_task_load_drains_at_bucket_latency(tmp_path):
    """Two minutes of a base task at ~200 sequences a minute, every bucket call 90 ms: each upkeep turn (records,
    decisions, verdict documents) stays short and the held backlog drains; the verdicts finish on their own task."""
    import time as _time

    records = LatentRecords(latency=0.09)
    env = Env(tmp_path, kind="gen", prompts=200, samples=2, records=records)
    env.sampled()
    finished = {"task": None}

    async def upkeep_turn():
        t0 = _time.monotonic()
        await env.coord.sweep(finish=False)
        if finished["task"] is None or finished["task"].done():
            finished["task"] = asyncio.create_task(env.coord.finish_pending())
        await env.source.flush()
        await env.ledger.flush(records, JOB)
        return _time.monotonic() - t0

    async def run():
        turns, delivered = [], []
        for minute in range(2):
            for _ in range(2):                              # 200 sequences a minute: 100 every half minute
                delivered += [sid for _, sids in env.deliver(limit=50) for sid in sids]
                turns.append(await upkeep_turn())
                env.clock.t += 30
        env.clock.t += HOLD_S + 1
        t0 = _time.monotonic()
        while True:
            turns.append(await upkeep_turn())
            await finished["task"]
            if not [i for i in env.coord._items.values() if i["state"] in ("held", "verdict")] \
                    and env.ledger.unwritten() == 0 and not env.source._outbox:
                break
        return turns, delivered, _time.monotonic() - t0

    turns, delivered, drain_s = asyncio.run(run())
    held = len(delivered) - sum(1 for i in env.coord._items.values() if i["state"] == "queued")
    assert len(delivered) == 400 and held > 250
    assert max(turns) < 15.0
    rate = held / drain_s
    print(f"drained {held} held sequences in {drain_s:.2f} s ({rate:.0f} sequences/s); longest turn {max(turns):.2f} s")
    assert rate > 200 / 60 * 3, "three times the load"


def _hex(n):
    import hashlib
    return hashlib.sha256(f"sid-{n}".encode()).hexdigest()


def test_a_hotkeys_receipts_on_every_order_count_for_the_slow_hotkey_rule(tmp_path):
    """q 0.2: a hotkey needs 5 receipts in the hold to be sampled. Three on each of two orders of the base are six:
    drawn at q, not audited whole because each order alone saw three."""
    env = Env(tmp_path, kind="gen", prompts=1, samples=1)
    env.sampled()
    sids = [_hex(n) for n in range(6)]
    for n, sid in enumerate(sids):
        order, job = (ORDER, JOB) if n < 3 else ("order-gen-other", "order-gen-2")
        env.coord.deliver(order, sid, {"job_id": job, "board_job": "b", "seq": 0, "slot": 0, "tokens": [1, 2, 3, 4],
                                       "prompt_len": 3, "draw": audit_spec("0" * 32, 0, DRAW, 0.7).to_wire(),
                                       "adapter": None, "hotkey": "5Miner", "received_at": env.clock.t,
                                       "kind": "gen", "routing": None, "delivered": None})
    env.sweep()
    queued = {sid for sid, i in env.coord._items.items() if i["state"] == "queued"}
    assert queued == {sid for sid in sids if drawn(RAND, sid, 0.2)} and len(queued) < len(sids)


def test_receipts_saved_per_order_are_counted_per_hotkey_after_a_restart(tmp_path):
    env = Env(tmp_path, kind="gen")
    doc = env.coord.snapshot() | {"seen": {f"{ORDER}|5Miner": [1.0, 2.0], "order-gen-other|5Miner": [3.0]}}
    env.coord.state_path.write_text(json.dumps(doc))
    env.coord.restore()
    assert env.coord._seen == {"5Miner": [1.0, 2.0, 3.0]}


def test_the_state_file_keeps_no_sequence_and_a_restart_reads_it_back(tmp_path):
    env = Env(tmp_path, kind="gen", prompts=3, samples=2)
    env.deliver()
    env.sweep()
    saved = json.loads((tmp_path / "audit.json").read_text())
    assert saved["items"] and all("tokens" not in i and "routing" not in i for i in saved["items"])
    before = {sid: (i["tokens"], i.get("routing")) for sid, i in env.coord._items.items()}
    again = env.make()
    again.restore()
    assert {sid: (i["tokens"], i.get("routing")) for sid, i in again._items.items()} == before


def test_a_state_saved_with_its_sequences_moves_them_to_the_payload_store(tmp_path):
    env = Env(tmp_path, kind="gen", prompts=2, samples=1)
    env.deliver()
    env.sweep()
    old = env.coord.snapshot()
    old["items"] = [{**i, "tokens": env.coord._items[i["sid"]]["tokens"], "routing": None} for i in old["items"]]
    (tmp_path / "audit.json").write_text(json.dumps(old))
    (tmp_path / "audit.payloads.sqlite3").unlink()
    again = env.make()
    again.restore()
    assert {sid: i["tokens"] for sid, i in again._items.items()} == {
        sid: i["tokens"] for sid, i in env.coord._items.items()}
    third = env.make()
    third.restore()
    assert set(third._items) == set(env.coord._items), "migrated once, read back from the store after"


def test_a_decided_items_payload_leaves_the_store(tmp_path):
    import sqlite3

    env = Env(tmp_path, kind="gen", prompts=12, samples=1)
    env.sampled()
    delivered = [sid for _, sids in env.deliver() for sid in sids]
    env.sweep()
    held = [sid for sid in delivered if not drawn(RAND, sid, 0.2)]
    env.clock.t += HOLD_S + 1
    env.sweep()
    env.coord.save()
    rows = {r[0] for r in sqlite3.connect(tmp_path / "audit.payloads.sqlite3").execute("SELECT sid FROM payloads")}
    assert held and not set(held) & set(env.coord._items) and not set(held) & rows
    assert rows == set(env.coord._items), "the store holds exactly the items still pending"


def test_a_batch_of_audited_passes_writes_the_miners_document_once(tmp_path):
    """A thousand verdicts audited together counted their passes one read and write each (2026-12-23: ~0.7 s a
    verdict, decided verdicts waited two hours): the batch writes each order's miners document once."""
    records = SlowRecords()
    env = Env(tmp_path, kind="eval", samples=8, audit_params={"audit_q": 1.0}, records=records)
    [(_, sids)] = env.deliver()
    env.sweep()
    lease = env.claim()
    for item in env.coord._items.values():
        if item["state"] == "leased":
            item["state"], item["outcome"] = "verdict", {"passed": True, "audited": True, "reason": None,
                                                         "charge": False}
    env.coord._leases.clear()
    writes = []
    write = records.write_miners

    async def counted(job_id, doc, etag):
        writes.append(job_id)
        return await write(job_id, doc, etag)

    records.write_miners = counted
    asyncio.run(env.coord.finish_pending())
    assert lease is not None
    assert sorted(sid for sid, ok in env.verdicts if ok) == sorted(sids)
    assert env.records.miner("5Miner")["audited_passed"] == 8
    assert writes.count(JOB) == 1, writes


def test_a_banned_miner_gets_no_pass_counted_in_a_batch(tmp_path):
    env = Env(tmp_path, kind="eval", samples=4, audit_params={"audit_q": 1.0})
    env.deliver()
    env.sweep()
    env.claim()
    for item in env.coord._items.values():
        if item["state"] == "leased":
            item["state"], item["outcome"] = "verdict", {"passed": True, "audited": True, "reason": None,
                                                         "charge": False}
    env.coord._leases.clear()
    doc, _ = env.records.miners.get(JOB, ({}, None))
    env.records.miners[JOB] = ({**doc, "5Miner": {"banned_until": env.clock.t + 3600}}, None)
    asyncio.run(env.coord.finish_pending())
    assert not [sid for sid, ok in env.verdicts if ok]
    assert env.records.miner("5Miner").get("audited_passed", 0) == 0


def test_an_item_waiting_for_its_reveal_is_no_cards_backlog(tmp_path):
    """2026-12-23: items waiting for their miners' routing reveals counted as late audit work, and the pool kept
    adding cards that had nothing to take."""
    env = Env(tmp_path, kind="eval", samples=2, audit_params={"audit_q": 1.0})
    env.deliver()
    env.sweep()
    items = list(env.coord._items.values())
    items[0]["state"] = "reveal"
    env.clock.t += 900
    b = env.coord.backlog()
    assert b["oldest_s"] >= 900 and b["items"] == len(items)
    assert b["card_units"] < b["units"]
    if len(items) == 1:
        assert b["card_oldest_s"] == 0.0


def test_the_audit_sweeps_on_its_own_loop_whatever_the_upkeep(monkeypatch):
    """2026-12-23: 100 s upkeeps held every item several passes before a card could take it."""
    from reliquary.base_market import runtime

    sweeps = []

    class Audit:
        async def sweep(self, finish=True):
            sweeps.append(finish)

        def save(self):
            pass

        async def finish_pending(self):
            pass

    market = SimpleNamespace(audit=Audit(), _audit_lock=asyncio.Lock(), _finish_task=None)
    market._finish_verdicts = lambda: runtime.BaseMarket._finish_verdicts(market)
    market.audit_once = lambda: runtime.BaseMarket.audit_once(market)
    monkeypatch.setattr(runtime, "AUDIT_EVERY_S", 0.01)

    async def run():
        loop = asyncio.create_task(runtime.BaseMarket.audit_forever(market))
        async with asyncio.timeout(10):          # a loaded machine takes longer than the loop's period
            while len(sweeps) < 3:
                await asyncio.sleep(0.01)
        loop.cancel()

    asyncio.run(run())
    assert not any(sweeps)


def test_an_items_lateness_starts_when_a_card_can_take_it(tmp_path):
    env = Env(tmp_path, kind="eval", samples=1, audit_params={"audit_q": 1.0})
    env.deliver()
    env.clock.t += 400                              # its miner's reveal took this long
    env.sweep()
    b = env.coord.backlog()
    assert b["oldest_s"] >= 400 and b["card_units"] > 0 and b["card_oldest_s"] == 0.0
    env.clock.t += 50
    assert env.coord.backlog()["card_oldest_s"] == 50.0


# ---- episodes whose prompts show images: leased only to an executor with the vision tower --------------------------
PAD = 999
IMG1, IMG2 = "data:image/png;base64,AAAA", "data:image/png;base64,BBBB"


def _image_item(ep):
    """Two turns; the prompt shows one image, the observation before turn 1 another (one pad run each)."""
    item = ep.item([("5A", 4), ("5B", 3)])
    tokens = item["tokens"]
    tokens[0:2] = [PAD, PAD]                         # the prompt's image
    first_obs = item["spans"][0]["end"]
    tokens[first_obs] = PAD                          # the observation's image
    return {**item, "tokens": tokens, "images": [IMG1, IMG2], "image_pad": PAD}


def test_an_episode_with_images_goes_only_to_an_executor_that_reads_them_with_its_prefixes_images(tmp_path):
    from reliquary.base_market.audit import image_runs

    env = Env(tmp_path, kind="eval")
    ep = Episodes(env)
    item = _image_item(ep)
    env.coord.deliver_episode(ORDER, "e" * 64, item)
    env.sweep()
    assert ep.claim() is None, "no vision tower: never leased"
    lease = env.claim(protocols=(AUDIT_PROTOCOL_V3, AUDIT_SPAN_DRAWS, AUDIT_IMAGES))
    assert lease is not None
    for wire in lease.items:
        shown = image_runs(wire.tokens, PAD)
        assert wire.images == [IMG1, IMG2][:shown] and shown >= 1
    env.coord.save()
    again = env.make()
    assert again._items["e" * 64]["images"] == [IMG1, IMG2] and again._items["e" * 64]["image_pad"] == PAD
    assert "BBBB" not in (tmp_path / "audit.json").read_text(), "images live in the payload store"


def test_image_runs_counts_one_per_placeholder_run():
    from reliquary.base_market.audit import image_runs

    assert image_runs([1, PAD, PAD, 2, PAD, 3], PAD) == 2 and image_runs([PAD], PAD) == 1
    assert image_runs([1, 2], PAD) == 0


def test_a_payload_store_from_before_images_gains_the_column(tmp_path):
    import sqlite3

    from reliquary.base_market.audit import _Payloads

    path = tmp_path / "p.sqlite3"
    db = sqlite3.connect(str(path))
    db.execute("CREATE TABLE payloads (sid TEXT PRIMARY KEY, tokens BLOB NOT NULL, routing TEXT)")
    db.execute("INSERT INTO payloads VALUES ('old', x'01000000', NULL)")
    db.commit()
    db.close()
    store = _Payloads(path)
    assert store.load("old") == ([1], None, None)
    store.put({"sid": "new", "tokens": [1, 2], "images": [IMG1]})
    store.flush()
    assert store.load("new") == ([1, 2], None, [IMG1])


def test_a_save_beside_the_loop_writes_payloads_before_the_state_and_never_an_older_one(tmp_path):
    env = Env(tmp_path, kind="eval", samples=1)
    env.deliver()
    payloads, gate, entered = env.coord._payloads, threading.Event(), threading.Event()
    real, order = payloads.write, []

    def slow(put, gone):
        order.append((sorted(put), threading.get_ident()))
        entered.set()
        assert gate.wait(10)
        real(put, gone)

    payloads.write = slow
    before = env.coord.state_path.read_text() if env.coord.state_path.exists() else None

    async def run():
        first = asyncio.create_task(env.coord.save_beside())
        while not entered.is_set():
            await asyncio.sleep(0.005)              # the loop goes on while the disk is slow
        now = env.coord.state_path.read_text() if env.coord.state_path.exists() else None
        assert now == before, "no state names a payload not written yet"
        env.coord._seen["5Later"] = [env.clock()]
        env.coord._dirty = True
        second = asyncio.create_task(env.coord.save_beside())
        await asyncio.sleep(0.02)
        gate.set()
        await asyncio.gather(first, second)

    asyncio.run(run())
    assert order and order[0][1] != threading.get_ident()
    doc = json.loads(env.coord.state_path.read_text())
    assert "5Later" in doc["seen"] and doc["items"] and payloads.load(doc["items"][0]["sid"]) is not None
    assert env.coord._to_write == [] and env.coord._state_due is None


def test_a_save_that_fails_is_written_whole_at_the_next_one(tmp_path):
    env = Env(tmp_path, kind="eval", samples=1)
    env.deliver()
    payloads = env.coord._payloads
    real, payloads.write = payloads.write, lambda *a: (_ for _ in ()).throw(OSError("disk full"))
    for _ in range(3):
        env.coord._dirty = True
        with pytest.raises(OSError):
            env.coord.save()
    assert len(env.coord._to_write) == 1, "the states that waited are not kept"
    payloads.write = real
    env.coord.save()
    doc = json.loads(env.coord.state_path.read_text())
    assert doc["items"] and all(payloads.load(i["sid"]) is not None for i in doc["items"])
