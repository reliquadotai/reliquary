"""End to end on one per-base market (LoRA market phase 3): an agentic eval order (2 tasks x 2: an episode job takes
two samples a task at least) played by the orchestrator, each model turn a job served by two miners, each episode
audited once with every turn judged on its own draw and miner.

Real: the admin app (the agentic market order's intake), the base market (board, turn affinity, admission, the
orchestrator's episode source, audit coordinator, reveal book, ledger) wired by ``__main__``'s own functions, the
orchestrator's session issuer and its signed tokens, the shared episode runner and the harness loop, the audit
executor's claim and result path, the record and job stores over one fake bucket (the admin reads it too), the
market's own signed grader, the admin's grading and the episode export's counts. Faked at the edges: the bucket, the
clock, the drand round, the sandbox fleet and box (record 0, answered calls, a graded final, signed by a machine key),
the turn renderer, the miners (tokens and routing) and the executor's scores.

It needs the pinned harness and sandbox client (it skips without them):

    PYTHONPATH=<reliquary-sandbox checkout>/src:<its harness/src>:/home/ubuntu/reliquary-sandbox/src:. \
        python -m pytest tests/unit/test_base_market_phase3_e2e.py -q"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("reliquary_harness.loop")
attest = pytest.importorskip("reliquary_sandbox.attest")
pytest.importorskip("reliquary_sandbox.tool_routing")
try:                                    # the pinned harness and sandbox client
    import reliquary.environment.agentic_swe  # noqa: F401
except ImportError:
    pytest.skip("the pinned harness and sandbox client are not installed", allow_module_level=True)

import httpx  # noqa: E402

from reliquary.adapters.registry import AdapterRegistry, MemoryBlobs  # noqa: E402
from reliquary.base_market.audit import trust_doc_id  # noqa: E402
from reliquary.base_market.pay import usd_to_share  # noqa: E402
from reliquary.base_market.runtime import BaseMarket, OrderRuntime, build_base_app  # noqa: E402
from reliquary.base_market.trust import TrustRamp  # noqa: E402
from reliquary.infrastructure import corpus_job_store as job_store  # noqa: E402
from reliquary.infrastructure import corpus_record_store as record_store  # noqa: E402
from reliquary.infrastructure.sandbox_store import MemorySessionStore  # noqa: E402
from reliquary.models import registry as model_registry  # noqa: E402
from reliquary.moe.routing import RoutingShape, canonical_routing, encode_routing, routing_sha256  # noqa: E402
from tests.unit.sandbox_fixtures import IMAGE, directory, signer, transcript  # noqa: E402
from tests.unit.test_corpus_period_settlement import Archives  # noqa: E402
from tests.unit.test_admin_eval_jobs import MODEL, REVISION, admin  # noqa: E402,F401
from tests.unit.test_jobs_cli import registry  # noqa: E402,F401
from tests.unit.test_order_agentic import SWE_SET, qwen35, swe_set  # noqa: E402,F401
from tests.unit.test_order_agentic import _order as _swe_order  # noqa: E402
from tests.unit.test_order_pinned import pins  # noqa: E402,F401
from tests.unit.test_sandbox_sessions import FakeFleet  # noqa: E402

FAMILY = next(f for f in model_registry.FAMILIES if f.id == "qwen4-35b-a3b")
JOB = "order-eval-swe1"
EOS, CALL = 151645, 777
TOKEN = "exec-token"
KEY = "5Validator"
RATE = {"usd_per_alpha": 1.0, "miner_alpha_per_period": 100.0}
OFFERS = {"5MinerA": 0.20, "5MinerB": 0.30}
A, B = OFFERS
RAND = "5e" * 32
GOOD = {"positions": 100, "stochastic": 50, "exact": 100, "max_miss": 0.0, "last_miss": 0.0}
FORGED = {"positions": 100, "stochastic": 50, "exact": 50, "max_miss": 0.5, "last_miss": 0.0}   # charged
CALLS = 2                               # turns 0 and 1 call a tool, turn 2 answers: three turns an episode
SHAPE = RoutingShape(layers=FAMILY.shape.num_layers, top_k=FAMILY.moe_audit.top_k, experts=FAMILY.shape.experts)


class Clock:
    def __init__(self):
        self.t = time.time()

    def __call__(self):
        return self.t


class Renderer:
    """The job's turn renderer: a 3-token prompt per task, a tool call wherever ``CALL`` is generated, each
    observation bridged as two tokens."""

    stop_ids = frozenset({EOS})

    def initial_ids(self, prompt):
        return [10, 11, 20 + int(prompt.rstrip(".").split()[-1])]

    def next_prompt(self, prompt_ids, completion_ids, observations):
        return [*prompt_ids, *completion_ids, 40, 41]

    def tool_calls(self, completion_ids, prompt_ids):
        return [("bash", json.dumps({"command": "ls"}))] if CALL in completion_ids else []


class Box:
    """The sandbox gateway: an episode per session token, record 0 and every call signed by the machine key, the
    final graded (reward 1) with the episode's diff as its state."""

    def __init__(self, validator, machine, tools):
        self.validator, self.machine, self.tools = validator, machine, tuple(tools)
        self.opened: list[str] = []

    def client(self, url):
        box = self

        class Client:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return None

            async def open(self, token):
                claims = attest.SessionClaims.from_dict(token["claims"])
                box.opened.append(claims.session_id)
                return Episode(box, claims)

        return Client()


class Episode:
    STATE = b"diff --git a/x b/x\n"

    def __init__(self, box, claims):
        self.box, self.claims, self.id = box, claims, claims.session_id
        self.calls: list[dict] = []
        self.record0 = self._signed()["records"][0]

    def _signed(self):
        return transcript(self.box.validator, self.box.machine, self.claims, calls=self.calls, state=self.STATE,
                          tools=self.box.tools)

    async def call(self, turn, k, tool, arguments):
        self.calls.append({"turn": turn, "k": k, "tool": tool, "arguments": arguments, "output": "file.py\n"})
        return SimpleNamespace(record=self._signed()["records"][-2], final=None)

    async def finish(self, **kw):
        return SimpleNamespace(record=self._signed()["records"][-1], state=self.STATE)

    async def transcript(self, **kw):
        return {"transcript": self._signed()}


class Resolver:
    """The env's task resolver: every row places the fixture image."""

    def __init__(self, split):
        self.split = split

    async def resolve(self, index):
        from reliquary.sandbox.tasks import ResolvedTask

        return ResolvedTask(IMAGE, {}, None, None, None)


class Fleet(FakeFleet):
    """One machine; the orchestrator's directory loop has nothing to read."""

    async def refresh_if_due(self):
        return None

    async def run(self):
        await asyncio.Event().wait()


def _routing(rows):
    return canonical_routing(np.tile(np.arange(SHAPE.top_k), (rows, SHAPE.layers, 1)), SHAPE, rows)


def _miner(hk, **kw):
    return {"miner_hotkey": hk, "at": int(time.time()), "signature": "00"} | kw


class Miners:
    """Two miners over the market's HTTP routes: lease turn jobs, generate (a tool call on turns 0 and 1, an answer
    on turn 2, the first token naming the miner, the second the sample slot), commit and reveal routing."""

    def __init__(self, http):
        self.http = http
        self.routings: dict[tuple[str, int], bytes] = {}

    async def ask(self):
        for hk, usd in OFFERS.items():
            got = await self.http.post("/rl/tinker/ask", json=_miner(hk, micro_usd_per_munits=int(usd * 1e6)))
            assert got.json()["accepted"], got.text

    async def lease(self, hk, max_jobs=4):
        got = await self.http.post("/rl/tinker/lease", json=_miner(hk, max_jobs=max_jobs, free_tokens=1_000_000))
        return got.json()["jobs"]

    async def submit(self, hk, job):
        turn = int(job["turn"])
        slot = int(job.get("rollout_start", 0))
        tokens = [100 + list(OFFERS).index(hk), 70 + slot, CALL if turn < CALLS else 60 + turn, EOS]
        canonical = _routing(len(job["prompt_tokens"]) + len(tokens) - 1)
        self.routings[(job["job_id"], 0)] = canonical
        seq = {"tokens": tokens, "logprobs": [-0.1] * len(tokens), "stop_reason": "stop",
               "routing_sha256": routing_sha256(canonical)}
        done = await self.http.post("/rl/tinker/submit", json=_miner(hk, job_id=job["job_id"], sequences=[seq]))
        assert done.status_code == 200, done.text

    async def work(self, hk, max_jobs=4):
        jobs = await self.lease(hk, max_jobs)
        for job in jobs:
            await self.submit(hk, job)
        return jobs

    async def reveal(self):
        for hk in OFFERS:
            asked = (await self.http.post("/rl/tinker/routing-requests", json=_miner(hk))).json()["requests"]
            for req in asked:
                text = encode_routing(self.routings[(req["job_id"], req["index"])])
                got = await self.http.post("/rl/tinker/routing", json=_miner(hk, routing=text, **req))
                assert got.json() == {"ok": True}, got.text


@pytest.fixture
def bucket_admin(monkeypatch):
    """The admin app reads the job's records from the bucket the market writes (taken before ``admin``)."""
    import tests.unit.test_admin_eval_jobs as base_tests
    from reliquary.infrastructure.corpus_record_store import BucketRecordStore

    real = base_tests.create_admin_app
    monkeypatch.setattr(base_tests, "create_admin_app", lambda **kw: real(**{**kw, "records": BucketRecordStore()}))


@pytest.fixture
def world(monkeypatch, tmp_path, bucket_admin, admin, swe_set, qwen35):  # noqa: F811
    """The agentic eval order on a Qwen4-family base market, the base's market wired by ``__main__``."""
    from reliquary.base_market.__main__ import base_tasks, make_market_order, market_audit, orchestrator_sessions_on
    from reliquary.environment import agentic_swe, bridged_swe
    from reliquary.infrastructure import task_registry_store
    from reliquary.infrastructure.corpus_job_store import BucketJobStore
    from reliquary.sandbox.sessions import SandboxPolicy
    from reliquary.validator import sandbox_wiring
    from reliquary_sandbox import episode_client

    real = model_registry.family_for_repo
    monkeypatch.setattr(model_registry, "family_for_repo", lambda repo: FAMILY if repo == MODEL else real(repo))
    monkeypatch.setenv("RELIQUARY_BASE_MARKETS", MODEL)
    monkeypatch.setenv("RELIQUARY_AUDIT_EXECUTOR_TOKEN", TOKEN)
    monkeypatch.setattr(record_store, "get_s3_client", lambda **kw: admin.bucket)
    created = admin("POST", "/admin/v1/jobs", _swe_order(prompt_count=2, samples_per_prompt=2))
    assert created.status_code == 201, created.text

    clock = Clock()
    validator, machine = signer(tmp_path, "v", "v1"), signer(tmp_path, "m", "k1")
    spec, _ = asyncio.run(job_store.read_job(JOB))
    box = Box(validator, machine, spec.episode.sandbox.tools)
    monkeypatch.setattr(episode_client, "EpisodeClient", box.client)
    monkeypatch.setattr(agentic_swe, "job_turn_renderer", lambda job, directory: Renderer())
    from reliquary.agentic import renderers

    monkeypatch.setattr(renderers, "turn_renderer_refusal", lambda model, pin: None)   # the fake is the base's
    monkeypatch.setattr(bridged_swe, "prompt_of", lambda split, index: f"Fix the failing test of task {index}.")
    view = sandbox_wiring.signed_job_view        # the env's task resolver (its package is not installed here)
    monkeypatch.setattr(sandbox_wiring, "signed_job_view", lambda job: view(job, resolver_factory=Resolver))

    jobs, holder, archives = BucketJobStore(), {}, Archives()      # the settled periods' archives (R2)

    async def read_tasks():
        entries, _ = await task_registry_store.read_registry(strict=False)
        return base_tasks(entries, MODEL, REVISION)

    async def checkpoint_dir(spec):
        return str(tmp_path / "checkpoint")

    def make_order(task) -> OrderRuntime:
        return make_market_order(task, market=holder["market"], jobs=jobs, decoder=None,
                                 archives=lambda t: archives, checkpoint_dir=checkpoint_dir)

    adapters = AdapterRegistry(MemoryBlobs(), clock=clock)
    market = BaseMarket(MODEL, REVISION, state_dir=tmp_path / "market", read_tasks=read_tasks,
                        make_order=make_order, factors=FAMILY.market_factors, vocab_size=152_000, ceiling_usd=0.50,
                        pay_mode="on", trust=TrustRamp(start_units=1e9), clock=clock, **RATE)
    holder["market"] = market
    market.sessions = orchestrator_sessions_on(
        SandboxPolicy.orchestrator({}), hotkey=KEY, signer=validator,
        verifier=attest.Ed25519TokenVerifier({"v1": validator.public_key_b64}), store=MemorySessionStore(),
        fleet=Fleet(directory(machine)), clock=clock)
    market_audit(market, registry=adapters, randomness=lambda received_at: RAND)
    return SimpleNamespace(market=market, clock=clock, box=box, admin=admin)


class Model(torch.nn.Module):
    def forward(self, input_ids=None):
        return input_ids


def _executor(market_http):
    from reliquary.validator.corpus_audit_executor import BASE_MARKET_AUDIT_PREFIX, AuditExecutor

    ex = AuditExecutor(http=market_http, executor_id="exec1", token=TOKEN, model_id=MODEL, model_revision=REVISION,
                       prefix=BASE_MARKET_AUDIT_PREFIX, base_market=True)
    ex._models = {"bfloat16": Model()}
    return ex


class Scores:
    """The executor's scores: every span follows its draw, except turn 1 of the first episode served by miner A
    alone, which is forged (a charged miss) each time it is scored."""

    def __init__(self):
        self.target: tuple | None = None          # that episode's tokens to the end of turn 1
        self.forged = 0

    def __call__(self, lease):
        out = []
        for item in lease.items:
            spans = [tuple(s) for s in item.spans]
            if self.target is None and len(spans) == CALLS + 1 and all(item.tokens[a] == 100 for a, _ in spans):
                self.target = tuple(item.tokens[:spans[1][1]])
            draws = []
            for a, b in spans:
                forged = self.target is not None and b == len(self.target) and tuple(item.tokens[:b]) == self.target
                self.forged += forged
                draws.append(FORGED if forged else GOOD)
            out.append({"status": "ok", "chunks": [], "span_draws": draws,
                        "span_routing": [{"cells_over": 0, "cells": 400} for _ in spans]})
        return out


async def _until(check, what, timeout=10.0):
    end = time.monotonic() + timeout
    while not check():
        if time.monotonic() > end:
            raise AssertionError(f"not reached: {what}")
        await asyncio.sleep(0.005)


def _queued(market, turn):
    return [j for j in market.board._jobs.values() if j.turn == turn and j.leased_by is None]


def test_agentic_episodes_on_a_base_market_end_to_end(world):
    from reliquary.base_market.work import input_to_compute, job_units
    from reliquary.environment.agentic_swe import job_signed_source
    from reliquary.infrastructure.corpus_record_store import BucketRecordStore
    from reliquary.sandbox.sessions import SUBMITTED
    from reliquary.validator.corpus_job_status import stored_job_counts
    from reliquary.validator.corpus_periods import PERIOD_SECONDS
    from reliquary.corpus.delivery import episode_rows
    from reliquary.eval.grading import EpisodeJobRows
    from reliquary.infrastructure.corpus_record_store import without_turn_pay

    market, clock = world.market, world.clock
    records = BucketRecordStore()
    app = build_base_app(market, validator_hotkey="5V", verify=False)
    scores = Scores()

    async def go():
        http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://market")
        executor = _executor(http)
        executor._score = scores
        miners = Miners(http)
        loops = await market.sessions.start()            # as the process's lifespan does
        await market.refresh()
        src = market.orders[JOB].source
        await records.write_miners(trust_doc_id(f"{MODEL}@{REVISION}"), {hk: {"audited_passed": 20} for hk in OFFERS},
                                   None)
        await miners.ask()
        market.tick()

        # 1. Four episodes (2 tasks x 2) start, each on its own session; miner A serves every turn 0.
        await market.upkeep_once()
        await _until(lambda: len(_queued(market, 0)) == 4, "four turn-0 jobs")
        assert {j.job_class for j in _queued(market, 0)} == {"elastic"} and market.sessions.live() == 4
        assert len(await miners.work(A)) == 4

        # 2. Turn 1 waits for A (affinity): B gets nothing. A takes the four, answers three and goes silent on one.
        await _until(lambda: len(_queued(market, 1)) == 4, "four turn-1 jobs")
        assert {(j.job_class, j.prev_miner) for j in _queued(market, 1)} == {("pressed", A)}
        assert await miners.lease(B) == []
        held = await miners.lease(A)
        assert len(held) == 4
        silent, silent_at = held.pop(), clock.t
        for job in held:
            await miners.submit(A, job)
        await _until(lambda: len(_queued(market, 2)) == 3, "three turn-2 jobs")
        for left in (3, 2, 1):                           # one after the other: each episode received at its time
            assert len(await miners.work(A, max_jobs=1)) == 1
            await _until(lambda: src.live() == left, "an episode played")
            clock.t += 1

        # A stays silent: past the silence rule its lease ends and B (admitted once A covers nothing) takes the
        # turn; the next turn of that episode then waits for B.
        moved = []
        for _ in range(20):                              # the market's loop runs on, B keeps polling
            clock.t += 5
            market.tick()
            await market.upkeep_once()
            moved = await miners.lease(B)
            if moved:
                break
        assert clock.t - silent_at > 60, "B is admitted to A's turn only once A is silent"
        [moved] = moved
        board_job = market.board.job(moved["job_id"])
        assert moved["job_id"] == silent["job_id"] and board_job.prev_miner == A
        assert board_job.refused_by == {A}, "the lapsed lease's miner is refused the job"
        await miners.submit(B, moved)
        await _until(lambda: len(_queued(market, 2)) == 1, "the moved episode's turn 2")
        assert [j.prev_miner for j in _queued(market, 2)] == [B]
        assert await miners.lease(A) == []
        assert len(await miners.work(B)) == 1
        await _until(lambda: src.live() == 0, "every episode played")
        await market.upkeep_once()                       # records written

        async def audit_round():
            await market.upkeep_once()                   # decisions; a reveal asked per turn
            await miners.reveal()
            await market.upkeep_once()                   # revealed: queued for the executor
            while await executor.step():
                pass
            await market.upkeep_once()                   # verdicts, ledgers and pay documents written

        # 3. The audit: one turn of the first A-only episode received is forged; that episode re-runs with A
        # refused, B serves it. A's episodes received after it stay paid.
        await audit_round()
        assert scores.forged == 1, "judged once, on its own miner's reveal"
        await _until(lambda: len(_queued(market, 0)) == 1, "the re-run's turn 0")
        [redo] = _queued(market, 0)
        assert redo.refused_by == {A}
        assert await miners.lease(A) == []
        for turn in range(CALLS + 1):
            await _until(lambda: len(_queued(market, turn)) == 1, f"the re-run's turn {turn}")
            assert len(await miners.work(B)) == 1
        await _until(lambda: src.live() == 0, "the re-run played")
        await market.upkeep_once()
        await audit_round()
        assert scores.forged == 1 and not market.audit._items and src.complete

        delivered = dict(market.ledger.db.execute("SELECT job_id, units FROM deliveries").fetchall())

        # 4. The periods close and settle: the eval drains.
        for _ in range(4):
            clock.t += PERIOD_SECONDS
            await market.upkeep_once()
            await market.settle_once()

        await src.grader.drain()                         # the market's grader: every record graded
        for task in loops:
            task.cancel()
        await src.stop()
        await http.aclose()
        return src, delivered

    trust, reset = market.admission.trust, []
    reset_ramp = trust.failed
    trust.failed = lambda hk: (reset.append(hk), reset_ramp(hk))[1]
    src, delivered = asyncio.run(go())
    assert market.sessions.live() == 0 and len(world.box.opened) == 5
    assert {r.state for r in market.sessions.issuer.book.of_hotkey(KEY)} == {SUBMITTED}

    async def read():
        counts = await stored_job_counts(records, JOB, with_final=True)
        subs = {sid: await records.read_submission(JOB, sid) for sid in await records.list_submission_ids(JOB)}
        verdicts = {sid: await records.read_verdict(JOB, sid) for sid in await records.list_verdict_ids(JOB)}
        return counts, subs, verdicts, (await records.read_miners(JOB))[0]

    counts, subs, verdicts, miner_docs = asyncio.run(read())

    # The eval is final: five episodes (one failed, re-run), every verdict settled.
    assert counts["final"] is True and counts["drained"] is True and counts["submissions"] == 5, counts
    turns_of = {sid: r["completions"][0]["turns"] for sid, r in subs.items()}
    served = sorted(tuple(t["market"]["miner"] for t in turns) for turns in turns_of.values())
    assert served == [(A, A, A)] * 3 + [(A, B, B), (B, B, B)]
    assert all(r["hotkey"] == KEY for r in subs.values())

    # The market's own grader graded every record from its signed transcript.
    eval_job, _ = asyncio.run(job_store.read_job(JOB))
    grades = {sid: asyncio.run(records.read_grade(JOB, sid)) for sid in subs}
    [failed] = [sid for sid in subs if not verdicts[sid]["passed"]]
    for sid, grade in grades.items():
        assert grade["status"] == "ok" and grade["graded_success"] is True, grade
        assert grade["grade"]["reward"] == 1.0 and grade["graded_by"] == ["sandbox:machine-1"]
        assert grade["grade"]["session_id"] == subs[sid]["completions"][0]["transcript"]["token"]["claims"][
            "session_id"]

    # The customer's view counts the episodes, never the turns' pay documents: the counts, the grading rows (one per
    # passing episode, nothing ungraded), the export's counts and the admin's grading.
    assert counts["verdicts"] == 5 and counts["unaudited"] == 0
    rows = asyncio.run(EpisodeJobRows.collect(eval_job, without_turn_pay(records), allow_incomplete=False))
    assert rows.samples_by_prompt == {0: 2, 1: 2} and rows.verdicts == 5 and rows.ungraded == 0
    generated = {sid: sum(t["end"] - t["start"] for t in turns) for sid, turns in turns_of.items()}
    assert sum(v["token_count"] for _, _, _, v in rows._passing) == sum(
        n for sid, n in generated.items() if sid != failed) > 0, "billed on what the turns generated"
    exported = {}

    class Unrendered(Renderer):                          # the rows need the job's real renderer: counts only here
        turn_markup_ids = frozenset()

        def span_is_canonical(self, prompt_ids, completion_ids):
            return False

        def reasoning_unclosed(self, prompt_ids, completion_ids):
            return False

    async def export():
        return [r async for r in episode_rows(job=eval_job, records=records, renderer=Unrendered(),
                                              source=job_signed_source(eval_job, use_served=False),
                                              counts=exported, quarantined=())]

    asyncio.run(export())
    assert (exported["verdicts"], exported["passing_submissions"], exported["ungraded"]) == (5, 4, 0), exported
    body = {"source": "job", "job_id": JOB, "set_ids": [SWE_SET], "problems_per_set": {SWE_SET: 2},
            "samples_per_set": {SWE_SET: 2}}
    for _ in range(200):
        graded = world.admin("POST", "/admin/v1/evaluations/order-swe-e1/grade", body)
        if graded.status_code != 202:
            break
        time.sleep(0.02)
    assert graded.status_code == 200, graded.text

    # Pay: each turn of a passed episode has its own document, its miner's, at its offer, for its units (the
    # turn's input rule: the whole context after a miner change, the new tokens otherwise); the episode's own
    # document pays nobody.
    price = {hk: usd_to_share(usd, **RATE) for hk, usd in OFFERS.items()}
    for sid, turns in turns_of.items():
        assert verdicts[sid]["token_count"] == 0 and verdicts[sid]["hotkey"] == KEY
        n = len(subs[sid]["completions"][0]["prompt_tokens"])
        prev = None
        for t in turns:
            m = t["market"]
            doc = verdicts.get(hashlib.sha256(f"{sid}|{m['job_id']}".encode()).hexdigest())
            if sid == failed:
                assert doc is None, "the struck miner's turns are not paid"
                continue
            assert doc["hotkey"] == m["miner"] and doc["lease_price"] == price[m["miner"]] and doc["episode"] == sid
            context = n + t["start"]
            units = job_units(FAMILY.market_factors, context, [t["end"] - t["start"]], input_to_compute(
                context, turn=0 if prev is None else 1, prev_miner=None if prev is None else prev["market"]["miner"],
                miner=m["miner"], prev_context_len=0 if prev is None else n + prev["end"]))
            assert delivered[m["job_id"]] == pytest.approx(units[0])
            assert doc["token_count"] == round(units[0])
            prev = t
    assert sorted(v["hotkey"] for v in verdicts.values() if v.get("episode")) == [A] * 7 + [B] * 5

    # The struck miner is the forged span's: A, once; B untouched; the failed slot ran again without A.
    v = verdicts[failed]
    assert [(t["miner"], t["passed"], t["reason"]) for t in v["turns"]] == [
        (A, False, "forfeited"), (A, False, "draw_mismatch"), (A, False, "forfeited")]
    assert v["passed"] is False and "penalty" not in v
    assert len(miner_docs[A]["confirmed_failures"]) == 1 and not miner_docs[B].get("confirmed_failures")
    p, s = subs[failed]["prompt_index"], subs[failed]["cursor"]
    assert src._slot(p, s).refused == {A} and src._slot(p, s).attempts == 2
    assert A in reset and B not in reset, "A's trust ramp was reset by its failure"
    market.close()


# ---- the same order on an image env: images ride on each turn job to a miner that reads them, and to the audit ----
PAD = 999


def _image(k):
    import base64

    return "data:image/png;base64," + base64.b64encode(f"image {k}".encode()).decode()


def _runs(ids):
    return sum(1 for k, t in enumerate(ids) if t == PAD and (k == 0 or ids[k - 1] != PAD))


class ImageRenderer(Renderer):
    """The task prompt shows an image, each observation another (one placeholder run each). Its ``images`` are its
    last render's (read by the turn job before any await, as the episode's own renderer would hold them)."""

    _images, image_pad_id = True, PAD

    def __init__(self):
        self.images = []

    def initial_ids(self, prompt):
        ids = [10, PAD, PAD, 11, 20 + int(prompt.rstrip(".").split()[-1])]
        self.images = [_image(0)]
        return ids

    def next_prompt(self, prompt_ids, completion_ids, observations):
        ids = [*prompt_ids, *completion_ids, 40, PAD, 41]
        self.images = [_image(k) for k in range(_runs(ids))]
        return ids


def test_an_image_episodes_turn_jobs_and_audit_carry_its_images(world, monkeypatch):
    from reliquary.environment import agentic_swe
    from reliquary.validator.corpus_audit_protocol import AUDIT_IMAGES

    monkeypatch.setattr(agentic_swe, "job_turn_renderer", lambda job, directory: ImageRenderer())
    market, clock = world.market, world.clock
    app = build_base_app(market, validator_hotkey="5V", verify=False)
    leased, audited = [], []

    def scores(lease):
        out = []
        for item in lease.items:
            audited.append((list(item.tokens), list(item.images or ())))
            out.append({"status": "ok", "chunks": [], "span_draws": [GOOD for _ in item.spans],
                        "span_routing": [{"cells_over": 0, "cells": 400} for _ in item.spans]})
        return out

    async def go():
        http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://market")
        text_only, executor = _executor(http), _executor(http)
        executor._score, executor._images = scores, True
        text_only._score = lambda lease: pytest.fail("an executor without the vision tower got an image item")
        miners = Miners(http)

        async def lease(hk, max_jobs=4, images=4):
            got = await http.post("/rl/tinker/lease", json=_miner(hk, max_jobs=max_jobs, free_tokens=1_000_000,
                                                                     **({"max_images": images} if images else {})))
            jobs = got.json()["jobs"]
            leased.extend(jobs)
            return jobs

        miners.lease = lease
        loops = await market.sessions.start()
        await market.refresh()
        src = market.orders[JOB].source
        await miners.ask()
        market.tick()
        await market.upkeep_once()
        await _until(lambda: len(_queued(market, 0)) == 4, "four turn-0 jobs")
        assert await lease(A, images=0) == [], "a miner whose engine reads no images gets no image job"
        for turn in range(CALLS + 1):
            await _until(lambda: len(_queued(market, turn)) == 4, f"four turn-{turn} jobs")
            assert len(await miners.work(A)) == 4
        await _until(lambda: src.live() == 0, "every episode played")
        await market.upkeep_once()
        await market.upkeep_once()
        await miners.reveal()
        await market.upkeep_once()
        assert not await text_only.step(), "no image item for an executor without AUDIT_IMAGES"
        while await executor.step():
            pass
        await market.upkeep_once()
        for task in loops:
            task.cancel()
        await src.stop()
        await http.aclose()
        return src

    src = asyncio.run(go())
    assert leased and all(len(j["images"]) == _runs(j["prompt_tokens"]) >= 1 for j in leased)
    assert {len(j["images"]) for j in leased} == {1, 2, 3}, "each turn's prompt shows one image more"
    assert audited and all(images == [_image(k) for k in range(_runs(tokens))] and images
                           for tokens, images in audited)
    assert AUDIT_IMAGES and not market.audit._items, "every episode decided"
    market.close()
