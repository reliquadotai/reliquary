"""The orchestrator source (LoRA market phase 3): an agentic order played in the base market, each turn a job."""
from __future__ import annotations

import asyncio
import shutil
import time
from types import SimpleNamespace

import httpx
import pytest

from reliquary.base_market.draw import order_nonce
from reliquary.base_market.episodes import EpisodeConfig, EpisodeSource
from reliquary.base_market.orders import CorpusJobView
from reliquary.base_market.runtime import BaseMarket, OrderRuntime
from reliquary.models.spec import MarketFactors
from reliquary.tinker_market.jobs import Adapter, SampleJob
from reliquary.tinker_market.task import TinkerTask

engine = pytest.importorskip("reliquary_harness.engine")

from reliquary.agentic.runner import EpisodeResult  # noqa: E402

try:                                    # the pinned harness and sandbox client (the admin and process paths)
    import reliquary.environment.agentic_swe  # noqa: F401
    import reliquary_sandbox.attest  # noqa: F401
    AGENTIC = True
except ImportError:
    AGENTIC = False
needs_agentic = pytest.mark.skipif(not AGENTIC, reason="the pinned harness and sandbox client are not installed")

F = MarketFactors((8192,), (1.0, 2.0), 0.1)
MODEL, REV = "Qwen/Qwen4-35B-A3B", "c93e"
DRAW = {"kind": "gumbel_max", "t": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0}
ADAPTER = Adapter("ab" * 32, "", 16)
ORDER, JOB = "o1", "order-eval-a1"
KEY = "5Orchestrator"


class Renderer:
    stop_ids = frozenset({2})

    def tool_calls(self, completion_ids, prompt_ids):
        return [("bash", "{}")] if 7 in completion_ids else []


class Sessions:
    """The orchestrator's sessions: grants up to ``max_live`` held at once."""

    def __init__(self, max_live=4, per_order=4):
        self.hotkey, self.max_live, self.per_order = KEY, max_live, per_order
        self.held, self.opened, self.closed = set(), [], []
        self.views = {}
        self.gate = None                 # awaited by open
        self.refuse = None               # every open refused with this reason (or raises it, an exception)
        self.settles = "submitted"       # what a kept close ends in (or raises, an exception)

    def free(self):
        return self.max_live - len(self.held)

    async def open(self, job_id, prompt_index, episode_id):
        if self.gate is not None:
            await self.gate.wait()
        if isinstance(self.refuse, Exception):
            raise self.refuse
        if self.refuse is not None:
            return SimpleNamespace(reason=self.refuse, retry_after=1)
        if not self.free():
            return SimpleNamespace(reason="live_cap", retry_after=1)
        sid = f"s{len(self.opened)}"
        self.opened.append((job_id, prompt_index, episode_id))
        self.held.add(sid)
        return SimpleNamespace(session_id=sid, token={"claims": {"session_id": sid}, "signature": "SECRET"},
                               gateway_url="https://gw")

    async def close(self, session_id, transcript, *, kept):
        self.held.discard(session_id)
        self.closed.append((session_id, kept))
        if kept and isinstance(self.settles, Exception):
            raise self.settles
        return self.settles if kept else "closed"


class Runner:
    """Plays ``turns`` turns: a 3-token prompt, then each turn's completion and a 2-token observation. ``gate``:
    awaited before each turn after the first."""

    def __init__(self, turns=2, gate=None, status="graded", wall=None):
        self.turns, self.gate, self.status, self.wall = turns, gate, status, wall

    def factory(self, grant, keep_renderer):
        runner = self

        class One:
            async def run(self, *, token, prompt, generate, on_trace=None):
                keep_renderer(Renderer())
                prompt_ids, played, error = [10, 11, 12], [], None
                for k in range(runner.turns):
                    if k and runner.gate is not None:
                        await runner.gate.wait()
                    try:                         # the runner's wall budget (``asyncio.timeout_at``) past turn 0
                        async with asyncio.timeout(runner.wall if k else None):
                            turn = await generate(prompt_ids, None)
                    except TimeoutError:
                        error = "stopped before the episode's wall budget ran out"
                        break
                    played.append(turn)
                    prompt_ids = [*prompt_ids, *turn.completion_ids, 40, 41]
                transcript = {"token": dict(token), "records": [{"n": 1}]}
                return EpisodeResult(grant.session_id, SimpleNamespace(id="t"), {"body": {"status": runner.status}},
                                     b"diff --git", transcript, (), error, "agent_completed", tuple(played))
        return One()


class Records:
    def __init__(self):
        self.written = {}

    async def write_submission(self, job_id, sid, record):
        self.written[sid] = record
        return True


class Audit:
    def __init__(self):
        self.items = {}

    def deliver_episode(self, order_id, sid, item):
        self.items[sid] = (order_id, item)

    def on_unrecorded_turns(self, order_id, episode_id, item):
        self.unrecorded = getattr(self, "unrecorded", []) + [(order_id, episode_id, item)]

    def holds(self, sid):
        return sid in self.items

    def save(self):
        pass

    async def sweep(self):
        pass

    def backlog(self):
        return {"units": 0.0, "oldest_s": 0.0}


def _view(prompts=1, samples=1):
    return CorpusJobView(job_id=JOB, prompts={p: () for p in range(prompts)}, samples_per_prompt=samples,
                         max_new_tokens=200, draw=DRAW, seed=9, eos_ids=(2,), kind="eval", audit_q=1.0,
                         prompt_start=0, prompt_count=prompts, deadline_at=time.time() + 3600,
                         adapter={"sha256": ADAPTER.sha256, "rank": 16})


def _task():
    return TinkerTask(task_id=ORDER, job_id=JOB, model_id=MODEL, model_revision=REV, cap=0.1, max_price=None,
                      audit_params={}, active=True, admitting=True)


def _market(tmp_path, *, sessions, runner, records, view=None, audit=None):
    holder = {}

    async def read_tasks():
        return {ORDER: _task()}

    def make_order(task):
        async def auth(token):
            return False

        async def source():
            return EpisodeSource(view or _view(), market=holder["m"], open_session=sessions,
                                 runner_factory=runner.factory, records=records, clock=time.time, max_live=8,
                                 config=EpisodeConfig(max_turns=4, max_tokens_per_turn=8, max_total_tokens=100),
                                 adapter=ADAPTER, order_id=ORDER, turn_timeout_s=30.0)
        return OrderRuntime(task=task, auth=auth, kind="order", source_factory=source)

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks, make_order=make_order, factors=F,
                   vocab_size=100, ceiling_usd=0.50, usd_per_alpha=1.0, miner_alpha_per_period=100.0,
                   family=None)
    holder["m"] = m
    m.audit, m.sessions = audit, sessions
    return m


def _source(m):
    return m.orders[ORDER].source


async def _miner(market, miner, stop_event, completion=(7, 5, 2)):
    """Serves every queued turn job until ``stop_event``."""
    while not stop_event.is_set():
        for view in market.board.lease(miner, max_jobs=4):
            market.board.submit_result(miner, view["job_id"], [
                {"tokens": list(completion), "logprobs": [-0.1] * len(completion), "stop_reason": "stop"}])
        await asyncio.sleep(0.002)


async def _until(check, timeout=5.0):
    end = time.monotonic() + timeout
    while not check():
        if time.monotonic() > end:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.005)


def test_episode_played_and_trajectory_record_written(tmp_path):
    sessions, records, audit = Sessions(), Records(), Audit()
    m = _market(tmp_path, sessions=sessions, runner=Runner(turns=2), records=records, audit=audit)

    async def go():
        await m.refresh()
        done = asyncio.Event()
        miner = asyncio.create_task(_miner(m, "5A", done))
        await m._source_upkeep()
        signals = m.signals()
        assert signals["episodes_live"] == 1 and signals["episodes_cap"] == 4
        await _until(lambda: _source(m).live() == 0)
        await m._source_upkeep()                       # flushes the record
        done.set()
        await miner

    asyncio.run(go())
    [(job_id, prompt, episode_id)] = sessions.opened
    assert (job_id, prompt) == (JOB, 0) and sessions.closed == [("s0", True)]
    [(sid, record)] = records.written.items()
    assert record["schema"] == "reliquary/corpus-submission-record/v2" and record["hotkey"] == KEY
    assert record["job_id"] == JOB and (record["prompt_index"], record["cursor"]) == (0, 0)
    [traj] = record["completions"]
    assert traj["prompt_tokens"] == [10, 11, 12]
    assert traj["tokens"] == [7, 5, 2, 40, 41, 7, 5, 2]
    assert [(t["start"], t["end"]) for t in traj["turns"]] == [(0, 3), (5, 8)]
    assert traj["stop"] == "agent_completed" and traj["final_diff"] == "diff --git"
    assert "signature" not in traj["transcript"]["token"], "the session token's signature never leaves"
    nonce = order_nonce(JOB, 0, 9)
    for k, turn in enumerate(traj["turns"]):
        assert turn["market"] == {"job_id": f"{ORDER}:ep:{episode_id}:{k}", "miner": "5A", "nonce": nonce,
                                  "draw": DRAW, "draw_offset": 3 * k, "adapter_sha256": ADAPTER.sha256}
    assert record["token_count"] == 6 and record["market"]["episode_id"] == episode_id
    # handed to the audit: absolute spans, each with its miner and board job
    order, item = audit.items[sid]
    assert order == ORDER and item["tokens"] == [10, 11, 12, 7, 5, 2, 40, 41, 7, 5, 2]
    assert [(s["start"], s["end"], s["miner"], s["draw_offset"]) for s in item["spans"]] == [
        (3, 6, "5A", 0), (8, 11, "5A", 3)]
    # each turn a delivery on the ledger, awaiting the episode's verdict
    rows = m.ledger.db.execute("SELECT job_id, miner FROM deliveries ORDER BY job_id").fetchall()
    assert rows == [(f"{ORDER}:ep:{episode_id}:0", "5A"), (f"{ORDER}:ep:{episode_id}:1", "5A")]
    src = _source(m)
    assert src.awaiting() == {sid: (0, 0, KEY)} and src.progress()["done"] == 0
    src.on_verdict(sid, True)
    assert src.complete


def test_each_written_record_goes_to_the_grader(tmp_path):
    class Grader:
        def __init__(self):
            self.enqueued, self.runs = [], 0

        async def run(self):
            self.runs += 1
            await asyncio.Event().wait()

        def enqueue(self, sid):
            self.enqueued.append(sid)

    sessions, records, grader = Sessions(), Records(), Grader()
    m = _market(tmp_path, sessions=sessions, runner=Runner(turns=1), records=records, audit=Audit())

    async def go():
        await m.refresh()
        _source(m).grader = grader
        done = asyncio.Event()
        miner = asyncio.create_task(_miner(m, "5A", done))
        await m._source_upkeep()
        await _until(lambda: _source(m).live() == 0)
        await m._source_upkeep()                       # flushes the record, hands it to the grader
        await m._source_upkeep()
        done.set()
        await miner
        await asyncio.sleep(0)
        running = _source(m)._grading
        await _source(m).stop()
        return running

    running = asyncio.run(go())
    assert grader.enqueued == list(records.written) and grader.runs == 1
    assert running.cancelled(), "stopped with the source"


def test_session_cap_holds_new_episodes(tmp_path):
    sessions, gate = Sessions(max_live=2), asyncio.Event()
    m = _market(tmp_path, sessions=sessions, runner=Runner(turns=2, gate=gate), records=Records(),
                view=_view(prompts=2, samples=2))

    async def go():
        await m.refresh()
        done = asyncio.Event()
        miner = asyncio.create_task(_miner(m, "5A", done))
        await m._source_upkeep()
        src = _source(m)
        await asyncio.sleep(0.02)
        assert src.live() == 2 and len(sessions.opened) == 2
        await asyncio.sleep(0.05)                       # turn 0 played, the episodes wait
        await m._source_upkeep()
        assert src.live() == 2 and len(sessions.opened) == 2, "no new episode while the sessions are full"
        gate.set()                                      # the episodes in progress finish
        await _until(lambda: src.live() == 0)
        await m._source_upkeep()
        await asyncio.sleep(0.02)
        assert len(sessions.opened) == 4
        await _until(lambda: src.live() == 0)
        done.set()
        await miner
        return src

    src = asyncio.run(go())
    assert len(src.awaiting()) == 4 and len({e for _, _, e in sessions.opened}) == 4
    # the per-order cap binds the same way
    sessions2 = Sessions(max_live=10, per_order=1)
    m2 = _market(tmp_path / "b", sessions=sessions2, runner=Runner(turns=1, gate=asyncio.Event()),
                 records=Records(), view=_view(prompts=3))

    async def go2():
        await m2.refresh()
        await m2._source_upkeep()
        live = _source(m2).live()
        await _source(m2).stop()
        return live

    assert asyncio.run(go2()) == 1


def test_new_episodes_wait_while_pressed_queue_is_long(tmp_path):
    sessions = Sessions()
    m = _market(tmp_path, sessions=sessions, runner=Runner(turns=1), records=Records())

    async def go():
        await m.refresh()
        # another episode's later turn waits: pressed work, and no measured fleet rate yet
        m.board.submit(SampleJob(f"{ORDER}:ep:other:1", (1, 2, 3), 1, 8, 1.0, (2,), None, "ab" * 16,
                                 episode_id="other", turn=1), order=ORDER, job_class="pressed")
        await m._source_upkeep()
        assert _source(m).live() == 0 and not sessions.opened
        m.board.cancel(f"{ORDER}:ep:other:1", order=ORDER)
        m.board._drop(f"{ORDER}:ep:other:1")
        await m._source_upkeep()
        assert _source(m).live() == 1
        await _source(m).stop()

    asyncio.run(go())


def _crash(market):
    """The process dies: the episodes stop with no hand-over, nothing cleaned up or saved after."""
    market._withdraw = lambda *a: None
    for task in list(_source(market)._tasks.values()):
        task.cancel()


def _killed(market, state_dir, to):
    """What the disk holds when the process is killed: no ``close()``, so nothing is saved on the way out."""
    shutil.copytree(state_dir, to)
    market.close()
    return to


@pytest.mark.parametrize("killed", [False, True])
def test_restart_mid_episode_pays_the_old_turn_once_and_reruns_the_slot(tmp_path, killed):
    sessions, records, audit = Sessions(), Records(), Audit()
    gate = asyncio.Event()
    state = tmp_path / "state"
    m = _market(state, sessions=sessions, runner=Runner(turns=2, gate=gate), records=records, audit=audit)

    async def first_life():
        await m.refresh()
        done = asyncio.Event()
        miner = asyncio.create_task(_miner(m, "5A", done))
        await m._source_upkeep()
        await _until(lambda: m.ledger.db.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0] == 1)
        done.set()
        await miner
        gate.set()                                      # turn 1 is queued, no miner takes it
        await _until(lambda: any(j.turn == 1 for j in m.board._jobs.values()))
        _crash(m)
        await asyncio.sleep(0.01)

    asyncio.run(first_life())
    [(_, _, old_episode)] = sessions.opened
    assert any(j.episode_id == old_episode for j in m.board._jobs.values())
    assert not getattr(audit, "unrecorded", None), "a crash hands nothing over"
    if killed:
        state = _killed(m, state, tmp_path / "killed")
    else:
        m.close()

    sessions2, audit2 = Sessions(), Audit()
    m2 = _market(state, sessions=sessions2, runner=Runner(turns=2), records=records, audit=audit2)

    async def second_life():
        await m2.refresh()                              # restored: the running slot released, its turns unsettled
        src = _source(m2)
        assert src.live() == 0 and src.progress()["done"] == 0
        await m2._source_upkeep()                       # the old episode settled (its queued turn withdrawn)
        assert not any(j.episode_id == old_episode for j in m2.board._jobs.values())
        done = asyncio.Event()
        miner = asyncio.create_task(_miner(m2, "5B", done))
        await _until(lambda: src.live() == 0)
        await m2._source_upkeep()
        done.set()
        await miner
        return src

    src = asyncio.run(second_life())
    [(_, _, new_episode)] = sessions2.opened
    assert new_episode != old_episode, "a re-run slot is a new episode"
    [record] = records.written.values()
    jobs = [t["market"]["job_id"] for t in record["completions"][0]["turns"]]
    assert jobs == [f"{ORDER}:ep:{new_episode}:0", f"{ORDER}:ep:{new_episode}:1"]
    rows = m2.ledger.db.execute("SELECT job_id, miner FROM deliveries ORDER BY at").fetchall()
    assert rows == [(f"{ORDER}:ep:{old_episode}:0", "5A"), (jobs[0], "5B"), (jobs[1], "5B")]
    # the old episode's delivered turn goes to the audit once, to be judged and paid
    [(order, episode, item)] = audit2.unrecorded
    assert (order, episode) == (ORDER, old_episode)
    assert [(s["board_job"], s["miner"], s["start"], s["end"]) for s in item["spans"]] == [
        (f"{ORDER}:ep:{old_episode}:0", "5A", 3, 6)] and item["unplaced"] == []
    assert item["tokens"] == [10, 11, 12, 7, 5, 2] and item["nonce"] == order_nonce(JOB, 0, 9)
    assert src._slot(0, 0).attempts == 1
    assert not m2.board._results and not m2.board._failed
    assert not list(m2.episode_dir(ORDER).glob("*.json")), "no episode file left"


def test_a_killed_market_plays_no_delivered_episode_again(tmp_path):
    """Three episodes delivered, their verdicts not in yet: a market killed then restarts with nothing to play."""
    sessions, records, audit = Sessions(), Records(), Audit()
    m = _market(tmp_path / "state", sessions=sessions, runner=Runner(turns=1), records=records, audit=audit,
                view=_view(prompts=3))

    async def first_life():
        await m.refresh()
        done = asyncio.Event()
        miner = asyncio.create_task(_miner(m, "5A", done))
        await m._source_upkeep()
        await _until(lambda: len(audit.items) == 3 and _source(m).live() == 0)
        await m._source_upkeep()                        # their records written
        done.set()
        await miner

    asyncio.run(first_life())
    assert len(records.written) == 3
    state = _killed(m, tmp_path / "state", tmp_path / "killed")

    sessions2, audit2 = Sessions(), Audit()
    m2 = _market(state, sessions=sessions2, runner=Runner(turns=1), records=records, audit=audit2,
                 view=_view(prompts=3))

    async def second_life():
        await m2.refresh()
        await m2._source_upkeep()

    asyncio.run(second_life())
    src = _source(m2)
    assert not sessions2.opened, "no slot is played again"
    assert set(src.awaiting()) == set(records.written), "their verdicts are still awaited"
    m2.close()


def test_an_episode_order_is_not_quiet_while_an_episode_runs_or_settles(tmp_path):
    """A retired order ends at ``quiet``: not before the turns its episodes hold are handed to the audit."""
    sessions, records, audit = Sessions(), Records(), Audit()
    gate = asyncio.Event()
    m = _market(tmp_path, sessions=sessions, runner=Runner(turns=2, gate=gate), records=records, audit=audit)

    async def go():
        await m.refresh()
        src = _source(m)
        assert src.quiet()
        done = asyncio.Event()
        miner = asyncio.create_task(_miner(m, "5A", done))
        await m._source_upkeep()
        await _until(lambda: m.ledger.db.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0] == 1)
        done.set()
        await miner
        assert src.live() == 1 and not src.quiet()
        gate.set()
        await _until(lambda: any(j.turn == 1 for j in m.board._jobs.values()))
        [view] = m.board.lease("5A", max_jobs=1)
        await src.stop()                                # its leased turn is awaited before the hand-over
        assert src.live() == 0 and not src.quiet()
        m.board.submit_result("5A", view["job_id"], [{"tokens": [8, 2], "logprobs": [-0.1, -0.1],
                                                      "stop_reason": "stop"}])
        src.settle()
        assert src.quiet() and len(audit.unrecorded) == 1

    asyncio.run(go())


def test_a_stop_keeps_a_leased_turn_and_pays_it_after_the_restart(tmp_path):
    sessions, records, audit = Sessions(), Records(), Audit()
    gate = asyncio.Event()
    m = _market(tmp_path, sessions=sessions, runner=Runner(turns=2, gate=gate), records=records, audit=audit)

    async def first_life():
        await m.refresh()
        done = asyncio.Event()
        miner = asyncio.create_task(_miner(m, "5A", done))
        await m._source_upkeep()
        await _until(lambda: m.ledger.db.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0] == 1)
        done.set()
        await miner
        gate.set()
        await _until(lambda: any(j.turn == 1 for j in m.board._jobs.values()))
        [view] = m.board.lease("5A", max_jobs=1)         # 5A generates turn 1 through the shutdown
        await _source(m).stop()
        return view

    view = asyncio.run(first_life())
    [(_, _, old_episode)] = sessions.opened
    assert not getattr(audit, "unrecorded", None), "the leased turn is awaited before the hand-over"
    assert _source(m)._slot(0, 0).attempts == 0 and _source(m)._slot(0, 0).status == "todo"
    m.close()

    sessions2, audit2 = Sessions(max_live=0), Audit()
    m2 = _market(tmp_path, sessions=sessions2, runner=Runner(turns=2), records=records, audit=audit2)

    async def second_life():
        await m2.refresh()
        await m2._source_upkeep()
        assert not getattr(audit2, "unrecorded", None)
        m2.board.submit_result("5A", view["job_id"], [{"tokens": [8, 2], "logprobs": [-0.1, -0.1],
                                                       "stop_reason": "stop"}])
        await m2._source_upkeep()

    asyncio.run(second_life())
    [(order, episode, item)] = audit2.unrecorded
    assert episode == old_episode
    assert [(s["board_job"], s["miner"], s["start"], s["end"], s["draw_offset"]) for s in item["spans"]] == [
        (f"{ORDER}:ep:{old_episode}:0", "5A", 3, 6, 0), (f"{ORDER}:ep:{old_episode}:1", "5A", 8, 10, 3)]
    assert item["tokens"] == [10, 11, 12, 7, 5, 2, 40, 41, 8, 2]
    assert not m2.board._jobs and not m2.board._results
    assert not list(m2.episode_dir(ORDER).glob("*.json"))


def test_a_turn_leased_when_the_wall_budget_cuts_the_episode_is_kept_and_paid(tmp_path):
    sessions, records, audit = Sessions(), Records(), Audit()
    m = _market(tmp_path, sessions=sessions, runner=Runner(turns=2, wall=0.05), records=records, audit=audit)

    async def go():
        await m.refresh()
        src = _source(m)
        await m._source_upkeep()
        await _until(lambda: any(j.turn == 0 for j in m.board._jobs.values()))
        [v0] = m.board.lease("5A", max_jobs=1)
        m.board.submit_result("5A", v0["job_id"], [{"tokens": [7, 5, 2], "logprobs": [-0.1] * 3,
                                                    "stop_reason": "stop"}])
        await _until(lambda: any(j.turn == 1 for j in m.board._jobs.values()))
        [v1] = m.board.lease("5A", max_jobs=1)
        await _until(lambda: src.live() == 0 and sessions.closed)      # the wall budget ran out
        held = m.board.job(v1["job_id"])
        assert held is not None and held.leased_by == "5A", "a leased turn is never withdrawn"
        assert not getattr(audit, "unrecorded", None)
        m.board.submit_result("5A", v1["job_id"], [{"tokens": [8, 2], "logprobs": [-0.1, -0.1],
                                                    "stop_reason": "stop"}])
        src._hold_until = float("inf")
        await m._source_upkeep()
        return v1

    v1 = asyncio.run(go())
    assert not records.written
    [(_, episode, item)] = audit.unrecorded
    assert [(s["board_job"], s["miner"]) for s in item["spans"]] == [
        (f"{ORDER}:ep:{episode}:0", "5A"), (v1["job_id"], "5A")]
    rows = m.ledger.db.execute("SELECT job_id, miner FROM deliveries ORDER BY at").fetchall()
    assert rows[-1] == (v1["job_id"], "5A"), "its delivery recorded, paid through the audit's verdict"


def test_a_restore_removes_episode_files_it_does_not_name(tmp_path):
    m = _market(tmp_path, sessions=Sessions(max_live=0), runner=Runner(), records=Records())
    asyncio.run(m.refresh())
    src = _source(m)
    folder = m.episode_dir(ORDER)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "stale.json").write_text('{"prompt": 0, "slot": 0}')
    (folder / "kept.json").write_text('{"prompt": 0, "slot": 0, "turns": [], "sequence": [], "pending": null}')
    doc = {**src.snapshot(), "running": {"kept": [0, 0]}}
    src.restore(doc)
    assert sorted(p.name for p in folder.iterdir()) == ["kept.json"]
    assert "kept" in src.running()


def test_a_slot_restored_twice_in_a_row_counts_its_attempt(tmp_path):
    m = _market(tmp_path, sessions=Sessions(), runner=Runner(), records=Records())
    asyncio.run(m.refresh())
    src = _source(m)

    def crash_with_slot_running():
        slot = src._slot(0, 0)
        slot.status, slot.attempts = "issued", slot.attempts + 1
        src._running["e%d" % slot.attempts] = (0, 0)
        doc = src.snapshot()
        src._running.clear()
        src.restore(doc)
        return src._slot(0, 0)

    first = crash_with_slot_running()
    assert (first.attempts, first.status) == (0, "todo"), "one restore: released uncounted"
    second = crash_with_slot_running()
    assert (second.attempts, second.status) == (1, "todo"), "the slot crashed the process again: counted"


def test_a_leased_turn_outlives_the_queue_timeout(tmp_path):
    m = _market(tmp_path, sessions=Sessions(), runner=Runner(), records=Records())

    async def go():
        await m.refresh()
        job = SampleJob(f"{ORDER}:ep:e1:0", (1, 2, 3), 1, 8, 1.0, (2,), None, "ab" * 16, episode_id="e1", turn=0)
        wait = asyncio.create_task(m.submit_and_wait(ORDER, job, 0.05))
        await asyncio.sleep(0.01)
        [view] = m.board.lease("5A", max_jobs=1)
        await asyncio.sleep(0.15)                       # past the timeout: the leased job is still awaited
        assert not wait.done()
        m.board.submit_result("5A", view["job_id"], [{"tokens": [4, 2], "logprobs": [-0.1, -0.1],
                                                      "stop_reason": "stop"}])
        out = await wait
        # a queued one times out and leaves the board
        queued = SampleJob(f"{ORDER}:ep:e1:1", (1, 2, 3), 1, 8, 1.0, (2,), None, "ab" * 16, episode_id="e1",
                           turn=1)
        late = await m.submit_and_wait(ORDER, queued, 0.05)
        return out, late

    out, late = asyncio.run(go())
    assert out.miner == "5A" and late == "timeout" and not m.board._jobs


def test_turn_jobs_are_not_counted_or_spent_as_order_jobs(tmp_path):
    from reliquary.base_market.orders import UNSERVED_SPEND_S

    m = _market(tmp_path, sessions=Sessions(), runner=Runner(), records=Records())
    asyncio.run(m.refresh())
    job = SampleJob(f"{ORDER}:ep:e1:0", (1, 2, 3), 1, 8, 1.0, (2,), None, "ab" * 16, episode_id="e1", turn=0,
                    refused_by={"5A"})
    m.board.submit(job, order=ORDER, job_class="elastic")
    m.board._jobs[job.job_id].created -= UNSERVED_SPEND_S + 1
    m._started -= UNSERVED_SPEND_S
    m._spend_unserved(ORDER)
    assert job.job_id in m.board._jobs and job.job_id not in m.board._failed


# -- the admin: an agentic eval order on a base market ------------------------------------------------------------

from tests.unit.test_admin_eval_jobs import admin  # noqa: E402,F401
from tests.unit.test_jobs_cli import registry  # noqa: E402,F401
from tests.unit.test_order_agentic import _order as _swe_order, qwen35, swe_set  # noqa: E402,F401
from tests.unit.test_order_pinned import pins  # noqa: E402,F401


def test_an_episode_over_the_audit_cap_is_refused():
    from reliquary.base_market import intake

    assert intake.episode_token_cap({}) == 65536
    assert intake.episode_cap_refusal({"max_total_tokens": 65536}, {}) is None
    refusal = intake.episode_cap_refusal({"max_total_tokens": 131072}, {})
    assert refusal.startswith("episode_too_long") and "65536" in refusal
    assert intake.episode_cap_refusal({"max_total_tokens": 4096}, {intake.EPISODE_MAX_TOKENS_ENV: "2048"})


@needs_agentic
def test_admin_refuses_an_agentic_market_order_past_the_audit_cap(admin, swe_set, qwen35, monkeypatch):  # noqa: F811
    from reliquary.models import registry as model_registry
    from tests.unit.test_admin_eval_jobs import MODEL

    family = next(f for f in model_registry.FAMILIES if f.id == "qwen4-35b-a3b")
    real = model_registry.family_for_repo
    monkeypatch.setattr(model_registry, "family_for_repo", lambda repo: family if repo == MODEL else real(repo))
    monkeypatch.setenv("RELIQUARY_BASE_MARKETS", MODEL)
    monkeypatch.setenv("RELIQUARY_AUDIT_EPISODE_MAX_TOKENS", "1024")
    created = admin("POST", "/admin/v1/jobs", _swe_order())
    assert created.status_code == 422 and "episode_too_long" in created.text


@needs_agentic
def test_admin_agentic_order_on_base_market(admin, swe_set, qwen35, monkeypatch):  # noqa: F811
    from reliquary.base_market import intake
    from reliquary.base_market.episodes import episode_job_view
    from reliquary.corpus.job import is_signed_sandbox
    from reliquary.eval import qualification as qual
    from reliquary.infrastructure import corpus_job_store as job_store
    from reliquary.models import registry as model_registry
    from reliquary.validator.eval_control import order_job_refusal
    from tests.unit.test_admin_eval_jobs import MODEL

    family = next(f for f in model_registry.FAMILIES if f.id == "qwen4-35b-a3b")
    real = model_registry.family_for_repo
    monkeypatch.setattr(model_registry, "family_for_repo", lambda repo: family if repo == MODEL else real(repo))
    monkeypatch.setenv("RELIQUARY_BASE_MARKETS", MODEL)
    created = admin("POST", "/admin/v1/jobs", _swe_order())
    assert created.status_code == 201, created.text
    job, _ = asyncio.run(job_store.read_job("order-eval-swe1"))
    assert is_signed_sandbox(job)
    assert set(job.market) == {"adapter", "deadline_at"} and job.market["adapter"] is None, "no prompt ids artifact"
    assert abs(job.market["deadline_at"] - time.time() - intake.DEFAULT_DEADLINE_S) < 60
    record = asyncio.run(qual.EvalJobStore().read("order-eval-swe1"))
    assert record["base_market"] is True and record["deadline_at"] == job.market["deadline_at"]
    entry = admin.registry["entries"]["order-eval-swe1"]
    assert entry.params["base_market"] is True
    assert "base market" in order_job_refusal(entry, job)          # the order control leaves it to the market
    view, config = episode_job_view(job, audit_q=1.0)
    assert sorted(view.prompts) == [0, 1, 2] and view.samples_per_prompt == 2 and view.kind == "eval"
    assert (config.max_tokens_per_turn, config.max_turns) == (1024, job.episode.max_turns)


@needs_agentic
def test_the_process_gives_an_agentic_market_order_an_episode_source(tmp_path, monkeypatch):
    from reliquary.base_market import __main__ as main
    from reliquary.base_market import episodes
    from reliquary.environment import agentic_swe
    from reliquary.validator import sandbox_wiring

    spec = SimpleNamespace(job_id=JOB, market={"adapter": {"sha256": ADAPTER.sha256, "rank": 16}, "deadline_at": 2e9},
                           episode=SimpleNamespace(max_turns=4))
    config = EpisodeConfig(max_turns=4, max_tokens_per_turn=8, max_total_tokens=100)
    monkeypatch.setattr(episodes, "episode_job_view", lambda s, audit_q: (_view(), config))
    monkeypatch.setattr(agentic_swe, "job_turn_renderer", lambda s, d: Renderer())
    monkeypatch.setattr(agentic_swe, "job_signed_source", lambda s, use_served: SimpleNamespace(prompt=str))
    monkeypatch.setattr(sandbox_wiring, "signed_job_view", lambda s: "view")

    class Jobs:
        async def read_job(self, job_id):
            return spec, None

    async def checkpoint_dir(s):
        return str(tmp_path)

    m = _market(tmp_path, sessions=None, runner=Runner(), records=Records())
    runtime = main.make_market_order(_task(), market=m, jobs=Jobs(), decoder=None, records=Records(),
                                     registry=SimpleNamespace(signed_url=lambda sha, ttl: f"https://r/{sha}"),
                                     archives=lambda t: None, checkpoint_dir=checkpoint_dir)
    with pytest.raises(ValueError, match="sandbox key"):
        asyncio.run(runtime.source_factory())
    m.sessions = Sessions(max_live=5)
    # The renderer follows the base's family: Qwen4 plays native@1 only, a job under a bash harness is refused.
    with pytest.raises(ValueError, match="not the harness's qwen38 template"):
        asyncio.run(runtime.source_factory())
    from reliquary.agentic import renderers

    monkeypatch.setattr(renderers, "turn_renderer_refusal", lambda model, pin: None)
    m.sessions = Sessions(max_live=5)
    source = asyncio.run(runtime.source_factory())
    assert isinstance(source, EpisodeSource) and source.max_live == 5 and source.prompt_of(3) == "3"
    assert m.sessions.views == {JOB: "view"} and source.adapter == ADAPTER
    from reliquary.validator.signed_grading import SignedEpisodeGrader

    assert isinstance(source.grader, SignedEpisodeGrader), "the market grades its own episodes"
    assert source._adapter().url == f"https://r/{ADAPTER.sha256}"


def test_the_base_context_comes_from_the_env_then_the_family():
    from reliquary.base_market.__main__ import base_context

    family = SimpleNamespace(rl_fit=(SimpleNamespace(max_context=32768), SimpleNamespace(max_context=65536)))
    assert base_context(family, {}) == 65536
    assert base_context(family, {"RELIQUARY_BASE_MARKET_MAX_CONTEXT": "40000"}) == 40000
    assert base_context(None, {}) is None


def test_only_a_signed_sandbox_episode_goes_to_the_base_market():
    from reliquary.admin.service import market_plays_episode
    from tests.unit.test_order_agentic import _swe_episode

    assert market_plays_episode(None) and market_plays_episode(_swe_episode())
    suite = {"env": {"package": "reliquary-suite", "name": "x", "version": "v", "split": "benchmark"},
             "harness": "suite", "renderer": "reliquary-chatml-tools-v1", "max_turns": 4,
             "max_tokens_per_turn": 64, "max_total_tokens": 512}
    assert not market_plays_episode(suite)
    assert not market_plays_episode({**_swe_episode(), "execution": "replay"})


@needs_agentic
def test_a_replayed_episode_order_on_a_market_base_stays_on_the_existing_path(admin, swe_set, qwen35,  # noqa: F811
                                                                              monkeypatch):
    from reliquary.admin import service
    from reliquary.eval import qualification as qual
    from reliquary.infrastructure import corpus_job_store as job_store
    from reliquary.models import registry as model_registry
    from reliquary.validator.eval_control import order_job_refusal
    from tests.unit.test_admin_eval_jobs import MODEL

    family = next(f for f in model_registry.FAMILIES if f.id == "qwen4-35b-a3b")
    real = model_registry.family_for_repo
    monkeypatch.setattr(model_registry, "family_for_repo", lambda repo: family if repo == MODEL else real(repo))
    monkeypatch.setenv("RELIQUARY_BASE_MARKETS", MODEL)
    monkeypatch.setattr(service, "market_plays_episode", lambda episode: False)   # as a suite episode reads
    created = admin("POST", "/admin/v1/jobs", _swe_order())
    assert created.status_code == 201, created.text
    job, _ = asyncio.run(job_store.read_job("order-eval-swe1"))
    assert job.market is None
    record = asyncio.run(qual.EvalJobStore().read("order-eval-swe1"))
    assert "base_market" not in record
    entry = admin.registry["entries"]["order-eval-swe1"]
    assert "base_market" not in entry.params and order_job_refusal(entry, job) is None



@pytest.mark.parametrize("settles", ["closed", RuntimeError("store down")])
def test_an_episode_whose_session_is_not_submitted_is_not_delivered(tmp_path, settles):
    sessions, records, audit = Sessions(), Records(), Audit()
    sessions.settles = settles
    m = _market(tmp_path, sessions=sessions, runner=Runner(turns=2), records=records, audit=audit)

    async def go():
        await m.refresh()
        done = asyncio.Event()
        miner = asyncio.create_task(_miner(m, "5A", done))
        await m._source_upkeep()
        await _until(lambda: sessions.closed and _source(m).live() == 0)
        await m._source_upkeep()
        done.set()
        await miner

    asyncio.run(go())
    src = _source(m)
    assert not records.written and not audit.items and not src.awaiting()
    assert src._slot(0, 0).attempts >= 1
    # its turns were delivered by miners: kept for the audit to settle
    [(order, episode, item)] = audit.unrecorded[:1]
    assert order == ORDER and episode == sessions.opened[0][2]
    # the last context and one span per turn, each with its job, miner and draw offset; none unplaced
    assert item["unrecorded"] and item["unplaced"] == []
    assert item["tokens"] == [10, 11, 12, 7, 5, 2, 40, 41, 7, 5, 2] and item["prompt_len"] == 3
    assert [(s["board_job"], s["start"], s["end"], s["miner"], s["draw_offset"]) for s in item["spans"]] == [
        (f"{ORDER}:ep:{episode}:0", 3, 6, "5A", 0), (f"{ORDER}:ep:{episode}:1", 8, 11, "5A", 3)]


def test_a_turn_not_in_the_last_context_is_unplaced(tmp_path):
    from reliquary.base_market.turns import TurnRecord, token_digest

    m = _market(tmp_path, sessions=Sessions(), runner=Runner(), records=Records())
    asyncio.run(m.refresh())
    seq = [10, 11, 12, 7, 5, 2, 40, 41, 7, 5, 2]
    from reliquary.base_market.episodes import Unsettled

    gen = Unsettled(prompt=0, slot=0, sequence=seq, turns=[
        TurnRecord("j0", "5A", 3, 3, 0, token_digest([10, 11, 12, 9, 9, 2])),     # re-rendered after its turn
        TurnRecord("j1", "5B", 8, 3, 3, token_digest(seq))])
    item = _source(m).unrecorded_item("e1", gen)
    assert item["unplaced"] == [{"board_job": "j0", "miner": "5A"}]
    assert [(s["board_job"], s["start"]) for s in item["spans"]] == [("j1", 8)] and item["prompt_len"] == 8


def test_a_failing_unrecorded_hook_still_releases_the_slot(tmp_path, caplog):
    import logging

    class Broken(Audit):
        def on_unrecorded_turns(self, order_id, episode_id, item):
            raise RuntimeError("audit down")

    sessions, records = Sessions(), Records()
    sessions.settles = "closed"
    m = _market(tmp_path, sessions=sessions, runner=Runner(turns=1), records=records, audit=Broken())

    async def go():
        await m.refresh()
        done = asyncio.Event()
        miner = asyncio.create_task(_miner(m, "5A", done))
        await m._source_upkeep()
        await _until(lambda: sessions.closed and _source(m).live() == 0)
        done.set()
        await miner

    with caplog.at_level(logging.ERROR, logger="reliquary.base_market.episodes"):
        asyncio.run(go())
    assert _source(m)._slot(0, 0).status == "todo" and _source(m).live() == 0
    assert any("not handed to the audit" in r.getMessage() for r in caplog.records)


def test_starts_count_episodes_still_opening_their_session(tmp_path):
    sessions = Sessions(max_live=2)
    sessions.gate = asyncio.Event()
    m = _market(tmp_path, sessions=sessions, runner=Runner(turns=1), records=Records(), view=_view(prompts=4))

    async def go():
        await m.refresh()
        await m._source_upkeep()
        await asyncio.sleep(0.01)
        await m._source_upkeep()                         # the two opens still pending: nothing more starts
        live = _source(m).live()
        await _source(m).stop()
        return live

    assert asyncio.run(go()) == 2


def test_the_upkeep_drops_turn_jobs_of_episodes_no_longer_played(tmp_path):
    m = _market(tmp_path, sessions=Sessions(max_live=0), runner=Runner(), records=Records())

    async def go():
        await m.refresh()
        m.board.submit(SampleJob(f"{ORDER}:ep:gone:0", (1, 2, 3), 1, 8, 1.0, (2,), None, "ab" * 16,
                                 episode_id="gone", turn=0), order=ORDER, job_class="elastic")
        await m._source_upkeep()

    asyncio.run(go())
    assert not m.board._jobs and not m.board._failed


@pytest.mark.parametrize("refuse", ["prompt_mismatch", "job_not_served", "task_unplaceable",
                                    RuntimeError("issuer down")])
def test_a_permanent_refusal_or_a_crash_spends_the_slot(tmp_path, refuse):
    from reliquary.base_market.orders import MAX_ATTEMPTS, SPENT

    sessions = Sessions()
    sessions.refuse = refuse
    m = _market(tmp_path, sessions=sessions, runner=Runner(), records=Records())

    async def go():
        await m.refresh()
        src = _source(m)
        for _ in range(MAX_ATTEMPTS + 2):
            src._hold_until = 0.0
            await m._source_upkeep()
            await _until(lambda: src.live() == 0)
        return src

    src = asyncio.run(go())
    assert src._slot(0, 0).status == SPENT and src.complete


def _refused_rounds(m, rounds):
    async def go():
        await m.refresh()
        src = _source(m)
        for _ in range(rounds):
            src._hold_until = 0.0
            await m._source_upkeep()
            await _until(lambda: src.live() == 0)
        return src

    return asyncio.run(go())


class _DownRunner:
    """A granted session whose gateway cannot open the episode, ``down`` times; then it plays."""

    def __init__(self, exc, down):
        self.exc, self.down, self.inner = exc, down, Runner(turns=1)

    def factory(self, grant, keep_renderer):
        if self.down <= 0:
            return self.inner.factory(grant, keep_renderer)
        self.down -= 1
        exc = self.exc

        class Down:
            async def run(self, **_):
                raise exc
        return Down()


class _GatewayError(Exception):
    def __init__(self, status, detail):
        super().__init__(f"{status}: {detail}")
        self.status = status


_BOX_FAILED = _GatewayError(503, "the task box could not be prepared")


def _outage(tmp_path, exc, down):
    runner = _DownRunner(exc, down)
    m = _market(tmp_path, sessions=Sessions(), runner=runner, records=Records())
    before = time.time()
    src = _refused_rounds(m, down)
    return src, src._slot(0, 0), before


@pytest.mark.parametrize("exc", [_GatewayError(409, "image not present on this machine"),
                                 _GatewayError(503, "the task box could not be prepared"),
                                 httpx.ConnectError("refused")])
def test_a_gateway_that_cannot_open_costs_the_slot_no_attempt(tmp_path, exc):
    """2026-12-23: the sandbox provider was down for 14 minutes and seven slots spent their five attempts in it."""
    from reliquary.base_market.episodes import GATEWAY_HOLD_S
    from reliquary.base_market.orders import MAX_ATTEMPTS, TODO

    src, slot, before = _outage(tmp_path, exc, MAX_ATTEMPTS + 3)
    assert (slot.status, slot.attempts) == (TODO, 0)
    assert src._hold_until >= before + GATEWAY_HOLD_S - 1, "no new episode right away"


def test_gateways_that_open_nothing_spend_a_slot_only_after_the_time_bound(tmp_path):
    """When no episode of the base opens, the machines are down: the order is not closed with nothing played."""
    from reliquary.base_market.episodes import MAX_REFUSALS, REFUSED_SPEND_S
    from reliquary.base_market.orders import SPENT, TODO

    src, slot, _ = _outage(tmp_path, _BOX_FAILED, MAX_REFUSALS + 5)
    assert (slot.status, slot.attempts) == (TODO, 0) and not src.complete
    src.clock = lambda: time.time() + REFUSED_SPEND_S + 1

    async def again():
        src.runner_factory = _DownRunner(_BOX_FAILED, 1).factory
        src._hold_until = 0.0
        await src.market._source_upkeep()
        await _until(lambda: src.live() == 0)

    asyncio.run(again())
    assert slot.status == SPENT and src.complete


class _BrokenTask:
    """Its gateway opens every prompt but ``broken``."""

    def __init__(self, sessions, broken):
        self.sessions, self.broken, self.inner, self.tried = sessions, broken, Runner(turns=1), []

    def factory(self, grant, keep_renderer):
        prompt = self.sessions.opened[int(grant.session_id[1:])][1]
        self.tried.append(prompt)
        if prompt != self.broken:
            return self.inner.factory(grant, keep_renderer)
        return _DownRunner(_BOX_FAILED, 1).factory(grant, keep_renderer)


def test_a_task_no_gateway_can_open_is_spent_while_the_others_play(tmp_path):
    from reliquary.base_market.episodes import MAX_REFUSALS
    from reliquary.base_market.orders import DELIVERED, SPENT, TODO

    sessions = Sessions()
    runner = _BrokenTask(sessions, broken=2)               # the others open before it fails
    m = _market(tmp_path, sessions=sessions, runner=runner, records=Records(), view=_view(prompts=3), audit=Audit())

    async def go(rounds):
        await m.refresh()
        src, done = _source(m), asyncio.Event()
        miner = asyncio.create_task(_miner(m, "5A", done))
        for _ in range(rounds):
            src._hold_until = 0.0
            await m._source_upkeep()
            await _until(lambda: src.live() == 0)
        done.set()
        await miner
        return src

    src = asyncio.run(go(MAX_REFUSALS - 1))
    assert [src._slot(p, 0).status for p in range(3)] == [DELIVERED, DELIVERED, TODO]
    src = asyncio.run(go(1))
    assert src._slot(2, 0).status == SPENT, "spent after the others, though nothing else is left to open"
    assert runner.tried.count(2) == MAX_REFUSALS


def test_gateways_that_open_nothing_get_one_episode_at_a_time(tmp_path):
    """A whole wave at each try only asks a provider that is down for as many boxes at once."""
    sessions = Sessions(max_live=3)
    tried, down = [], True

    class Gateway:
        def factory(self, grant, keep_renderer):
            tried.append(sessions.opened[int(grant.session_id[1:])][1])
            if down:
                return _DownRunner(_BOX_FAILED, 1).factory(grant, keep_renderer)
            return Runner(turns=2, gate=asyncio.Event()).factory(grant, keep_renderer)

    m = _market(tmp_path, sessions=sessions, runner=Gateway(), records=Records(), view=_view(prompts=5))

    async def go():
        nonlocal down
        await m.refresh()
        src, done = _source(m), asyncio.Event()

        async def upkeep():
            src._hold_until = 0.0
            before = len(tried)
            await m._source_upkeep()
            await asyncio.sleep(0.02)
            return tried[before:]

        assert await upkeep() == [0, 1, 2], "the first wave finds the gateways down"
        assert [await upkeep() for _ in range(6)] == [[3], [4], [0], [1], [2], [3]], "refused longest ago first"
        down = False
        miner = asyncio.create_task(_miner(m, "5A", done))
        assert await upkeep() == [4]
        await _until(lambda: src.unopened() == 0 and src.live() == 1)
        assert await upkeep() == [0, 1], "one opened: up to the caps again"
        done.set()
        await miner
        await src.stop()

    asyncio.run(go())


def test_an_open_that_hangs_holds_the_next_try_for_a_while_only(tmp_path):
    from reliquary.base_market.episodes import PROBE_WAIT_S

    sessions = Sessions()
    m = _market(tmp_path, sessions=sessions, runner=_DownRunner(_BOX_FAILED, 1), records=Records(),
                view=_view(prompts=3))

    async def go():
        await m.refresh()
        src = _source(m)
        src.max_live = 1
        await m._source_upkeep()
        await _until(lambda: src.live() == 0)
        src.max_live, sessions.gate = 8, asyncio.Event()       # the next opens hang
        lives = []
        for late in (0, 0, PROBE_WAIT_S + 1, PROBE_WAIT_S + 1):
            src._hold_until, src.clock = 0.0, lambda late=late: time.time() + late
            await m._source_upkeep()
            lives.append(src.live())
        await src.stop()
        return lives

    assert asyncio.run(go()) == [1, 1, 2, 2]


def test_the_signals_say_that_no_episode_opens_and_why(tmp_path):
    sessions = Sessions()
    m = _market(tmp_path, sessions=sessions, runner=_DownRunner(_BOX_FAILED, 1), records=Records())
    seen = ("episodes_live", "episodes_opening", "episodes_opened_at", "episodes_refused")

    async def go():
        def signals():
            m._signals = None
            out = m.signals()
            return [out[k] for k in seen]

        await m.refresh()
        src, done = _source(m), asyncio.Event()
        assert signals() == [0, 0, None, None]
        sessions.gate = asyncio.Event()
        await m._source_upkeep()
        assert signals() == [1, 1, None, None], "live, and nothing to mine yet"
        sessions.gate.set()
        await _until(lambda: src.live() == 0)
        live, opening, opened_at, refused = signals()
        assert (live, opening, opened_at, refused["reason"]) == (0, 0, None, "gateway_unavailable")
        sessions.refuse, src._hold_until = RuntimeError("https://host/with?a=secret"), 0.0
        await m._source_upkeep()
        await _until(lambda: src.live() == 0)
        assert signals()[3]["reason"] == "session_error", "never an error's text"
        sessions.refuse, src._hold_until = None, 0.0
        await m._source_upkeep()
        await _until(lambda: src.unopened() == 0)
        live, opening, opened_at, _ = signals()
        assert (live, opening) == (1, 0) and opened_at > refused["at"]
        done.set()
        await src.stop()

    asyncio.run(go())


def test_a_slots_refusals_survive_a_restart_and_an_older_state(tmp_path):
    src, _, _ = _outage(tmp_path, _BOX_FAILED, 2)
    saved = src.snapshot()
    src.restore(saved)
    assert src.snapshot()["refusals"] == saved["refusals"] and len(saved["refusals"]["0:0"]) == 4
    src.restore({**saved, "refusals": {"0:0": [3, 50.0, 1]}})
    assert src._refusals[(0, 0)] == [3, 50.0, 1, 50.0]


def test_a_task_its_gateway_refuses_still_costs_an_attempt(tmp_path):
    _, slot, _ = _outage(tmp_path, _GatewayError(422, "the token's image is not this task's image"), 1)
    assert slot.attempts == 1


def test_task_unavailable_counts_from_its_third_refusal(tmp_path):
    from reliquary.base_market.episodes import UNAVAILABLE_COUNTED
    from reliquary.base_market.orders import MAX_ATTEMPTS, SPENT

    sessions = Sessions()
    sessions.refuse = "task_unavailable"
    m = _market(tmp_path, sessions=sessions, runner=Runner(), records=Records())
    src = _refused_rounds(m, UNAVAILABLE_COUNTED - 1)
    assert src._slot(0, 0).attempts == 0
    m2 = _market(tmp_path / "b", sessions=sessions, runner=Runner(), records=Records())
    src = _refused_rounds(m2, UNAVAILABLE_COUNTED - 1 + MAX_ATTEMPTS)
    assert src._slot(0, 0).status == SPENT and src.complete


def test_capacity_refusals_spend_a_slot_only_after_the_time_bound(tmp_path):
    from reliquary.base_market.episodes import REFUSED_SPEND_S
    from reliquary.base_market.orders import SPENT

    sessions = Sessions()
    sessions.refuse = "sandbox_capacity"
    m = _market(tmp_path, sessions=sessions, runner=Runner(), records=Records())
    src = _refused_rounds(m, 25)                       # 25 capacity refusals within the hour
    slot = src._slot(0, 0)
    assert (slot.status, slot.attempts) == ("todo", 0) and not src.complete
    src.clock = lambda: time.time() + REFUSED_SPEND_S + 1

    async def again():
        src._hold_until = 0.0
        await m._source_upkeep()
        await _until(lambda: src.live() == 0)

    asyncio.run(again())
    assert src._slot(0, 0).status == SPENT and src.complete


def test_a_slot_refused_too_often_or_too_long_is_spent(tmp_path):
    from reliquary.base_market.episodes import MAX_REFUSALS, REFUSED_SPEND_S
    from reliquary.base_market.orders import SPENT

    sessions = Sessions()
    sessions.refuse = "session_unknown"                # not a capacity refusal: the count applies
    m = _market(tmp_path, sessions=sessions, runner=Runner(), records=Records())
    src = _refused_rounds(m, MAX_REFUSALS)
    assert src._slot(0, 0).status == SPENT and src.complete and src._slot(0, 0).attempts == 0

    m2 = _market(tmp_path / "b", sessions=sessions, runner=Runner(), records=Records())
    src = _refused_rounds(m2, 1)
    src.clock = lambda: time.time() + REFUSED_SPEND_S + 1
    src._hold_until = 0.0

    async def again():
        await m2._source_upkeep()
        await _until(lambda: src.live() == 0)

    asyncio.run(again())
    assert src._slot(0, 0).status == SPENT and src.complete


def test_a_retryable_refusal_does_not_spend_the_slot(tmp_path):
    sessions = Sessions()
    sessions.refuse = "sandbox_capacity"
    m = _market(tmp_path, sessions=sessions, runner=Runner(), records=Records())

    async def go():
        await m.refresh()
        src = _source(m)
        for _ in range(8):
            src._hold_until = 0.0
            await m._source_upkeep()
            await _until(lambda: src.live() == 0)
        return src

    src = asyncio.run(go())
    assert src._slot(0, 0).attempts == 0 and not src.complete


def test_reconcile_names_an_awaiting_episode_the_audit_lost(tmp_path, caplog):
    import logging

    from reliquary.base_market import episodes

    episodes.logger.setLevel(logging.DEBUG)
    m = _market(tmp_path, sessions=Sessions(), runner=Runner(), records=Records())
    asyncio.run(m.refresh())
    src = _source(m)
    src._sids["f" * 64] = (0, 0, KEY)                   # flushed, and unknown to the audit
    with caplog.at_level(logging.ERROR, logger=episodes.logger.name):
        src.reconcile_audit(Audit())
    assert any("f" * 12 in r.getMessage() and r.levelno == logging.ERROR for r in caplog.records)


def test_reconcile_takes_an_episode_read_back_from_the_store(tmp_path):
    m = _market(tmp_path, sessions=Sessions(), runner=Runner(), records=Records())
    asyncio.run(m.refresh())
    src, handed = _source(m), []
    src._sids["f" * 64] = (0, 0, KEY)
    src._written["f" * 64] = {"schema": "read back"}
    src.hand_to_audit = lambda audit, sid, record: handed.append((sid, record["schema"]))
    src.reconcile_audit(Audit())
    assert handed == [("f" * 64, "read back")]
