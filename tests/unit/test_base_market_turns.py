"""A market-backed generate (LoRA market phase 3): each episode turn is one job on the base's board."""
from __future__ import annotations

import asyncio
import time

import pytest

from reliquary.base_market.draw import order_nonce
from reliquary.base_market.runtime import BaseMarket, OrderRuntime
from reliquary.models.spec import MarketFactors
from reliquary.tinker_market.jobs import Adapter
from reliquary.tinker_market.task import TinkerTask

engine = pytest.importorskip("reliquary_harness.engine")

F = MarketFactors((8192,), (1.0, 2.0), 0.1)
MODEL, REV = "Qwen/Qwen4-35B-A3B", "c93e"
DRAW = {"kind": "gumbel_max", "t": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0}
ADAPTER = Adapter("ab" * 32, "https://x/a", 16)


class Clock:
    def __init__(self):
        self.t = time.time()

    def __call__(self):
        return self.t


class Renderer:
    """A turn calls a tool while its completion holds token 7."""
    stop_ids = frozenset({2, 1})

    def tool_calls(self, completion_ids, prompt_ids):
        return [("bash", '{"cmd": "ls"}')] if 7 in completion_ids else []

    def initial_ids(self, prompt):
        return [10, 11, 12]

    def next_prompt(self, prompt_ids, completion_ids, observations):
        return [*prompt_ids, *completion_ids, *([30] * 20)]


class Source:
    """An order's source that must never see a turn job."""
    deadline_at = time.time() + 3600

    def __init__(self):
        self.delivered, self.failed = [], []

    def progress(self):
        return {"remaining_units": 0.0}

    def on_delivered(self, job, result):
        self.delivered.append(job.job_id)
        return []

    def on_job_failed(self, job, reason):
        self.failed.append(job.job_id)

    def snapshot(self):
        return {}


def _task(task_id):
    return TinkerTask(task_id=task_id, job_id=task_id, model_id=MODEL, model_revision=REV, cap=0.1, max_price=None,
                      audit_params={}, active=True, admitting=True, max_tokens=1_000_000,
                      deadline_at=time.time() + 3600)


def _market(tmp_path, clock=None, mode="shadow", source=None, max_context=None):
    async def read_tasks():
        return {"o1": _task("o1")}

    def make_order(task):
        async def auth(token):
            return False
        if source is not None:
            return OrderRuntime(task=task, auth=auth, kind="order", source=source)
        return OrderRuntime(task=task, auth=auth)

    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read_tasks, make_order=make_order, factors=F,
                   vocab_size=100, ceiling_usd=0.50, usd_per_alpha=1.0, miner_alpha_per_period=100.0,
                   pay_mode=mode, family=None, max_context=max_context, clock=clock or time.time)
    asyncio.run(m.refresh())
    return m


def _generate(market, **kw):
    from reliquary.base_market.turns import MarketGenerate

    args = dict(order_id="o1", renderer=Renderer(), episode_id="ep1", prompt_index=3, slot=2,
                nonce=order_nonce("o1", 3, 9), draw=DRAW, max_tokens_per_turn=8, max_total_tokens=100,
                adapter=ADAPTER, timeout_s=5.0)
    return MarketGenerate(market, **(args | kw))


async def _serve(market, miner, completion, stop="stop", seen=None):
    """A miner: lease the next turn job and answer it with ``completion``."""
    for _ in range(500):
        leased = market.board.lease(miner, max_jobs=1)
        if leased:
            [view] = leased
            if seen is not None:
                seen.append((view, market.board.job(view["job_id"])))
            market.board.submit_result(miner, view["job_id"], [
                {"tokens": list(completion), "logprobs": [-0.1] * len(completion), "stop_reason": stop}])
            return view
        await asyncio.sleep(0.005)
    raise AssertionError("no turn job queued")


def test_first_turn_is_elastic_later_turns_pressed_with_prev_miner(tmp_path):
    m = _market(tmp_path)
    gen = _generate(m)
    seen = []

    async def go():
        t0, _ = await asyncio.gather(gen([10, 11, 12], None), _serve(m, "5A", [7, 2], seen=seen))
        p1 = [10, 11, 12, 7, 2, 30, 30]
        t1, _ = await asyncio.gather(gen(p1, 5), _serve(m, "5A", [4, 5, 1], seen=seen))
        return t0, t1

    t0, t1 = asyncio.run(go())
    (v0, j0), (v1, j1) = seen
    assert j0.job_class == "elastic" and j0.turn == 0 and j0.prev_miner is None and j0.prev_context_len == 0
    assert j1.job_class == "pressed" and j1.turn == 1 and j1.prev_miner == "5A" and j1.prev_context_len == 5
    for v, j in seen:
        assert j.num_samples == 1 and j.episode_id == "ep1" and j.order_id == "o1"
        assert set(j.stop) == {1, 2} and j.adapter == ADAPTER and j.draw == DRAW and j.temperature == 1.0
        assert j.nonce == order_nonce("o1", 3, 9) and j.rollout_start == 2 and v["rollout_start"] == 2
    assert t0.prompt_ids == (10, 11, 12) and t0.completion_ids == (7, 2) and t0.finish_reason == "stop"
    assert t0.calls == (("call_0", "bash", '{"cmd": "ls"}'),) and t1.calls == ()
    # deliveries recorded on the market's ledger, the results read by the episode (none left on the board)
    rows = m.ledger.db.execute("SELECT job_id, order_id FROM deliveries ORDER BY job_id").fetchall()
    assert [r[0] for r in rows] == [j0.job_id, j1.job_id] and {r[1] for r in rows} == {"o1"}
    assert m.board._results == {} and m.board._waiters == {}


def test_turn_delivery_priced_with_the_turn_input_rule(tmp_path):
    m = _market(tmp_path, mode="on")
    m.admission.post("5A", 0.20)
    m.tick()
    gen = _generate(m)

    async def go():
        await asyncio.gather(gen([10, 11, 12], None), _serve(m, "5A", [7, 2]))
        await asyncio.gather(gen([10, 11, 12, 7, 2, 30, 30], 5), _serve(m, "5A", [4, 1]))

    asyncio.run(go())
    (u0,), (u1,) = m.ledger.db.execute("SELECT units FROM deliveries ORDER BY job_id").fetchall()
    assert u0 == pytest.approx(2 * 1.0 + 3 * 0.1)          # turn 0: its whole prompt
    assert u1 == pytest.approx(2 * 1.0 + 2 * 0.1)          # same miner: only the 2 new prompt tokens


def test_draw_offset_counts_previous_completions(tmp_path):
    m = _market(tmp_path)
    gen = _generate(m, max_tokens_per_turn=8, max_total_tokens=20)
    seen = []

    async def go():
        await asyncio.gather(gen([10, 11, 12], None), _serve(m, "5A", [7, 7, 2], seen=seen))
        p1 = [10, 11, 12, 7, 7, 2, 30]
        await asyncio.gather(gen(p1, 6), _serve(m, "5A", [7, 2], seen=seen))
        p2 = [*p1, 7, 2, 30, 30, 30, 30]
        await asyncio.gather(gen(p2, 9), _serve(m, "5A", [5], seen=seen, stop="length"))

    asyncio.run(go())
    jobs = [j for _, j in seen]
    assert [j.draw_offset for j in jobs] == [0, 3, 5]
    assert [v.get("draw_offset", 0) for v, _ in seen] == [0, 3, 5]
    assert [j.max_tokens for j in jobs] == [8, 8, 7]       # the last turn: 20 - its 13-token prompt
    assert [j.prev_context_len for j in jobs] == [0, 6, 9]
    assert [(t.miner, t.prompt_len, t.completion_len, t.draw_offset) for t in gen.turns] == [
        ("5A", 3, 3, 0), ("5A", 7, 2, 3), ("5A", 13, 1, 5)]
    assert [t.job_id for t in gen.turns] == [j.job_id for j in jobs] and len({j.job_id for j in jobs}) == 3


def test_overlong_prompt_ends_episode(tmp_path):
    from reliquary_harness.loop import CONTEXT_LENGTH, play

    m = _market(tmp_path, max_context=64)
    gen = _generate(m, max_total_tokens=20)

    async def answer(turn, calls, call_id):
        return "ok"

    async def go():
        # turn 0 calls a tool; the bridged prompt (25 tokens) leaves no room under the episode's 20
        served = asyncio.create_task(_serve(m, "5A", [7, 2]))
        outcome = await play(renderer=Renderer(), prompt="task", max_turns=5, generate=gen, answer=answer,
                             closed=lambda: False)
        await served
        return outcome

    outcome = asyncio.run(go())
    assert outcome.stop == CONTEXT_LENGTH and len(outcome.turns) == 1 and len(gen.turns) == 1
    assert m.board.stats()["queued"] == 0                   # the overlong turn never reached the board

    # over the base's context, under the episode's total
    big = _generate(m, episode_id="ep2", max_total_tokens=1000)
    with pytest.raises(engine.OverlongPrompt):
        asyncio.run(big(list(range(64)), None))
    assert big.turns == [] and m.board.stats()["queued"] == 0


def test_failed_job_raises_turn_failed(tmp_path):
    from reliquary.base_market.turns import TurnFailed

    clock = Clock()
    m = _market(tmp_path, clock=clock)
    m.board.max_attempts = 1
    gen = _generate(m)

    async def lapse():
        for _ in range(500):
            if m.board.lease("5A", max_jobs=1):
                clock.t += 10_000                          # the lease runs out, the job's attempts are spent
                m.board.sweep()
                return
            await asyncio.sleep(0.005)

    async def go():
        return await asyncio.gather(gen([10, 11, 12], None), lapse(), return_exceptions=True)

    failed, _ = asyncio.run(go())
    assert isinstance(failed, TurnFailed) and "no miner completed the job" in str(failed)
    assert gen.turns == [] and m.board._failed == {}

    # nobody serves it: the wait times out and the job leaves the board
    slow = _generate(m, episode_id="ep2", timeout_s=0.05)
    with pytest.raises(TurnFailed, match="timeout"):
        asyncio.run(slow([10, 11, 12], None))
    assert m.board.stats() == {"queued": 0, "leased": 0, "results_waiting": 0} and m.board._failed == {}


def test_turn_jobs_stay_with_their_waiter_not_the_order_source(tmp_path):
    from reliquary.base_market.turns import TurnFailed

    source = Source()
    m = _market(tmp_path, source=source)
    gen = _generate(m)

    async def go():
        await asyncio.gather(gen([10, 11, 12], None), _serve(m, "5A", [7, 2]))

    asyncio.run(go())
    m.board.fail_order("o1")
    gen2 = _generate(m, episode_id="ep2")

    async def closed():
        task = asyncio.create_task(gen2([10, 11, 12], None))
        await asyncio.sleep(0.02)
        m.board.fail_order("o1")
        return await asyncio.gather(task, return_exceptions=True)

    [failed] = asyncio.run(closed())
    assert isinstance(failed, TurnFailed) and "order_closed" in str(failed)
    assert source.delivered == [] and source.failed == [] and len(gen.turns) == 1
