"""From the offers' date: customers' jobs go to the cheapest miners that are enough to do them in time (``Admission``,
``deadline.Targets``, ``share.py``)."""
from __future__ import annotations

import asyncio
from collections import deque

import pytest

from reliquary.base_market.admission import price_step
from reliquary.base_market.deadline import EARLY, Targets
from reliquary.base_market.intake import DEADLINE_MIN_S, DEADLINE_TIMES
from reliquary.base_market.orders import CorpusJobView, OrderSource
from reliquary.base_market.runtime import BaseMarket, OrderRuntime
from reliquary.base_market.share import CLIENT_WAIT_S
from reliquary.tinker_market.jobs import SampleJob
from tests.unit.test_base_market_audit import DRAW
from tests.unit.test_base_market_batch import sized
from tests.unit.test_base_market_runtime import MODEL, REV, Clock, F, _auth, _task

PRICES = {"5Cheap": 0.30, "5Mid": 0.40, "5Dear": 0.50}


# ---- the aim ---------------------------------------------------------------------------------------------------

def _targets():
    clock = Clock()
    clock.t = 1000.0
    return Targets(clock=clock), clock


def test_a_small_order_aims_at_the_least_time_and_a_big_one_at_three_times_the_fleets():
    targets, _ = _targets()
    pace = targets.update({"small": (100.0, 100.0, 1e9, 0.0, True), "big": (1e6, 1e6, 1e9, 0.0, True)},
                          fleet_pace=100.0)
    small, big = DEADLINE_MIN_S, DEADLINE_TIMES * 1e6 / 100.0
    assert [targets.view()[o]["at"] for o in ("small", "big")] == [1000.0 + small, 1000.0 + big]
    assert pace == pytest.approx((100.0 / small + 1e6 / big) / (1 - EARLY))


def test_the_aim_is_set_once_the_length_is_known_and_survives_a_restart():
    targets, clock = _targets()
    targets.update({"o": (1e6, 1e6, 1e9, 0.0, False)}, fleet_pace=100.0)
    targets.update({"o": (5e5, 5e5, 1e9, 0.0, True)}, fleet_pace=100.0)
    aim = targets.view()["o"]["at"]
    assert aim == 1000.0 + DEADLINE_TIMES * 5e5 / 100.0
    again = Targets(clock=clock)
    again.restore(targets.snapshot())
    for t in (targets, again):
        t.update({"o": (4e5, 5e5, 1e9, 0.0, True)}, fleet_pace=1000.0)
        assert t.view()["o"]["at"] == aim, "a fleet that speeds up brings no rush"


def test_an_order_never_aims_past_its_own_deadline_and_is_late_once_a_job_no_longer_fits():
    targets, clock = _targets()
    order = {"o": (1e6, 1e6, 1500.0, 100.0, True)}
    targets.update(order, fleet_pace=1.0)
    assert targets.view()["o"]["at"] == 1500.0 and not targets.late("o")
    clock.t = 1500.0 - 100.0 - EARLY * 500.0
    assert targets.update(order, fleet_pace=1.0) == 0.0 and targets.late("o")
    targets.update({"o": (0.0, 1e6, 1500.0, 100.0, True)}, fleet_pace=1.0)
    assert not targets.late("o"), "nothing is left to deliver"


def test_with_no_pace_and_no_promise_nothing_is_kept():
    targets, _ = _targets()
    targets.update({"o": (10.0, 10.0, float("inf"), 0.0, False)}, fleet_pace=0.0)
    assert targets.late("o")


# ---- the market ------------------------------------------------------------------------------------------------

class Market:
    """``5Cheap``, ``5Mid`` and ``5Dear`` in contact, with verified work, each delivering 100 tokens a second or its
    ``pace``; a batch order of ``prompts`` questions of 100 tokens at most, and a training order."""

    def __init__(self, tmp_path, *, prompts=2000, prices=PRICES, **pace):
        self.clock = Clock()
        view = CorpusJobView(job_id="lot", prompts={i: (1, 2, 3) for i in range(prompts)}, samples_per_prompt=1,
                             max_new_tokens=100, draw=dict(DRAW), seed=1, eos_ids=(2,), kind="gen", audit_q=0.2,
                             prompt_start=0, prompt_count=prompts, deadline_at=self.clock.t + 1e9)
        source = OrderSource(view, records=None, adapter=None, factors=F, clock=self.clock, order_id="lot")

        async def read():
            return {o: _task(o) for o in ("lot", "rl")}

        def make(task):
            if task.task_id == "lot":
                return OrderRuntime(task, _auth("x"), kind="order", source=source)
            return OrderRuntime(task, _auth("x"))

        self.m = m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=read, factors=F, vocab_size=100,
                                ceiling_usd=0.50, usd_per_alpha=1.0, miner_alpha_per_period=100.0, pay_mode="on",
                                family=None, clock=self.clock, make_order=make, compat_until=0.0)
        asyncio.run(m.refresh())
        self.prices = prices
        for hk, usd in prices.items():
            m.admission.trust.verified(hk)
            m.admission.trust._work.clear()
            assert m.admission.post(hk, usd) is None
            sized(m.batches, hk, 1000.0)
        self.settle(**pace)

    def settle(self, **pace):
        """Every miner calls, full; what each delivered lately; a tick."""
        for hk in self.prices:
            self.m._rates[hk] = deque([(self.clock.t, 0.0, 1, 0, 300.0 * pace.get(hk, 100.0))])
            self.m.board.lease(hk, max_jobs=0, free_tokens=10**6)
        self.m.tick()
        self.m.refill_once()

    def ask(self, hk, n=1):
        return [self.m.board.job(j["job_id"]) for j in self.m.board.lease(hk, max_jobs=n, free_tokens=10**6)]

    def rl(self, name, **kw):
        self.m.board.submit(SampleJob(name, (1, 2), 1, 4, 1.0, (), None, "ab" * 8, **kw), order="rl",
                            job_class="pressed")


def test_an_order_in_time_is_for_the_cheapest_alone_however_long_its_jobs_wait(tmp_path):
    f = Market(tmp_path, prompts=500)
    assert f.m.admission.first_to == 0.30
    f.clock.t += 40.0
    f.settle()
    assert f.ask("5Mid") == [] and f.ask("5Dear") == [] and f.ask("5Else") == []
    assert f.m.board.refusal is None, "told why, a miner would stay away"
    [job] = f.ask("5Cheap")
    assert (job.order_id, job.offer) == ("lot", 0.30)


def test_the_next_price_comes_in_for_what_the_cheapest_cannot_do_in_time(tmp_path):
    f = Market(tmp_path, prompts=1500, **{"5Cheap": 150.0, "5Mid": 1000.0})      # 1500 x 103 in 810 s at most
    assert f.m.admission.first_to == 0.40
    assert f.ask("5Dear") == []
    missing = f.m.admission._short
    assert 50.0 < missing < 70.0
    assert len(f.ask("5Mid", 100)) == pytest.approx(missing * 30.0 / 100.0, abs=1), "what is missing, not all it can"
    assert f.ask("5Mid", 100) == []
    f.clock.t += 20.0
    f.settle(**{"5Cheap": 150.0, "5Mid": 1000.0})
    assert 5 <= len(f.ask("5Mid", 100)) <= 15, "at the pace that is missing"
    assert len(f.ask("5Cheap", 60)) == 60, "no limit for the cheapest"


def test_a_late_order_is_for_all(tmp_path):
    f = Market(tmp_path, prompts=500)
    f.m.targets._at["lot"] = f.clock.t - 1.0
    f.settle()
    assert f.m.targets.late("lot") and len(f.ask("5Dear")) == 1 and len(f.ask("5Else")) == 1


def test_jobs_that_no_cheap_miner_can_take_are_for_all(tmp_path):
    f = Market(tmp_path, prompts=500)
    f.m.rooms["5Cheap"].context = 50
    assert len(f.ask("5Dear")) == 1


def test_the_cheapest_gone_or_hoarding_is_no_longer_waited_for(tmp_path):
    f = Market(tmp_path, prompts=500)
    sized(f.m.batches, "5Cheap", 20.0)
    assert len(f.ask("5Cheap", 20)) == 20
    f.m.tick()
    assert f.m.admission.first_to == 0.40, "it holds all it delivers in time: more would wait"
    f.m.refill_once()
    assert f.ask("5Cheap") == [] and len(f.ask("5Mid")) == 1


def test_a_hair_under_the_others_is_no_lower_price(tmp_path):
    assert price_step(0.599999) == price_step(0.60) == price_step(0.591) != price_step(0.59)
    f = Market(tmp_path, prompts=500, prices={"5Hair": 0.499999, "5Dear": 0.50})
    assert f.m.admission.first("5Hair") and f.m.admission.first("5Dear")


# ---- training and agents ----------------------------------------------------------------------------------------

def test_a_training_job_goes_to_the_cheapest_with_room_else_to_the_next_at_once(tmp_path):
    f = Market(tmp_path, prompts=0)
    f.rl("a")
    f.m.rooms["5Cheap"].jobs = 4
    assert f.ask("5Mid") == [], "the cheaper one has room"
    f.m.rooms["5Cheap"].jobs = 0
    assert [j.job_id for j in f.ask("5Mid")] == ["a"]


def test_a_training_job_waits_seconds_for_a_cheaper_miner_about_to_end_one(tmp_path):
    f = Market(tmp_path, prompts=0)
    f.m._rates["5Cheap"] = deque([(f.clock.t, 0.0, 1, 1, 100.0)] * 90)      # it ends 1.5 jobs in five seconds
    f.rl("a")
    assert f.ask("5Mid") == []
    f.rl("b")
    assert [j.job_id for j in f.ask("5Mid")] == ["b"], "it ends one, not two"
    f.clock.t += CLIENT_WAIT_S
    assert [j.job_id for j in f.ask("5Mid")] == ["a"]


def test_only_the_first_turn_of_an_agents_episode_waits_for_a_cheaper_miner(tmp_path):
    f = Market(tmp_path, prompts=0)
    f.m._rates["5Cheap"] = deque([(f.clock.t, 0.0, 1, 1, 100.0)] * 90)
    f.rl("later", episode_id="e1", turn=3)
    assert [j.job_id for j in f.ask("5Mid")] == ["later"]
    f.rl("first", episode_id="e2")
    assert f.ask("5Mid") == []
    f.clock.t += CLIENT_WAIT_S
    assert [j.job_id for j in f.ask("5Mid")] == ["first"]


def test_the_cheaper_miners_count_together(tmp_path):
    f = Market(tmp_path, prompts=0)
    for miner in ("5Cheap", "5Mid"):
        f.m._rates[miner] = deque([(f.clock.t, 0.0, 1, 1, 100.0)] * 36)      # 0.6 of a job in five seconds
    f.rl("a")
    assert f.ask("5Dear") == [], "the two end 1.2"
    assert [j.job_id for j in f.ask("5Mid")] == ["a"], "the cheaper one alone ends 0.6"


def test_a_cheap_miner_that_holds_too_much_comes_last(tmp_path):
    f = Market(tmp_path, prompts=0)
    sized(f.m.batches, "5Cheap", 16.0)
    for k in range(16):
        f.rl(f"h{k}")
    assert len(f.ask("5Cheap", 16)) == 16
    f.rl("a")
    f.m.rooms["5Mid"].jobs = 4
    assert f.ask("5Cheap") == [], "it would wait behind the sixteen"
    assert [j.job_id for j in f.ask("5Mid")] == ["a"]


def test_before_the_date_the_price_changes_nothing(tmp_path):
    f = Market(tmp_path, prompts=500)
    f.m.compat_until = f.clock.t + 60.0
    f.m.tick()
    assert len(f.ask("5Dear")) == 1


def test_before_the_date_a_training_job_goes_to_the_first_with_the_least_in_hand(tmp_path):
    f = Market(tmp_path, prompts=0)
    f.m.compat_until = f.clock.t + 60.0
    f.m.tick()
    f.rl("a")
    f.m.rooms["5Cheap"].jobs = 4
    assert [j.job_id for j in f.ask("5Dear")] == ["a"]
