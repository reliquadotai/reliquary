"""Scheduling across orders on the per-base market (LoRA market phase 1)."""
from __future__ import annotations

from reliquary.base_market.schedule import MIN_TIME_LEFT_S, OrderPace, Scheduler, floors
from reliquary.tinker_market.jobs import Adapter, SampleJob, reserved_for


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def _job(job_id, order="o1", cls="pressed", created=0.0, adapter=None, prev_miner=None, prompt=10, max_tokens=100):
    j = SampleJob(job_id=job_id, prompt_tokens=tuple(range(prompt)), num_samples=1, max_tokens=max_tokens,
                  temperature=1.0, stop=(), adapter=None if adapter is None else Adapter(adapter, "u"),
                  nonce="ab" * 16)
    j.order_id, j.job_class, j.created, j.prev_miner = order, cls, created, prev_miner
    return j


def _sched(orders, clock=None, **kw):
    clock = clock or Clock()
    return Scheduler(lambda: orders, clock=clock, **kw), clock


def _ids(jobs):
    return [j.job_id for j in jobs]


def test_pressed_before_elastic():
    s, _ = _sched({})
    out = s([_job("e", cls="elastic", created=950), _job("p", cls="pressed", created=990)], "m", set(), None)
    assert _ids(out) == ["p", "e"]


def test_starved_elastic_ranks_as_pressed():
    s, clock = _sched({})
    out = s([_job("p", cls="pressed", created=990), _job("e", cls="elastic", created=clock.t - 601)], "m", set(), None)
    assert _ids(out) == ["e", "p"]


def test_order_under_floor_first():
    orders = {"a": OrderPace("a", remaining_units=1e6, deadline_at=2000.0, served_units_s=10.0),
              "b": OrderPace("b", remaining_units=1e3, deadline_at=2000.0, served_units_s=500.0)}
    s, _ = _sched(orders)
    out = s([_job("b1", order="b", created=1), _job("a1", order="a", created=500)], "m", set(), None)
    assert _ids(out) == ["a1", "b1"]


def test_surplus_to_closest_to_done():
    orders = {"a": OrderPace("a", remaining_units=1e5, deadline_at=1e9, served_units_s=1e6),
              "b": OrderPace("b", remaining_units=1e3, deadline_at=1e9, served_units_s=1e6)}
    s, _ = _sched(orders)
    out = s([_job("a1", order="a", created=1), _job("b1", order="b", created=2)], "m", set(), None)
    assert _ids(out) == ["b1", "a1"]


def test_locality_breaks_ties():
    s, _ = _sched({})
    out = s([_job("cold", adapter="x" * 64, created=1), _job("warm", adapter="y" * 64, created=2),
             _job("turn", prev_miner="m", created=3)], "m", {"y" * 64}, None)
    assert _ids(out) == ["warm", "turn", "cold"]


def test_background_comes_last():
    s, _ = _sched({})
    jobs = [_job(f"bg{i}", cls="background", created=i) for i in range(2)]
    assert _ids(s(jobs + [_job("c", cls="elastic", created=99)], "m", set(), 1000)) == ["c", "bg0", "bg1"]


def test_all_background_when_no_client_job():
    s, _ = _sched({})
    jobs = [_job(f"bg{i}", cls="background", created=i, prompt=0, max_tokens=100) for i in range(5)]
    assert len(s(jobs, "m", set(), 1000)) == 5


def test_base_task_jobs_go_by_age_without_a_look_at_the_orders_paces():
    def paces():
        raise AssertionError("counted for every order, on a call that has no client job to rank")

    s = Scheduler(paces, clock=Clock())
    jobs = [_job(f"bg{i}", cls="background", created=t) for i, t in enumerate((30, 10, 20))]
    assert _ids(s(jobs, "m", set(), None)) == ["bg1", "bg2", "bg0"]


def test_floor_uses_min_time_left_past_deadline():
    f = floors({"a": OrderPace("a", remaining_units=600.0, deadline_at=0.0)}, now=1000.0)
    assert f["a"] == 600.0 / MIN_TIME_LEFT_S


def test_affinity_reserves_then_releases():
    s, clock = _sched({})
    j = _job("t", prev_miner="m1", created=clock.t - 30)
    assert _ids(s([j], "m2", set(), None)) == []         # a big batch: 30 s in, still the holder's
    assert _ids(s([j], "m1", set(), None)) == ["t"]
    clock.t += 31                                        # past created + AFFINITY_S (60 s)
    assert _ids(s([j], "m2", set(), None)) == ["t"]


def test_affinity_released_early_when_prev_miner_silent():
    silent = {"m1"}
    s, clock = _sched({}, silent=lambda m: m in silent)
    j = _job("t", prev_miner="m1", created=clock.t - 1)
    assert _ids(s([j], "m2", set(), None)) == ["t"]


def test_jobs_without_prev_miner_unaffected():
    s, clock = _sched({})
    assert _ids(s([_job("t", created=clock.t)], "m2", set(), None)) == ["t"]


def test_reserved_for_boundaries():
    j = _job("t", prev_miner="m1", created=100.0)
    never = lambda m: False  # noqa: E731
    assert reserved_for(j, 109.9, never, 10.0) == "m1"
    assert reserved_for(j, 110.0, never, 10.0) is None          # exactly created + affinity: released
    assert reserved_for(j, 105.0, lambda m: True, 10.0) is None
    assert reserved_for(_job("u", created=100.0), 101.0, never, 10.0) is None
