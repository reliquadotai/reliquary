"""What an operator may hold on a base market, by what it delivers; who a job just queued is for; how long jobs are."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from reliquary.base_market import batch as batch_module
from reliquary.base_market.batch import FLOOR_SEQUENCES, HALF_LIFE_S, KNOWN_SEQUENCES, SPAN_MIN_S, START_SEQUENCES, HoldCap, Lengths
from reliquary.base_market.runtime import CALLS_S, KEPT_S
from reliquary.base_market.share import BASE_WAIT_S, CLIENT_WAIT_S
from reliquary.tinker_market.jobs import SampleJob
from tests.unit.test_base_market_deliveries import Fleet
from tests.unit.test_base_market_runtime import Clock


def _run(cap, clock, engines, seconds=3600.0):
    """``engines``: hotkey -> (jobs of 4 it runs at once, tokens a second of each sequence, tokens, jobs waiting)."""
    start, events = clock.t, []
    for hk, (batch, speed, tokens, waiting) in engines.items():
        took = tokens / speed
        for slot in range(batch):
            at = took * slot / batch
            while (at := at + took) <= seconds:
                events.append((start + at, hk, max(start, start + at - took * (1 + waiting / batch)), tokens))
    for at, hk, leased_at, tokens in sorted(events):
        clock.t = at
        cap.delivered(hk, leased_at, [tokens] * 4)
    clock.t = start + seconds


@pytest.mark.parametrize("tokens", [300, 4000, 16000])
@pytest.mark.parametrize("batch, speed", [(8, 45.0), (50, 25.0), (100, 15.0)])
def test_an_engine_always_full_has_its_batch_and_two_minutes_of_work(tokens, batch, speed):
    clock = Clock()
    cap = HoldCap(clock=clock)
    _run(cap, clock, {"5A": (batch, speed, tokens, 0)}, seconds=7200.0)
    ahead = 4 * batch * speed / tokens * 60.0
    assert cap.limit("5A") >= 4 * batch + ahead


def test_holding_more_gives_no_more():
    clock = Clock()
    cap = HoldCap(clock=clock)
    _run(cap, clock, {"5Works": (100, 20.0, 4000, 0), "5Hoards": (100, 20.0, 4000, 600)})
    assert cap.limit("5Hoards") == pytest.approx(cap.limit("5Works"), rel=0.02)
    assert cap.limit("5Hoards") < 1000, "it holds 2800"


def test_an_operators_hotkeys_share_one_limit():
    clock = Clock()
    cap = HoldCap(clock=clock, coldkey_of={"5A": "cold", "5B": "cold"}.get)
    _run(cap, clock, {"5A": (100, 20.0, 4000, 0), "5B": (100, 20.0, 4000, 0)})
    assert cap.limit("5A") == cap.limit("5B") == pytest.approx(2 * cap._may["5A"][0], rel=0.02)
    assert cap.limit("5Else") == FLOOR_SEQUENCES


def test_the_pace_of_short_answers_says_nothing_of_long_ones():
    clock = Clock()
    cap = HoldCap(clock=clock)
    _run(cap, clock, {"5A": (32, 45.0, 200, 0)}, seconds=1800.0)
    short = cap.limit("5A")
    _run(cap, clock, {"5A": (32, 45.0, 16000, 0)}, seconds=1800.0)
    assert cap.limit("5A") <= short


def test_a_limit_outlives_a_restart_and_a_lack_of_work():
    clock = Clock()
    cap = HoldCap(clock=clock)
    _run(cap, clock, {"5A": (400, 20.0, 4000, 0)})
    limit = cap.limit("5A")
    again = HoldCap(clock=clock)
    again.restore(cap.snapshot())
    assert again.limit("5A") == pytest.approx(limit)
    clock.t += HALF_LIFE_S
    assert again.limit("5A") == pytest.approx(limit / 2)


def test_what_was_delivered_before_a_restart_makes_nobody_smaller():
    """Production, 26 December: a miner that ran over a hundred sequences was held to 19 after a restart."""
    clock = Clock()
    whole, fresh = HoldCap(clock=clock), HoldCap(clock=clock)
    _run(whole, clock, {"5A": (60, 20.0, 4000, 0)}, seconds=1800.0)
    _run(fresh, clock, {"5A": (60, 20.0, 4000, 0)}, seconds=1100.0)
    assert fresh.limit("5A") >= 4 * 60


def test_an_operator_not_measured_yet_is_not_held_small_just_after_a_start():
    clock = Clock()
    cap = HoldCap(clock=clock)
    assert cap.limit("5A") == START_SEQUENCES
    cap.restore({"5Known": (300.0, clock.t)})
    assert cap.limit("5Known") == pytest.approx(300.0) and cap.limit("5A") == START_SEQUENCES
    cap.delivered("5Known", clock.t - 10, [1000])
    clock.t += SPAN_MIN_S
    assert cap.limit("5A") == FLOOR_SEQUENCES


# ---- how long the jobs are ---------------------------------------------------------------------------------------

def _of(order, max_tokens=16384, job_class="elastic"):
    return SimpleNamespace(order_id=order, max_tokens=max_tokens, job_class=job_class)


def test_a_job_counts_for_what_its_order_really_writes_once_known():
    lengths = Lengths()
    for n in range(KNOWN_SEQUENCES // 4):
        assert lengths.tokens(_of("o1")) == 16384, n
        lengths.delivered(_of("o1"), [1000, 2000, 3000, 6000])
    assert lengths.tokens(_of("o1")) == pytest.approx(3000)
    assert lengths.tokens(_of("o1", max_tokens=500)) == 500
    assert lengths.tokens(_of("o2")) == 16384, "each order its own"
    again = Lengths()
    again.restore(lengths.snapshot())
    assert again.tokens(_of("o1")) == pytest.approx(3000)
    for _ in range(1000):
        lengths.delivered(_of("o1"), [9000] * 4)
    assert lengths.tokens(_of("o1")) == pytest.approx(9000, rel=0.01), "it follows"


def test_the_base_tasks_orders_are_one():
    lengths = Lengths()
    lengths.delivered(_of("shard1", job_class="background"), [4000] * KNOWN_SEQUENCES)
    assert lengths.tokens(_of("shard2", job_class="background")) == 4000


# ---- on the market ------------------------------------------------------------------------------------------------

def _held_to(f, floor=6, coldkeys=None):
    f.m.batches.floor = floor
    f.m.batches._since = f.clock.t - SPAN_MIN_S             # not just started
    if coldkeys:
        f.m.batches.coldkey_of = coldkeys.get
    return f


def _only_ours(tmp_path, floor):
    """No job on the board but those the test puts there."""
    f = _held_to(Fleet(tmp_path), floor=floor)
    f.source.window_jobs = 0
    for job_id in list(f.m.board._jobs):
        f.m.board.cancel(job_id, order="o1")
    return f


def _base(f, n, first=0, samples=1):
    """``n`` jobs of the base task, just queued."""
    for i in range(first, first + n):
        f.m.board.submit(SampleJob(f"b{i}", (1, 2), samples, 4, 1.0, (), None, "ab" * 8), order="o1",
                         job_class="background")


def _with_room(f, *hks, jobs=8):
    for hk in hks:
        f.ask(hk, 0)
        f.m.rooms[hk].jobs = jobs


def test_no_job_beyond_the_limit_and_new_ones_as_it_delivers(tmp_path):
    f = _held_to(Fleet(tmp_path, window=16))
    held = f.ask("5Works", 16)
    assert len(held) == 6
    assert f.ask("5Works", 16) == [] and f.m.board.refusal == "over_batch"
    f.deliver("5Works", held[:2])
    assert len(f.ask("5Works", 16)) == 2


def test_a_second_hotkey_gives_no_second_limit(tmp_path):
    f = _held_to(Fleet(tmp_path, window=16), coldkeys={"5Works": "cold", "5Twin": "cold"})
    f.m.admission.trust.verified("5Twin")
    assert len(f.ask("5Works", 4)) == 4 and len(f.ask("5Twin", 16)) == 2


def test_the_base_task_held_keeps_no_customers_job_from_its_miner(tmp_path):
    f = _held_to(Fleet(tmp_path, window=4))
    _base(f, 8)
    for n in range(6):
        job = f.m.board.job(f"b{n}")
        job.leased_by, job.leased_at, job.lease_expires = "5Works", f.clock.t, f.clock.t + 600
    assert len(f.ask("5Works", 16)) == 4, "the customers' jobs"
    assert f.ask("5Works", 16) == [] and f.m.board.refusal == "over_batch", "no more of the base task"


def test_no_job_is_kept_for_a_miner_at_its_limit(tmp_path):
    f = _held_to(Fleet(tmp_path, window=8))
    assert len(f.ask("5Works", 16)) == 6
    f.m.refill_once()
    assert len(f.ask("5New", 8)) == 2


def test_jobs_too_few_for_all_are_shared_whoever_calls_first(tmp_path):
    f = _only_ours(tmp_path, floor=100)
    _with_room(f, "5B", "5C")
    _base(f, 12)
    assert [len(f.ask(hk, 12)) for hk in ("5A", "5B", "5C")] == [4, 4, 4]


def test_the_one_that_holds_the_least_of_what_it_may_comes_first(tmp_path):
    f = _only_ours(tmp_path, floor=10)
    f.m.batches._may["5Big"] = 40.0, f.clock.t
    _with_room(f, "5Big", jobs=64)
    _base(f, 10)
    assert len(f.ask("5Small", 10)) == 2 and len(f.ask("5Big", 10)) == 8


def test_with_jobs_enough_for_all_none_is_kept(tmp_path):
    f = _only_ours(tmp_path, floor=100)
    _with_room(f, "5B", jobs=3)
    _base(f, 20)
    assert len(f.ask("5A", 17)) == 17 and len(f.ask("5B", 3)) == 3


@pytest.mark.parametrize("gone", ["late", "full", "small", "quiet", "limit"])
def test_no_job_is_kept_for_one_that_cannot_take_it(tmp_path, gone):
    f = _only_ours(tmp_path, floor=100)
    _with_room(f, "5B", jobs=0 if gone == "full" else 8)
    room = f.m.rooms["5B"]
    if gone == "late":
        room.at -= CALLS_S + 1
    elif gone == "small":
        room.context = 3
    elif gone == "quiet":
        f.m._silent["5B"] = f.clock.t, 0
    elif gone == "limit":
        f.m.batches.floor = 1
        f.m.batches._may["5A"] = 100.0, f.clock.t
        _base(f, 1, first=50)
        job = f.m.board.job("b50")
        job.leased_by, job.lease_expires = "5B", f.clock.t + 60
    _base(f, 8)
    assert len(f.ask("5A", 8)) == 8


@pytest.mark.parametrize("client, wait", [(True, CLIENT_WAIT_S), (False, BASE_WAIT_S)])
def test_a_job_nobody_called_for_is_anybodys(tmp_path, client, wait):
    f = _only_ours(tmp_path, floor=100)
    f.m.admission.trust.verified("5A")
    _with_room(f, "5Works")
    _base(f, 1, first=50)
    job = f.m.board.job("b50")
    job.leased_by, job.lease_expires = "5A", f.clock.t + 60
    if client:
        f.m.board.submit(SampleJob("c", (1, 2), 1, 4, 1.0, (), None, "ab" * 8), order="o1", job_class="elastic")
    else:
        _base(f, 1)
    assert f.ask("5A", 8) == [] and f.m.board.refusal is None, "told why, it would stay away for a while"
    f.clock.t += wait
    assert len(f.ask("5A", 8)) == 1


@pytest.mark.parametrize("holds, kept", [(8, True), (7, False)])
def test_a_customers_job_does_not_wait_behind_all_a_miner_near_its_limit_holds(tmp_path, holds, kept):
    f = _only_ours(tmp_path, floor=10)
    f.m.admission.trust.verified("5A")
    f.ask("5Works", 0)                             # its engine is full now
    _base(f, holds, first=50)
    for n in range(50, 50 + holds):
        job = f.m.board.job(f"b{n}")
        job.leased_by, job.lease_expires = "5A", f.clock.t + 600
    f.m.board.submit(SampleJob("c", (1, 2), 1, 4, 1.0, (), None, "ab" * 8), order="o1", job_class="elastic")
    f.clock.t += CLIENT_WAIT_S
    assert f.ask("5A", 8) == ([] if kept else ["c"])
    f.clock.t += KEPT_S - CLIENT_WAIT_S
    f.ask("5Works", 0)
    assert f.ask("5A", 8) == (["c"] if kept else [])


def test_a_conversation_stays_with_its_miner(tmp_path):
    f = _only_ours(tmp_path, floor=100)
    f.m.admission.trust.verified("5A")
    _with_room(f, "5Works")
    _base(f, 1, first=50)
    job = f.m.board.job("b50")
    job.leased_by, job.lease_expires = "5A", f.clock.t + 60
    turn = SampleJob("c", (1, 2), 1, 4, 1.0, (), None, "ab" * 8, turn=1, prev_miner="5A", prev_context_len=1)
    f.m.board.submit(turn, order="o1", job_class="elastic")
    assert f.ask("5A", 8) == ["c"]


def test_the_lowest_offer_comes_before_the_least_in_hand(tmp_path):
    f = _only_ours(tmp_path, floor=100)
    for hk in ("5Cheap", "5Dear"):
        f.m.admission.trust.verified(hk)
    f.m.compat_until = 0.0
    f.m.admission.first_to = 0.1
    f.m.admission.first = lambda hk: hk == "5Cheap"
    _with_room(f, "5Dear")
    _base(f, 1, first=50)
    job = f.m.board.job("b50")
    job.leased_by, job.lease_expires = "5Cheap", f.clock.t + 60
    f.m.board.submit(SampleJob("c", (1, 2), 1, 4, 1.0, (), None, "ab" * 8), order="o1", job_class="elastic")
    assert f.ask("5Cheap", 8) == ["c"]


def test_a_miners_space_holds_jobs_of_their_real_length(tmp_path):
    f = _only_ours(tmp_path, floor=1000)
    f.m.lengths.delivered(_of("", job_class="background"), [1] * KNOWN_SEQUENCES)
    _base(f, 20, samples=4)
    room = {"free_tokens": 60}                     # 18 tokens a job at most, 7 really, the margin included
    assert len(f.ask("5A", 20, **room)) == 8
    f.m.batches.mode = "observe"
    assert len(f.ask("5B", 20, **room)) == 3


def test_the_jobs_in_hand_have_their_room_before_they_write(tmp_path):
    f = _only_ours(tmp_path, floor=1000)
    f.m.lengths.delivered(_of("", job_class="background"), [1] * KNOWN_SEQUENCES)
    _base(f, 40, samples=4)                        # 7 tokens each, the margin included
    assert len(f.ask("5A", 6, free_tokens=60)) == 6
    assert len(f.ask("5A", 20, free_tokens=55)) == 2, "its engine has written little of them yet"
    assert f.ask("5A", 20, free_tokens=50) == []


def test_an_engine_first_seen_at_work_is_not_taken_for_a_small_one(tmp_path):
    f = _only_ours(tmp_path, floor=1000)
    f.m.lengths.delivered(_of("", job_class="background"), [1] * KNOWN_SEQUENCES)
    _base(f, 40, samples=4)
    f.ask("5A", 6, free_tokens=60)
    f.m.lengths._space.clear()
    assert len(f.ask("5A", 20, free_tokens=24)) == 3


@pytest.mark.parametrize("mode", ["observe", "off"])
def test_an_observed_limit_changes_nothing_and_says_so(tmp_path, monkeypatch, mode):
    f = _held_to(Fleet(tmp_path, window=16))
    f.m.batches.mode = mode
    _with_room(f, "5B")
    told = []
    monkeypatch.setattr(batch_module.logger, "info", lambda text, *args: told.append(text % args))
    assert len(f.ask("5Works", 16)) == 16
    assert any("observed, not refused" in line for line in told) == (mode == "observe")
    with pytest.raises(ValueError):
        HoldCap(clock=f.clock, mode="shadow")


def test_an_observed_market_counts_the_jobs_others_came_first_for(tmp_path):
    f = _only_ours(tmp_path, floor=100)
    f.m.batches.mode = "observe"
    _with_room(f, "5B", "5C")
    _base(f, 12)
    assert len(f.ask("5A", 12)) == 12 and f.m.batches._left == {"5A": 8}


def test_the_measures_are_saved_with_the_market(tmp_path):
    f = Fleet(tmp_path)
    f.m.batches._may["5Works"] = 600.0, f.clock.t
    f.m.lengths = Lengths()
    f.m.lengths.delivered(_of("o1"), [4] * KNOWN_SEQUENCES)
    f.m.save()
    again = f.market()
    assert again.batches.limit("5Works") == pytest.approx(600.0) and again.lengths.tokens(_of("o1")) == 4
