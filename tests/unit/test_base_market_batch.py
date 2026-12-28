"""What an operator may hold on a base market, by what it delivers; who a job just queued is for; how long jobs are."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from reliquary.base_market import batch as batch_module
from reliquary.base_market.batch import (AHEAD_S, FLOOR_SEQUENCES, KNOWN_SEQUENCES, SPAN_MIN_S,
                                         START_SEQUENCES, WINDOW_S, HoldCap, Lengths, rise)
from reliquary.base_market.runtime import CALLS_S, KEPT_S, BaseMarket
from reliquary.base_market.share import BASE_WAIT_S, CLIENT_WAIT_S
from reliquary.tinker_market.jobs import SampleJob
from tests.unit.test_base_market_deliveries import Fleet
from tests.unit.test_base_market_runtime import MODEL, REV, Clock


def sized(cap, hotkey, may):
    """``hotkey`` measured at ``may`` sequences, for as long as the test lasts."""
    cap._before[hotkey] = may
    cap._fade = lambda now: 1.0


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
    assert cap.limit("5A") == cap.limit("5B") == pytest.approx(2 * cap._may["5A"], rel=0.02)
    assert cap.limit("5Else") == FLOOR_SEQUENCES


def test_the_pace_of_short_answers_says_nothing_of_long_ones():
    clock = Clock()
    cap = HoldCap(clock=clock)
    _run(cap, clock, {"5A": (32, 45.0, 200, 0)}, seconds=1800.0)
    short = cap.limit("5A")
    _run(cap, clock, {"5A": (32, 45.0, 16000, 0)}, seconds=1800.0)
    assert cap.limit("5A") <= short


def test_a_limit_outlives_a_restart_for_as_long_as_a_measure_takes():
    clock = Clock()
    cap = HoldCap(clock=clock)
    _run(cap, clock, {"5A": (400, 20.0, 4000, 0)})
    limit = cap.limit("5A")
    again = HoldCap(clock=clock)
    again.restore(cap.snapshot())
    assert again.limit("5A") == pytest.approx(limit)
    clock.t += WINDOW_S / 2
    assert again.limit("5A") == pytest.approx(limit / 2)
    clock.t += WINDOW_S / 2
    assert again.limit("5A") == FLOOR_SEQUENCES


def test_a_hotkey_that_delivers_no_more_counts_for_no_more():
    """The highest pace was kept for hours: an engine whose work went round its hotkeys counted for each."""
    clock = Clock()
    cap = HoldCap(clock=clock, floor=0)
    _run(cap, clock, {"5A": (100, 20.0, 4000, 0)})
    busy = cap.measured("5A")
    clock.t += WINDOW_S / 2
    assert cap.measured("5A") == pytest.approx(busy / 2, rel=0.05)
    clock.t += WINDOW_S / 2 + 1
    assert cap.measured("5A") == 0.0


class _Tape:
    """The deliveries of a run, to play again under other hotkeys."""

    def __init__(self, clock):
        self.clock, self.played = clock, []

    def delivered(self, hotkey, leased_at, counts):
        self.played.append((self.clock.t, leased_at, counts))


@pytest.mark.parametrize("turn_s", [120.0, 300.0, 900.0, 3600.0])
@pytest.mark.parametrize("coldkeys", [True, False])
def test_an_engine_counts_once_however_many_keys_its_work_goes_round(turn_s, coldkeys):
    """5F7CYQMX, 28 December: 18 hotkeys, measured at 0.67 sequences per token a second; the others at 0.12 to 0.15."""
    clock = Clock()
    tape = _Tape(clock)
    _run(tape, clock, {"5E": (60, 20.0, 1500, 0)}, seconds=7200.0)
    keys = [f"5K{n}" for n in range(18)]
    measures = []
    for under in (lambda at: "5One", lambda at: keys[int((at - tape.played[0][0]) // turn_s) % len(keys)]):
        clock.t = tape.played[0][0] - 1.0
        cap = HoldCap(clock=clock, floor=0, coldkey_of=(lambda hk: None) if coldkeys else (lambda hk: "cold"))
        for at, leased_at, counts in tape.played:
            clock.t = at
            cap.delivered(under(at), leased_at, counts)
        measures.append(sum(cap.measured(o) for o in {cap.operator(hk) for hk in ["5One", *keys]}))
    assert measures[0] > 0 and measures[1] == pytest.approx(measures[0], rel=0.01)


def test_what_was_delivered_before_a_restart_makes_nobody_smaller():
    """Production, 26 December: a miner that ran over a hundred sequences was held to 19 after a restart."""
    clock = Clock()
    whole, fresh = HoldCap(clock=clock), HoldCap(clock=clock)
    _run(whole, clock, {"5A": (60, 20.0, 4000, 0)}, seconds=1800.0)
    _run(fresh, clock, {"5A": (60, 20.0, 4000, 0)}, seconds=1100.0)
    assert fresh.limit("5A") >= 4 * 60


def test_the_time_before_the_first_delivery_known_does_not_count():
    clock = Clock()
    cap = HoldCap(clock=clock, floor=0)
    leased_at, start = clock.t - 1000.0, clock.t
    for n in range(60):
        clock.t = start + 10.0 * n
        cap.delivered("5A", leased_at, [1500] * 4)
    clock.t = start + 600.0
    assert cap.measured("5A") == pytest.approx(240 / 600.0 * (AHEAD_S + 100.0))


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


def _wrote(lengths, order, counts, hotkey="5Else", seconds=60.0, **kw):
    lengths.delivered(_of(order, **kw), counts, hotkey, seconds)


def test_a_job_counts_for_what_its_order_really_writes_once_known():
    lengths = Lengths()
    for n in range(KNOWN_SEQUENCES // 4):
        assert lengths.tokens(_of("o1")) == 16384, n
        _wrote(lengths, "o1", [1000, 2000, 3000, 6000])
    assert lengths.tokens(_of("o1")) == pytest.approx(3000)
    assert lengths.tokens(_of("o1", max_tokens=500)) == 500
    assert lengths.tokens(_of("o2")) == 16384, "each order its own"
    again = Lengths()
    again.restore(lengths.snapshot())
    assert again.tokens(_of("o1")) == pytest.approx(3000)
    for _ in range(1000):
        _wrote(lengths, "o1", [9000] * 4)
    assert lengths.tokens(_of("o1")) == pytest.approx(9000, rel=0.01), "it follows"


def test_a_miners_speed_is_what_its_jobs_really_last():
    lengths = Lengths()
    _wrote(lengths, "o1", [100, 100, 100, 1700], hotkey="5A", seconds=50.0)
    assert lengths.speed("5A") == 10.0, "a job of 500 tokens a sequence lasts 50 s, its longest in it"


def test_the_base_tasks_orders_are_one():
    lengths = Lengths()
    _wrote(lengths, "shard1", [4000] * KNOWN_SEQUENCES, job_class="background")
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


def _clients(f, n, first=0):
    """``n`` customers' jobs, just queued."""
    for i in range(first, first + n):
        f.m.board.submit(SampleJob(f"c{i}", (1, 2), 1, 4, 1.0, (), None, "ab" * 8), order="o1", job_class="elastic")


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
    sized(f.m.batches, "5Big", 40.0)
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
        sized(f.m.batches, "5A", 100.0)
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
    (_clients if client else _base)(f, 1, first=50)
    job = f.m.board.job("c50" if client else "b50")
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
    _clients(f, holds, first=50)
    for n in range(50, 50 + holds):
        job = f.m.board.job(f"c{n}")
        job.leased_by, job.lease_expires = "5A", f.clock.t + 600
    f.m.board.submit(SampleJob("c", (1, 2), 1, 4, 1.0, (), None, "ab" * 8), order="o1", job_class="elastic")
    f.clock.t += CLIENT_WAIT_S
    assert f.ask("5A", 8) == ([] if kept else ["c"])
    f.clock.t += KEPT_S - CLIENT_WAIT_S
    f.ask("5Works", 0)
    assert f.ask("5A", 8) == (["c"] if kept else [])


@pytest.mark.parametrize("base", [1, 9, 40])
def test_the_base_task_a_miner_runs_costs_it_no_customers_job(tmp_path, base):
    """A miner, 28 December: with a card full of the base task it came after the others; it ran 60 sequences of 256."""
    f = _only_ours(tmp_path, floor=10)
    for hk in ("5A", "5Works"):
        f.m.admission.trust.verified(hk)
    _with_room(f, "5Works")
    _base(f, base, first=50)
    for n in range(50, 50 + base):
        job = f.m.board.job(f"b{n}")
        job.leased_by, job.lease_expires = "5A", f.clock.t + 600
    _clients(f, 1, first=90)
    job = f.m.board.job("c90")
    job.leased_by, job.lease_expires = "5Works", f.clock.t + 600
    _clients(f, 1)
    assert f.ask("5A", 8) == ["c0"], "5Works holds a customer's job, 5A none"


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


def test_a_miners_space_holds_jobs_of_their_real_length(tmp_path):
    f = _only_ours(tmp_path, floor=1000)
    _wrote(f.m.lengths, "", [1] * KNOWN_SEQUENCES, job_class="background")
    _base(f, 20, samples=4)
    room = {"free_tokens": 60}                     # 18 tokens a job at most, 7 really, the margin included
    assert len(f.ask("5A", 20, **room)) == 8
    f.m.batches.mode = "observe"
    assert len(f.ask("5B", 20, **room)) == 3


# ---- the room an engine has left ----------------------------------------------------------------------------------

def test_jobs_leased_together_take_their_full_length_and_those_at_work_make_room_for_one_another():
    assert rise([(100.0, 0.0, 60.0)] * 5) == pytest.approx(500.0), "just leased: none ends before the others are done"
    assert rise([(100.0, 50.0, 30.0)] * 5) == pytest.approx(250.0)
    at_work = [(100.0, 100.0 * n / 50, 60.0 * (1 - n / 50)) for n in range(50)]
    assert rise(at_work) < 0.05 * sum(tokens for tokens, *_ in at_work)
    assert rise([(100.0, 100.0, 0.0)] * 5) == 0.0 == rise([]), "as long as it should be: what is free shows it"
    assert rise([(100.0, 90.0, 6.0), (100.0, 0.0, 60.0)]) == pytest.approx(20.0), "the first gives its 90 back"


ROOM, LASTS_S = 462, 69.0       # what a job of ``_known`` takes, the margin included, and how long


def _known(tmp_path):
    """Jobs of 4 sequences of 100 tokens that may write 16,384: 5A ends one in a minute, and its lease is for 35."""
    f = _only_ours(tmp_path, floor=1000)
    f.m.admission.trust.start_units = 1e12
    _wrote(f.m.lengths, "", [100] * KNOWN_SEQUENCES, hotkey="5A", seconds=60.0, job_class="background")
    _long(f, 60)
    return f


def _long(f, n, first=0):
    for i in range(first, first + n):
        f.m.board.submit(SampleJob(f"b{i}", (1, 2), 4, 16384, 1.0, (), None, "ab" * 8), order="o1",
                         job_class="background")


def _ends(f, hotkey, job_id):
    f.m.board.submit_result(hotkey, job_id, [{"tokens": [1] * 100, "logprobs": [0.0] * 100, "stop_reason": "stop"}] * 4)


def test_the_jobs_in_hand_have_their_room_before_they_write(tmp_path):
    f = _known(tmp_path)
    assert len(f.ask("5A", 6, free_tokens=8 * ROOM)) == 6
    assert len(f.ask("5A", 20, free_tokens=8 * ROOM)) == 2, "its engine has written nothing of them yet"
    assert f.ask("5A", 20, free_tokens=8 * ROOM) == []


def _works(f, engines=1, space=30 * ROOM, told=None):
    """The tokens in each of 5A's ``engines`` of ``space``, on the mean and at the most, once at work. They say what
    is free, or always ``told``."""
    held, used, taken = [{} for _ in range(engines)], [[] for _ in range(engines)], 0
    for second in range(900):
        f.clock.t += 1.0
        for mine, seen in zip(held, used):
            for job in [job for job, (at, lasts) in mine.items() if f.clock.t - at >= lasts]:
                del mine[job]
                _ends(f, "5A", job)
            _long(f, max(0, 40 - sum(j.leased_by is None for j in f.m.board._jobs.values())), first=10_000 + taken)
            seen.append(sum(ROOM * (f.clock.t - at) / LASTS_S for at, _ in mine.values()))
            for job in f.ask("5A", 64, free_tokens=max(0, int(space - seen[-1])) if told is None else told):
                taken += 1                          # from half to one and a half times as long
                mine[job] = f.clock.t, LASTS_S * (0.5 + taken * 7 % 11 / 10)
    return [(sum(seen[300:]) / 600 / space, max(seen) / space) for seen in used]


def test_an_engine_at_work_is_kept_full(tmp_path):
    """Each job in hand counted for its whole length until its delivery, an engine stayed 40 % full."""
    (mean, most), = _works(_known(tmp_path))
    assert mean > 0.7 and most < 1.25, "the longest of those leased together at first: its engine starts one over"


def test_an_engine_that_always_says_the_same_gets_no_more(tmp_path):
    (mean, most), = _works(_known(tmp_path), told=30 * ROOM)
    assert mean < 1.0 and most < 1.25


def test_two_engines_on_one_hotkey_both_get_work(tmp_path):
    works = _works(_known(tmp_path), engines=2)
    assert all(mean > 0.4 and most < 1.25 for mean, most in works)


DOCUMENT = 1000 + 115           # a job of ``_documents``: its prompt, its answer and the margin


def _documents(f, n, prompt=1000):
    for i in range(n):
        f.m.board.submit(SampleJob(f"d{i}", (1,) * prompt, 1, 16384, 1.0, (), None, "ab" * 8), order="o1",
                         job_class="background")


def test_a_long_prompt_already_in_the_engine_is_not_counted_again(tmp_path):
    f = _known(tmp_path)
    f.m.board._jobs.clear()
    _documents(f, 8)
    assert len(f.ask("5A", 3, free_tokens=4 * DOCUMENT)) == 3
    f.clock.t += 5.0
    assert len(f.ask("5A", 8, free_tokens=4 * DOCUMENT - 3 * 1000)) == 1, "the three prompts are in what is not free"
    assert f.ask("5A", 8, free_tokens=4 * DOCUMENT - 4 * 1000) == []


def test_a_long_prompt_still_to_read_has_its_room(tmp_path):
    f = _known(tmp_path)
    f.m.board._jobs.clear()
    _documents(f, 12)
    assert len(f.ask("5A", 3, free_tokens=4 * DOCUMENT)) == 3
    f.clock.t += 5.0
    assert len(f.ask("5A", 9, free_tokens=4 * DOCUMENT)) == 1, "its engine has read none of the three"
    f.clock.t += LASTS_S / 2
    assert f.ask("5A", 9, free_tokens=4 * DOCUMENT) == [], "nor of the four: they wait in its queue"


def test_an_engine_that_lost_its_jobs_waits_for_them_no_longer_than_they_should_last(tmp_path):
    f = _known(tmp_path)
    lost = f.ask("5A", 20, free_tokens=8 * ROOM)
    f.clock.t += LASTS_S + 1.0                      # it started again, empty
    assert len(lost) == 8 == len(f.ask("5A", 20, free_tokens=8 * ROOM))
    assert all(f.m.board.job(job).leased_by == "5A" for job in lost), "their leases still run"


def test_the_time_to_read_a_long_prompt_is_in_what_a_job_lasts(tmp_path):
    f = _known(tmp_path)
    f.m.board._jobs.clear()
    _documents(f, 4, prompt=40_000)
    assert len(f.ask("5A", 4, free_tokens=2 * 40_115)) == 2
    f.clock.t += LASTS_S + 10.0
    assert f.ask("5A", 4, free_tokens=2 * 40_115) == [], "20 seconds more to read them"
    f.clock.t += 10.0
    assert len(f.ask("5A", 4, free_tokens=2 * 40_115)) == 2


def test_before_its_first_delivery_a_miners_jobs_keep_their_room_for_their_lease(tmp_path):
    f = _known(tmp_path)
    f.m.lengths._speed.clear()
    lost = f.ask("5A", 20, free_tokens=8 * ROOM)
    f.clock.t += LASTS_S + 1.0
    assert len(lost) == 8 and f.ask("5A", 20, free_tokens=8 * ROOM) == []


def test_the_jobs_in_hand_keep_their_room_when_the_market_starts_again(tmp_path):
    f = _known(tmp_path)
    assert len(f.ask("5A", 6, free_tokens=8 * ROOM)) == 6
    f.m.save()
    f.m = f.market()
    f.m.batches.floor, f.m.admission.trust.start_units = 1000, 1e12
    assert len(f.ask("5A", 20, free_tokens=8 * ROOM)) == 2


# ---- jobs of any size ---------------------------------------------------------------------------------------------

def test_under_its_limit_a_miner_takes_a_job_of_any_size_and_those_behind_it(tmp_path):
    f = _only_ours(tmp_path, floor=10)
    _base(f, 6)
    assert len(f.ask("5A", 6)) == 6
    _base(f, 1, first=100, samples=8)
    f.clock.t += 1.0
    _base(f, 3, first=200)
    assert f.ask("5A", 1) == ["b100"], "the big one first: it waits for no one else"
    assert f.ask("5A", 8) == [] and f.m.board.refusal == "over_batch"
    assert sorted(f.ask("5B", 8)) == ["b200", "b201", "b202"]


def _holding(tmp_path, **held):
    """A base market whose miners hold ``held`` sequences of the base task, with room for more."""
    f = _only_ours(tmp_path, floor=10_000)
    for i, (hk, n) in enumerate(held.items()):
        _base(f, n, first=1000 * i)
        assert len(f.ask(f"5{hk}", n)) == n
    f.clock.t += 1.0
    return f


def test_a_big_job_goes_to_the_one_that_holds_less_when_it_may_take_it(tmp_path):
    f = _holding(tmp_path, A=9, B=8)
    f.m.batches.floor = 10
    _with_room(f, "5B")
    _base(f, 1, first=9000, samples=8)
    assert f.ask("5A", 8) == [] and f.m.board.refusal is None, "left for 5B, that holds 8 of its 10"
    assert f.ask("5B", 8) == ["b9000"]


def test_a_big_job_is_not_left_for_one_at_its_limit(tmp_path):
    f = _holding(tmp_path, A=20, B=40)
    f.m.batches.floor = 32
    sized(f.m.batches, "5B", 40.0)
    _with_room(f, "5B")
    _base(f, 1, first=9000, samples=8)
    assert f.ask("5A", 8) == ["b9000"]


@pytest.mark.parametrize("mode", ["enforce", "observe", "off"])
def test_no_more_deliveries_are_kept_than_the_measure_reads(mode):
    clock = Clock()
    cap = HoldCap(clock=clock, mode=mode)
    for _ in range(200):
        clock.t += 60.0
        cap.delivered("5A", clock.t - 30.0, [100])
    assert len(cap._jobs["5A"]) <= WINDOW_S / 60.0 + 1


@pytest.mark.parametrize("mode", ["enforce", "observe", "off"])
def test_the_market_takes_the_setting_and_the_coldkeys_it_is_given(tmp_path, mode):
    m = BaseMarket(MODEL, REV, state_dir=tmp_path, read_tasks=None, make_order=None, factors=None, vocab_size=100,
                   ceiling_usd=0.5, usd_per_alpha=1.0, miner_alpha_per_period=100.0, batch_limit=mode,
                   coldkey_of={"5A": "cold", "5B": "cold"}.get)
    assert (m.batches.on, m.batches.enforced) == (mode != "off", mode == "enforce")
    assert m.batches.operator("5A") == m.batches.operator("5B") == "cold" and m.batches.operator("5C") == "5C"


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
    f.m.batches._before["5Works"] = 600.0
    f.m.lengths = Lengths()
    _wrote(f.m.lengths, "o1", [4] * KNOWN_SEQUENCES, hotkey="5Works", seconds=2.0)
    f.m.save()
    again = f.market()
    assert again.batches.limit("5Works") == pytest.approx(600.0) and again.lengths.tokens(_of("o1")) == 4
    assert again.lengths.speed("5Works") == 2.0 and again.lengths.speed("5New") is None
