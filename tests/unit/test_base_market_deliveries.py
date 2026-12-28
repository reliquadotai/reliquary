"""Per-base market: a miner is counted on for as many customers' jobs as it has delivered beyond those it let go. Any
more are kept a while for the miners that have room and are counted on for them; held, they leave their places in the
order's window."""
from __future__ import annotations

import asyncio
from collections import deque
from itertools import count
from types import SimpleNamespace

import pytest

from reliquary.base_market import trust
from reliquary.base_market.batch import Lengths
from reliquary.base_market.orders import UNSERVED_SPEND_S
from reliquary.base_market.runtime import CALLS_S, BaseMarket, OrderRuntime
from reliquary.base_market.trust import LATE_S
from reliquary.tinker_market.jobs import SampleJob
from tests.unit.test_base_market_runtime import MODEL, REV, SEQ, Clock, F, _auth, _task


def _job(job_id, **kw):
    return SampleJob(job_id, (1, 2), 1, 4, 1.0, (), None, "ab" * 8, **kw)


class Fleet:
    """Orders with endless jobs of 4.2 units (6 tokens of an engine's space, a lease of 60.5 s), ``window`` of each on
    the board, and miners served without an offer. ``5Works`` has delivered 32 jobs; its engine is full, and it stays
    in contact. ``5New`` and ``5Newer`` delivered some so long ago that they are counted on for nothing; any other
    miner has never had a customer's job."""

    def __init__(self, tmp_path, window=4, orders=("o1",), roomless=True):
        self.clock, self.dir, self.orders, ids = Clock(), tmp_path, orders, count()
        self.source = SimpleNamespace(
            window_jobs=window, deadline_at=self.clock.t + 3600.0, drained=lambda: False, snapshot=lambda: {},
            progress=lambda: {"remaining_units": 1e6}, on_delivered=lambda job, result: [],
            on_job_failed=lambda job, reason: None, pending_jobs=lambda n: [_job(f"j{next(ids)}") for _ in range(n)])
        self.m = self.market()
        if not roomless:                    # the room of a customer's job, as before 28 December, or with no limit on
            self.m.board._roomless = lambda: False
        self.m.refill_once()
        for _ in range(32 // window):
            self.deliver("5Works", self.ask("5Works", window))
        self.m.lengths = Lengths()          # 6 tokens a job, as long as it may be (test_base_market_batch.py)
        self.ended(0)
        self.ask("5Works", 0)
        for hk in ("5New", "5Newer"):
            self.m.admission.trust._work[hk] = trust.Work(at=self.clock.t, gave=1.0)

    def market(self):
        async def read():
            return {o: _task(o) for o in self.orders}

        m = BaseMarket(MODEL, REV, state_dir=self.dir, read_tasks=read, factors=F, vocab_size=100, ceiling_usd=0.50,
                       usd_per_alpha=1.0, miner_alpha_per_period=100.0, pay_mode="on", family=None, clock=self.clock,
                       make_order=lambda task: OrderRuntime(task, _auth("x"), kind="order", source=self.source))
        asyncio.run(m.refresh())
        return m

    def ask(self, hk, n, free_tokens=1000, **engine):
        return [j["job_id"] for j in self.m.board.lease(hk, max_jobs=n, free_tokens=free_tokens, **engine)]

    def deliver(self, hk, job_ids):
        for job_id in job_ids:
            self.m.board.submit_result(hk, job_id, SEQ)
        self.m.refill_once()

    def wait(self, seconds, *hks):
        """``5Works`` and ``hks`` call meanwhile, their engines full."""
        while seconds > 0:
            self.clock.t += min(50, seconds)
            seconds -= 50
            for hk in ("5Works", *hks):
                self.ask(hk, 0)
        self.m.refill_once()

    def ended(self, n):
        """``5Works`` ended ``n`` jobs of one sequence in the last five minutes."""
        self.m._rates["5Works"] = deque([(self.clock.t, 0.0, 1, 1)] * n)

    def board(self):
        return len(self.m.board._jobs)


# ---- the jobs a miner cannot be counted on for are kept a while for the others -----------------------------------

def test_a_customers_job_goes_first_to_a_miner_that_can_be_counted_on_and_has_room(tmp_path):
    f = Fleet(tmp_path)
    f.deliver("5Works", f.ask("5Works", 8))               # room for four more, and four more come
    assert f.ask("5New", 8) == [] and f.m.board.refusal is None, "told why, it would stay away for a while"
    assert len(f.ask("5Works", 8)) == 4


@pytest.mark.parametrize("room", [{"n": 6}, {"n": 8, "free_tokens": 36}])
def test_no_more_jobs_are_kept_than_it_has_room_for(tmp_path, room):
    f = Fleet(tmp_path, roomless=False)
    f.deliver("5Works", f.ask("5Works", **room))          # four, and room for two more
    assert len(f.ask("5New", 8)) == 2 and f.ask("5Newer", 8) == []


def _two_with_the_same_record(f, units):
    for hk in ("5A", "5B"):
        f.m.admission.trust._work[hk] = trust.Work(delivered=units, at=f.clock.t)
        f.ask(hk, 0)
        f.m.rooms[hk].jobs = 8


def test_two_miners_with_the_same_record_share_the_jobs_beyond_it(tmp_path):
    f = Fleet(tmp_path, window=8)
    _two_with_the_same_record(f, 9.0)                     # two jobs
    assert f.ask("5New", 8) == [], "whatever they are counted on for, it is more than for this one"
    assert len(f.ask("5A", 8)) == 4 and len(f.ask("5B", 8)) == 4


def test_two_miners_with_the_same_record_do_not_wait_for_each_other(tmp_path):
    f = Fleet(tmp_path, window=1)
    _two_with_the_same_record(f, 1.0)                     # not even one job
    assert len(f.ask("5A", 8)) == 1


@pytest.mark.parametrize("holds, kept", [(None, 1), ("elastic", 0), ("background", 0)])
def test_only_an_idle_miner_has_room_for_one_job_of_any_size(tmp_path, holds, kept):
    f = Fleet(tmp_path, roomless=False)
    f.deliver("5Works", f.ask("5Works", 8, free_tokens=5))
    f.m._rates.clear()
    if holds is not None:
        f.m.board.submit(_job("held"), order="o1", job_class=holds)
        job = f.m.board.job("held")
        job.leased_by, job.lease_expires = "5Works", f.clock.t + 60
    assert len(f.ask("5New", 8)) == 4 - kept


def test_the_room_of_every_miner_counted_on_is_seen(tmp_path):
    f = Fleet(tmp_path)
    for _ in range(2):
        f.deliver("5Other", f.ask("5Other", 4))
    f.deliver("5Other", f.ask("5Other", 6))               # room for two more; 5Works, seen first, has none
    f.m._rates.clear()
    assert len(f.ask("5New", 8)) == 2


def test_a_miner_that_calls_no_more_has_no_room(tmp_path):
    f = Fleet(tmp_path)
    f.deliver("5Works", f.ask("5Works", 8))
    f.clock.t += CALLS_S
    assert f.ask("5New", 8) == []
    f.clock.t += 1
    assert len(f.ask("5New", 8)) == 4


def test_a_job_that_a_miner_with_room_does_not_take_is_kept_no_longer(tmp_path):
    f = Fleet(tmp_path)
    f.deliver("5Works", f.ask("5Works", 8))
    f.clock.t += 61
    f.m.board.note_contact("5Works")
    f.m.rooms["5Works"].at = f.clock.t
    assert len(f.ask("5New", 8)) == 4


def test_jobs_too_big_for_the_engine_that_asks_are_checked_once(tmp_path):
    """On a full board a check of each would take a tenth of a second."""
    f, checked = Fleet(tmp_path, roomless=False), []
    assert len(f.ask("5New", 1)) == 1
    f.m._awaits = lambda job, rooms, **kw: checked.append(job)
    assert f.ask("5New", 8, free_tokens=5) == [] and len(checked) == 1


@pytest.mark.parametrize("ended, kept", [([60], 0), ([10] * 6, 1), ([1] * 60, 4)])      # the sequences of each job
def test_no_more_jobs_are_kept_for_a_busy_miner_than_it_should_end_in_time(tmp_path, ended, kept):
    f = Fleet(tmp_path)
    f.m._rates.clear()
    assert len(f.ask("5Works", 4)) == 4
    for i, n in enumerate(ended):
        f.m.board.submit(SampleJob(f"batch{i}", (1, 2), n, 4, 1.0, (), None, "ab" * 8), order="o1", job_class="elastic")
    batches = f.ask("5Works", len(ended), free_tokens=None)
    f.ask("5Works", 0)
    for job_id, n in zip(batches, ended):
        f.m.board.submit_result("5Works", job_id, SEQ * n)
    f.source.window_jobs = 8
    f.m.refill_once()
    assert len(f.ask("5New", 8)) == 4 - kept


@pytest.mark.parametrize("most, kept", [(5, False), (6, True)])
def test_a_job_is_not_kept_for_a_busy_miner_whose_engine_is_too_small_for_it(tmp_path, most, kept):
    f = Fleet(tmp_path)
    f.m.rooms.clear()
    for free_tokens in (0, most, 0):
        f.ask("5Works", 0, free_tokens=free_tokens)
    f.ended(60)
    assert (f.ask("5New", 8) == []) == kept


@pytest.mark.parametrize("lease_s, kept_s", [(60.0, 60), (3990.0, 200)])      # a minute, or a twentieth of the lease
def test_a_job_waits_for_a_busy_miner_that_should_have_room_in_time(tmp_path, lease_s, kept_s):
    f = Fleet(tmp_path)
    f.m.board.lease_s = lease_s
    f.ended(60)       # over five minutes: a sequence every five seconds
    assert f.ask("5New", 8) == []
    f.wait(kept_s - 11)
    assert len(f.ask("5New", 8)) == 2, "it should end two more sequences by then"
    f.wait(11)
    assert len(f.ask("5New", 8)) == 2


def test_a_job_that_came_back_is_kept_again(tmp_path):
    f = Fleet(tmp_path, window=1)
    f.ended(60)
    [job] = f.ask("5Works", 1)
    f.m.board.job(job).leased_by = "5Lost"
    f.wait(65)
    assert f.m.board.job(job).leased_by is None and f.ask("5New", 1) == []
    f.wait(60)
    assert f.ask("5New", 1) == [job]


@pytest.mark.parametrize("waited_s, kept", [(980, True), (1010, False)])
def test_a_job_that_came_back_is_kept_for_a_quarter_of_its_lease(tmp_path, waited_s, kept):
    f = Fleet(tmp_path, window=1)
    [job] = f.ask("5Lost", 1)
    f.wait(65)
    f.m.board.lease_s = 3990.0
    f.wait(waited_s)
    f.ended(6000)     # it should have room at any moment
    assert f.ask("5New", 1) == ([] if kept else [job])


@pytest.mark.parametrize("has_room, kept", [("5Works", True), ("5Other", False)])
def test_a_job_that_came_back_goes_first_to_a_miner_that_has_delivered_some(tmp_path, has_room, kept):
    f = Fleet(tmp_path, window=1)
    for hk in ("5Verified", "5Other"):                    # counted on for any other job
        f.m.admission.trust.verified(hk)
    [job] = f.ask("5Lost", 1)
    f.wait(65, "5Other")
    f.m.rooms[has_room].jobs = 1
    assert f.ask("5Verified", 1) == ([] if kept else [job])


@pytest.mark.parametrize("mine, others, holds, kept", [(1.0, 2.0, 0, True), (2.0, 1.0, 0, False), (0.0, 1.0, 1, True)])
def test_a_job_that_came_back_goes_to_the_one_with_more_deliveries(tmp_path, mine, others, holds, kept):
    """Their first verified work counts for neither."""
    f = Fleet(tmp_path, window=1 + holds)
    f.m.board.lease_s = 3990.0
    assert len(f.ask("5Other", holds)) == holds
    f.m.board.lease_s = 60.0
    [job] = f.ask("5Lost", 1)
    f.wait(65, "5Other")
    for hk, units in (("5New", mine), ("5Other", others)):
        f.m.admission.trust.verified(hk)
        f.m.admission.trust.delivered(hk, units, f.clock.t)
    f.m.rooms["5Other"].jobs = 8
    assert (job not in f.ask("5New", 8)) == kept


@pytest.mark.parametrize("delivers, leases, kept", [(True, 1, True), (True, 2, True), (False, 1, False)])
def test_a_job_that_came_back_goes_first_to_a_miner_that_has_delivered_since(tmp_path, delivers, leases, kept):
    """Since its first lease: what was delivered before does not count, however much it was."""
    f = Fleet(tmp_path, window=1)
    f.m.admission.trust.delivered("5Before", 1e6, f.clock.t)
    f.wait(50, "5Before")
    for i in range(leases):
        [job] = f.ask(f"5Lost{i}", 1)
        if delivers and i == 0:
            f.m.admission.trust.delivered("5Works", 1.0, f.clock.t)
        f.wait(65, "5Before")
    f.m.rooms["5Works"].jobs = 1
    assert (f.ask("5Before", 1) != [job]) == kept


def test_a_miner_first_takes_as_many_jobs_as_it_has_delivered(tmp_path):
    f = Fleet(tmp_path, window=8)
    f.deliver("5Once", f.ask("5Once", 3))                 # nobody else had room
    f.ask("5Works", 0)
    f.ended(60)
    assert len(f.ask("5Once", 8)) == 3 and f.ask("5Once", 8) == [] and f.ask("5New", 8) == []


def test_a_miner_alone_takes_more_jobs_than_it_has_delivered(tmp_path):
    f = Fleet(tmp_path, window=3)
    f.deliver("5Once", f.ask("5Once", 8))                 # its own room keeps nothing from it
    f.source.window_jobs = 8
    f.m.refill_once()
    assert len(f.ask("5Once", 8)) == 8


def test_a_miner_with_verified_work_first_takes_a_few_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(trust, "CREDIT_UNITS", 9.0)       # two jobs
    f = Fleet(tmp_path)
    f.deliver("5Works", f.ask("5Works", 8))
    f.m.admission.trust.verified("5New")
    assert len(f.ask("5New", 8)) == 2


def test_a_new_miner_gets_one_customers_job_at_a_time_until_its_first_verified_work(tmp_path):
    f = Fleet(tmp_path)
    f.deliver("5Works", f.ask("5Works", 8))               # room for four more
    first = f.ask("5First", 8)
    assert len(first) == 1 and f.ask("5First", 8) == [] and len(f.ask("5Second", 8)) == 1
    for _ in range(2):
        f.deliver("5First", first)
        f.wait(1, "5Works")                               # its record is worth a little less than one job by now
        _new_jobs(f)
        first = f.ask("5First", 1)
        assert len(first) == 1, "it holds none: one more, whatever room the others have"
    f.deliver("5First", first)
    f.m.admission.trust.failed("5First")
    _new_jobs(f)
    assert f.ask("5First", 8) == [], "after a confirmed failure, it comes after the others"
    f.wait(61, "5First")
    f.deliver("5First", f.ask("5First", 1))
    f.wait(1, "5Works", "5First")
    _new_jobs(f)
    assert f.ask("5First", 8) == [], "and goes on so until its next verified work"


@pytest.mark.parametrize("delivered", [False, True])
def test_a_new_miner_that_lets_its_first_job_go_comes_after_the_others(tmp_path, delivered):
    f = Fleet(tmp_path)
    f.deliver("5Works", f.ask("5Works", 8))
    first = f.ask("5First", 8)
    f.wait(61, "5First")
    if delivered:
        assert set(first) < set(back := f.ask("5Works", 8))
        f.deliver("5Works", back)
    _new_jobs(f, but=first)
    assert f.ask("5First", 8) == []


@pytest.mark.parametrize("why", ["came back", "an agent's turn", "a run's next turn", "a long lease", "it is quiet",
                                 "it failed"])
def test_what_a_new_miner_does_not_get_first(tmp_path, why):
    f = Fleet(tmp_path)
    f.deliver("5Works", f.ask("5Works", 8))
    for job in f.m.board._jobs.values():
        if why == "came back":
            job.let_go = [["5Other", f.clock.t, f.clock.t]]
            f.m.admission.trust.delivered("5Works", 1.0, f.clock.t)
        elif why == "an agent's turn":
            job.episode_id = "e1"
        elif why == "a run's next turn":
            job.turn = 1                                  # through the gateway: no episode, its miner gone
    if why == "it failed":
        f.m.admission.trust.failed("5First")              # on the base task: it never had a customers' job
    if why == "a long lease":
        f.m.board.lease_s = 1199.6                        # over 20 minutes with the time for the tokens
    elif why == "it is quiet":
        f.m._silent["5First"] = f.clock.t, 0
    assert f.ask("5First", 8) == [] and len(f.ask("5Works", 8)) == 4


def test_a_new_miner_gets_a_job_with_a_lease_of_twenty_minutes(tmp_path):
    f = Fleet(tmp_path)
    f.deliver("5Works", f.ask("5Works", 8))
    f.m.board.lease_s = 1199.4
    assert len(f.ask("5First", 8)) == 1


@pytest.mark.parametrize("max_context, got", [(1000, "base"), (999, "a customer's")])
def test_a_new_miner_starts_with_the_base_task_if_it_may_take_it(tmp_path, max_context, got):
    f = Fleet(tmp_path)
    f.deliver("5Works", f.ask("5Works", 8))
    f.m.board.submit(SampleJob("base", (1, 2), 1, 998, 1.0, (), None, "ab" * 8), order="o1", job_class="background")
    jobs = f.ask("5First", 8, free_tokens=None, max_context=max_context)
    assert len(jobs) == 1 and (jobs == ["base"]) == (got == "base")


def test_the_next_turn_goes_to_the_miner_that_holds_its_context(tmp_path):
    f = Fleet(tmp_path)
    f.deliver("5Works", f.ask("5Works", 8))
    f.m.board.submit(_job("turn", episode_id="e1", turn=1, prev_miner="5New"), order="o1", job_class="pressed")
    assert f.ask("5New", 8) == ["turn"]


def test_a_turn_that_came_back_is_kept_for_nobody(tmp_path):
    """``submit_and_wait`` gives up on it a second after its lease."""
    f = Fleet(tmp_path, window=1)
    f.source.window_jobs = 0
    f.deliver("5Works", f.ask("5Works", 1))

    async def go():
        turn = _job("turn", episode_id="e1", turn=0, order_id="o1", job_class="pressed")
        wait = asyncio.create_task(f.m.submit_and_wait("o1", turn, 0.05))
        await asyncio.sleep(0.01)
        assert f.ask("5Slow", 1) == ["turn"]
        f.m.board.job("turn").lease_expires = f.clock.t
        await asyncio.sleep(0.1)                          # past the timeout: it is awaited to the end of its lease
        f.clock.t += 1
        f.m.admission.trust.delivered("5Works", 1.0, f.clock.t)
        f.ended(60)                                       # it should have room for the turn in time
        f.ask("5Works", 0)
        assert f.ask("5New", 1) == ["turn"]
        f.m.board.submit_result("5New", "turn", SEQ)
        return await wait

    assert asyncio.run(go()).miner == "5New"


def test_the_base_tasks_jobs_are_kept_for_nobody(tmp_path):
    f = Fleet(tmp_path)
    f.deliver("5Works", f.ask("5Works", 16))              # room for twelve more
    f.m.board.submit(_job("base"), order="o1", job_class="background")
    assert f.ask("5New", 8) == ["base"]


def test_no_job_is_kept_for_a_miner_without_a_record(tmp_path):
    f = Fleet(tmp_path)
    f.source.window_jobs = 0
    f.deliver("5Works", f.ask("5Works", 4))
    assert f.ask("5New", 8) == [], "nothing to lease, and room for eight"
    f.source.window_jobs = 4
    f.m.refill_once()
    assert len(f.ask("5Newer", 8)) == 4


@pytest.mark.parametrize("engine, kept", [({}, False), ({"max_context": 6, "max_images": 1}, True),
                                          ({"max_context": 5, "max_images": 1}, False), ({"max_context": 6}, False)])
def test_a_job_is_kept_for_an_engine_that_can_take_it(tmp_path, engine, kept):
    f = Fleet(tmp_path, window=1)
    f.deliver("5Works", f.ask("5Works", 1))
    for job in f.m.board._jobs.values():
        job.images = ("an image",)
    f.ended(60)
    f.ask("5Works", 0, **engine)
    assert len(f.ask("5New", 1, max_images=1)) == (0 if kept else 1)


def test_a_job_is_not_kept_for_the_miner_that_let_it_go(tmp_path):
    f = Fleet(tmp_path, window=1)
    [job] = f.ask("5Works", 1)
    f.wait(65)
    f.ended(60)
    assert f.ask("5New", 1) == [job]


def _gone(f):
    f.clock.t += 61


def _full(f):
    f.m.admission.trust.start_units = 4.0
    assert len(f.ask("5Works", 1)) == 1


def _pauses(f):
    for k in range(2):
        f.m.admission.trust.let_go("5Works", 1000.0, f.clock.t + k, f.clock.t + k, f.clock.t)
    f.m.admission.trust._work["5Works"].let_go = 0.0      # but for that it could be counted on


def _in_doubt(f):
    f.m.admission.trust.let_go("5Works", 1000.0, f.clock.t, f.clock.t, f.clock.t)


@pytest.mark.parametrize("why", [_gone, _full, _pauses, _in_doubt])
def test_a_job_is_kept_for_nobody_that_gets_no_more(tmp_path, why):
    f = Fleet(tmp_path)
    f.m.board.lease_s = 3990.0                            # kept for 200 s
    f.ended(60)
    assert f.ask("5New", 8) == []
    why(f)
    assert len(f.ask("5New", 8)) >= 1


# ---- jobs held by miners in doubt leave their places in an order's window -------------------------------------------

def test_jobs_held_by_a_miner_in_doubt_leave_as_many_places_as_the_others_have_room_for(tmp_path):
    f = Fleet(tmp_path)
    assert len(f.ask("5New", 3)) == 3
    f.m.refill_once()
    assert f.board() == 4, "nobody else has room"
    assert len(f.ask("5Works", 3)) == 1                   # and room for two more
    f.m.refill_once()
    assert f.board() == 6
    assert len(f.ask("5Works", 9)) == 2
    f.m.refill_once()
    assert f.board() == 7, "as many as 5New holds"


def test_jobs_held_within_the_record_keep_their_places(tmp_path, monkeypatch):
    monkeypatch.setattr(trust, "CREDIT_UNITS", 8.5)       # two jobs
    f = Fleet(tmp_path)
    f.m.admission.trust.verified("5Verified")
    assert len(f.ask("5Verified", 2)) == 2 and len(f.ask("5Works", 9)) == 2
    f.m.refill_once()
    assert f.board() == 4


def test_the_places_left_are_filled_again_each_time_the_others_have_room(tmp_path):
    f, held = Fleet(tmp_path), []
    assert len(f.ask("5New", 4)) == 4
    for _ in range(4):
        f.ask("5Works", 2 - len(held))                    # an engine of two jobs
        f.m.refill_once()
        held += f.ask("5Works", 2 - len(held))
        assert len(held) == 2
        f.deliver("5Works", [held.pop()])
        f.m._rates.clear()


def test_a_queued_job_takes_the_room_of_the_others_first(tmp_path):
    f = Fleet(tmp_path)
    assert len(f.ask("5New", 3)) == 3                     # the fourth is still queued
    f.m.rooms["5Works"].jobs = 2
    f.m.refill_once()
    assert f.board() == 5


def test_a_job_refused_by_the_one_with_room_leaves_it_to_the_other_queued_ones(tmp_path):
    f = Fleet(tmp_path)
    f.m.board.lease_s = 3990.0
    assert len(f.ask("5New", 2)) == 2
    f.m.board.lease_s = 60.0
    assert len(f.ask("5Works", 1)) == 1
    f.wait(65, "5New")                                    # it lets that one go: two are queued
    f.m.rooms["5Works"].jobs = 1
    f.m.refill_once()
    assert f.board() == 4


def test_a_big_job_queued_first_leaves_the_room_to_the_smaller_ones(tmp_path):
    f = Fleet(tmp_path, window=2, roomless=False)
    assert len(f.ask("5New", 1)) == len(f.ask("5Works", 1)) == 1
    f.source.window_jobs, small = 4, f.source.pending_jobs
    f.source.pending_jobs = lambda n: [SampleJob("big", (1, 2), 1, 5, 1.0, (), None, "ab" * 8), *small(n - 1)]
    f.m.refill_once()
    f.source.pending_jobs = small
    f.m.rooms["5Works"].jobs, f.m.rooms["5Works"].tokens = 8, 6
    f.m.refill_once()
    assert f.board() == 4, "room for one job, and a small one is queued"


def test_queued_jobs_are_checked_until_one_finds_no_room(tmp_path):
    """On a full board a check of each, at every refill, would take a third of a second."""
    f, checked = Fleet(tmp_path, window=8), []
    assert len(f.ask("5New", 2)) == 2
    awaits = f.m._awaits
    f.m._awaits = lambda job, rooms, **kw: checked.append(job) or awaits(job, rooms, **kw)
    f.m.refill_once()
    assert len(checked) == 2, "the first of the six, and one more like those that 5New holds"


def test_a_miner_counted_on_has_all_the_room_it_says(tmp_path):
    f = Fleet(tmp_path)
    f.m.admission.trust._work["5Works"].delivered = 1.0   # not even one job
    assert len(f.ask("5New", 4)) == 4 and f.ask("5Works", 9) == []
    f.m.refill_once()
    assert f.board() == 8


def test_the_place_of_a_job_that_came_back_is_left_as_any_other(tmp_path):
    f = Fleet(tmp_path, window=1)
    f.wait(50)
    [job] = f.ask("5Works", 1)
    f.wait(65)
    assert f.ask("5New", 1) == [job] and f.ask("5Works", 8) == []
    f.m.refill_once()
    assert f.board() == 2, "the one that let it go can take another"


def test_places_are_left_for_miners_that_have_delivered_customers_jobs(tmp_path):
    f = Fleet(tmp_path)
    f.m.admission.trust.verified("5Idle")
    assert len(f.ask("5New", 4)) == 4 and f.ask("5Idle", 2) == []
    f.m.refill_once()
    assert f.board() == 4
    f.m.admission.trust.delivered("5Idle", 1.0, f.clock.t)
    f.m.refill_once()
    assert f.board() == 6


@pytest.mark.parametrize("ended, sequences, places", [(10, 1, 2), (1, 2, 1)])      # sequences of each job: ended, new
def test_places_are_left_for_half_of_what_the_others_should_end_in_time(tmp_path, ended, sequences, places):
    f, more = Fleet(tmp_path, window=8), count()
    f.source.pending_jobs = lambda n: [
        SampleJob(f"j-{next(more)}", (1, 2), sequences, 4, 1.0, (), None, "ab" * 8) for _ in range(n)]
    f.deliver("5Works", f.ask("5Works", 8))
    f.ask("5Works", 0)
    f.m._rates.clear()
    assert len(f.ask("5New", 8)) == 8
    f.m._rates["5Works"] = deque([(f.clock.t, 0.0, ended, 1)] * 20)      # four jobs a minute
    f.m.refill_once()
    assert f.board() == 8 + places


def test_an_order_never_has_more_than_two_windows_of_jobs(tmp_path):
    f = Fleet(tmp_path)
    for hk in ("5New", "5Newer", "5Newest"):
        f.ask(hk, 8)
        assert f.ask("5Works", 40) == []
        f.ended(600)
        f.m.refill_once()
        f.ask("5Works", 0)
        f.m._rates.clear()
    assert f.board() == 8


@pytest.mark.parametrize("left", [None, 2, 0])            # of the first order's jobs
def test_two_orders_share_the_room_of_the_others(tmp_path, left):
    f = Fleet(tmp_path, orders=("o1", "o2"))
    assert len(f.ask("5New", 8)) == 8 and f.ask("5Works", 3) == []
    if left is not None:
        more = f.source.pending_jobs
        f.m.orders["o1"].source = SimpleNamespace(**{**vars(f.source), "pending_jobs": lambda n: more(min(n, left))})
    f.m.refill_once()
    assert f.board() == 11


@pytest.mark.parametrize("lease_s, late_s", [(1000.0, 900), (2999.0, 2000)])      # two thirds of the lease, or more
def test_jobs_a_recorded_miner_holds_for_long_leave_their_places_once_it_delivers_none(tmp_path, lease_s, late_s):
    f = Fleet(tmp_path, window=5)
    for _ in range(2):
        f.deliver("5Slow", f.ask("5Slow", 5))
    f.wait(400)
    f.m.board.lease_s = lease_s
    assert len(f.ask("5Slow", 4)) == 4
    f.wait(late_s - 50, "5Slow")
    assert len(f.ask("5Slow", 1)) == 1                    # not late, that one
    f.ask("5Works", 8)
    f.m.refill_once()
    assert f.board() == 5
    f.wait(50, "5Slow")
    f.ask("5Works", 8)
    f.m.refill_once()
    assert f.board() == 10


# ---- a miner that goes quiet: its engine may have lost the jobs it holds -----------------------------------------

def _holding(f, n, lease_s, hk="5Quiet"):
    """``hk`` has delivered 16 jobs, and holds ``n`` more on leases of ``lease_s``."""
    for _ in range(2):
        f.deliver(hk, f.ask(hk, 8))
    f.m.board.lease_s = lease_s - 0.5
    held = f.ask(hk, n)
    assert len(held) == n
    return held


def _quiet(f):
    return f.m._record("5Quiet", f.m._in_hand()) < 0


def test_a_quiet_miner_leaves_its_places_and_comes_after_the_others_until_it_delivers(tmp_path):
    f = Fleet(tmp_path, window=8)
    held = _holding(f, 8, 100)
    f.wait(60, "5Quiet")
    f.ended(80)                                           # 5Works should have room for eight at half its pace
    f.m.refill_once()
    assert f.board() == 8
    f.wait(1, "5Quiet")
    f.ended(80)
    f.m.refill_once()
    assert f.board() == 16 and f.ask("5Quiet", 8) == [] and f.m.board.refusal is None
    f.m.board.submit_result("5Quiet", held[0], SEQ)
    assert len(f.ask("5Quiet", 8)) == 8


def test_a_quiet_miner_gets_what_the_others_have_no_room_for(tmp_path):
    f = Fleet(tmp_path, window=8)
    _holding(f, 6, 100)
    f.wait(99, "5Quiet")
    assert _quiet(f) and len(f.ask("5Quiet", 8)) == 2
    assert _quiet(f), "it still holds the others"


@pytest.mark.parametrize("job_class, episode_id, waited_s, got", [
    ("pressed", "", 400, 0), ("elastic", "", 50, 0), ("elastic", "", 61, 8), ("pressed", "e1", 61, 8)])
def test_a_quiet_miner_leaves_a_training_runs_jobs_to_the_others_for_longer(
        tmp_path, job_class, episode_id, waited_s, got):
    """The run waits for each of them. A question is kept a minute, and so is a turn of an evaluation's agent."""
    f = Fleet(tmp_path, window=8)
    _holding(f, 8, 1000)
    f.wait(501, "5Quiet")
    assert _quiet(f)
    _new_jobs(f)
    jobs = [job for job in f.m.board._jobs.values() if job.leased_by is None]
    for job in jobs:
        job.job_class, job.episode_id = job_class, episode_id
    f.wait(waited_s, "5Quiet")
    f.ended(800)                                          # 5Works should have room for all of them
    assert len(jobs) == 8 and len(f.ask("5Quiet", 8)) == got


@pytest.mark.parametrize("waited_s, got", [(240, 0), (260, 8)])       # a quarter of its lease, as for any miner
def test_a_training_runs_job_that_came_back_is_left_to_the_others_no_longer(tmp_path, waited_s, got):
    f = Fleet(tmp_path, window=8)
    _holding(f, 8, 1000)
    f.wait(501, "5Quiet")
    _new_jobs(f)
    jobs = [job for job in f.m.board._jobs.values() if job.leased_by is None]
    for job in jobs:
        job.let_go = [("5Slow", f.clock.t - 1000, f.clock.t)]
    f.wait(waited_s, "5Quiet")
    f.ended(800)                                          # 5Works should have room for all of them
    assert _quiet(f) and len(jobs) == 8 and len(f.ask("5Quiet", 8)) == got


@pytest.mark.parametrize("ended, got", [(2, 4), (0, 8)])  # two in five minutes: four in the next eleven
def test_a_quiet_miner_gets_the_training_jobs_that_nobody_else_should_have_room_for(tmp_path, ended, got):
    f = Fleet(tmp_path, window=8)
    _holding(f, 8, 1000)
    f.wait(501, "5Quiet")
    _new_jobs(f)
    f.ended(ended)
    assert _quiet(f) and len(f.ask("5Quiet", 8)) == got


@pytest.mark.parametrize("jobs, lease_s, quiet_s", [(8, 100, 60), (8, 1000, 500), (5, 1000, 800)])
def test_a_miner_is_quiet_after_a_minute_and_the_time_its_leases_give_it_for_four_jobs(tmp_path, jobs, lease_s, quiet_s):
    f = Fleet(tmp_path, window=8)
    _holding(f, jobs, lease_s)
    f.wait(quiet_s, "5Quiet")
    assert not _quiet(f)
    f.wait(1, "5Quiet")
    assert _quiet(f)


@pytest.mark.parametrize("later, quiet_s", [(0, 360), (600, 180)])      # a wait counts half as much ten minutes later
def test_a_miner_is_quiet_after_three_times_its_longest_recent_wait(tmp_path, later, quiet_s):
    f = Fleet(tmp_path, window=40)
    held = _holding(f, 40, 1200)                          # the time of four leases, for one job more or less: two minutes
    f.wait(120, "5Quiet")
    f.deliver("5Quiet", held[:1])
    for job_id in held[1:1 + later // 50]:                # one every 50 seconds
        f.wait(50, "5Quiet")
        f.deliver("5Quiet", [job_id])
    f.wait(quiet_s, "5Quiet")
    assert not _quiet(f)
    f.wait(1, "5Quiet")
    assert _quiet(f)


def test_the_time_before_its_last_delivery_does_not_make_a_miner_quiet(tmp_path):
    f = Fleet(tmp_path, window=18)
    for job_id in _holding(f, 18, 1000)[:8]:
        f.wait(50, "5Quiet")
        f.deliver("5Quiet", [job_id])
    f.wait(390, "5Quiet")                                 # ten jobs, 39 % of a lease each since
    assert not _quiet(f)
    f.wait(20, "5Quiet")
    assert _quiet(f)


def test_the_jobs_of_the_others_do_not_make_a_miner_quiet(tmp_path):
    f = Fleet(tmp_path, window=8)
    _holding(f, 1, 100)
    assert len(f.ask("5Works", 7)) == 7
    f.wait(99, "5Quiet")
    assert not _quiet(f)


def test_the_base_task_counts_for_a_quiet_miner_as_customers_jobs_do(tmp_path):
    f = Fleet(tmp_path, window=8)
    held = _holding(f, 8, 100)
    for job_id in held:
        f.m.board.job(job_id).job_class = "background"
    f.wait(61, "5Quiet")
    assert _quiet(f)
    f.m.board.submit_result("5Quiet", held[0], SEQ)
    assert not _quiet(f)


def test_a_miner_that_had_nothing_to_do_is_not_quiet_and_that_time_is_no_wait(tmp_path):
    f = Fleet(tmp_path, window=8)
    f.deliver("5Quiet", _holding(f, 8, 1000))
    f.wait(2000, "5Quiet")
    assert not _quiet(f)
    held = f.ask("5Quiet", 8)
    f.wait(60, "5Quiet")
    assert len(held) == 8 and not _quiet(f)
    f.deliver("5Quiet", held[:1])
    f.wait(600, "5Quiet")
    assert _quiet(f)


def test_a_miner_that_comes_back_to_work_has_a_minute_first(tmp_path):
    f = Fleet(tmp_path, window=8)
    f.deliver("5Quiet", _holding(f, 8, 100))
    f.wait(2000, "5Quiet")
    assert len(f.ask("5Quiet", 8)) == 8
    f.wait(60, "5Quiet")                                  # more than half of eight leases
    assert not _quiet(f)
    f.wait(1, "5Quiet")
    assert _quiet(f)


def _new_jobs(f, but=()):
    """Every job (``but`` these) is one that nobody has held, queued now, and ``5Works`` should have room for all of
    them in time."""
    f.ended(80)
    f.m.refill_once()
    for job in f.m.board._jobs.values():
        if job.leased_by is None and job.job_id not in but:
            job.let_go, job.refused_by, job.created = [], set(), f.clock.t


def test_the_end_of_its_leases_does_not_end_a_miners_silence(tmp_path):
    f = Fleet(tmp_path, window=8)
    _holding(f, 8, 100)
    f.wait(61, "5Quiet")
    assert _quiet(f)
    f.wait(60, "5Quiet")
    assert not f.m._in_hand()["5Quiet"].leased and _quiet(f)
    _new_jobs(f)
    f.m._silent["5Quiet"] = f.clock.t + 1e6, 1            # none is tried on it
    assert f.ask("5Quiet", 8) == []
    for job in f.m.board._jobs.values():
        job.job_class = "elastic"                         # an order's questions, not a training run's jobs
    f.wait(61, "5Quiet")                                  # nobody has taken them: it may have them
    f.deliver("5Quiet", f.ask("5Quiet", 1))
    assert not _quiet(f)


def _silent_with_nothing_left(f, proven=True):
    """5Quiet has verified work, or not; it is quiet, its leases have ended, and new jobs wait."""
    if proven:
        f.m.admission.trust.verified("5Quiet")
    _holding(f, 8, 100)
    f.wait(61, "5Quiet")
    _new_jobs(f)
    assert _quiet(f) and f.ask("5Quiet", 8) == [], "it still holds its jobs"
    f.wait(60, "5Quiet")
    _new_jobs(f)
    return [job for job in f.m.board._jobs.values() if job.leased_by is None]


def test_one_job_is_tried_on_a_quiet_miner_and_the_next_waits_longer_each_time(tmp_path):
    f = Fleet(tmp_path, window=8)
    _silent_with_nothing_left(f)
    for waits_s in (1200, 2400, 3600, 3600):
        assert len(f.ask("5Quiet", 8)) == 1 and f.ask("5Quiet", 8) == [], "whether or not its engine is back"
        f.wait(100 + waits_s - 1, "5Quiet")
        _new_jobs(f)
        assert f.ask("5Quiet", 8) == []
        f.wait(2, "5Quiet")
        _new_jobs(f)
    tried = f.ask("5Quiet", 8)
    f.deliver("5Quiet", tried)
    assert len(tried) == 1 and not _quiet(f) and len(f.ask("5Quiet", 8)) > 1


@pytest.mark.parametrize("proven, let_go, tried", [(True, 1e6, 1), (False, 0.0, 1), (False, 1e6, 0)])
def test_a_job_is_tried_on_one_with_verified_work_or_that_delivered_more_than_it_let_go(
        tmp_path, proven, let_go, tried):
    f = Fleet(tmp_path, window=8)
    _silent_with_nothing_left(f, proven=proven)
    f.m.admission.trust.let_go("5Quiet", let_go, f.clock.t, f.clock.t, f.clock.t)
    assert len(f.ask("5Quiet", 8)) == tried


def test_no_customers_job_is_tried_on_a_quiet_miner_that_may_take_the_base_task(tmp_path):
    f = Fleet(tmp_path, window=8)
    base = _silent_with_nothing_left(f)[-1]
    base.job_class = "background"
    assert f.ask("5Quiet", 8) == [base.job_id] and f.ask("5Quiet", 8) == []
    f.deliver("5Quiet", [base.job_id])
    _new_jobs(f)
    assert not _quiet(f) and len(f.ask("5Quiet", 8)) > 1


@pytest.mark.parametrize("why", ["came back", "an agent's turn"])
def test_what_is_not_tried_on_a_quiet_miner(tmp_path, why):
    f = Fleet(tmp_path, window=8)
    jobs = _silent_with_nothing_left(f)
    f.m.admission.trust.delivered("5Works", 1.0, f.clock.t)
    for job in jobs:
        if why == "came back":
            job.let_go = [["5Other", f.clock.t, f.clock.t]]
        else:
            job.episode_id = "e1"
    assert f.ask("5Quiet", 8) == []


def test_a_burst_of_jobs_does_not_make_a_miner_quiet_for_the_old_one_it_holds(tmp_path):
    f = Fleet(tmp_path, window=40)
    _holding(f, 1, 1000)
    f.wait(200, "5Quiet")
    f.m.board.lease_s = 100
    assert len(f.ask("5Quiet", 39)) == 39
    f.wait(60, "5Quiet")
    assert not _quiet(f)
    f.wait(1, "5Quiet")
    assert _quiet(f)


def test_an_engine_that_returns_all_its_jobs_at_once_is_quiet_when_it_stops(tmp_path):
    f = Fleet(tmp_path, window=8)
    held = _holding(f, 8, 570)
    for _ in range(3):                                    # a wait of more than a third of its lease
        f.wait(300, "5Quiet")
        f.deliver("5Quiet", held)
        assert not _quiet(f)
        held = f.ask("5Quiet", 8)
    f.wait(560, "5Quiet")
    assert len(held) == 8 and not _quiet(f), "three times its longest wait"
    f.wait(11, "5Quiet")
    _new_jobs(f)
    assert len(f.ask("5Quiet", 8)) == 8, "it goes on leasing"
    f.wait(385, "5Quiet")
    assert _quiet(f)


def test_a_miner_with_four_jobs_is_never_quiet(tmp_path):
    f = Fleet(tmp_path, window=4)
    _holding(f, 4, 100)
    f.clock.t += 101                                      # its leases have ended, and nobody has called since
    assert len(f.m._in_hand()["5Quiet"].leased) == 4 and not _quiet(f)


def _delivers_none(f):
    """Quiet, not only with a late job."""
    return f.m._quiet("5Quiet", f.m._in_hand()["5Quiet"].leased)


def _one_job_every_200_s(f, slots, times):
    """5Quiet holds ``slots`` jobs at most, on leases of 1,000 s, and takes one more every 200 s at most."""
    for _ in range(times):
        f.wait(200, "5Quiet")
        f.ask("5Quiet", min(1, slots - len(f.m._in_hand()["5Quiet"].leased)))


@pytest.mark.parametrize("slots, quiet", [(5, True), (4, False)])      # with four jobs or fewer, it never is
def test_the_leases_that_ended_since_its_last_delivery_count_for_a_miner(tmp_path, slots, quiet):
    f = Fleet(tmp_path, window=40)
    f.m.board.note_gateway()                              # of a training run that has ended since
    _holding(f, 1, 1000)
    _one_job_every_200_s(f, slots, 5)
    assert not _delivers_none(f), "one lease has ended, and it holds 20, 40, 60 and 80 % of the four others"
    _one_job_every_200_s(f, slots, 5)
    assert _delivers_none(f) == quiet


def test_a_delivery_starts_the_count_of_the_leases_that_ended_again(tmp_path):
    f = Fleet(tmp_path, window=40)
    _holding(f, 1, 1000)
    for _ in range(4):
        _one_job_every_200_s(f, 5, 5)
        assert not _delivers_none(f)
        f.deliver("5Quiet", [f.m._in_hand()["5Quiet"].leased[-1].job_id])


def test_the_jobs_an_engine_lost_while_it_went_on_delivering_do_not_make_it_quiet(tmp_path):
    f = Fleet(tmp_path, window=40)
    _holding(f, 8, 1000)                                  # eight that it never delivers
    for _ in range(9):
        f.wait(110, "5Quiet")
        f.deliver("5Quiet", f.ask("5Quiet", 1))
    f.wait(11, "5Quiet")
    assert not f.m._in_hand()["5Quiet"].leased and len(f.ask("5Quiet", 8)) == 8
    f.wait(400, "5Quiet")                                 # 40 % of eight leases, and more than its waits
    assert not _delivers_none(f)


def test_a_lease_that_ended_before_the_last_delivery_counts_for_nothing(tmp_path):
    f = Fleet(tmp_path, window=16)
    _holding(f, 8, 100)
    f.m.board.lease_s = 1000
    longer = f.ask("5Quiet", 1)
    f.wait(80, "5Quiet")
    f.clock.t += 25                                       # no call meanwhile: the market has not seen the others end
    f.m.board.submit_result("5Quiet", longer[0], SEQ)
    f.ask("5Quiet", 0)
    assert not f.m._in_hand()["5Quiet"].leased and f.m._ended == {"5Quiet": 0.0}


@pytest.mark.parametrize("free_tokens", [1000, None])     # the board does not see the second one go down
def test_the_leases_that_end_while_a_miner_does_not_call_do_not_make_it_quiet(tmp_path, free_tokens):
    f = Fleet(tmp_path, window=8)
    f.deliver("5Quiet", f.ask("5Quiet", 8, free_tokens=free_tokens))
    f.m.board.lease_s = 1000
    assert len(f.ask("5Quiet", 8, free_tokens=free_tokens)) == 8
    f.wait(3600)
    for job in f.m.board._jobs.values():
        job.refused_by = set()
    assert len(f.ask("5Quiet", 8, free_tokens=free_tokens)) == 8
    f.clock.t += 50
    assert not _delivers_none(f)


def test_the_leases_taken_back_from_a_miner_that_was_down_do_not_make_it_quiet(tmp_path):
    f = Fleet(tmp_path, window=8)
    _holding(f, 8, 1000)
    f.wait(100)                                           # it has not called for more than a minute
    assert not f.m._in_hand()["5Quiet"].leased
    for job in f.m.board._jobs.values():
        job.refused_by = set()
    assert len(f.ask("5Quiet", 8)) == 8
    f.wait(400, "5Quiet")
    assert not _delivers_none(f)


def test_after_a_restart_of_the_market_a_miner_is_quiet_again_in_time(tmp_path):
    f = Fleet(tmp_path, window=40)
    _holding(f, 40, 1000)
    f.wait(101, "5Quiet")
    assert _quiet(f)
    f.m.save()
    f.m = f.market()
    f.wait(100, "5Quiet")
    assert not _quiet(f)
    f.wait(1, "5Quiet")
    assert _quiet(f)


def test_a_result_read_back_at_start_is_no_long_wait(tmp_path):
    f = Fleet(tmp_path, window=8)
    held = _holding(f, 8, 1000)
    f.m._waits.clear()
    f.m.board.job(held[0]).leased_at = 0.0                # as in a job made again from its result
    f.deliver("5Quiet", held[:1])
    assert f.m._waits["5Quiet"] == (f.clock.t, f.clock.t - f.m._started)


def test_no_miner_is_quiet_for_the_time_the_market_was_down(tmp_path):
    f = Fleet(tmp_path, window=8)
    _holding(f, 8, 100)
    f.m.save()
    f.clock.t += 61
    f.m = f.market()
    f.ask("5Quiet", 0)
    assert len(f.m._in_hand()["5Quiet"].jobs["o1"]) == 8 and not _quiet(f)


@pytest.mark.parametrize("lease_s, counted_on", [(60.0, True), (1000.0, False)])
def test_a_job_let_go_was_late_only_if_the_miner_held_it_for_long(tmp_path, lease_s, counted_on):
    f = Fleet(tmp_path, window=1)
    f.m.board.lease_s = lease_s
    assert len(f.ask("5Works", 1)) == 1
    f.wait(2000)                                          # nobody has delivered it since
    assert (f.m._record("5Works", f.m._in_hand()) > 0) == counted_on


def test_a_restart_of_the_market_gives_every_job_its_time_again(tmp_path):
    f = Fleet(tmp_path)
    for _ in range(2):
        f.deliver("5Slow", f.ask("5Slow", 4))
    f.m.board.lease_s = 1000.0
    assert len(f.ask("5Slow", 4)) == 4
    f.wait(850, "5Slow")
    f.m.save()
    f.m.close()
    f.clock.t += 100
    f.m = f.market()
    f.m.board.lease_s = 1000.0
    assert f.m._record("5Slow", f.m._in_hand()) > 0 and f.board() == 4
    f.clock.t += LATE_S
    assert f.m._record("5Slow", f.m._in_hand()) < 0


def test_after_a_restart_a_job_waits_for_the_miners_that_have_not_called_yet(tmp_path):
    f = Fleet(tmp_path, window=1)
    [job] = f.ask("5Lost", 1)
    f.wait(65)                                            # let go: only another miner may take it
    f.wait(UNSERVED_SPEND_S)
    f.m.save()
    f.m.close()
    f.m = f.market()
    f.ask("5Lost", 0)                                     # the first to call again is the one that let it go
    f.m._spend_unserved("o1")
    f.clock.t += UNSERVED_SPEND_S - 1
    f.ask("5Lost", 0)
    f.m._spend_unserved("o1")
    assert f.m.board.job(job) is not None
    assert f.ask("5Works", 1) == [job]


@pytest.mark.parametrize("cut_s", [600.0, 2 * UNSERVED_SPEND_S])
def test_no_job_is_given_up_while_the_miners_cannot_reach_the_market(tmp_path, cut_s):
    f = Fleet(tmp_path, window=1)
    [job] = f.ask("5Lost", 1)
    f.wait(65)
    f.wait(UNSERVED_SPEND_S, "5Lost")
    f.clock.t += cut_s
    f.m.tick()
    f.m._spend_unserved("o1")
    assert f.ask("5Works", 1) == [job]


@pytest.mark.parametrize("stall_s", [0.0, 100.0])
def test_a_job_is_given_up_once_the_last_miner_that_could_take_it_is_gone_for_long(tmp_path, stall_s):
    f = Fleet(tmp_path, window=1)
    [job] = f.ask("5Lost", 1)
    f.wait(65)
    f.m.note_alive()
    for wait_s, there in ((UNSERVED_SPEND_S - 20, True), (stall_s, True), (20.0, True), (1.0, False)):
        f.clock.t += wait_s
        if wait_s == UNSERVED_SPEND_S - 20:
            f.m.board._store.mark_alive(f.clock.t)        # up all this time
        f.m.note_alive()                                  # a stall of the market says nothing of who is there
        f.ask("5Lost", 0)
        f.m._spend_unserved("o1")
        assert (f.m.board.job(job) is not None) == there


def test_a_job_no_miner_may_take_is_spent_in_the_end_after_a_restart_too(tmp_path):
    f = Fleet(tmp_path, window=1)
    [job] = f.ask("5Lost", 1)
    f.wait(65)
    f.m.save()
    f.m.close()
    f.m = f.market()
    f.clock.t += UNSERVED_SPEND_S
    f.ask("5Lost", 0)                                     # the only one left
    f.m._spend_unserved("o1")
    assert f.m.board.job(job) is None


# ---- the record -----------------------------------------------------------------------------------------------------

def _counted_on(f, hk):
    return f.m.admission.trust.counted_on(hk, f.clock.t)


def test_a_job_let_go_counts_as_held_until_another_miner_delivers_it(tmp_path):
    f = Fleet(tmp_path, window=1)
    [job] = f.ask("5Lost", 1)
    f.wait(65)
    assert f.m._in_hand()["5Lost"].units == pytest.approx(4.2) and _counted_on(f, "5Lost") == 0.0
    f.deliver("5Works", f.ask("5Works", 1))
    assert f.m._in_hand()["5Lost"].units == 0.0 and _counted_on(f, "5Lost") == pytest.approx(-4.2)


def test_a_job_delivered_in_the_end_counts_against_all_who_let_it_go(tmp_path):
    f = Fleet(tmp_path, window=1)
    for hk in ("5A", "5B"):
        assert len(f.ask(hk, 1)) == 1
        f.wait(125)
    f.deliver("5Works", f.ask("5Works", 1))
    assert _counted_on(f, "5A") == _counted_on(f, "5B") == pytest.approx(-4.2)


def test_a_job_nobody_delivers_counts_against_nobody(tmp_path):
    f = Fleet(tmp_path, window=1)
    [job] = f.ask("5A", 1)
    for hk in ("5B", "5C", "5D", "5E"):
        f.wait(125)
        assert f.ask(hk, 1) == [job]
    f.wait(125)
    assert f.m.board.job(job) is None and all(_counted_on(f, hk) == 0.0 for hk in ("5A", "5B", "5C", "5D", "5E"))


def test_the_base_task_is_no_part_of_the_record(tmp_path):
    f = Fleet(tmp_path, window=1)
    f.source.window_jobs = 0
    f.deliver("5Works", f.ask("5Works", 1))
    f.m.board.submit(_job("base"), order="o1", job_class="background")
    assert f.ask("5Lost", 1) == ["base"] and f.m._in_hand()["5Lost"].units == 0.0
    f.wait(65)
    assert f.ask("5New", 1) == ["base"]
    f.deliver("5New", ["base"])
    assert _counted_on(f, "5Lost") == _counted_on(f, "5New") == 0.0


def _lets_go_twice(f, **engine):
    for _ in range(2):
        assert len(f.ask("5Lost", 3)) == 3
        f.wait(65)
        f.deliver("5Works", f.ask("5Works", 4))
        f.ask("5Works", 0, **engine)
        f.ended(0)


def test_a_miner_that_lets_its_jobs_go_twice_in_a_row_gets_none_for_a_while(tmp_path):
    f = Fleet(tmp_path)
    _lets_go_twice(f)
    f.wait(100)
    f.ended(2)
    assert f.ask("5Lost", 8) == [] and f.m.board.refusal is None
    assert len(f.ask("5New", 1)) == 1, "for the others a minute is enough"
    f.wait(500)
    f.ended(2)
    assert len(f.ask("5Lost", 8)) == 4, "the pause is over"


def test_a_turn_is_kept_no_longer_in_a_pause(tmp_path):
    f = Fleet(tmp_path)
    _lets_go_twice(f)
    f.m.board.submit(_job("turn", episode_id="e1", turn=1), order="o1", job_class="pressed")
    f.ended(60)
    assert f.ask("5Lost", 8) == []
    f.wait(60)
    f.ended(60)
    assert f.ask("5Lost", 8) == ["turn"]


@pytest.mark.parametrize("verified, came_back, got", [(True, False, 1), (False, False, 0), (True, True, 0)])
def test_after_one_failure_a_miner_with_verified_work_starts_again_with_one_job(tmp_path, verified, came_back, got):
    f = Fleet(tmp_path)
    if verified:
        f.m.admission.trust.verified("5Once")
    f.m.admission.trust.let_go("5Once", 1e6, f.clock.t, f.clock.t, f.clock.t)
    for job in f.m.board._jobs.values():
        job.let_go = [["5Other", f.clock.t, f.clock.t]] if came_back else []
    f.ended(60)                                           # 5Works should have room for all of them in time
    jobs = f.ask("5Once", 8)
    assert len(jobs) == got and f.ask("5Once", 8) == []
    if got:
        f.deliver("5Once", jobs)
        f.ended(60)
        assert len(f.ask("5Once", 8)) == 2, "one more than it has delivered since"


def test_after_three_times_a_miner_starts_again_with_one_job(tmp_path):
    f = Fleet(tmp_path)
    f.m.admission.trust.verified("5Lost")                 # counted on for many, but for that
    for k in range(3):
        f.m.admission.trust.let_go("5Lost", 10.0, f.clock.t + k, f.clock.t + k, f.clock.t)
    f.wait(1300)
    f.ended(2)
    got = f.ask("5Lost", 8)
    assert len(got) == 1 and f.ask("5Lost", 8) == []
    f.deliver("5Lost", got)
    assert len(f.ask("5Lost", 8)) == 2


def test_a_quiet_miner_that_let_jobs_go_makes_up_for_none(tmp_path):
    f = Fleet(tmp_path)
    f.m.admission.trust.verified("5Once")
    f.m.admission.trust.let_go("5Once", 1e6, f.clock.t, f.clock.t, f.clock.t)
    f.m.admission.trust.delivered("5Once", 1e3, f.clock.t)
    f.ended(60)
    f.m._quiet = lambda miner, leased: miner == "5Once"
    assert f.ask("5Once", 8) == []
    del f.m._quiet
    assert len(f.ask("5Once", 8)) == 4


def test_no_job_is_kept_for_a_miner_that_starts_again_and_has_one(tmp_path):
    f = Fleet(tmp_path)
    f.m.admission.trust.verified("5Lost")
    for k in range(3):
        f.m.admission.trust.let_go("5Lost", 10.0, f.clock.t + k, f.clock.t + k, f.clock.t)
    f.wait(1300)
    f.ended(2)
    assert len(f.ask("5Lost", 8)) == 1
    f.m._rates.clear()
    f.m.rooms["5Lost"].jobs = 8
    for job in f.m.board._jobs.values():
        job.created = f.clock.t
    assert len(f.ask("5New", 8)) == 3


def test_a_job_nobody_else_can_take_does_not_hold_it_back_then(tmp_path):
    f = Fleet(tmp_path)
    [job] = f.ask("5Lost", 1)
    for k in range(3):
        f.m.admission.trust.let_go("5Lost", 10.0, f.clock.t + k, f.clock.t + k, f.clock.t)
    f.wait(1300)
    assert f.m.board.job(job).leased_by is None
    f.m.admission.trust.verified("5Lost")
    f.ended(2)
    assert len(f.ask("5Lost", 8)) == 1


@pytest.mark.parametrize("ended, got", [(2, 0), (1, 2), (0, 4)])
def test_a_pause_leaves_the_others_no_more_than_they_should_have_room_for(tmp_path, ended, got):
    """An outage of the market's own can make every miner let its jobs go twice: the orders go on."""
    f = Fleet(tmp_path)
    _lets_go_twice(f)
    f.ended(ended)
    assert len(f.ask("5Lost", 8)) == got


def test_a_pause_leaves_the_others_no_job_that_they_cannot_take(tmp_path):
    f = Fleet(tmp_path)
    _lets_go_twice(f, max_context=6)
    f.source.window_jobs = 5
    f.source.pending_jobs = lambda n: [SampleJob("long", (1, 2), 1, 5, 1.0, (), None, "ab" * 8)]
    f.m.refill_once()
    f.ended(60)
    assert f.ask("5Lost", 8) == ["long"], "5Works cannot take it"
    f.clock.t += 61
    assert len(f.ask("5Lost", 8)) == 4, "5Works is gone"


def test_one_engine_failure_refuses_a_miner_no_work(tmp_path):
    f = Fleet(tmp_path, window=8)
    assert len(f.ask("5Failed", 4)) == 4
    assert len(f.ask("5Failed", 4)) == 4, "its engine is back; the jobs it lost still count as held"
    f.wait(65)
    f.deliver("5Works", f.ask("5Works", 8))
    f.ask("5Works", 0)
    f.m._rates.clear()
    assert len(f.ask("5Failed", 8)) == 8


def test_the_state_written_before_the_record_is_read(tmp_path):
    f = Fleet(tmp_path)
    old = {k: v for k, v in f.m.admission.snapshot().items() if k != "work"}
    f.m.admission.restore(old)
    assert _counted_on(f, "5Works") == 0.0


# ---- a customer's job needs no room: the engine puts the base task aside for it -----------------------------------

@pytest.mark.parametrize("roomless, taken", [(True, 4), (False, 1)])
def test_an_engine_full_of_the_base_task_takes_the_customers_jobs(tmp_path, roomless, taken):
    """Its base task fills all the room it says; a sequence of it ends every few seconds, and the engine puts the rest
    aside. As before 28 December, it took one job, as an idle engine of any size."""
    f = Fleet(tmp_path, roomless=roomless)
    assert len(f.ask("5Works", 8, free_tokens=0)) == taken


@pytest.mark.parametrize("roomless, kept", [(True, 4), (False, 1)])
def test_a_customers_job_waits_for_a_miner_counted_on_whose_engine_is_full_of_the_base_task(tmp_path, roomless, kept):
    f = Fleet(tmp_path, roomless=roomless)
    f.deliver("5Works", f.ask("5Works", 8, free_tokens=0))
    assert len(f.ask("5New", 8)) == 4 - kept


def test_the_base_task_still_takes_only_the_room_there_is(tmp_path):
    f = Fleet(tmp_path)
    assert len(f.ask("5Works", 8)) == 4                     # not idle now
    f.m.board.submit(_job("bg"), order="o1", job_class="background")
    assert not f.m.board.roomless(f.m.board.job("bg"))
    assert f.ask("5Works", 8, free_tokens=0) == []
    assert f.ask("5Works", 8) == ["bg"]


def test_a_customers_job_with_no_room_needed_is_still_held_to_what_its_operator_delivers(tmp_path):
    f = Fleet(tmp_path)
    f.m.batches.limit = lambda hotkey: 2                    # over_batch: HoldCap, by what it delivers
    assert len(f.ask("5Works", 8, free_tokens=0)) == 2


@pytest.mark.parametrize("job_class, roomless, dealt", [
    ("elastic", True, True), ("elastic", False, False), ("background", True, False)])
def test_on_paper_a_customers_job_goes_to_an_engine_full_of_the_base_task(job_class, roomless, dealt):
    from reliquary.base_market.share import Other, Share

    full = Other("5Full", "opB", jobs=4, tokens=0.0, context=1e9, images=0, client_units=1e9, units=1e9,
                 roomless=roomless)
    share = Share("opA", [full], {"opA": 10}, {"opA": 100.0, "opB": 100.0}, {"opA": 100.0, "opB": 100.0})
    job = SimpleNamespace(job_class=job_class, units=1.0, num_samples=1, prompt_tokens=(1, 2), max_tokens=4, images=())
    assert share._deal(full, job, 50.0, False) is dealt
