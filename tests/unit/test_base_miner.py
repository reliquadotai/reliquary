"""Miners and the base order (pricing ``base``): ranked last, stopped for a contract held or a priced order, left
on ``contracted_elsewhere`` with its leases given back, and an exhausted shard's order left for the next one."""
from __future__ import annotations

import pytest
import typer

from reliquary.cli import main
from reliquary.miner import agentic_follow
from reliquary.miner import order_follow as follow
from reliquary.miner.corpus_miner import NOT_CONTRACTED_WAIT_SECONDS, mine_steps
from tests.unit.test_draw_leases import _Gen, _granted, _Tok
from tests.unit.test_eval_draw import _job

MODEL, REV = "org/A", "a" * 40


def _base(job_id, *, ended=False, model=MODEL):
    return {"job_id": job_id, "state": "open", "model": model, "revision": REV, "pricing": "base",
            "auction": {"pricing": "base", "live_leases": 0, "target_leases": 8, "ended": ended}}


def _priced(job_id, model=MODEL):
    return {"job_id": job_id, "state": "open", "model": model, "revision": REV, "pricing": "auction",
            "auction": {"pricing": "auction", "price_alpha_per_mtoken": 0.2}}


def _contract(job_id):
    return {"job_id": job_id, "state": "open", "model": MODEL, "revision": REV, "pricing": "contract",
            "auction": {"pricing": "contract", "phase": "running"}}


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_base_ranked_last():
    # Listed first and on the loaded model, the base order still waits for every customer order.
    orders = [_base("base"), _priced("paid", model="org/B")]
    assert follow.choose_order(orders, current=f"{MODEL}@{REV}") == ("paid", None)
    assert follow.choose_order([_base("base")]) == ("base", None)
    assert follow.choose_order([_base("base"), _contract("c")], held=frozenset({"c"})) == ("c", None)
    # The agentic ranking too: a base order after an order paying nothing.
    base = agentic_follow.Candidate("base", MODEL, 0.0, True, False, base=True)
    free = agentic_follow.Candidate("free", "org/B", 0.0, True, False)
    assert [c.job_id for c in agentic_follow.rank([base, free], loaded=frozenset({MODEL}))] == ["free", "base"]
    assert agentic_follow.leases_free(_base("x")) and not agentic_follow.leases_free(_base("x", ended=True))


def test_contract_preempts_base_and_releases_leases():
    # Follower: the base child is stopped once this hotkey holds a contract; the contract is mined next.
    views = {"c": {"phase": "running", "contract": None}}
    orders = [_contract("c"), _base("base")]
    clock, mined, polls = _Clock(), [], []

    def mine(job_id):
        mined.append(job_id)
        clock.now += 3600
        return 0

    def mine_base(job_id, preempted):
        mined.append(job_id)
        polls.append(preempted())                                 # no contract yet: goes on
        views["c"] = {"phase": "running", "contract": {"state": "active"}}
        polls.append(preempted())                                 # won: gives way
        clock.now += 3600
        return -2

    follow.follow_orders(list_orders=lambda: orders, mine=mine, mine_base=mine_base, fetch=lambda m: None,
                         sleep=lambda s: None, clock=clock, rounds=2, own_view=views.get)
    assert polls == [False, True] and mined == ["base", "c"]

    # A priced order open while the base child runs preempts it too.
    lists = iter([[_base("base")], [_base("base"), _priced("paid")], [_base("base"), _priced("paid")]])
    stopped = []
    follow.follow_orders(list_orders=lambda: next(lists), mine=lambda j: mined.append(j) or 0,
                         mine_base=lambda j, preempted: stopped.append(preempted()) or 1, fetch=lambda m: None,
                         sleep=lambda s: None, clock=_Clock(), rounds=2)
    assert stopped == [True] and mined[-1] == "paid"

    # Child: an interrupted generation (the follower's SIGINT) gives its base lease back.
    class _Interrupted(_Gen):
        def generate_drawn(self, prompt_ids, draws):
            raise KeyboardInterrupt

    client = _BaseClient([_granted(0, 0, "a" * 32)])
    try:
        _mine(client, generator=_Interrupted())
    except KeyboardInterrupt:
        pass
    assert client.released == ["a" * 32]


class _BaseClient:
    """A validator serving a base job: scripted lease answers, every release kept."""

    def __init__(self, leases, *, next_leases=()):
        self.leases, self.next_leases = list(leases), list(next_leases)
        self.released, self.submitted = [], []

    def lease(self, body):
        return self.leases.pop(0) if self.leases else {"leased": False, "reason": "job_complete"}

    def release_lease(self, body):
        self.released.append(body["lease_id"])
        return {"leased": False, "reason": "released"}

    def submit(self, body):
        self.submitted.append((body["prompt_index"], body["cursor"]))
        detail = {"next_leases": self.next_leases}
        self.next_leases = []
        return {"accepted": True, "reason": "accepted", "detail": detail}

    def ask(self, body):
        return {"accepted": False, "reason": "not_priced_by_auction", "detail": {}}

    def open_prompts(self):
        return None


def _mine(client, *, generator=None, sleep=lambda s: None, **kw):
    return mine_steps(job=_job(), hotkey="5A", client=client, generator=generator or _Gen(), tokenizer=_Tok(),
                      render=lambda i: f"prompt {i}", sign=lambda body: "sig", sleep=sleep,
                      sign_lease=lambda body: "lsig", ask_alpha_per_mtoken=0.0, ask_capacity=1, **kw)


def _elsewhere():
    return {"leased": False, "reason": "contracted_elsewhere", "detail": {"pricing": "base", "held": 0}}


def test_contracted_elsewhere_stops_base_child():
    # Followed: the child leaves the base job at once (exit 75 from the CLI); the follower tries another order
    # first and comes back to the base one only on a later pass.
    client = _BaseClient([_granted(0, 0, "a" * 32), _elsewhere(), _granted(1, 0, "b" * 32)])
    slept = []
    counts = _mine(client, sleep=slept.append, leave_uncontracted=True)
    assert counts["left_contracted_elsewhere"] == 1 and client.submitted == [(0, 0)] and slept == []
    assert len(client.leases) == 1                                # no lease asked after the refusal

    with pytest.raises(typer.Exit) as exited:
        main._contract_exit_code(counts, True)
    assert exited.value.exit_code == follow.UNCONTRACTED_EXIT_CODE

    mined, slept = [], []
    clock = _Clock()

    def mine_base(job_id, preempted):
        mined.append(job_id)
        return follow.UNCONTRACTED_EXIT_CODE

    def wait(seconds):
        slept.append(seconds)
        clock.now += seconds

    follow.follow_orders(list_orders=lambda: [_base("base")], mine=lambda j: 0, mine_base=mine_base,
                         fetch=lambda m: None, sleep=wait, clock=clock, rounds=12)
    # Refused, then left alone for CONTRACTED_ELSEWHERE_SECONDS (10 idle passes), then the base order again.
    idle = int(follow.CONTRACTED_ELSEWHERE_SECONDS / follow.IDLE_SECONDS)
    assert mined == ["base", "base"] and slept == [follow.IDLE_SECONDS] * idle

    # Not followed: it waits and leases again.
    client = _BaseClient([_elsewhere(), _granted(0, 0, "a" * 32)])
    slept = []
    counts = _mine(client, sleep=slept.append)
    assert counts["lease_contracted_elsewhere"] == 1 and slept == [NOT_CONTRACTED_WAIT_SECONDS]
    assert client.submitted == [(0, 0)]


def test_base_exhausted_job_moves_to_next_shard():
    # Review Focus 3: shard 1's order ended (its view says so): shard 2's order is mined, with no restart of 1.
    assert follow.choose_order([_base("s1", ended=True), _base("s2")]) == ("s2", None)
    assert follow.choose_order([_base("s1", ended=True)]) == (None, None)
    # Its child ends job_complete at once while the list still shows it open and not ended (a stale read):
    # shard 2 next, not shard 1 again.
    clock, mined = _Clock(), []

    def mine_base(job_id, preempted):
        mined.append(job_id)
        clock.now += 1 if job_id == "s1" else 3600
        return 0

    follow.follow_orders(list_orders=lambda: [_base("s1"), _base("s2")], mine=lambda j: 1, mine_base=mine_base,
                         fetch=lambda m: None, sleep=lambda s: None, clock=clock, rounds=2)
    assert mined == ["s1", "s2"]
    # The child itself stops on job_complete, and on a base order's ``ended`` (it leases nothing more).
    client = _BaseClient([_granted(0, 0, "a" * 32)])
    counts = _mine(client, leave_uncontracted=True)
    assert counts["job_complete"] == 1 and client.submitted == [(0, 0)]
    slept = []
    client = _BaseClient([_granted(0, 0, "a" * 32), {"leased": False, "reason": "ended", "detail": {}},
                          _granted(1, 0, "b" * 32)])
    counts = _mine(client, sleep=slept.append, leave_uncontracted=True)
    assert counts["job_complete"] == 1 and client.submitted == [(0, 0)] and slept == [] and len(client.leases) == 1


def test_a_slow_starting_exhausted_base_child_is_not_restarted():
    # Its child loads the model for longer than QUICK_EXIT_SECONDS, then finds the job complete (exit 0): the
    # follower does not start that order again.
    clock, mined, slept = _Clock(), [], []

    def mine_base(job_id, preempted):
        mined.append(job_id)
        clock.now += 2 * follow.QUICK_EXIT_SECONDS
        return 0

    def wait(seconds):
        slept.append(seconds)
        clock.now += seconds

    follow.follow_orders(list_orders=lambda: [_base("s1")], mine=lambda j: 1, mine_base=mine_base,
                         fetch=lambda m: None, sleep=wait, clock=clock, rounds=6)
    assert mined == ["s1"] and slept == [follow.IDLE_SECONDS] * 5


def test_a_finished_base_order_stays_off_in_one_follower():
    # The next shard's order opens later: mined then, the finished one still not.
    clock, mined = _Clock(), []

    def mine_base(job_id, preempted):
        mined.append(job_id)
        clock.now += 2 * follow.QUICK_EXIT_SECONDS
        return 0

    def wait(seconds):
        clock.now += seconds

    orders = [[_base("s1")]]
    rounds = iter(range(100))

    def listing():
        if next(rounds) == 3:
            orders[0] = [_base("s1"), _base("s2")]           # the next shard's order opens
        return orders[0]

    follow.follow_orders(list_orders=listing, mine=lambda j: 1, mine_base=mine_base,
                         fetch=lambda m: None, sleep=wait, clock=clock, rounds=6)
    assert mined == ["s1", "s2"]


def test_a_preempted_child_is_interrupted_so_it_gives_its_lease_back(monkeypatch):
    import sys

    script = "import signal, sys, time; signal.signal(signal.SIGINT, lambda *a: sys.exit(7)); time.sleep(30)"
    monkeypatch.setattr(follow, "child_command", lambda job_id, argv: [sys.executable, "-c", script])
    asked = []

    def stop():
        asked.append(True)
        return len(asked) >= 2                                    # goes on once, then gives way

    assert follow.run_child("base", [], stop=stop, check_seconds=0.2) == 7 and len(asked) == 2


def test_a_priced_order_that_failed_preempts_the_base_order_once_its_back_off_has_passed():
    # P fails at once; the base order is mined meanwhile, and gives way to P once P's back-off is over.
    clock, mined, polls = _Clock(), [], []

    def mine(job_id):
        mined.append(job_id)
        clock.now += 1
        return 1

    def mine_base(job_id, preempted):
        mined.append(job_id)
        polls.append(preempted())                                 # P still backed off: goes on
        clock.now += follow.FAILED_BACKOFF_SECONDS
        polls.append(preempted())                                 # its back-off over: gives way
        return -2

    follow.follow_orders(list_orders=lambda: [_priced("P"), _base("base")], mine=mine, mine_base=mine_base,
                         fetch=lambda m: None, sleep=lambda s: None, clock=clock, rounds=3)
    assert mined == ["P", "base", "P"] and polls == [False, True]
