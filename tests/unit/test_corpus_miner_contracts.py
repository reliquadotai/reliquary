"""The corpus miner on a job priced by contract (``corpus.order_contracts``): its standing offer on the job's market,
its sealed bid once per window, the wait for a window to close, and a job it holds no contract on."""
from __future__ import annotations

import collections
import time

import pytest

from reliquary.corpus.token_auction import market_key
from reliquary.miner.corpus_miner import (
    NOT_CONTRACTED_WAIT_SECONDS, STANDING_REPOST_SECONDS, ContractBids, mine_steps,
)
from tests.unit.test_draw_leases import _Gen, _granted, _Tok
from tests.unit.test_eval_draw import _job


def _view(phase, *, ends=None, contract=None):
    return {"pricing": "contract", "phase": phase, "window_ends_at": ends, "ceiling_alpha_per_mtoken": 1.0,
            "contract": contract}


class _ContractClient:
    """A validator serving a job priced by contract: scripted lease answers, every ask and standing offer kept."""

    def __init__(self, leases, *, ask_view, ask_accepted=True, standing=None):
        self.leases, self.ask_view, self.ask_accepted = list(leases), ask_view, ask_accepted
        self.standing = standing if standing is not None else [{"accepted": True, "reason": "accepted"}]
        self.asks, self.standing_bodies, self.submitted = [], [], []

    def standing_ask(self, body):
        self.standing_bodies.append(body)
        return self.standing.pop(0) if len(self.standing) > 1 else self.standing[0]

    def ask(self, body):
        self.asks.append(body)
        view = self.ask_view() if callable(self.ask_view) else self.ask_view
        if self.ask_accepted:
            return {"accepted": True, "reason": "accepted", "detail": view}
        return {"accepted": False, "reason": "window_closed", "detail": view}

    def lease(self, body):
        return self.leases.pop(0) if self.leases else {"leased": False, "reason": "job_complete"}

    def release_lease(self, body):
        return {"leased": False, "reason": "released"}

    def submit(self, body):
        self.submitted.append((body["prompt_index"], body["cursor"]))
        return {"accepted": True, "reason": "accepted"}

    def open_prompts(self):
        return None


def _mine(client, sleep, **kw):
    return mine_steps(job=_job(), hotkey="5A", client=client, generator=_Gen(), tokenizer=_Tok(),
                      render=lambda i: f"prompt {i}", sign=lambda body: "sig", sleep=sleep,
                      sign_lease=lambda body: "lsig", ask_alpha_per_mtoken=0.25, ask_capacity=3, **kw)


def _refused(reason, view):
    return {"leased": False, "reason": reason, "detail": view}


def test_miner_posts_standing_offer():
    client = _ContractClient([_granted(0, 0, "a" * 32)], ask_view=_view("running"), ask_accepted=False)
    counts = _mine(client, sleep=lambda s: None)
    assert client.submitted == [(0, 0)]
    [body] = client.standing_bodies
    assert body["market"] == market_key(_job()) and body["miner_hotkey"] == "5A"
    assert body["micro_alpha_per_mtoken"] == 250_000 and body["capacity"] == 3 and body["signature"] == "lsig"
    # The window was closed: its refusal is no error, and outside a window nothing is posted again.
    assert counts["ask_window_closed"] == 1 and len(client.asks) == 1


def test_standing_offer_reposted_every_ten_minutes_and_stopped_by_a_404():
    now = [1000.0]
    client = _ContractClient([], ask_view=None,
                             standing=[{"accepted": True}, {"accepted": True}, None, {"accepted": True}])
    slept = []
    bids = ContractBids(client=client, job=_job(), hotkey="5A", alpha_per_mtoken=0.25, capacity=3,
                        sign_lease=lambda body: "lsig", post_bid=lambda: None, sleep=slept.append,
                        clock=lambda: now[0])
    bids.post_standing()
    bids.post_standing()
    assert len(client.standing_bodies) == 1                           # not again within ten minutes
    now[0] += STANDING_REPOST_SECONDS
    bids.post_standing()
    now[0] += STANDING_REPOST_SECONDS
    bids.post_standing()                                               # 404: no contract job on the market
    now[0] += 10 * STANDING_REPOST_SECONDS
    bids.post_standing()
    assert len(client.standing_bodies) == 3 and slept == []


def test_a_stale_standing_offer_waits_a_second_and_is_not_retried_at_once():
    now = [1000.0]
    client = _ContractClient([], ask_view=None, standing=[{"accepted": False, "reason": "stale_ask"}])
    slept = []
    bids = ContractBids(client=client, job=_job(), hotkey="5A", alpha_per_mtoken=0.25, capacity=3,
                        sign_lease=lambda body: "lsig", post_bid=lambda: None, sleep=slept.append,
                        clock=lambda: now[0])
    bids.post_standing()
    bids.post_standing()
    assert slept == [1.0] and len(client.standing_bodies) == 1
    now[0] += STANDING_REPOST_SECONDS
    bids.post_standing()
    assert len(client.standing_bodies) == 2


def test_miner_waits_out_the_window():
    ends = time.time() + 90
    client = _ContractClient([_refused("bidding", _view("bidding", ends=ends)), _granted(1, 0, "b" * 32)],
                             ask_view=_view("bidding", ends=ends))
    slept = []
    counts = _mine(client, sleep=slept.append)
    assert len(client.asks) == 1                                       # its bid in this window, once
    assert counts["lease_bidding"] == 1 and client.submitted == [(1, 0)]
    assert slept and 80 < slept[0] <= 90


def test_not_contracted_skips_job():
    ends = time.time() + 60
    client = _ContractClient([
        _refused("not_contracted", _view("running")),
        _refused("not_contracted", _view("running")),
        _refused("not_contracted", _view("topup", ends=ends)),         # a top-up window: bid once
        _refused("not_contracted", _view("topup", ends=ends)),
        _granted(2, 0, "c" * 32),
    ], ask_view=_view("running"), ask_accepted=False)
    slept = []
    counts = _mine(client, sleep=slept.append)
    assert counts["lease_not_contracted"] == 4 and client.submitted == [(2, 0)]
    assert len(client.asks) == 2                                       # at start, then the top-up window
    assert slept[:2] == [NOT_CONTRACTED_WAIT_SECONDS] * 2


def test_an_exiting_hotkey_stops_mining_the_job():
    client = _ContractClient([_refused("exiting", _view("running", contract={"state": "exiting"}))],
                             ask_view=_view("running"), ask_accepted=False)
    counts = _mine(client, sleep=lambda s: None)
    assert counts["lease_exiting"] == 1 and client.submitted == []


def test_an_auction_job_keeps_its_reposts():
    """No contract seen: the ask is reposted on ``no_ask`` as before, and a 404 ends the standing offers."""
    client = _ContractClient([{"leased": False, "reason": "no_ask"}, _granted(0, 0, "d" * 32)],
                             ask_view={"price_alpha_per_mtoken": 0.2}, standing=[None])
    _mine(client, sleep=lambda s: None)
    assert len(client.asks) == 2 and len(client.standing_bodies) == 1


def test_the_exit_body_is_signed_for_its_job():
    from reliquary.miner.corpus_miner import exit_body
    from reliquary.protocol.corpus_submission import CorpusExitRequest

    body = exit_body("job-1", "5A", lambda b: "esig")
    assert CorpusExitRequest(**body).job_id == "job-1" and body["signature"] == "esig"


@pytest.mark.parametrize(("order", "free"), [
    ({"auction": {"pricing": "contract", "phase": "bidding", "budget": 0, "leased": 0}}, True),
    ({"auction": {"pricing": "contract", "phase": "running", "budget": 0.0, "leased": 3}}, True),
    ({"auction": {"pricing": "contract", "phase": "ended", "budget": 0, "leased": 0}}, False),
    ({"auction": {"budget": 4, "leased": 4}}, False),
])
def test_the_follower_reads_a_contract_order(order, free):
    from reliquary.miner.agentic_follow import leases_free

    assert leases_free(order) is free


def test_an_agentic_miner_bids_once_waits_out_the_window_and_stops_on_exit(monkeypatch):
    import asyncio

    from reliquary.miner import corpus_miner
    from reliquary.miner.agentic_miner import Identity, harness_key, mine_agentic
    from tests.unit.test_agentic_miner import FakeClient, FakeEngine, FakeRunner, _drawn_job

    monkeypatch.setattr(corpus_miner, "WINDOW_WAIT_MIN_SECONDS", 0.01)
    ends = time.time() - 1                                             # closing now: the shortest wait

    class Client(FakeClient):
        def __init__(self):
            super().__init__()
            self.asks, self.standing_bodies = [], []
            self.answers = [_refused("bidding", _view("bidding", ends=ends)),
                            _refused("exiting", _view("running", contract={"state": "exiting"}))]

        def standing_ask(self, body):
            self.standing_bodies.append(body)
            return {"accepted": True, "reason": "accepted"}

        def ask(self, body):
            self.asks.append(body)
            return {"accepted": True, "reason": "accepted", "detail": _view("bidding", ends=ends)}

        def lease(self, body):
            return self.answers.pop(0)

        def release_lease(self, body):
            return {"leased": False, "reason": "released"}

    client = Client()
    identity = Identity("5Hot", sign=lambda body: "sig", episodes=2, sign_lease=lambda body: "lsig",
                        ask_alpha_per_mtoken=0.4, ask_capacity=8)
    counts = asyncio.run(asyncio.wait_for(mine_agentic(
        job=_drawn_job(), identities=[identity], client=client, engine=FakeEngine(),
        runners={harness_key(None): FakeRunner()}, decode=lambda ids: "".join(map(str, ids)),
        concurrency=1), timeout=10))
    assert len(client.asks) == 1 and [b["capacity"] for b in client.standing_bodies] == [8, 0]   # withdrawn on exit
    assert counts["5Hot"]["lease_bidding"] == 1 and counts["5Hot"]["lease_exiting"] == 1
    assert client.answers == []


def test_the_http_client_posts_standing_offers_and_exits():
    import httpx

    from reliquary.miner.corpus_miner import HttpCorpusClient

    seen, status = [], [200]

    def handle(request):
        seen.append(request.url.path)
        if status[0] != 200:
            return httpx.Response(status[0], json={"detail": "x"})
        return httpx.Response(200, json={"accepted": True, "reason": "accepted", "detail": {}})

    client = HttpCorpusClient(httpx.Client(transport=httpx.MockTransport(handle), base_url="http://v"),
                              job_id="job-1")
    assert client.standing_ask({"market": "m"})["accepted"] is True
    assert client.exit({"job_id": "job-1"})["accepted"] is True
    assert seen == ["/corpus/asks", "/corpus/jobs/job-1/exit"]
    status[0] = 404
    assert client.standing_ask({"market": "m"}) is None
    status[0] = 409
    assert client.standing_ask({"market": "m"}) == {"accepted": False, "reason": "stale_ask"}


def test_the_rl_transport_signs_its_standing_offer_and_exit_for_their_routes():
    import asyncio

    import httpx

    from reliquary.miner.rl_async import HttpRlTransport, RequestRefused
    from reliquary.protocol.signatures import build_rl_exit_binding, build_rl_standing_ask_binding

    bodies = []

    def handle(request):
        import json

        bodies.append((request.url.path, json.loads(request.content)))
        if request.url.path.endswith("/exit"):
            return httpx.Response(409, json={"reason": "exit_refused", "detail": {"why": "not_contracted"}})
        return httpx.Response(200, json={"accepted": True})

    signed = []

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            transport = HttpRlTransport(client, base_url="http://v", hotkey="5A", validator_hotkey="5V",
                                        prefix="/rl/t1", sign_binding=lambda b: signed.append(b) or "aa",
                                        clock=lambda: 1000.0)
            await transport.standing_ask("math", 500_000, 8)
            with pytest.raises(RequestRefused) as caught:
                await transport.exit("math")
            return caught.value

    refused = asyncio.run(run())
    assert refused.status == 409 and refused.detail == {"why": "not_contracted"}
    assert [path for path, _ in bodies] == ["/rl/t1/asks", "/rl/t1/exit"]
    assert signed == [
        build_rl_standing_ask_binding(hotkey="5A", at=1000, environment="math", micro_alpha_per_mtoken=500_000,
                                      capacity=8, validator_hotkey="5V", path="/rl/t1/asks"),
        build_rl_exit_binding(hotkey="5A", at=1000, environment="math", validator_hotkey="5V", path="/rl/t1/exit")]


# --- following orders priced by contract ---------------------------------------------------------------
def _contract_order(job_id, phase="running"):
    return {"job_id": job_id, "state": "open", "model": "org/A", "revision": "a" * 40, "pricing": "contract",
            "auction": {"pricing": "contract", "phase": phase, "ceiling_alpha_per_mtoken": 1.0}}


def _follower(orders, own, **options):
    from types import SimpleNamespace

    from reliquary.miner import agentic_follow as follow

    launched, children = [], {}

    class Child:
        def __init__(self):
            self.code = None

        def poll(self):
            return self.code

        def terminate(self):
            self.code = -15

        def wait(self, timeout=None):
            return self.code

        def kill(self):
            self.code = -9

    def launch(job_id, slot, hotkey):
        launched.append(job_id)
        children[job_id] = Child()
        return children[job_id]

    job = SimpleNamespace(checkpoint_repo="org/A", checkpoint_revision="a" * 40,
                          episode=SimpleNamespace(kind="suite", max_total_tokens=1000))
    follower = follow.AgenticFollower(
        list_jobs=lambda: {"sandbox_hotkey": "5Val", "orders": orders()}, read_manifest=lambda job_id: job,
        launch=launch, fetch=lambda m: None, parse=lambda raw: raw, serve_refusal=lambda j: None,
        sleep=lambda s: None, own_view=own, **options)
    return follower, launched, children


def test_the_follower_starts_the_job_it_holds_a_contract_on(monkeypatch):
    from reliquary.corpus import job as job_module

    monkeypatch.setattr(job_module, "is_signed_sandbox", lambda job: False)
    views = {"lost": {"phase": "running", "contract": None},
             "won": {"phase": "running", "contract": {"state": "active", "price_alpha_per_mtoken": 0.3}},
             "left": {"phase": "running", "contract": {"state": "exiting"}}}
    orders = [_contract_order("lost"), _contract_order("left"), _contract_order("won"),
              {"job_id": "auction", "state": "open", "model": "org/A", "revision": "a" * 40,
               "auction": {"price_alpha_per_mtoken": 0.9}}]
    follower, launched, _ = _follower(lambda: orders, views.get)
    follower.step()
    assert launched == ["won"]                        # its contract first, over a better paying auction
    assert "left" in follower.done                    # its exit is final: never started again


def test_a_child_left_uncontracted_frees_its_slot_until_a_window_opens(monkeypatch):
    from reliquary.corpus import job as job_module
    from reliquary.miner import agentic_follow as follow

    monkeypatch.setattr(job_module, "is_signed_sandbox", lambda job: False)
    now = [0.0]
    views = {"a": {"phase": "bidding", "contract": None}, "b": {"phase": "running", "contract": None}}
    orders = [_contract_order("a"), _contract_order("b")]
    follower, launched, children = _follower(lambda: orders, views.get, clock=lambda: now[0])
    follower.step()
    assert launched == ["a"]                          # a window open: the child bids there
    views["a"] = {"phase": "running", "contract": None}  # it lost: its child ends
    children["a"].code = follow.UNCONTRACTED_EXIT_CODE
    views["b"] = {"phase": "topup", "contract": None}
    follower.step()
    assert launched == ["a", "b"] and "a" in follower.uncontracted and "a" not in follower.done
    # Without its own view, a left order waits UNCONTRACTED_RECHECK_SECONDS.
    follower.own_view = None
    children["b"].code = follow.UNCONTRACTED_EXIT_CODE
    now[0] += 30
    follower.step()
    assert launched == ["a", "b"]
    now[0] += follow.UNCONTRACTED_RECHECK_SECONDS
    follower.step()
    assert launched[2:] == ["a"]


def test_a_followed_agentic_child_leaves_a_job_it_holds_no_contract_on():
    import asyncio

    from reliquary.miner.agentic_miner import Identity, harness_key, mine_agentic
    from tests.unit.test_agentic_miner import FakeClient, FakeEngine, FakeRunner, _drawn_job

    class Client(FakeClient):
        def __init__(self):
            super().__init__()
            self.leases = 0

        def standing_ask(self, body):
            return {"accepted": True, "reason": "accepted"}

        def ask(self, body):
            return {"accepted": False, "reason": "window_closed", "detail": _view("running")}

        def lease(self, body):
            self.leases += 1
            return _refused("not_contracted", _view("running"))

        def release_lease(self, body):
            return {"leased": False, "reason": "released"}

    client = Client()
    identity = Identity("5Hot", sign=lambda body: "sig", episodes=2, sign_lease=lambda body: "lsig",
                        ask_alpha_per_mtoken=0.4, ask_capacity=8, leave_uncontracted=True)
    counts = asyncio.run(asyncio.wait_for(mine_agentic(
        job=_drawn_job(), identities=[identity], client=client, engine=FakeEngine(),
        runners={harness_key(None): FakeRunner()}, decode=lambda ids: "".join(map(str, ids)),
        concurrency=1), timeout=10))
    assert counts["5Hot"]["left_uncontracted"] == 1 and client.leases == 1


# --- leaving a contract withdraws the standing offer; the single-turn follower ----------------------------
class _StandingClient(_ContractClient):
    """``POST /corpus/asks`` on a real ``Standing``, as the route keeps it (issued_at strictly newer)."""

    def __init__(self, leases, standing, **kw):
        super().__init__(leases, ask_view=_view("running"), ask_accepted=False, **kw)
        self.book = standing

    def standing_ask(self, body):
        self.standing_bodies.append(body)
        why = self.book.post_standing(body["miner_hotkey"], f"hotkey:{body['miner_hotkey']}", "m",
                                      body["micro_alpha_per_mtoken"] / 1e6, body["capacity"],
                                      issued_at=body["issued_at"])
        return {"accepted": False, "reason": why} if why else {"accepted": True, "reason": "accepted"}


def test_an_exit_withdraws_the_standing_offer_so_a_later_window_does_not_count_it(monkeypatch):
    from reliquary.miner import corpus_miner
    from tests.unit.contract_helpers import close_window, make_contracts

    now = [1000.0]                                    # frozen: the withdrawal lands in the offer's second (409)
    monkeypatch.setattr(corpus_miner.time, "time", lambda: now[0])
    contracts, clock, standing, _ = make_contracts(slots=8)
    client = _StandingClient([_refused("exiting", _view("running", contract={"state": "exiting"}))], standing)
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    counts = _mine(client, sleep=sleep)
    assert counts["lease_exiting"] == 1 and counts["standing_withdrawn"] == 1
    assert [b["capacity"] for b in client.standing_bodies] == [3, 0, 0] and slept == [1.0]
    assert "5A" not in standing.standing_offers("m")
    close_window(contracts, clock)                    # the market's next window: no bid from 5A
    assert contracts.view("5A")["contract"] is None and contracts.view("5A")["waitlisted"] is False


def test_the_exit_command_withdraws_the_standing_offer(monkeypatch):
    from types import SimpleNamespace

    import typer

    from reliquary.cli import main

    class Client:
        def __init__(self):
            self.standing = []

        def job(self):
            return {"job_id": "j"}

        def standing_ask(self, body):
            self.standing.append(body)
            return {"accepted": True, "reason": "withdrawn"}

    client = Client()
    monkeypatch.setattr("reliquary.corpus.job.parse_job", lambda raw: _job())
    wallet = SimpleNamespace(hotkey=SimpleNamespace(ss58_address="5A", sign=lambda b: b"\x01"))
    monkeypatch.setattr("reliquary.protocol.signatures.sign_corpus_lease", lambda w, body: "lsig")
    echoed = []
    monkeypatch.setattr(typer, "echo", lambda *a, **k: echoed.append(a[0]))
    main._withdraw_corpus_standing(client, "j", wallet)
    [body] = client.standing
    assert body["capacity"] == 0 and body["market"] == market_key(_job()) and body["signature"] == "lsig"


def test_a_followed_corpus_child_leaves_a_job_it_holds_no_contract_on():
    client = _ContractClient([_refused("not_contracted", _view("running"))] * 3, ask_view=_view("running"),
                             ask_accepted=False)
    slept = []
    counts = _mine(client, sleep=slept.append, leave_uncontracted=True)
    assert counts["left_uncontracted"] == 1 and slept == [] and len(client.leases) == 2


def test_the_single_turn_follower_mines_its_contract_first_and_never_an_exited_job():
    from reliquary.miner import order_follow as follow

    views = {"lost": {"phase": "running", "contract": None},
             "won": {"phase": "running", "contract": {"state": "active"}},
             "left": {"phase": "running", "contract": {"state": "exiting"}},
             "later": {"phase": "running", "contract": None}}
    orders = [_contract_order("lost"), _contract_order("left"), _contract_order("later"),
              {"job_id": "auction", "state": "open", "model": "org/A", "revision": "a" * 40},
              _contract_order("won")]
    codes = {"won": follow.EXITED_EXIT_CODE, "auction": 0, "later": follow.UNCONTRACTED_EXIT_CODE}
    mined = []

    def mine(job_id):
        mined.append(job_id)
        if job_id == "auction" and mined.count("auction") == 1:
            views["later"] = {"phase": "topup", "contract": None}      # a top-up opens there
        if job_id == "later":
            views["later"] = {"phase": "running", "contract": None}    # it lost: no contract, no window
        return codes[job_id]

    follow.follow_orders(list_orders=lambda: orders, mine=mine, fetch=lambda m: None, sleep=lambda s: None,
                         rounds=5, own_view=views.get)
    # its contract first; never "lost" (no window), "left" (its exit) nor "won" again after its exit
    assert mined[:3] == ["won", "auction", "later"] and "lost" not in mined and "left" not in mined
    assert mined.count("won") == 1 and mined.count("later") == 1


def test_an_agentic_miner_offers_no_more_than_it_runs_at_once():
    from reliquary.cli.main import _agentic_ask_capacity

    assert _agentic_ask_capacity(0.4, None, 4) == 4
    assert _agentic_ask_capacity(0.4, 16, 4) == 4                     # a follower slot's share: never more
    assert _agentic_ask_capacity(0.4, 2, 4) == 2
    assert _agentic_ask_capacity(None, None, 4) is None


def test_a_withdrawal_still_refused_after_its_retry_is_not_counted():
    client = _ContractClient([], ask_view=None, standing=[{"accepted": False, "reason": "stale_ask"}])
    counts = collections.Counter()
    bids = ContractBids(client=client, job=_job(), hotkey="5A", alpha_per_mtoken=0.25, capacity=3,
                        sign_lease=lambda body: "lsig", post_bid=lambda: None, sleep=lambda s: None,
                        counts=counts)
    bids.withdraw()
    assert len(client.standing_bodies) == 2 and counts["standing_withdrawn"] == 0


def test_a_lease_refusal_with_a_bare_string_detail_is_no_crash():
    client = _ContractClient([{"leased": False, "reason": "not_contracted", "detail": "not_contracted"},
                              _granted(0, 0, "a" * 32)], ask_view=_view("running"), ask_accepted=False)
    counts = _mine(client, sleep=lambda s: None, leave_uncontracted=True)
    assert counts["left_uncontracted"] == 1
