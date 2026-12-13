"""Orders priced by contract, through their routes: the job builds ``OrderContracts``, a lease waits for the window
and then pays its holder's own offer, the record carries the lease's audit share, standing offers and exits are
signed routes, and an auction job is untouched."""
from __future__ import annotations

import asyncio
import json
import math
import secrets
import time
from types import SimpleNamespace

import pytest

from reliquary.corpus.miner_standing import Standing
from reliquary.corpus.contract_demand import QUEUE_TARGET_CARD_SECONDS, QUEUE_TAU_SECONDS
from reliquary.corpus.order_contracts import OrderContracts, order_demand
from reliquary.corpus.token_auction import AuctionParams, TokenAuction, job_auction
from reliquary.validator.corpus_periods import price_params
from tests.unit.contract_helpers import Clock, FakeDemand
from tests.unit.test_corpus_service import _r2_client, fake_r2  # noqa: F401  (fixtures)
from tests.unit.test_draw_leases import _submit_as

EMISSION = 100.0
MARKET = "org/Frozen|turn"


class _Records:
    def __init__(self):
        self.submissions = {}

    async def write_submission(self, job_id, submission_id, record):
        if submission_id in self.submissions:
            return False
        self.submissions[submission_id] = record
        return True


def _contracts(clock, standing=None, *, slots=4, coldkey_of=None, order_q=1.0):
    return OrderContracts(AuctionParams(ceiling=0.5 / 1e6 / EMISSION, miner_alpha_per_period=EMISSION),
                          kind="order", job_id="swe-v1", market=MARKET, demand=FakeDemand(slots),
                          standing=standing if standing is not None else Standing(None, clock=clock),
                          coldkey_of=coldkey_of, order_q=order_q, clock=clock, mean_tokens=100)


def _app(fake_r2, auction, records, *, prompts=2, slots=1, coldkey_of=None, seed=True):
    """The jobs router over one draw job's router, as the order control mounts it."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from reliquary.infrastructure import corpus_job_store as job_store
    from reliquary.validator.corpus_service import CorpusJobRoutes, build_corpus_jobs_router, build_corpus_router
    from tests.unit.test_corpus_service import (
        _CountingStore, _Environment, _manifest, _Renderer, _SeededJob, _Tokenizer,
    )

    raw = {**_manifest(), "prompt_count": prompts, "slots_per_prompt": slots, "seed": 5,
           "sampling": {**_manifest()["sampling"], "draw": "gumbel_max"}}
    if seed:
        asyncio.run(job_store.write_job(raw, None, **fake_r2))
    seeded = _SeededJob(_CountingStore(fake_r2), _Renderer(), _Environment(), raw)
    router = build_corpus_router(
        job_id="swe-v1", store=seeded.store, tokenizer=_Tokenizer(), renderer=seeded.renderer,
        verify_signature=lambda request: True, verify_lease_signature=lambda request: request.signature != "bad",
        prompt_job_for=seeded.prompt_job_for, records=records, durable_records=False, auction=auction,
        coldkey_of=coldkey_of)
    routes = CorpusJobRoutes()
    routes.add("swe-v1", router, spec=SimpleNamespace(job_id="swe-v1", checkpoint_repo="org/Frozen", episode=None))
    app = FastAPI()
    app.include_router(build_corpus_jobs_router(routes, legacy=True))
    return TestClient(app), routes


def _signed(**body):
    return {**body, "issued_at": int(time.time()), "nonce": secrets.token_hex(16),
            "signature": body.pop("signature", "ok")}


def _ask(client, hotkey, alpha, capacity=4):
    return client.post("/corpus/jobs/swe-v1/ask", json=_signed(
        job_id="swe-v1", miner_hotkey=hotkey, micro_alpha_per_mtoken=int(alpha * 1e6), capacity=capacity)).json()


def _lease(client, hotkey):
    return client.post("/corpus/jobs/swe-v1/lease", json=_signed(job_id="swe-v1", miner_hotkey=hotkey)).json()


def _standing(client, hotkey, alpha, capacity, market=MARKET, signature="ok"):
    return client.post("/corpus/asks", json=_signed(
        miner_hotkey=hotkey, market=market, micro_alpha_per_mtoken=int(alpha * 1e6), capacity=capacity,
        signature=signature))


def _contract_params(**extra):
    return {"settlement": "period-ema-v1", "pricing": "contract", **price_params(0.5, EMISSION, 1.0), **extra}


def test_the_last_submission_updates_contract_demand_without_another_lease_request(fake_r2):  # noqa: F811
    clock = Clock(time.time())
    contracts = _contracts(clock, slots=4)
    client, _ = _app(fake_r2, contracts, _Records(), prompts=1)
    assert _ask(client, "5A", 0.3)["accepted"]
    clock.now += 121
    lease = _lease(client, "5A")
    assert _submit_as(client, "5A", lease["prompt_index"], lease["slot"])["accepted"]
    assert contracts.progress_tokens() == 0


def test_contract_job_builds_order_contracts():
    job = SimpleNamespace(job_id="swe-v1", checkpoint_repo="org/Frozen", episode=None)
    demand = FakeDemand(3)
    built = job_auction(_contract_params(contract_window_seconds=60, audit_q=0.5), job=job, demand=demand,
                        coldkey_of=lambda h: "5COLD", order_q=0.5, outage=lambda: False)
    assert isinstance(built, OrderContracts)
    view = built.view()
    assert view["pricing"] == "contract" and view["phase"] == "bidding"
    assert view["window_ends_at"] - built._opened_at == 60
    assert built._market == MARKET and built._order_q == 0.5 and built._demand is demand
    assert built._op("5A") == "coldkey:5COLD"
    # No demand given: the initial leases at the close, never a crash.
    assert isinstance(job_auction(_contract_params(), job=job), OrderContracts)


def test_order_demand_reports_to_the_market_pace_and_takes_its_share():
    from reliquary.corpus import lease_allocator as la

    clock = Clock()
    market = f"org/Pace-{secrets.token_hex(4)}|turn"
    demand, bind = order_demand(job_id="o1", market=market, audit=lambda: (1000.0, 1.0),
                                backlog_records=lambda: 2, clock=clock)
    contracts = _contracts(clock, slots=4)
    bind(contracts)
    contracts.note_progress(10, 110)
    contracts.post_ask("5A", 0.3, 4)
    pace = la.market_pace(market, clock)
    # An auction order on the same card, reported as ``TokenAuction._report`` does.
    pace.report("a1", q=1.0, remaining_tokens=360_000, deadline=clock.now + 3600, supply=1e9, backlog_tokens=0.0,
                unmet_at=None)
    assert demand.needed_slots(clock.now) is not None
    report = pace._jobs["o1"]
    assert report.remaining_tokens == pytest.approx(100 * 100)
    assert report.backlog_tokens == pytest.approx(2 * 100)
    assert report.q == 1.0
    # Unsigned offers are no supply: an order holds no audit share for miners it has not contracted.
    assert report.supply == pytest.approx(0.0)
    # One card split between both: the auction order keeps at least its deadline floor, never the whole of it.
    assert pace.target("a1") >= 100.0
    assert 0 < pace.target("o1") < 1000.0
    assert pace.target("o1") + pace.target("a1") == pytest.approx(1000.0)


def test_lease_refused_bidding_then_granted_at_own_price(fake_r2):
    clock = Clock(time.time())
    contracts = _contracts(clock, slots=8)
    client, _ = _app(fake_r2, contracts, _Records())
    refused = _lease(client, "5A")
    assert refused["reason"] == "bidding"
    assert refused["detail"]["window_ends_at"] == pytest.approx(clock.now + 120)
    assert _ask(client, "5A", 0.3)["accepted"] is True
    assert _ask(client, "5B", 0.2)["accepted"] is True
    clock.now += 121
    late = _ask(client, "5C", 0.1)
    assert late["reason"] == "window_closed" and "window_ends_at" in late["detail"]
    lease = _lease(client, "5A")
    assert lease["leased"] is True
    assert lease["detail"]["price_alpha_per_mtoken"] == pytest.approx(0.3)
    assert _lease(client, "5B")["detail"]["price_alpha_per_mtoken"] == pytest.approx(0.2)
    outsider = _lease(client, "5C")
    assert outsider["reason"] == "not_contracted" and "window_ends_at" in outsider["detail"]


def test_accepted_record_carries_lease_q(fake_r2):
    clock = Clock(time.time())
    contracts = _contracts(clock, slots=4, order_q=0.25)
    records = _Records()
    client, _ = _app(fake_r2, contracts, records)
    _ask(client, "5A", 0.3)
    clock.now += 121
    lease = _lease(client, "5A")
    assert _submit_as(client, "5A", lease["prompt_index"], lease["slot"])["accepted"] is True
    (record,) = records.submissions.values()
    assert contracts.params.alpha_of(record["lease_price"]) == pytest.approx(0.3)
    # A new coldkey's trust term: q = 1 until it has clean audits.
    assert record["lease_q"] == pytest.approx(contracts.view("5A")["q"])
    assert 0 < record["lease_q"] <= 1


def test_record_store_keeps_lease_q_optional():
    from reliquary.infrastructure import corpus_record_store as store
    from reliquary.infrastructure.corpus_record_store import _record_identity, submission_meta
    from reliquary.protocol.corpus_submission import CorpusCompletion
    from tests.unit.test_corpus_service import EOS

    completion = CorpusCompletion(tokens=[7, 7, EOS], text="x").model_dump()
    record = {"schema": store.RECORD_SCHEMA_V1, "submission_id": "ab" * 32, "job_id": "swe-v1", "hotkey": "5A",
              "cursor": 0, "prompt_index": 0, "rendered_prompt": "p", "received_at": 1.0, "token_count": 3,
              "completions": [completion]}
    priced = {**record, "lease_price": 1e-6, "lease_debit": 0.0}
    _record_identity("swe-v1", "ab" * 32, priced)
    _record_identity("swe-v1", "ab" * 32, {**priced, "lease_q": 0.25})
    for bad in (0.0, 1.5, -0.1, float("nan"), "0.5"):
        with pytest.raises(ValueError):
            _record_identity("swe-v1", "ab" * 32, {**priced, "lease_q": bad})
    # Not part of the pair: the pair stays both or neither.
    with pytest.raises(ValueError):
        _record_identity("swe-v1", "ab" * 32, {**record, "lease_price": 1e-6, "lease_q": 0.5})
    tail = json.dumps({"cursor": 0, "hotkey": "5A", "received_at": 2.0, "token_count": 9, "lease_price": 1.5e-6,
                       "lease_debit": 0.0, "lease_q": 0.25, "completions": []}, sort_keys=True)
    meta = submission_meta(tail.replace(" ", "").encode())
    assert meta["lease_q"] == pytest.approx(0.25)
    assert "lease_q" not in submission_meta(json.dumps(
        {"cursor": 0, "hotkey": "5A", "received_at": 2.0, "token_count": 9}).replace(" ", "").encode())


def test_standing_ask_route_signed_and_withdrawn_with_zero(fake_r2, monkeypatch):
    from reliquary.corpus import miner_standing

    monkeypatch.setattr(miner_standing, "_shared", {})
    monkeypatch.delenv("RELIQUARY_AUCTION_STATE_DIR", raising=False)
    clock = Clock(time.time())
    client, _ = _app(fake_r2, _contracts(clock), _Records(), coldkey_of=lambda h: "5COLD")
    assert _standing(client, "5A", 0.3, 4, signature="bad").json()["reason"] == "bad_signature"
    answer = _standing(client, "5A", 0.3, 4).json()
    assert answer["accepted"] is True and answer["detail"]["price_alpha_per_mtoken"] == pytest.approx(0.3)
    book = miner_standing.shared_standing()
    assert book.standing_offers(MARKET) == {"5A": (pytest.approx(0.3), 4)}
    assert book._read()["offers"][MARKET]["5A"][2] == "coldkey:5COLD"
    withdrawn = _signed(miner_hotkey="5A", market=MARKET, micro_alpha_per_mtoken=300_000, capacity=0)
    withdrawn["issued_at"] += 1                       # newer than the post above
    assert client.post("/corpus/asks", json=withdrawn).json()["reason"] == "withdrawn"
    assert book.standing_offers(MARKET) == {}
    # An older post sent again (a new nonce, so not a replay of the request): refused, the offer stays withdrawn.
    late = _standing(client, "5A", 0.3, 4)
    assert late.status_code == 409 and late.json()["detail"] == "stale_ask"
    assert book.standing_offers(MARKET) == {}
    unknown = _standing(client, "5A", 0.3, 4, market="org/Other|turn")
    assert unknown.status_code == 404 and unknown.json()["detail"] == "unknown_market"
    body = _signed(miner_hotkey="5B", market=MARKET, micro_alpha_per_mtoken=1, capacity=1)
    assert client.post("/corpus/asks", json=body).json()["accepted"] is True
    assert client.post("/corpus/asks", json=body).json()["reason"] == "replayed_request"


def test_standing_asks_need_a_served_contract_job_on_the_market(fake_r2):
    auction = TokenAuction(AuctionParams(ceiling=0.5 / 1e6 / EMISSION, miner_alpha_per_period=EMISSION))
    client, _ = _app(fake_r2, auction, _Records())
    answer = _standing(client, "5A", 0.3, 4)
    assert answer.status_code == 404 and answer.json()["detail"] == "unknown_market"


def test_contracts_on_a_real_order_demand_take_the_paced_slots():
    from reliquary.corpus import lease_allocator as la
    from reliquary.corpus.order_contracts import LEASE_NO_HISTORY_SECONDS

    clock = Clock()
    market = f"org/E2E-{secrets.token_hex(4)}|turn"
    demand, bind = order_demand(job_id="e2e", market=market, audit=lambda: (1.0, 1.0),
                                backlog_records=lambda: None, clock=clock)
    contracts = OrderContracts(AuctionParams(ceiling=0.5 / 1e6 / EMISSION, miner_alpha_per_period=EMISSION),
                               kind="order", job_id="e2e", market=market, demand=demand,
                               standing=Standing(None, clock=clock), clock=clock, mean_tokens=90)
    bind(contracts)
    assert contracts.post_ask("5A", 0.2, 3) is None
    assert contracts.post_ask("5B", 0.3, 3) is None
    clock.now += 121
    terms = contracts.admit("5A")
    assert not isinstance(terms, str)
    # A slot delivers 90 tokens per 900 s (no history yet); the card audits 1 token/s at q 1 and the queue stands
    # at its target: 1 / 0.1 = 10 slots needed, capped by the card's share; 3 + 3 offered, all taken.
    slot_rate = 90 / LEASE_NO_HISTORY_SECONDS
    target = la.market_pace(market, clock).target("e2e")
    needed = min(10, -(-target // slot_rate))
    assert needed == 10                                # not the 64 initial leases: paced on the card
    view = contracts.view()
    assert view["budget"] == needed
    assert contracts.view("5A")["contract"]["slots"] == 3
    assert contracts.view("5B")["contract"]["slots"] == min(3, needed - 3)


def test_exit_route(fake_r2):
    clock = Clock(time.time())
    contracts = _contracts(clock, slots=4)
    client, _ = _app(fake_r2, contracts, _Records())
    _ask(client, "5A", 0.3)
    clock.now += 121

    def exit_(hotkey, signature="ok"):
        return client.post("/corpus/jobs/swe-v1/exit", json=_signed(job_id="swe-v1", miner_hotkey=hotkey,
                                                                    signature=signature)).json()

    assert exit_("5A", signature="bad")["reason"] == "bad_signature"
    assert exit_("5B")["reason"] == "not_contracted"
    left = exit_("5A")
    assert left["accepted"] is True and left["detail"]["contract"]["state"] == "exiting"
    assert _lease(client, "5A")["reason"] == "exiting"


def test_exit_route_refused_on_an_auction_job(fake_r2):
    auction = TokenAuction(AuctionParams(ceiling=0.5 / 1e6 / EMISSION, miner_alpha_per_period=EMISSION))
    client, _ = _app(fake_r2, auction, _Records())
    answer = client.post("/corpus/jobs/swe-v1/exit", json=_signed(job_id="swe-v1", miner_hotkey="5A"))
    assert answer.status_code == 404 and answer.json()["detail"] == "not_contracted_pricing"


def test_auction_job_unchanged(fake_r2):
    job = SimpleNamespace(job_id="swe-v1", checkpoint_repo="org/Frozen", episode=None)
    params = {"settlement": "period-ema-v1", "pricing": "auction", **price_params(0.5, EMISSION, 1.0)}
    auction = job_auction(params, job=job, demand=FakeDemand(1), coldkey_of=lambda h: "x", order_q=0.1)
    assert type(auction) is TokenAuction
    assert auction.view()["pricing"] == "auction"
    client, routes = _app(fake_r2, auction, _Records())
    assert routes.orders()[0]["pricing"] == "auction"
    _ask(client, "5A", 0.3)
    lease = _lease(client, "5A")
    assert lease["leased"] is True and lease["detail"]["price_alpha_per_mtoken"] == pytest.approx(0.3)


def test_standing_asks_and_exits_are_signed_under_their_own_domains():
    from reliquary.protocol.corpus_submission import CorpusExitRequest, CorpusLeaseRequest, CorpusStandingAskRequest
    from reliquary.protocol.signatures import (
        build_contract_exit_binding, build_corpus_lease_binding, build_corpus_standing_ask_binding,
    )

    fields = {"job_id": "swe-v1", "miner_hotkey": "5A", "issued_at": 7, "nonce": "ab" * 16, "signature": "s"}
    exit_ = CorpusExitRequest(**fields)
    lease = CorpusLeaseRequest(**fields)
    # Same fields as a lease request: told apart by type, never replayable as one.
    assert build_corpus_lease_binding(exit_) == build_contract_exit_binding(exit_)
    assert build_corpus_lease_binding(exit_) != build_corpus_lease_binding(lease)
    ask = CorpusStandingAskRequest(miner_hotkey="5A", market=MARKET, micro_alpha_per_mtoken=3, capacity=2,
                                   issued_at=7, nonce="ab" * 16, signature="s")
    assert build_corpus_lease_binding(ask) == build_corpus_standing_ask_binding(ask)
    for change in ({"capacity": 0}, {"market": "x|turn"}, {"micro_alpha_per_mtoken": 4}):
        assert build_corpus_standing_ask_binding(ask.model_copy(update=change)) != build_corpus_standing_ask_binding(ask)


@pytest.mark.parametrize("restored_full", [False, True])
def test_the_order_control_wires_a_contract_order(monkeypatch, tmp_path, restored_full):
    from unittest.mock import MagicMock

    from reliquary.corpus import miner_standing
    from reliquary.corpus.token_auction import state_path_for
    from reliquary.validator.eval_control import build_eval_control
    from tests.unit.test_corpus_body_cap_routers import _big_job

    monkeypatch.setattr(miner_standing, "_shared", {})
    monkeypatch.delenv("RELIQUARY_AUCTION_STATE_DIR", raising=False)
    job = _big_job()
    if restored_full:
        monkeypatch.setenv("RELIQUARY_AUCTION_STATE_DIR", str(tmp_path))
        state_path_for(job.job_id).write_text(json.dumps({
            "phase": "topup", "topup_needed": 2, "needed": 2, "bids": {"5A": [1e-10, 2]},
        }))
    dispatcher = MagicMock()
    dispatcher.audit_pace.return_value = (1000.0, 0.5)
    dispatcher.pending_items.return_value = 0
    _, job_set = build_eval_control(store=MagicMock(), records=MagicMock(), dispatcher=dispatcher,
                                    directory=MagicMock(), verify_signature=lambda request: True,
                                    operator_of=lambda hotkey: "5COLD")
    w = SimpleNamespace(entry=SimpleNamespace(job_id=job.job_id, params=_contract_params(audit_q=0.25)),
                        tokenizer=MagicMock(), renderer=None, prompt_job_for=None, on_accepted=None, job=job,
                        proof=SimpleNamespace(chunk_tokens=32), vocab_size=None, is_banned=None, seen_index=None,
                        auditor=SimpleNamespace(audit_backlog=lambda: 3),
                        initial_progress=(3, 3) if restored_full else None)
    router = job_set._router_for(w)
    contracts = router.auction
    assert isinstance(contracts, OrderContracts)
    if restored_full:
        view = router.auction_view()
        assert view["phase"] == "running" and view["budget"] == 0 and view["contracts"] == 0
        assert contracts.snapshot()["bids"] == {}
        return
    assert contracts._order_q == 0.25 and contracts._op("5A") == "coldkey:5COLD"
    assert contracts._outage() is False and contracts._bids_refused() is False
    job_set._routes.stop_lease_clock_on(str(job.job_id), "held")
    job_set._routes.hold(str(job.job_id), lambda: False, why=lambda: "held")
    assert contracts._outage() is True
    # Held: every ask is refused (admission), so its window waits.
    assert contracts._bids_refused() is True
    later = contracts.view()["window_ends_at"] + 600
    contracts._clock = lambda: later
    contracts.tick()
    assert contracts.phase == "bidding"
    assert contracts.view()["window_ends_at"] == pytest.approx(later + contracts._window_seconds)
    contracts.note_progress(1, 3)
    assert contracts._remaining_tokens() == pytest.approx(2 * contracts.mean_tokens)
    assert contracts._demand._backlog() == pytest.approx(3 * contracts.mean_tokens)


ALICE = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
BOB = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"


def test_the_auction_route_shows_a_hotkey_whether_it_holds_a_contract(fake_r2):
    """The order follower reads whether it holds a contract per order (``?hotkey=``, unsigned): never its sealed
    terms (price, slots, allowance, debt, r, q), which only its signed calls answer with."""
    clock = Clock(time.time())
    client, _ = _app(fake_r2, _contracts(clock, slots=4), _Records())
    asked = _ask(client, ALICE, 0.3)
    clock.now += 121
    public = client.get("/corpus/jobs/swe-v1/auction").json()
    assert "contract" not in public and public["phase"] == "running"
    own = client.get("/corpus/jobs/swe-v1/auction", params={"hotkey": ALICE}).json()
    assert own["contract"] == {"state": "active"}
    for key in ("price_alpha_per_mtoken", "debt_alpha", "reliability", "q", "allowance", "waitlisted"):
        assert key not in own
    assert client.get("/corpus/jobs/swe-v1/auction", params={"hotkey": BOB}).json()["contract"] is None
    assert client.get("/corpus/jobs/swe-v1/auction", params={"hotkey": "5A"}).status_code == 422
    # Signed: the ask's answer carries the hotkey's own terms.
    assert asked["accepted"] is True and "price_alpha_per_mtoken" in asked["detail"]


def _on_loop() -> bool:
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def test_contract_calls_from_the_routes_run_off_the_event_loop(fake_r2):
    """A contract's calls write its state and the shared standing under a file lock: never on the event loop."""
    clock = Clock(time.time())
    contracts = _contracts(clock, slots=4)
    client, _ = _app(fake_r2, contracts, _Records())
    seen: dict[str, list[bool]] = {}
    for name in ("post_ask", "exit", "view", "observe_delivery"):
        real = getattr(contracts, name)

        def spy(*a, _real=real, _name=name, **kw):
            seen.setdefault(_name, []).append(_on_loop())
            return _real(*a, **kw)

        setattr(contracts, name, spy)
    _ask(client, ALICE, 0.3)
    _ask(client, "5A", 0.3)
    clock.now += 121
    lease = _lease(client, "5A")
    assert _submit_as(client, "5A", lease["prompt_index"], lease["slot"])["accepted"] is True
    client.get("/corpus/jobs")
    client.get("/corpus/jobs/swe-v1/auction", params={"hotkey": ALICE})
    client.post("/corpus/jobs/swe-v1/exit", json=_signed(job_id="swe-v1", miner_hotkey="5A"))
    assert set(seen) == {"post_ask", "exit", "view", "observe_delivery"}
    assert not any(on for calls in seen.values() for on in calls), seen


def test_the_corpus_validator_refuses_contract_pricing():
    from reliquary.validator.corpus_validator import refuse_contract_pricing

    with pytest.raises(ValueError, match="order control"):
        refuse_contract_pricing({"pricing": "contract"})
    refuse_contract_pricing({"pricing": "auction"})
    refuse_contract_pricing(None)


def test_an_order_sized_on_its_own_cards_ignores_its_market_share():
    """``own_audit``: the order's cards (K x a card's capacity) size its leases; its share of the market's live cards
    (crowded by other orders, or by an eval with no miners) does not cap it, though it still reports to the pace."""
    from reliquary.corpus import lease_allocator as la

    clock = Clock()
    market = f"org/Own-{secrets.token_hex(4)}|turn"
    demand, bind = order_demand(job_id="own", market=market, audit=lambda: (100.0, 1.0),
                                own_audit=lambda: (5000.0, None), backlog_records=lambda: 0, clock=clock)
    contracts = _contracts(clock, slots=4)
    bind(contracts)
    contracts.note_progress(10, 110)
    pace = la.market_pace(market, clock)
    pace.report("hog", q=1.0, remaining_tokens=1e9, deadline=clock.now + 600, supply=1e9, backlog_tokens=0.0,
                unmet_at=None)
    needed = demand.needed_slots(clock.now)
    rate = 5000.0 / contracts.q_avg() + QUEUE_TARGET_CARD_SECONDS * 5000.0 / QUEUE_TAU_SECONDS
    assert needed == math.ceil(rate / contracts.slot_rate())
    assert "own" in pace._jobs                      # still reported
    assert pace.target("own") < rate                # its share would have capped it


def test_a_signed_episode_contract_order_measures_disappearances_over_two_of_its_leases():
    from reliquary.corpus.draw_leases import lease_seconds
    from reliquary.corpus.order_contracts import DISAPPEAR_SECONDS

    sandbox = SimpleNamespace(budgets=SimpleNamespace(wall_s=7200))
    job = SimpleNamespace(job_id="agentic-v1", checkpoint_repo="org/Frozen",
                          episode=SimpleNamespace(max_total_tokens=60000, sandbox=sandbox))
    built = job_auction(_contract_params(), job=job)
    assert built._window == 2 * lease_seconds(job) > DISAPPEAR_SECONDS
    single = SimpleNamespace(job_id="gen-v1", checkpoint_repo="org/Frozen", episode=None)
    assert job_auction(_contract_params(), job=single)._window == DISAPPEAR_SECONDS


def test_a_contract_orders_clocks_follow_its_own_lease():
    from reliquary.corpus.draw_leases import lease_seconds
    from reliquary.corpus.order_contracts import NO_SHOW_SECONDS

    job = SimpleNamespace(job_id="long-v1", checkpoint_repo="org/Frozen", episode=None,
                          sampling=SimpleNamespace(max_new_tokens=32768, n=1))
    built = job_auction(_contract_params(), job=job)
    assert built.lease_seconds("5A", lease_seconds(job)) == lease_seconds(job) > 900
    assert built._no_show_seconds == NO_SHOW_SECONDS
    assert built._longest == 32768                  # its leases also cover a 32k sample at each hotkey's pace


def test_a_signed_episode_order_leases_never_on_decode_pace():
    sandbox = SimpleNamespace(budgets=SimpleNamespace(wall_s=7200))
    job = SimpleNamespace(job_id="agentic-v1", checkpoint_repo="org/Frozen",
                          episode=SimpleNamespace(max_total_tokens=60000, sandbox=sandbox))
    assert job_auction(_contract_params(), job=job)._longest is None


def test_a_contract_order_contracts_bidders_only():
    job = SimpleNamespace(job_id="gen-v1", checkpoint_repo="org/Frozen", episode=None)
    assert job_auction(_contract_params(), job=job)._standing_bids is False
