from types import SimpleNamespace
import time


from reliquary.validator.lease_observations import LeaseObservations, register
from tests.unit.test_order_contracts_routes import _app, _ask, _contracts, _lease, Clock, _Records, _submit_as
from tests.unit.test_corpus_service import fake_r2, _r2_client  # noqa: F401

HK = "5" + "a" * 47


def test_cohort_uses_original_first_grant_and_first_authenticated_return(tmp_path):
    db = LeaseObservations(tmp_path / "observations")
    now = int(time.time() * 1000)
    def lease(i, at, slot):
        return SimpleNamespace(lease_id=i, prompt_index=0, slot=slot, granted_at=at/1000)
    first, second = lease("one", now-60000, 3), lease("two", now-40000, 4)
    db.grants("job", HK, [first, second])
    db.receipt("other", HK, "two", now-9000, "bad")
    db.receipt("job", HK, "two", now-10000, "signed-two")
    db.receipt("job", HK, "one", now-5000, "signed-one")
    reopened = LeaseObservations(tmp_path / "observations")
    reopened.receipt("job", HK, "two", now-2000, "signed-two")
    feed = reopened.snapshot(now)
    r, = feed["firstReturns"]
    assert abs(r["receivedAt"]-r["grantedAt"]-50000)<=1
    assert feed["miners"][0]["firstReturnAt"] == now-10000
    db.grants("job", HK, [lease("three", now-1000, 4)])
    db.receipt("job", HK, "three", now, "different")
    assert reopened.snapshot(now)["firstReturns"] == feed["firstReturns"]


def test_a_resent_lease_does_not_pull_new_leases_into_its_group(tmp_path):
    db = LeaseObservations(tmp_path / "observations")
    now = int(time.time() * 1000)
    def lease(i, at, slot):
        return SimpleNamespace(lease_id=i, prompt_index=0, slot=slot, granted_at=at/1000)
    a, b, c = lease("a", now-60000, 1), lease("b", now-60000, 2), lease("c", now-20000, 3)
    db.grants("job", HK, [a, b])
    db.receipt("job", HK, "b", now-50000, "signed-b")
    db.grants("job", HK, [a, c])                     # "a" still open, resent beside the new "c"
    db.receipt("job", HK, "c", now-15000, "signed-c")
    returns = sorted((r["grantedAt"], r["receivedAt"]) for r in db.snapshot(now)["firstReturns"])
    assert returns == [(now-60000, now-50000), (now-20000, now-15000)]
    db.grants("job", HK, [lease("old", now-86400001, 5)])
    db.grants("other", HK, [lease("separate", now-30000, 6)])
    def unavailable():
        raise RuntimeError("allocator is restarting")
    data = db.snapshot(now, markets=[("job", SimpleNamespace(observed_market=unavailable))])
    assert data["marketActivity"] == [{"taskId": "job", "grants24h": 3}]
    assert len(data["firstReturns"]) == 2


def test_market_readings_track_live_offers_and_reopened_slots():
    from tests.unit.test_token_auction import _auction, ASK_TTL_SECONDS
    from tests.unit.contract_helpers import make_base_order

    auction, clock, _ = _auction()
    auction.post_ask("first", 0.3, 4)
    auction.post_ask("first", 0.2, 6)
    assert auction.observed_market() == {"liveOffers": 1}
    clock.now += ASK_TTL_SECONDS + 1
    assert auction.observed_market() == {"liveOffers": 0}
    base, _, _, _ = make_base_order()
    assert base.observed_market() == {}
    for market in (base, auction):
        market.note_progress(8, 8)
        assert market.observed_market()["filledSlots"] == 8
        market.note_progress(6, 8)
        assert market.observed_market()["filledSlots"] == 6
        assert market.observed_market()["totalSlots"] == 8


def test_routes_capture_assigned_hotkey_and_private_read(fake_r2, tmp_path, monkeypatch):  # noqa: F811
    path = str(tmp_path/"events")
    monkeypatch.setenv("RELIQUARY_OWNER_LEASE_DB",path)
    monkeypatch.setenv("RELIQUARY_OWNER_LEASE_READ_TOKEN","a"*48)
    clock = Clock(time.time())
    auction = _contracts(clock, slots=4)
    auction._state_path = tmp_path / "auction.json"
    client, routes = _app(fake_r2, auction, _Records(), prompts=1)
    register(client.app, routes)
    url = "/corpus/owner/lease-observations"
    assert client.get(url).status_code == 403
    headers={"Authorization":"Bearer "+"a"*48}
    assert _ask(client, HK, 0.3)["accepted"]
    extended = {**headers, "X-Owner-Lease-Metrics": "1"}
    assert client.get(url, headers={"X-Owner-Lease-Metrics": "1"}).status_code == 403
    assert "marketActivity" not in client.get(url, headers=headers).json()
    assert _ask(client, HK, 0.2)["accepted"]
    market, = client.get(url, headers=extended).json()["marketActivity"]
    assert market["directBids"] == 1
    assert market["windowEndsAt"] == round((clock.now + 120) * 1000)
    assert not (set(market) - {"taskId", "directBids", "windowEndsAt", "totalSlots", "filledSlots", "reservedSlots"})
    clock.now += 121
    lease = _lease(client, HK)
    assert lease["leased"]
    feed = client.get(url,headers=headers).json()
    assert feed["miners"][0]["hotkey"]==HK and feed["firstReturns"]==[]
    assert feed["holdings"][0]["miners"] == [{"hotkey": HK, "openLeases": 1}]
    market, = client.get(url, headers=extended).json()["marketActivity"]
    assert market["grants24h"] == 1 and market["filledSlots"] == 0 and market["totalSlots"] > 0
    assert market["reservedSlots"] == 1 and "grantRates" not in market
    assert "directBids" not in market and "windowEndsAt" not in market
    # Rebuild the serving router before the miner returns, without asking for a new lease.
    client, routes = _app(fake_r2, auction, _Records(), prompts=1, seed=False)
    register(client.app, routes)
    assert _submit_as(client, HK, lease["prompt_index"], lease["slot"])["accepted"]
    res=client.get(url,headers=headers)
    assert res.json()["holdings"][0]["minerCount"] == 0
    result, = res.json()["firstReturns"]
    assert result["taskId"]=="swe-v1" and result["hotkey"]==HK
    assert result["receivedAt"]>=result["grantedAt"] and res.headers["cache-control"]=="private, no-store"
    assert "prompt" not in result and "signature" not in result
    monkeypatch.delenv("RELIQUARY_OWNER_LEASE_READ_TOKEN")
    assert client.get(url,headers=headers).status_code==404

def test_snapshot_reader_does_not_lock_out_new_grants(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    db = LeaseObservations(tmp_path / "lease.db")
    now = int(time.time() * 1000)
    def grant(identity, slot):
        db.grants("job", HK, [SimpleNamespace(lease_id=identity, granted_at=now/1000,
                                              prompt_index=0, slot=slot)])
    grant("first", 1)
    paused, resume = Event(), Event()
    original = db.connect
    def connect():
        conn = original()
        def trace(query):
            if "HAVING MAX(MAX(granted)" in query:
                paused.set()
                assert resume.wait(3)
        conn.set_trace_callback(trace)
        return conn
    db.connect = connect
    with ThreadPoolExecutor(1) as pool:
        read = pool.submit(db.snapshot, now)
        try:
            assert paused.wait(3)
            grant("second", 2)
        finally:
            resume.set()
        assert read.result()["miners"]
