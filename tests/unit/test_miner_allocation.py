"""The reference miner follows the validator's allocation for its hotkey: it runs as many episode groups as its
potential allows (never above its own ceiling, never below one group), starts a group with one open at a time and
sends the rest side by side once it started, and handles every refusal of the RL routes (reopen the seed, drop the
seed, drop the task for the window) without ever giving up a half-opened group for a refusal of the validator's."""
import threading
import time

import pytest

bt = pytest.importorskip("bittensor")
attest = pytest.importorskip("reliquary_sandbox.attest")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from reliquary.protocol.sandbox_session import SessionRefused  # noqa: E402
from reliquary.sandbox.rl_capacity import USEFUL_HORIZON_S, YieldStats  # noqa: E402
from reliquary.sandbox.rl_quota import YieldQuota  # noqa: E402
from reliquary.sandbox.rl_routes import PRECOMMIT_STATUS, build_allocation_router  # noqa: E402
from reliquary.sandbox.routes import REFUSAL_STATUS  # noqa: E402
from reliquary.sandbox.sessions import SandboxPolicy  # noqa: E402
from reliquary.validator.rl_sandbox_wiring import _allocation_of  # noqa: E402
from tests.unit.episode_v2_fixtures import EPISODE, episode_contract  # noqa: E402
from tests.unit.sandbox_fixtures import NOW  # noqa: E402
from tests.unit.test_rl_episode_wiring import _services  # noqa: E402

MINER = bt.Keypair.create_from_uri("//Alice")
VALIDATOR = bt.Keypair.create_from_uri("//Bob")
CONTRACT = episode_contract()
POLICY = CONTRACT.episode_policy(EPISODE)
P32, CAPACITY = 32, 2_160


# --- the miner's number of groups ------------------------------------------------------------------------------


def sign(binding: bytes) -> str:
    return MINER.sign(binding).hex()


# --- the route -------------------------------------------------------------------------------------------------

def allocation_client(allocation_of, *, clock=lambda: float(NOW), registration=None):
    app = FastAPI()
    app.include_router(build_allocation_router(allocation_of, validator_hotkey=VALIDATOR.ss58_address,
                                               policy=SandboxPolicy(), clock=clock, registration=registration))
    return TestClient(app)


def body_of(keypair=MINER, *, hotkey=None, at=NOW, validator=VALIDATOR, path="/rl/sessions/allocation"):
    from reliquary.protocol.signatures import build_rl_allocation_binding

    hotkey = hotkey or keypair.ss58_address
    binding = build_rl_allocation_binding(hotkey=hotkey, at=at, validator_hotkey=validator.ss58_address, path=path)
    return {"miner_hotkey": hotkey, "at": at, "signature": keypair.sign(binding).hex()}


def test_the_route_answers_only_the_signed_callers_own_allocation():
    asked = []

    def allocation_of(hotkey):
        asked.append(hotkey)
        return {"hotkey": hotkey, "lane": "main", "sessions": 320, "groups": {EPISODE: 10}, "pool_seeds": {EPISODE: 32}}

    client = allocation_client(allocation_of)
    first = body_of()
    answer = client.post("/rl/sessions/allocation", json=first)
    assert answer.status_code == 200 and answer.json()["groups"] == {EPISODE: 10}
    assert asked == [MINER.ss58_address]
    unsigned = client.post("/rl/sessions/allocation", json={**body_of(at=NOW + 1), "signature": ""})
    assert unsigned.status_code == 401 and unsigned.json()["reason"] == "signature_required"
    other = bt.Keypair.create_from_uri("//Eve")                           # Eve signs a request naming Alice
    foreign = client.post("/rl/sessions/allocation", json=body_of(other, hotkey=MINER.ss58_address, at=NOW + 2))
    assert foreign.status_code == 403 and foreign.json()["reason"] == "bad_signature"
    elsewhere = client.post("/rl/sessions/allocation", json=body_of(at=NOW + 3, validator=other))
    assert elsewhere.status_code == 403                                   # signed for another validator
    stale = client.post("/rl/sessions/allocation", json=body_of(at=NOW - 10_000))
    assert stale.status_code == 400 and stale.json()["reason"] == "stale_request"
    replay = client.post("/rl/sessions/allocation", json=first)          # the same signed request again
    assert replay.status_code == 409 and replay.json()["reason"] == "request_reused"
    assert asked == [MINER.ss58_address]                                  # nobody else learnt anything


def test_the_route_refuses_an_unregistered_hotkey_and_bounds_each_hotkeys_minute():
    from reliquary.sandbox.rl_routes import ALLOCATION_MAX_PER_MINUTE

    from reliquary.validator.corpus_registration import NOT_REGISTERED

    async def gate(hotkey):
        return None if hotkey == MINER.ss58_address else NOT_REGISTERED

    client = allocation_client(lambda hotkey: {"groups": {}}, registration=gate)
    other = bt.Keypair.create_from_uri("//Eve")
    assert client.post("/rl/sessions/allocation", json=body_of(other)).status_code == 403
    codes = [client.post("/rl/sessions/allocation", json=body_of()).status_code
             for _ in range(ALLOCATION_MAX_PER_MINUTE + 1)]
    assert codes[:-1] == [200] * ALLOCATION_MAX_PER_MINUTE and codes[-1] == 429


def test_the_wiring_serves_the_signed_allocation_route(tmp_path):
    services, _ = _services(tmp_path, yield_path=tmp_path / "rl-yield.sqlite3")
    paths = [getattr(route, "path", "") for router in services.routers for route in router.routes]
    assert "/rl/sessions/allocation" in paths
    app = FastAPI()
    for router in services.routers:
        app.include_router(router)
    client = TestClient(app)
    import time as _time

    body = body_of(at=int(_time.time()))
    answer = client.post("/rl/sessions/allocation", json=body)
    assert answer.status_code == 200, answer.json()
    assert answer.json()["groups"] is None                            # no machine report yet: the miner keeps its own
    assert client.get(f"/rl/sessions/allocation/{MINER.ss58_address}").status_code in (404, 405)


def test_without_a_yield_quota_no_allocation_route(tmp_path):
    services, _ = _services(tmp_path)
    paths = [getattr(route, "path", "") for router in services.routers for route in router.routes]
    assert not any("/sessions/allocation" in path for path in paths)


class Ledger:
    def __init__(self, table):
        self.table, self.version = table, 0

    def snapshot(self):
        return self.table


def main_stats(concurrent: float) -> YieldStats:
    return YieldStats(useful=180, decided=200, useful_24h=int(concurrent * 48),
                      useful_s_24h=concurrent * USEFUL_HORIZON_S)


def test_an_unsized_fleet_tells_no_number():
    quota = YieldQuota(ledger=Ledger({"5Big": main_stats(300.0)}), pool_seeds=P32, group_size=P32 // 2,
                       capacity=lambda: 0, clock=lambda: float(NOW))
    assert _allocation_of(quota, {EPISODE: P32})("5Big")["groups"] is None


# --- the opens of one precommit --------------------------------------------------------------------------------

def grant(seed):
    return {"session_id": f"s-{seed}", "token": {}, "gateway_url": "http://g:1", "expires_at": NOW + 4500}


class Gate:
    """The RL session routes, faked: ``answer(seed, nth send of that seed, sends so far)`` -> a grant, or raises."""

    prefix, validator_hotkey = "/rl", VALIDATOR.ss58_address

    def __init__(self, answer, delay=0.0):
        self.answer, self.delay = answer, delay
        self.sent, self.live, self.most, self.most_before_grant = [], 0, 0, 0
        self.granted = 0
        self.lock = threading.Lock()

    def open(self, body):
        seed = body["engagement"]["precommit"]["seed_index"]
        with self.lock:
            self.sent.append(seed)
            nth, total = self.sent.count(seed), len(self.sent)
            self.live += 1
            self.most = max(self.most, self.live)
            if not self.granted:
                self.most_before_grant = self.most
        try:
            if self.delay:
                time.sleep(self.delay)
            answer = self.answer(seed, nth, total)
            with self.lock:
                self.granted += 1
            return answer
        finally:
            with self.lock:
                self.live -= 1

    def close(self, session_id, body):
        return {"state": "closed"}


def refused(reason, retry_after=5.0):
    status = REFUSAL_STATUS.get(reason, 502)
    return SessionRefused(reason, {}, status=status, retry_after=retry_after if status in (429, 503) else None)


# --- the precommit ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("reason", ["environment_unserved", "fleet_unavailable", "window_not_open", "precommit_rate"])
def test_a_retryable_precommit_refusal_is_sent_again(tmp_path, reason):
    from reliquary.constants import M_ROLLOUTS
    from tests.unit.test_episode_group_miner import Clock, Sessions, alternating, world

    busy = [SessionRefused(reason, status=PRECOMMIT_STATUS[reason], retry_after=10.0) for _ in range(3)]
    w = world(tmp_path, alternating(2 * M_ROLLOUTS), sessions=Sessions(refuse=busy), clock=Clock())
    assert w.mine(open_until=NOW + 3600).accepted
    assert len(w.miner._sessions.bodies) == 4


def test_an_unservable_task_is_dropped_for_the_window_and_opens_nothing(tmp_path):
    from reliquary.constants import M_ROLLOUTS
    from tests.unit.test_episode_group_miner import Clock, Sessions, alternating, world

    w = world(tmp_path, alternating(2 * M_ROLLOUTS), clock=Clock(),
              sessions=Sessions(refuse=[SessionRefused("task_unservable", status=409)]))
    with pytest.raises(SessionRefused):
        w.mine(open_until=NOW + 3600)
    assert len(w.miner._sessions.bodies) == 1 and w.runner.entered == []


# --- the closed loop: the miner's rule against the real quota, production regime -------------------------------
