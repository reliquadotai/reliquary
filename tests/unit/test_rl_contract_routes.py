"""The routes of an RL task priced by contract: ``POST /rl/asks`` (a signed standing offer on an env's market) and
``POST /rl/exit`` (a signed exit from a contract)."""
from __future__ import annotations

import random

import pytest

bt = pytest.importorskip("bittensor")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from reliquary.corpus.miner_standing import Standing  # noqa: E402
from reliquary.corpus.token_auction import AuctionParams  # noqa: E402
from reliquary.protocol.signatures import (  # noqa: E402
    build_rl_exit_binding, build_rl_lease_binding, build_rl_standing_ask_binding,
)
from reliquary.validator.rl_auction import RlAuctions  # noqa: E402
from reliquary.validator.rl_lease_routes import build_rl_lease_router  # noqa: E402
from reliquary.validator.rl_leases import LeaseBook, LeaseBookConfig, LeaseCollector  # noqa: E402

MINER = bt.Keypair.create_from_uri("//Alice")
VALIDATOR = bt.Keypair.create_from_uri("//Bob")
NOW = 1_800_000_000
ENV = "math"


class Clock:
    def __init__(self) -> None:
        self.t = float(NOW)

    def __call__(self) -> float:
        return self.t


def served(tmp_path, clock, pricing="contract"):
    standing = Standing(None, clock=clock)
    auctions = RlAuctions(AuctionParams(ceiling=1e-6, miner_alpha_per_period=1.0), {ENV: 1.0}, batch_groups=8,
                          lag=2, task_id="t", clock=clock, state_dir_job=lambda job: None, pricing=pricing,
                          standing=standing, window_seconds=60)
    book = LeaseBook(tmp_path / f"{pricing}.sqlite3", LeaseBookConfig(expiry_s={ENV: 600.0}),
                     quota=None, clock=clock, rng=random.Random(1), auctions=auctions)
    book.adopt_checkpoint(0)
    app = FastAPI()
    app.include_router(build_rl_lease_router(book=book, collector=LeaseCollector(book, interval_s=0.0),
                                             validator_hotkey=VALIDATOR.ss58_address, clock=clock))
    return TestClient(app), auctions, standing


def standing_ask(at, micro=400_000, capacity=4, env=ENV):
    binding = build_rl_standing_ask_binding(hotkey=MINER.ss58_address, at=at, environment=env,
                                            micro_alpha_per_mtoken=micro, capacity=capacity,
                                            validator_hotkey=VALIDATOR.ss58_address, path="/rl/asks")
    return {"miner_hotkey": MINER.ss58_address, "at": at, "environment": env, "micro_alpha_per_mtoken": micro,
            "capacity": capacity, "signature": MINER.sign(binding).hex()}


def exit_body(at, env=ENV):
    binding = build_rl_exit_binding(hotkey=MINER.ss58_address, at=at, environment=env,
                                    validator_hotkey=VALIDATOR.ss58_address, path="/rl/exit")
    return {"miner_hotkey": MINER.ss58_address, "at": at, "environment": env, "signature": MINER.sign(binding).hex()}


def lease(prompts, at):
    binding = build_rl_lease_binding(hotkey=MINER.ss58_address, at=at, environment=ENV, checkpoint=0,
                                     prompt_ids=list(prompts), validator_hotkey=VALIDATOR.ss58_address,
                                     path="/rl/lease")
    return {"miner_hotkey": MINER.ss58_address, "at": at, "environment": ENV, "checkpoint": 0,
            "prompt_ids": list(prompts), "signature": MINER.sign(binding).hex()}


def test_rl_standing_ask_and_exit_routes(tmp_path):
    clock = Clock()
    client, auctions, standing = served(tmp_path, clock)
    market = f"rl|{ENV}"
    # Not contracted yet: an exit is refused.
    refused = client.post("/rl/exit", json=exit_body(NOW))
    assert refused.status_code == 409 and refused.json()["detail"]["why"] == "not_contracted"
    posted = client.post("/rl/asks", json=standing_ask(NOW + 1))
    assert posted.status_code == 200, posted.json()
    assert posted.json()["market"] == market and posted.json()["reason"] == "accepted"
    assert standing.standing_offers(market) == {MINER.ss58_address: (pytest.approx(0.4), 4)}
    # An older post, freshly signed (a late one or a replay of an older offer), never replaces the kept one.
    stale = client.post("/rl/asks", json=standing_ask(NOW, capacity=0))
    assert stale.status_code == 409 and stale.json()["reason"] == "stale_ask"
    assert MINER.ss58_address in standing.standing_offers(market)
    tampered = standing_ask(NOW + 2)
    tampered["capacity"] = 9
    assert client.post("/rl/asks", json=tampered).json()["reason"] == "bad_signature"
    assert client.post("/rl/asks", json=standing_ask(NOW + 3, env="nope")).status_code == 404
    # The window closes on the standing offer: the miner is contracted at it, leases, then leaves.
    clock.t += 61
    at = int(clock.t)
    granted = client.post("/rl/lease", json=lease([1], at)).json()
    assert len(granted["leases"]) == 1, granted
    left = client.post("/rl/exit", json=exit_body(at))
    assert left.status_code == 200, left.json()
    assert left.json()["auction"]["contract"]["state"] == "exiting"
    after = client.post("/rl/lease", json=lease([2], at + 1)).json()
    assert [r["reason"] for r in after["refused"]] == ["exiting"]
    # Withdrawn with capacity 0.
    withdrawn = client.post("/rl/asks", json=standing_ask(at + 2, capacity=0))
    assert withdrawn.json()["reason"] == "withdrawn" and standing.standing_offers(market) == {}


def test_an_auction_task_serves_no_contract_route(tmp_path):
    client, _, _ = served(tmp_path, Clock(), pricing="auction")
    assert client.post("/rl/asks", json=standing_ask(NOW)).json()["reason"] == "not_contract_priced"
    assert client.post("/rl/exit", json=exit_body(NOW)).status_code == 404


def test_the_unsigned_auction_route_tells_only_whether_a_contract_is_held(tmp_path):
    clock = Clock()
    client, auctions, _ = served(tmp_path, clock)
    assert auctions.post_ask(ENV, MINER.ss58_address, 0.4, 4) is None
    clock.t += 61
    seen = client.get("/rl/auction", params={"hotkey": MINER.ss58_address}).json()["environments"][ENV]
    assert seen["contract"] == {"state": "active"}
    for key in ("price_alpha_per_mtoken", "debt_alpha", "reliability", "q", "allowance", "waitlisted"):
        assert key not in seen
    quota = client.get("/rl/quota", params={"hotkey": MINER.ss58_address}).json()["auction"]["environments"][ENV]
    assert quota["contract"] == {"state": "active"} and "price_alpha_per_mtoken" not in quota
    other = client.get("/rl/auction", params={"hotkey": VALIDATOR.ss58_address}).json()["environments"][ENV]
    assert other["contract"] is None
    # The miner's own signed calls still carry its terms (here, the book's view the quota answer uses).
    assert auctions.view(MINER.ss58_address)["environments"][ENV]["contract"]["price_alpha_per_mtoken"] == \
        pytest.approx(0.4)
