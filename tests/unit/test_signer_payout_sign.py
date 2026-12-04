"""Contract of the payer's signatures: three calls, a pinned collector, a delay, a ceiling."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from reliquary.ledger import payout as po
from reliquary.ledger.payout_remote import RemotePayerSigner
from reliquary.signer.journal import SignerJournal
from reliquary.signer.payout_client import PayoutSignerRefused
from reliquary.signer.payout_sign import (
    DAY_BLOCKS,
    PayoutChainView,
    PayoutRefused,
    PayoutSignConfig,
    PayoutSignature,
    PayoutSigner,
    _ChainSession,
    payout_sign_config_from_env,
)
from reliquary.signer.protocol import (
    PayoutSignRequest,
    PayoutSignResponse,
    PayoutTransfer,
    payout_operation_id,
)
from reliquary.signer.service import SignerPolicy, create_signer_app

bt = pytest.importorskip("bittensor")

ALPHA = 10**9
PREFIX = "RELIQUARY_SIGNER_PAYOUT_"
PAYER_KEY = bt.Keypair.create_from_uri("//RehearsalPayer")
PAYER = PAYER_KEY.ss58_address
COLLECTOR = bt.Keypair.create_from_uri("//RehearsalCollector").ss58_address
COLLECTOR_HOT = bt.Keypair.create_from_uri("//RehearsalCollectorHot").ss58_address
MINER_A = bt.Keypair.create_from_uri("//RehearsalMinerA").ss58_address
MINER_B = bt.Keypair.create_from_uri("//RehearsalMinerB").ss58_address
HOTKEY = "5FakeSignerHotkeyAddressLongEnoughForContract"
HEAD = 1_000_000


def config(**changes) -> PayoutSignConfig:
    values = dict(
        netuid=81,
        collector_coldkey=COLLECTOR,
        collector_hotkey=COLLECTOR_HOT,
        payer=PAYER,
        key_name="payer",
        min_delay_blocks=DAY_BLOCKS,
        max_per_day_rao=100 * ALPHA,
        max_per_batch_rao=60 * ALPHA,
        max_transfers=16,
    )
    values.update(changes)
    return PayoutSignConfig(**values)


def batch_hash(transfers) -> str:
    return "0x" + hashlib.sha256(json.dumps([list(t) for t in transfers]).encode()).hexdigest()


@dataclass
class FakeChain:
    """A payer with its proxy. It is its own session: one connection per request."""

    payer_address: str = PAYER
    block: int = HEAD
    proxies: list = field(
        default_factory=lambda: [{"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY_BLOCKS}]
    )
    signed: list = field(default_factory=list)
    sessions: int = 0
    fail_sign: bool = False
    # What this runtime composes for a batch, when it is not what the client composed.
    composes: str | None = None

    @contextlib.asynccontextmanager
    async def payout_session(self):
        self.sessions += 1
        yield self

    async def view(self) -> PayoutChainView:
        return PayoutChainView(block_number=self.block, proxies=tuple(self.proxies))

    async def call_hash(self, transfers) -> str:
        return self.composes or batch_hash(transfers)

    async def sign(self, action, *, transfers, call_hash, nonce, era_block, era_period):
        if self.fail_sign:
            raise RuntimeError("the node went away")
        self.signed.append((action, call_hash, nonce))
        digest = hashlib.sha256(f"{action}{call_hash}{nonce}{era_block}".encode()).hexdigest()
        return PayoutSignature(extrinsic_hash="0x" + digest, signature=bytes(64))


def request(action="announce", transfers=((MINER_A, 10 * ALPHA),), *, call_hash=None, nonce=0,
            era_block=HEAD, era_period=64, netuid=81) -> PayoutSignRequest:
    transfers = [] if action == "withdraw" else list(transfers)
    call_hash = call_hash or batch_hash(transfers)
    return PayoutSignRequest(
        operation_id=payout_operation_id(
            netuid=netuid, action=action, call_hash=call_hash, transfers=transfers, nonce=nonce,
            era_block=era_block, era_period=era_period,
        ),
        netuid=netuid, action=action, call_hash=call_hash,
        transfers=[PayoutTransfer(coldkey=c, amount_rao=a) for c, a in transfers],
        nonce=nonce, era_block=era_block, era_period=era_period,
    )


@pytest.fixture
def journal(tmp_path):
    journal = SignerJournal(str(tmp_path / "signer" / "journal.sqlite"))
    yield journal
    journal.close()


def signer(journal, chain=None, **changes) -> tuple[PayoutSigner, FakeChain]:
    chain = chain or FakeChain()
    return PayoutSigner(config=config(**changes), backend=chain, journal=journal), chain


def refused(payer: PayoutSigner, req: PayoutSignRequest) -> tuple[str, int]:
    with pytest.raises(PayoutRefused) as caught:
        asyncio.run(payer.sign(req))
    return caught.value.reason, caught.value.status


# --- configuration ----------------------------------------------------------------------------


def env(**changes) -> dict:
    values = {
        "MODE": "live", "NETUID": "81", "COLLECTOR_COLDKEY": COLLECTOR,
        "COLLECTOR_HOTKEY": COLLECTOR_HOT, "PAYER": PAYER, "KEY_NAME": "payer",
        "MAX_PER_DAY": "100",
    }
    values.update(changes)
    return {PREFIX + name: value for name, value in values.items() if value is not None}


def test_the_payer_is_disabled_unless_the_environment_says_live():
    assert payout_sign_config_from_env({}) is None
    assert payout_sign_config_from_env(env(MODE="disabled", NETUID=None)) is None
    parsed = payout_sign_config_from_env(env(MAX_PER_BATCH="40.5", MAX_TRANSFERS="8"))
    assert parsed == config(max_per_batch_rao=40_500_000_000, max_transfers=8)
    # Without its own figure a batch may take the whole day; the delay is a day of blocks.
    default = payout_sign_config_from_env(env())
    assert default.max_per_batch_rao == default.max_per_day_rao == 100 * ALPHA
    assert default.min_delay_blocks == 7200 and default.max_transfers == 16
    assert default.public()["max_per_day"] == "100.000000000" and "key_name" not in default.public()


@pytest.mark.parametrize("changes, message", [
    ({"MODE": "observe"}, "MODE must be one of"),
    ({"NETUID": None}, "NETUID is required"),
    ({"NETUID": "70000"}, "subnet number"),
    ({"PAYER": "not an address"}, "PAYER must be an ss58 address"),
    ({"PAYER": COLLECTOR}, "three different accounts"),
    ({"COLLECTOR_HOTKEY": COLLECTOR}, "three different accounts"),
    ({"KEY_NAME": "../coldkey"}, "KEY_NAME must be the name"),
    ({"MAX_PER_DAY": None}, "MAX_PER_DAY is required"),
    ({"MAX_PER_DAY": "1e3"}, "decimal amount"),
    ({"MAX_PER_DAY": "0"}, "0 < MAX_PER_BATCH <= MAX_PER_DAY"),
    ({"MAX_PER_BATCH": "101"}, "0 < MAX_PER_BATCH <= MAX_PER_DAY"),
    ({"MIN_DELAY_BLOCKS": "0"}, "MIN_DELAY_BLOCKS must be a number from 1"),
    ({"MAX_TRANSFERS": "29"}, "MAX_TRANSFERS must be a number from 1 to 28"),
])
def test_a_malformed_configuration_stops_the_signer(changes, message):
    with pytest.raises(RuntimeError, match=message):
        payout_sign_config_from_env(env(**changes))


def test_a_key_that_is_not_the_configured_payer_stops_the_signer(journal):
    with pytest.raises(RuntimeError, match="not RELIQUARY_SIGNER_PAYOUT_PAYER"):
        PayoutSigner(config=config(), backend=FakeChain(payer_address=MINER_A), journal=journal)


# --- the request ------------------------------------------------------------------------------


def test_a_request_binds_its_operation_and_carries_no_call_bytes():
    good = request()
    assert set(good.model_dump()) == {
        "protocol_version", "operation_id", "netuid", "action", "call_hash", "transfers", "nonce",
        "era_block", "era_period",
    }
    fields = good.model_dump()
    for change in ({"nonce": 1}, {"era_block": HEAD + 1}, {"action": "execute"},
                   {"transfers": [{"coldkey": MINER_B, "amount_rao": 10 * ALPHA}]},
                   {"call_hash": "0x" + "00" * 32}, {"call": "0x00"}):
        with pytest.raises(ValidationError):
            PayoutSignRequest(**{**fields, **change})
    # A removal names the hash alone; an announcement or an execution carries its transfers.
    removal = request("withdraw", call_hash=good.call_hash)
    assert removal.transfers == []
    with pytest.raises(ValidationError, match="withdraw carries none"):
        PayoutSignRequest(**{**removal.model_dump(), "transfers": fields["transfers"]})
    with pytest.raises(ValidationError, match="carry the transfers"):
        request("execute", transfers=())
    with pytest.raises(ValidationError, match="power of two"):
        request(era_period=100)
    with pytest.raises(ValidationError):
        request(era_period=512)
    with pytest.raises(ValidationError):
        request(transfers=((MINER_A, 0),))


# --- announce, execute, withdraw --------------------------------------------------------------


def test_an_announcement_is_recorded_before_it_is_signed_and_counted_once(journal):
    payer, chain = signer(journal)
    req = request()
    answer = asyncio.run(payer.sign(req))
    assert (answer.payer, answer.action, answer.call_hash) == (PAYER, "announce", req.call_hash)
    assert chain.signed == [("announce", req.call_hash, 0)] and not answer.cached
    row = journal.payout_signed(req.call_hash)
    assert (row.total_rao, row.transfers, row.block_number, row.state) == (
        10 * ALPHA, ((MINER_A, 10 * ALPHA),), HEAD, "signed")
    # The same request again is answered from the journal: nothing is signed, nothing counted twice.
    again = asyncio.run(payer.sign(req))
    assert again.cached and again.signature_hex == answer.signature_hex
    assert len(chain.signed) == 1 and chain.sessions == 1
    assert journal.payout_window_used_rao(after_block=HEAD - DAY_BLOCKS) == 10 * ALPHA


def test_only_a_batch_announced_here_is_executed_and_never_once_withdrawn(journal):
    payer, chain = signer(journal)
    transfers = ((MINER_A, 10 * ALPHA), (MINER_B, 5 * ALPHA))
    assert refused(payer, request("execute", transfers)) == ("batch_not_announced_here", 409)
    assert refused(payer, request("withdraw", call_hash=batch_hash(transfers))) == (
        "batch_not_announced_here", 409)
    asyncio.run(payer.sign(request("announce", transfers)))
    chain.block += DAY_BLOCKS
    executed = asyncio.run(payer.sign(request("execute", transfers, nonce=1, era_block=chain.block)))
    assert executed.action == "execute" and chain.signed[-1][0] == "execute"
    # An execution whose extrinsic expired is signed again, at another nonce or era.
    asyncio.run(payer.sign(request("execute", transfers, nonce=1, era_block=chain.block + 2)))
    # Other transfers are another call: it was never announced.
    assert refused(payer, request("execute", ((MINER_A, 15 * ALPHA),), era_block=chain.block)) == (
        "batch_not_announced_here", 409)
    # Once its removal is signed the batch is never executed, and no longer counts.
    asyncio.run(payer.sign(request("withdraw", call_hash=batch_hash(transfers), nonce=2,
                                   era_block=chain.block)))
    assert journal.payout_signed(batch_hash(transfers)) is None
    assert refused(payer, request("execute", transfers, nonce=3, era_block=chain.block)) == (
        "batch_not_announced_here", 409)
    assert journal.payout_window_used_rao(after_block=0) == 0
    # The removal itself may be signed again, and the batch announced again.
    asyncio.run(payer.sign(request("withdraw", call_hash=batch_hash(transfers), nonce=3,
                                   era_block=chain.block)))
    asyncio.run(payer.sign(request("announce", transfers, nonce=4, era_block=chain.block)))
    assert journal.payout_signed(batch_hash(transfers)).state == "signed"


def test_the_ceilings_bound_a_batch_and_a_day_of_blocks(journal):
    payer, chain = signer(journal)
    assert refused(payer, request(transfers=((MINER_A, 61 * ALPHA),))) == ("batch_ceiling_exceeded", 403)
    asyncio.run(payer.sign(request(transfers=((MINER_A, 60 * ALPHA),))))
    asyncio.run(payer.sign(request(transfers=((MINER_B, 40 * ALPHA),), nonce=1)))
    # 100 alpha are announced: one rao more waits for the window, and nothing is signed for it.
    assert refused(payer, request(transfers=((MINER_B, 1),), nonce=2)) == ("day_ceiling_exceeded", 409)
    assert len(chain.signed) == 2 and len(journal.payout_recent()) == 2
    chain.block = HEAD + DAY_BLOCKS - 1
    assert refused(payer, request(transfers=((MINER_B, 1),), nonce=2, era_block=chain.block)) == (
        "day_ceiling_exceeded", 409)
    chain.block = HEAD + DAY_BLOCKS
    asyncio.run(payer.sign(request(transfers=((MINER_B, 60 * ALPHA),), nonce=2, era_block=chain.block)))
    # A withdrawn batch gives its room back.
    asyncio.run(payer.sign(request("withdraw", call_hash=batch_hash(((MINER_B, 60 * ALPHA),)), nonce=3,
                                   era_block=chain.block)))
    asyncio.run(payer.sign(request(transfers=((MINER_A, 55 * ALPHA),), nonce=4, era_block=chain.block)))


@pytest.mark.parametrize("proxies", [
    [],
    [{"delegate": MINER_A, "proxy_type": "Transfer", "delay": DAY_BLOCKS}],
    [{"delegate": PAYER, "proxy_type": "Any", "delay": DAY_BLOCKS}],
    [{"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY_BLOCKS - 1}],
    [{"delegate": PAYER, "proxy_type": "Transfer", "delay": 0}],
    [{"delegate": PAYER, "proxy_type": "Transfer", "delay": None}],
    # A second Transfer proxy without the delay would let an execution through at once.
    [{"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY_BLOCKS},
     {"delegate": PAYER, "proxy_type": "Transfer", "delay": 0}],
])
def test_nothing_is_announced_or_executed_without_the_payers_delayed_proxy(journal, proxies):
    payer, chain = signer(journal)
    transfers = ((MINER_A, 10 * ALPHA),)
    asyncio.run(payer.sign(request("announce", transfers)))
    chain.proxies = proxies
    for req in (request("announce", transfers, nonce=1), request("execute", transfers, nonce=1)):
        assert refused(payer, req) == ("payer_proxy_missing_or_delay_too_short", 409)
    assert len(chain.signed) == 1 and len(journal.payout_recent()) == 1
    # Its own announcement the payer still removes, proxy or not.
    asyncio.run(payer.sign(request("withdraw", call_hash=batch_hash(transfers), nonce=1)))
    assert chain.signed[-1][0] == "withdraw"


def test_a_request_outside_the_pinned_collector_is_refused_before_anything_is_read(journal):
    payer, chain = signer(journal, max_transfers=2)
    for req, reason in (
        (request(netuid=82), "netuid_denied"),
        (request(transfers=((COLLECTOR, ALPHA),)), "destination_denied"),
        (request(transfers=((COLLECTOR_HOT, ALPHA),)), "destination_denied"),
        (request(transfers=((MINER_A, ALPHA), (PAYER, ALPHA))), "destination_denied"),
        (request(transfers=((MINER_A, ALPHA), (MINER_B, ALPHA), (MINER_A, 2 * ALPHA))), "too_many_transfers"),
    ):
        assert refused(payer, req) == (reason, 403)
    assert chain.sessions == 0 and journal.payout_recent() == []


def test_a_call_this_runtime_composes_otherwise_is_not_signed(journal):
    payer, chain = signer(journal, chain=FakeChain(composes="0x" + "ab" * 32))
    assert refused(payer, request()) == ("call_hash_mismatch", 409)
    assert chain.signed == [] and journal.payout_recent() == []


@pytest.mark.parametrize("era_block", [HEAD - 65, HEAD + 6])
def test_a_signature_is_mortal_from_a_block_the_signer_has_seen(journal, era_block):
    payer, chain = signer(journal)
    assert refused(payer, request(era_block=era_block)) == ("era_not_current", 409)
    assert chain.signed == []
    for current in (HEAD - 64, HEAD + 5):
        asyncio.run(payer.sign(request(era_block=current, nonce=current)))


def test_a_failure_before_any_signature_leaves_nothing_counted_and_may_be_retried(journal):
    payer, chain = signer(journal, chain=FakeChain(fail_sign=True))
    req = request()
    with pytest.raises(RuntimeError, match="node went away"):
        asyncio.run(payer.sign(req))
    assert [row.state for row in journal.payout_recent()] == ["unsigned"]
    assert journal.payout_window_used_rao(after_block=0) == 0
    assert refused(payer, request("execute")) == ("batch_not_announced_here", 409)
    chain.fail_sign = False
    asyncio.run(payer.sign(req))
    assert [row.state for row in journal.payout_recent()] == ["signed"]
    assert journal.payout_window_used_rao(after_block=0) == 10 * ALPHA


def test_an_announcement_lost_to_a_restart_is_asked_again_and_counted_once(tmp_path):
    path = str(tmp_path / "journal.sqlite")
    first = SignerJournal(path)
    payer, chain = signer(first)
    req = request()
    # The signer died after recording and signing, before its answer was kept.
    first.reserve(operation_id=req.operation_id, kind="payout-sign", payload_digest=req.operation_id)
    row = first.payout_record(
        operation_id=req.operation_id, netuid=81, call_hash=req.call_hash,
        transfers=[(MINER_A, 10 * ALPHA)], block_number=HEAD, window_blocks=DAY_BLOCKS,
        max_window_rao=100 * ALPHA,
    )
    first.payout_mark(row, state="signed")
    first.close()
    second = SignerJournal(path)
    # The day's ceiling is this very batch: counted twice, the retry would be refused.
    payer, chain = signer(second, max_per_day_rao=10 * ALPHA, max_per_batch_rao=10 * ALPHA)
    answer = asyncio.run(payer.sign(req))
    assert not answer.cached and chain.signed == [("announce", req.call_hash, 0)]
    assert len(second.payout_recent()) == 1
    assert second.payout_window_used_rao(after_block=0) == 10 * ALPHA
    second.close()


# --- the route --------------------------------------------------------------------------------


def app(journal, payout):
    return create_signer_app(
        policy=SignerPolicy(network="test", netuid=81, repo_id="owner/repo"),
        backend=SimpleNamespace(hotkey_address=HOTKEY), journal=journal, payout=payout,
    )


def test_the_route_is_closed_unless_the_payer_is_configured(journal):
    with TestClient(app(journal, None)) as client:
        answer = client.post("/v1/payout/sign", json=request().model_dump())
        assert (answer.status_code, answer.json()["detail"]) == (403, "payout_operation_disabled")
        assert client.get("/v1/payout/sign/status").json() == {"config": {"mode": "disabled"}}


def test_the_route_signs_refuses_and_reports(journal):
    payer, chain = signer(journal)
    with TestClient(app(journal, payer)) as client:
        answer = client.post("/v1/payout/sign", json=request().model_dump())
        assert answer.status_code == 200
        assert PayoutSignResponse.model_validate(answer.json()).action == "announce"
        over = client.post("/v1/payout/sign",
                           json=request(transfers=((MINER_A, 61 * ALPHA),)).model_dump())
        assert (over.status_code, over.json()["detail"]) == (403, "batch_ceiling_exceeded")
        # A body with call bytes, or one that does not bind its operation, never reaches the signer.
        assert client.post("/v1/payout/sign", json={**request().model_dump(), "call": "0x00"}).status_code == 422
        chain.fail_sign = True
        down = client.post("/v1/payout/sign", json=request(nonce=1).model_dump())
        assert (down.status_code, down.json()["detail"]) == (503, "payout_signing_failed")
        status = client.get("/v1/payout/sign/status").json()
    assert status["config"]["payer"] == PAYER and status["config"]["max_per_day"] == "100.000000000"
    assert [(row["state"], row["total"]) for row in status["recent"]] == [
        ("unsigned", "10.000000000"), ("signed", "10.000000000")]


# --- end to end: the ledger's remote signer against the service's own composition ---------------


class Substrate:
    """A chain that composes calls and builds extrinsics the same way for whoever asks."""

    def __init__(self, proxies=None) -> None:
        self.substrate = self
        self.block = HEAD
        self.proxies = proxies if proxies is not None else [
            {"delegate": PAYER, "proxy_type": {"Transfer": None}, "delay": DAY_BLOCKS}]

    async def get_chain_finalised_head(self):
        return f"0xhead{self.block}"

    async def get_block_number(self, _head):
        return self.block

    async def get_block_hash(self, block):
        return f"0xhash{block}"

    async def query(self, module, name, params, block_hash=None):
        assert (module, name, params) == ("Proxy", "Proxies", [COLLECTOR])
        return SimpleNamespace(value=(self.proxies, 93_000_000))

    async def compose_call(self, module, function, params):
        text = json.dumps([module, function, params], sort_keys=True, default=lambda call: call.text)
        encoded = text.encode()
        return SimpleNamespace(text=text, data=SimpleNamespace(data=bytearray(encoded)),
                               call_hash=hashlib.blake2b(encoded, digest_size=32).digest())

    @staticmethod
    def payload(call, era, nonce) -> bytes:
        return json.dumps([call.text, era, nonce], sort_keys=True).encode()

    async def create_signed_extrinsic(self, *, call, keypair, era, nonce, signature=None):
        if signature is None:
            signature = keypair.sign(self.payload(call, era, nonce))
        body = self.payload(call, era, nonce) + keypair.ss58_address.encode() + bytes(signature)
        return SimpleNamespace(extrinsic_hash=hashlib.blake2b(body, digest_size=32).digest(),
                               signature=bytes(signature), call=call, era=era, nonce=nonce)


class ChainBackend:
    payer_address = PAYER

    def __init__(self, substrate, keypair=PAYER_KEY) -> None:
        self.substrate, self.keypair = substrate, keypair

    @contextlib.asynccontextmanager
    async def payout_session(self):
        yield _ChainSession(self.substrate, self.keypair, config())


class RouteClient:
    """The payout client's ``sign``, through the service's route instead of mTLS."""

    def __init__(self, http) -> None:
        self.http, self.asked = http, []

    async def sign(self, *, netuid, action, call_hash, transfers, nonce, era_block, era_period):
        req = request(action, transfers, call_hash=call_hash, nonce=nonce, era_block=era_block,
                      era_period=era_period, netuid=netuid)
        self.asked.append(action)
        answer = self.http.post("/v1/payout/sign", json=req.model_dump())
        if answer.status_code != 200:
            raise PayoutSignerRefused(answer.status_code, answer.json()["detail"])
        return PayoutSignResponse.model_validate(answer.json())


def test_the_ledgers_remote_signer_sends_only_what_the_service_signed(journal):
    substrate = Substrate()
    payer = PayoutSigner(config=config(), backend=ChainBackend(substrate), journal=journal)
    transfers = [po.Transfer(coldkey=MINER_A, amount_rao=10 * ALPHA, obligation_ids=("a",)),
                 po.Transfer(coldkey=MINER_B, amount_rao=5 * ALPHA, obligation_ids=("b",))]
    era = {"nonce": 7, "era_block": HEAD, "era_period": 64}
    public = bt.Keypair(ss58_address=PAYER)
    with TestClient(app(journal, payer)) as http:
        remote = RemotePayerSigner(substrate, RouteClient(http), payer=PAYER, netuid=81,
                                   collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT)
        assert (remote.coldkey, remote.account) == (COLLECTOR, PAYER)
        # An announcement is asked for by the hash of a batch this pass composed.
        with pytest.raises(po.PayoutError, match="no batch of this pass"):
            asyncio.run(remote.sign_announcement("0x" + "00" * 32, **era))
        _, call_hash = asyncio.run(remote.inner_call(transfers))
        announced = asyncio.run(remote.sign_announcement(call_hash, **era))
        # The extrinsic is the client's own call with the payer's signature of it: the key never left.
        sent = announced.payload
        assert json.loads(sent.call.text)[:2] == ["Proxy", "announce"]
        assert json.loads(sent.call.text)[2] == {"real": COLLECTOR, "call_hash": call_hash}
        assert public.verify(Substrate.payload(sent.call, sent.era, sent.nonce), sent.signature)
        assert (announced.nonce, announced.era_block, announced.era_period) == (7, HEAD, 64)
        assert journal.payout_signed(call_hash).total_rao == 15 * ALPHA

        substrate.block += DAY_BLOCKS
        later = {"nonce": 8, "era_block": substrate.block, "era_period": 64}
        executed = asyncio.run(remote.sign_announced(transfers, **later))
        module, function, params = json.loads(executed.payload.call.text)
        assert (module, function) == ("Proxy", "proxy_announced")
        assert {k: v for k, v in params.items() if k != "call"} == {
            "delegate": PAYER, "real": COLLECTOR, "force_proxy_type": "Transfer"}
        inner = json.loads(params["call"])
        assert inner[:2] == ["Utility", "batch_all"]
        assert [json.loads(call)[2] for call in inner[2]["calls"]] == [
            {"destination_coldkey": t.coldkey, "hotkey": COLLECTOR_HOT, "origin_netuid": 81,
             "destination_netuid": 81, "alpha_amount": t.amount_rao} for t in transfers]
        assert public.verify(Substrate.payload(executed.payload.call, executed.payload.era, 8),
                             executed.payload.signature)

        withdrawn = asyncio.run(remote.sign_withdrawal(call_hash, **{**later, "nonce": 9}))
        assert json.loads(withdrawn.payload.call.text)[:2] == ["Proxy", "remove_announcement"]
        # After the removal the service gives no execution: the pass stops, nothing is signed.
        with pytest.raises(po.PayoutError, match="refused to execute this batch: batch_not_announced_here"):
            asyncio.run(remote.sign_announced(transfers, **{**later, "nonce": 10}))
        # A payer without a delay cannot use the service, and nothing here can sign or burn.
        with pytest.raises(po.PayoutError, match="announced batches only"):
            asyncio.run(remote.sign(transfers, **later))
        with pytest.raises(po.PayoutError, match="cannot burn"):
            asyncio.run(remote.sign_burn(ALPHA, **later))
        with pytest.raises(po.PayoutError, match="nothing is signed on this machine"):
            remote.wallet.coldkey  # noqa: B018
        assert remote.client.asked == ["announce", "execute", "withdraw", "execute"]


def test_an_extrinsic_that_is_not_the_one_the_service_signed_is_not_sent(journal):
    substrate = Substrate()
    payer = PayoutSigner(config=config(), backend=ChainBackend(substrate), journal=journal)
    transfers = [po.Transfer(coldkey=MINER_A, amount_rao=10 * ALPHA, obligation_ids=("a",))]

    class OtherRuntime(Substrate):
        """The client's node composes the announcement with one more field than the signer's."""

        async def compose_call(self, module, function, params):
            if function == "announce":
                params = {**params, "extra": 1}
            return await super().compose_call(module, function, params)

    with TestClient(app(journal, payer)) as http:
        remote = RemotePayerSigner(OtherRuntime(), RouteClient(http), payer=PAYER, netuid=81,
                                   collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT)
        _, call_hash = asyncio.run(remote.inner_call(transfers))
        with pytest.raises(po.PayoutError, match="composed different bytes. Nothing is sent"):
            asyncio.run(remote.sign_announcement(call_hash, nonce=0, era_block=HEAD, era_period=64))


def test_the_service_signs_with_the_ledgers_own_composition_of_the_batch(journal):
    """What the service signs for a batch is what a wallet payer would sign for it."""
    from reliquary.ledger import payout_chain as pc

    substrate = Substrate()
    session = _ChainSession(substrate, PAYER_KEY, config())
    wallet = SimpleNamespace(coldkeypub=PAYER_KEY, coldkey=PAYER_KEY)
    local = pc.ProxySigner(substrate, wallet, netuid=81, collector_coldkey=COLLECTOR,
                           collector_hotkey=COLLECTOR_HOT)
    pairs = [(MINER_A, 10 * ALPHA), (MINER_B, 5 * ALPHA)]
    transfers = [po.Transfer(coldkey=c, amount_rao=a, obligation_ids=("x",)) for c, a in pairs]
    _, call_hash = asyncio.run(local.inner_call(transfers))
    assert asyncio.run(session.call_hash(pairs)) == call_hash
    era = {"nonce": 3, "era_block": HEAD, "era_period": 64}
    public = bt.Keypair(ss58_address=PAYER)
    for action, mine in (("announce", local.sign_announcement(call_hash, **era)),
                         ("execute", local.sign_announced(transfers, **era)),
                         ("withdraw", local.sign_withdrawal(call_hash, **era))):
        wanted = asyncio.run(mine).payload
        got = asyncio.run(session.sign(action, transfers=pairs, call_hash=call_hash, **era))
        # sr25519 signatures differ each time: the same call is signed, by the same key.
        assert public.verify(Substrate.payload(wanted.call, wanted.era, wanted.nonce), got.signature)
        rebuilt = asyncio.run(substrate.create_signed_extrinsic(
            call=wanted.call, keypair=public, era=wanted.era, nonce=3, signature=got.signature))
        assert "0x" + rebuilt.extrinsic_hash.hex() == got.extrinsic_hash
    view = asyncio.run(session.view())
    assert view.block_number == HEAD
    assert view.proxies == ({"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY_BLOCKS},)


# --- the client and the command ---------------------------------------------------------------


def http_client(handler):
    """A payout client whose requests go to ``handler`` instead of the signer's mTLS port."""
    import httpx

    from reliquary.signer.payout_client import PayoutSignerClient

    client = object.__new__(PayoutSignerClient)
    client.base_url, client.expected_payer = "https://signer.internal:8444", PAYER
    client._client = lambda timeout: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


def test_the_client_takes_only_an_answer_bound_to_its_request():
    import httpx

    sent = {}
    wanted = request(nonce=5)

    def answer(**changes):
        body = dict(operation_id=wanted.operation_id, payer=PAYER, action="announce",
                    call_hash=wanted.call_hash, extrinsic_hash="0x" + "cd" * 32, signature_hex="ab" * 64)
        body.update(changes)
        return body

    replies = [httpx.Response(200, json=answer())]

    def handler(http_request):
        sent["path"], sent["body"] = http_request.url.path, json.loads(http_request.content)
        return replies.pop(0)

    client = http_client(handler)
    ask = dict(netuid=81, action="announce", call_hash=wanted.call_hash,
               transfers=[(MINER_A, 10 * ALPHA)], nonce=5, era_block=HEAD, era_period=64)
    got = asyncio.run(client.sign(**ask))
    assert got.signature_hex == "ab" * 64 and sent["path"] == "/v1/payout/sign"
    # The body is the request model, and nothing else: no call bytes leave the client.
    assert sent["body"] == wanted.model_dump()
    replies.append(httpx.Response(409, json={"detail": "day_ceiling_exceeded"}))
    with pytest.raises(PayoutSignerRefused) as caught:
        asyncio.run(client.sign(**ask))
    assert (caught.value.status, caught.value.reason) == (409, "day_ceiling_exceeded")
    replies.append(httpx.Response(502, text="bad gateway"))
    with pytest.raises(PayoutSignerRefused, match="502 unreadable answer"):
        asyncio.run(client.sign(**ask))
    for wrong in ({"payer": MINER_A}, {"operation_id": "0" * 64}, {"action": "execute"},
                  {"call_hash": "0x" + "00" * 32}):
        replies.append(httpx.Response(200, json=answer(**wrong)))
        with pytest.raises(RuntimeError, match="not bound to this payout request"):
            asyncio.run(client.sign(**ask))


@pytest.mark.parametrize("extra", [
    [],
    ["--execute"],
    ["--execute", "--payer", PAYER],
    ["--execute", "--payer", PAYER, "--payer-delay", "7200", "--wallet-name", "payer"],
])
def test_ledger_pay_takes_the_signing_service_only_for_a_delayed_payer_without_a_wallet(extra):
    from typer.testing import CliRunner

    from reliquary.ledger import cli

    result = CliRunner().invoke(cli.ledger_app, [
        "pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--signing-service", *extra])
    assert result.exit_code == 2 and "signing-service" in result.output


def test_the_signing_service_needs_its_client_certificate(monkeypatch, tmp_path):
    import typer

    from reliquary.ledger import cli

    names = ("RELIQUARY_SIGNER_URL", "RELIQUARY_SIGNER_CA", "RELIQUARY_SIGNER_CERT", "RELIQUARY_SIGNER_KEY")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    build = lambda: cli._remote_signer(None, netuid=81, collector_coldkey=COLLECTOR,  # noqa: E731
                                       collector_hotkey=COLLECTOR_HOT, payer=PAYER)
    with pytest.raises(typer.BadParameter, match="RELIQUARY_SIGNER_URL is required"):
        build()
    for name in names:
        monkeypatch.setenv(name, str(tmp_path / "missing.pem"))
    monkeypatch.setenv("RELIQUARY_SIGNER_URL", "http://signer.internal:8444")
    with pytest.raises(typer.BadParameter, match="https://"):
        build()
    monkeypatch.setenv("RELIQUARY_SIGNER_URL", "https://signer.internal:8444")
    with pytest.raises(typer.BadParameter, match="--signing-service"):
        build()


def test_the_signer_imports_only_what_its_image_carries():
    """The signer's image copies a few files of the package: a signer module that imports
    anything else compiles there, and fails at its first request."""
    import re
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    copied = []
    for line in (root / "docker" / "Dockerfile.signer").read_text().splitlines():
        if line.startswith("COPY reliquary/"):
            copied += [part for part in line.split()[1:-1] if part.startswith("reliquary/")]
    assert "reliquary/signer" in copied
    code = (
        "import sys\n"
        "import reliquary.signer.service, reliquary.signer.backend, reliquary.signer.gamma_pay\n"
        "import reliquary.signer.journal, reliquary.signer.protocol, reliquary.signer.payout_sign\n"
        "from reliquary.signer.payout_sign import _ChainSession, BittensorPayoutBackend\n"
        "print('\\n'.join(sorted(getattr(m, '__file__', None) or '' for n, m in sys.modules.items() "
        "if n == 'reliquary' or n.startswith('reliquary.'))))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    loaded = [Path(line).resolve().relative_to(root).as_posix()
              for line in done.stdout.splitlines() if line.endswith(".py")]
    assert any(path.endswith("signer/payout_sign.py") for path in loaded)
    outside = [path for path in loaded
               if not any(path == entry or path.startswith(entry.rstrip("/") + "/") for entry in copied)]
    assert outside == [], f"not in docker/Dockerfile.signer: {outside}"
    assert not re.search(r"^\s*(from|import) reliquary\.ledger", (
        root / "reliquary" / "signer" / "payout_sign.py").read_text(), re.M)
