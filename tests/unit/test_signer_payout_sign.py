"""Contract of the payer's signatures: three calls, a pinned collector, a delay, a ceiling,
served by a process of its own."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import re
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from reliquary.ledger import payout as po
from reliquary.ledger.payout_remote import RemotePayerSigner
from reliquary.signer.journal import SignerJournal
from reliquary.signer.payout_client import PayoutSignerRefused
from reliquary.signer.payout_server import create_payout_app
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

bt = pytest.importorskip("bittensor")

ALPHA = 10**9
PREFIX = "RELIQUARY_PAYOUT_SIGNER_"
PAYER_KEY = bt.Keypair.create_from_uri("//RehearsalPayer")
PAYER = PAYER_KEY.ss58_address
COLLECTOR = bt.Keypair.create_from_uri("//RehearsalCollector").ss58_address
COLLECTOR_HOT = bt.Keypair.create_from_uri("//RehearsalCollectorHot").ss58_address
MINER_A = bt.Keypair.create_from_uri("//RehearsalMinerA").ss58_address
MINER_B = bt.Keypair.create_from_uri("//RehearsalMinerB").ss58_address
HOTKEY = "5FakeSignerHotkeyAddressLongEnoughForContract"
HEAD = 1_000_000
BATCH, PLAN = "2026-12-04-0123456789ab", "0123456789abcdef"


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
    # What the chain lists as announced by the payer: ``{"real", "call_hash"}`` each.
    announcements: list = field(default_factory=list)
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
        return PayoutChainView(block_number=self.block, proxies=tuple(self.proxies),
                               announcements=tuple(self.announcements))

    async def call_hash(self, transfers) -> str:
        return self.composes or batch_hash(transfers)

    async def sign(self, action, *, transfers, call_hash, nonce, era_block, era_period):
        if self.fail_sign:
            raise RuntimeError("the node went away")
        self.signed.append((action, call_hash, nonce))
        digest = hashlib.sha256(f"{action}{call_hash}{nonce}{era_block}".encode()).hexdigest()
        return PayoutSignature(extrinsic_hash="0x" + digest, signature=bytes(64))


def request(action="announce", transfers=((MINER_A, 10 * ALPHA),), *, call_hash=None, nonce=0,
            era_block=HEAD, era_period=64, netuid=81, batch_id=BATCH, plan_digest=PLAN) -> PayoutSignRequest:
    transfers = [] if action == "withdraw" else list(transfers)
    call_hash = call_hash or batch_hash(transfers)
    # Only an announcement names its batch and its plan.
    names = {"batch_id": batch_id, "plan_digest": plan_digest} if action == "announce" else {}
    return PayoutSignRequest(
        operation_id=payout_operation_id(
            netuid=netuid, action=action, call_hash=call_hash, transfers=transfers, nonce=nonce,
            era_block=era_block, era_period=era_period, **names,
        ),
        netuid=netuid, action=action, call_hash=call_hash,
        transfers=[PayoutTransfer(coldkey=c, amount_rao=a) for c, a in transfers],
        nonce=nonce, era_block=era_block, era_period=era_period, **names,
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
    # What may stand announced at once is two days' worth unless it has its own figure.
    assert default.max_open_rao == 200 * ALPHA and default.public()["max_open"] == "200.000000000"
    assert payout_sign_config_from_env(env(MAX_OPEN="100")).max_open_rao == 100 * ALPHA
    assert default.public()["max_per_day"] == "100.000000000" and "key_name" not in default.public()
    # No ceiling given is a ceiling of zero, for the day and for a batch.
    unset = payout_sign_config_from_env(env(MAX_PER_DAY=None))
    assert unset.max_per_day_rao == unset.max_per_batch_rao == unset.max_open_rao == 0
    assert payout_sign_config_from_env(env(MAX_PER_DAY="0")) == unset


def test_a_live_service_with_no_ceiling_signs_no_transfer(journal):
    payer, chain = signer(journal, max_per_day_rao=0, max_per_batch_rao=0)
    for req in (request(transfers=((MINER_A, 1),)), request("execute", ((MINER_A, 1),))):
        assert refused(payer, req) == ("batch_ceiling_exceeded", 403)
    assert chain.sessions == 0 and journal.payout_recent() == []
    # Lowering a ceiling stops what was announced under the old one, and leaves it removable.
    earlier, _ = signer(journal)
    asyncio.run(earlier.sign(request()))
    assert refused(payer, request("execute")) == ("batch_ceiling_exceeded", 403)
    asyncio.run(payer.sign(request("withdraw", call_hash=request().call_hash, nonce=1)))
    assert chain.signed == [("withdraw", request().call_hash, 1)]


@pytest.mark.parametrize("changes, message", [
    ({"MODE": "observe"}, "MODE must be one of"),
    ({"NETUID": None}, "NETUID is required"),
    ({"NETUID": "70000"}, "subnet number"),
    ({"PAYER": "not an address"}, "PAYER must be an ss58 address"),
    ({"PAYER": COLLECTOR}, "three different accounts"),
    ({"COLLECTOR_HOTKEY": COLLECTOR}, "three different accounts"),
    ({"KEY_NAME": "../coldkey"}, "KEY_NAME must be the name"),
    ({"MAX_PER_DAY": "1e3"}, "decimal amount"),
    ({"MAX_PER_DAY": "-1"}, "decimal amount"),
    ({"MAX_PER_BATCH": "101"}, "MAX_PER_BATCH is at most"),
    ({"MAX_PER_DAY": None, "MAX_PER_BATCH": "1"}, "MAX_PER_BATCH is at most"),
    # A day's batches stand a day: less than a day's ceiling open would refuse the day itself.
    ({"MAX_OPEN": "99.999999999"}, "MAX_OPEN is at least"),
    ({"MAX_OPEN": "many"}, "decimal amount"),
    ({"MIN_DELAY_BLOCKS": "0"}, "MIN_DELAY_BLOCKS must be a number from 7200"),
    # Under the ceiling's window, an executed batch could pass for one that never landed.
    ({"MIN_DELAY_BLOCKS": "7199"}, "MIN_DELAY_BLOCKS must be a number from 7200"),
    ({"MAX_TRANSFERS": "29"}, "MAX_TRANSFERS must be a number from 1 to 28"),
])
def test_a_malformed_configuration_stops_the_signer(changes, message):
    with pytest.raises(RuntimeError, match=message):
        payout_sign_config_from_env(env(**changes))


def test_a_key_that_is_not_the_configured_payer_stops_the_signer(journal):
    with pytest.raises(RuntimeError, match="not RELIQUARY_PAYOUT_SIGNER_PAYER"):
        PayoutSigner(config=config(), backend=FakeChain(payer_address=MINER_A), journal=journal)


# --- the request ------------------------------------------------------------------------------


def test_a_request_binds_its_operation_and_carries_no_call_bytes():
    good = request()
    assert set(good.model_dump()) == {
        "protocol_version", "operation_id", "netuid", "action", "call_hash", "transfers", "batch_id",
        "plan_digest", "nonce", "era_block", "era_period",
    }
    fields = good.model_dump()
    for change in ({"nonce": 1}, {"era_block": HEAD + 1}, {"action": "execute"},
                   {"transfers": [{"coldkey": MINER_B, "amount_rao": 10 * ALPHA}]},
                   {"call_hash": "0x" + "00" * 32}, {"call": "0x00"},
                   {"batch_id": "2026-12-05-0123456789ab"}, {"plan_digest": "f" * 16},
                   {"batch_id": "a batch"}, {"plan_digest": "XYZ"}):
        with pytest.raises(ValidationError):
            PayoutSignRequest(**{**fields, **change})
    # An announcement names its batch and its plan, both; an execution and a removal name neither.
    for names in ({"batch_id": None}, {"plan_digest": None}, {"batch_id": None, "plan_digest": None}):
        with pytest.raises(ValidationError, match="names its batch and its plan"):
            request(**names)
    executed = request("execute").model_dump()
    assert executed["batch_id"] is None and executed["plan_digest"] is None
    with pytest.raises(ValidationError, match="names its batch and its plan"):
        PayoutSignRequest(**{**executed, "batch_id": BATCH, "plan_digest": PLAN})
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
    # Kept with the client's own names for it, and the last block its announcement can land in.
    assert (row.batch_id, row.plan_digest, row.expires_block) == (BATCH, PLAN, HEAD + 64)
    # The same request again is answered with the signature the journal keeps, once the chain is read
    # again: the same call, nonce and era. Nothing is signed, nothing counted twice.
    again = asyncio.run(payer.sign(req))
    assert again.cached and not again.announced
    assert (again.extrinsic_hash, again.signature_hex) == (answer.extrinsic_hash, answer.signature_hex)
    assert len(chain.signed) == 1 and chain.sessions == 2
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
    # Once its removal is signed the batch is never executed here, and it keeps counting: the
    # removal may never be sent, and anyone may execute a matured announcement.
    asyncio.run(payer.sign(request("withdraw", call_hash=batch_hash(transfers), nonce=2,
                                   era_block=chain.block)))
    assert journal.payout_signed(batch_hash(transfers)) is None
    assert refused(payer, request("execute", transfers, nonce=3, era_block=chain.block)) == (
        "batch_not_announced_here", 409)
    assert journal.payout_window_used_rao(after_block=0) == 15 * ALPHA
    # The removal itself may be signed again, and the batch announced again.
    asyncio.run(payer.sign(request("withdraw", call_hash=batch_hash(transfers), nonce=3,
                                   era_block=chain.block)))
    asyncio.run(payer.sign(request("announce", transfers, nonce=4, era_block=chain.block)))
    assert journal.payout_signed(batch_hash(transfers)).state == "signed"


def test_a_kept_answer_is_not_given_again_once_its_batch_is_withdrawn(journal):
    payer, chain = signer(journal)
    transfers = ((MINER_A, 10 * ALPHA), (MINER_B, 5 * ALPHA))
    announce = request("announce", transfers)
    asyncio.run(payer.sign(announce))
    lands(chain, announce)
    chain.block += DAY_BLOCKS
    execute = request("execute", transfers, nonce=1, era_block=chain.block)
    executed = asyncio.run(payer.sign(execute))
    # Asked again, the execution is answered with the signature it was given: nothing new is signed.
    again = asyncio.run(payer.sign(execute))
    assert again.cached and not again.announced and again.extrinsic_hash == executed.extrinsic_hash
    assert [action for action, _, _ in chain.signed] == ["announce", "execute"]
    withdraw = request("withdraw", call_hash=announce.call_hash, nonce=1, era_block=chain.block)
    removal = asyncio.run(payer.sign(withdraw))
    signed, sessions = list(chain.signed), chain.sessions
    # Once the removal is signed neither is given again, though the chain still lists the announcement.
    # Each is refused as the same request is when no answer was kept, by the journal alone.
    assert refused(payer, announce) == ("announcement_conflict", 409)
    assert refused(payer, execute) == ("batch_not_announced_here", 409)
    # The removal moves nothing: it is given again as it is, without the chain.
    again = asyncio.run(payer.sign(withdraw))
    assert again.cached and (again.action, again.extrinsic_hash) == ("withdraw", removal.extrinsic_hash)
    assert (chain.signed, chain.sessions) == (signed, sessions)
    # A refusal changes nothing in the journal: the same requests are refused the same way again.
    assert refused(payer, execute) == ("batch_not_announced_here", 409)
    assert refused(payer, announce) == ("announcement_conflict", 409)
    assert [row.state for row in journal.payout_recent()] == ["withdrawn"]


def _twice(chain, req):
    chain.announcements = [{"real": COLLECTOR, "call_hash": req.call_hash}] * 2


CHAIN_SINCE = {
    "the proxy was taken back": (lambda chain, req: chain.proxies.clear(), "payer_proxy_not_as_required"),
    "the proxy is of another type": (
        lambda chain, req: chain.proxies[0].update(proxy_type="Any"), "payer_proxy_not_as_required"),
    "the proxy's delay was shortened": (
        lambda chain, req: chain.proxies[0].update(delay=DAY_BLOCKS - 1), "payer_proxy_not_as_required"),
    "the payer holds a second proxy": (
        lambda chain, req: chain.proxies.append({"delegate": PAYER, "proxy_type": "Staking", "delay": 0}),
        "payer_proxy_not_as_required"),
    "the chain lists the call twice": (_twice, "announced_more_than_once"),
    "the era is over": (lambda chain, req: setattr(chain, "block", chain.block + 65), "era_not_current"),
    "the runtime composes the batch otherwise": (
        lambda chain, req: setattr(chain, "composes", "0x" + "11" * 32), "call_hash_mismatch"),
}


@pytest.mark.parametrize("action", ["announce", "execute"])
@pytest.mark.parametrize("since", sorted(CHAIN_SINCE))
def test_a_kept_answer_is_given_again_only_while_the_chain_would_have_it_signed(journal, action, since):
    payer, chain = signer(journal)
    announce = request()
    asyncio.run(payer.sign(announce))
    kept = announce
    if action == "execute":
        lands(chain, announce)
        chain.block += DAY_BLOCKS
        kept = request("execute", nonce=1, era_block=chain.block)
        asyncio.run(payer.sign(kept))
    # As things stand the kept answer is given again; the chain is read each time.
    sessions = chain.sessions
    assert asyncio.run(payer.sign(kept)).cached and chain.sessions == sessions + 1
    signed = list(chain.signed)
    change, reason = CHAIN_SINCE[since]
    change(chain, kept)
    assert refused(payer, kept) == (reason, 409)
    assert chain.signed == signed and chain.sessions == sessions + 2
    # The refusal changed nothing: the journal still holds the batch as announced and signed.
    assert journal.payout_signed(announce.call_hash).state == "signed"


def test_a_kept_announcement_is_not_given_again_beside_an_unknown_announcement(journal):
    payer, chain = signer(journal)
    announce = request()
    asyncio.run(payer.sign(announce))
    # An announcement of the payer this journal does not know: the key signed somewhere else.
    chain.announcements = [{"real": COLLECTOR, "call_hash": "0x" + "22" * 32}]
    assert refused(payer, announce) == ("unknown_announcement_on_chain", 409)
    # Executions go on beside it, a kept one as a new one.
    lands(chain, announce)
    chain.block += DAY_BLOCKS
    execute = request("execute", nonce=1, era_block=chain.block)
    asyncio.run(payer.sign(execute))
    assert asyncio.run(payer.sign(execute)).cached
    assert [action for action, _, _ in chain.signed] == ["announce", "execute"]


def test_a_kept_removal_is_given_again_after_the_proxy_was_taken_back(journal):
    payer, chain = signer(journal)
    announce = request()
    asyncio.run(payer.sign(announce))
    lands(chain, announce)
    withdraw = request("withdraw", call_hash=announce.call_hash, nonce=1)
    removal = asyncio.run(payer.sign(withdraw))
    # The collector's coldkey took the proxy back, and the removal's era is long over.
    chain.proxies.clear()
    chain.block += DAY_BLOCKS
    signed, sessions = list(chain.signed), chain.sessions
    again = asyncio.run(payer.sign(withdraw))
    assert again.cached and not again.announced
    assert (again.action, again.extrinsic_hash) == ("withdraw", removal.extrinsic_hash)
    assert (chain.signed, chain.sessions) == (signed, sessions)
    # A new removal needs no proxy either.
    asyncio.run(payer.sign(request("withdraw", call_hash=announce.call_hash, nonce=1, era_block=chain.block)))


def test_an_announcement_the_chain_already_lists_is_answered_as_announced(journal):
    payer, chain = signer(journal)
    req = request()
    first = asyncio.run(payer.sign(req))
    assert not first.cached and not first.announced
    lands(chain, req)
    # The chain lists it: the kept answer says so, whatever its era. It is the same extrinsic, by which
    # the client reads its fate from the chain instead of sending it again.
    for block in (HEAD + 1, HEAD + 65, HEAD + DAY_BLOCKS):
        chain.block = block
        again = asyncio.run(payer.sign(req))
        assert again.cached and again.announced
        assert (again.operation_id, again.call_hash, again.extrinsic_hash, again.signature_hex) == (
            first.operation_id, first.call_hash, first.extrinsic_hash, first.signature_hex)
    assert len(chain.signed) == 1
    # A new announcement of the call is still refused while the chain lists it.
    assert refused(payer, request(nonce=1, era_block=chain.block)) == ("already_announced", 409)
    # While the payer's proxy is not as required, the kept answer is not given either.
    held, chain.proxies = chain.proxies, []
    assert refused(payer, req) == ("payer_proxy_not_as_required", 409)
    chain.proxies = held
    # Executed or removed, the chain lists it no more: past its era the kept answer is refused.
    leaves(chain, req)
    assert refused(payer, req) == ("era_not_current", 409)
    assert len(chain.signed) == 1 and journal.payout_signed(req.call_hash).state == "signed"


def test_an_announcement_is_given_again_by_its_own_record_not_by_another_of_the_same_call(journal):
    payer, chain = signer(journal)
    first = request()
    asyncio.run(payer.sign(first))
    asyncio.run(payer.sign(request("withdraw", call_hash=first.call_hash, nonce=1)))
    # Past the first one's era, with nothing on the chain, the same call is announced anew and signed.
    chain.block = HEAD + 65
    second = request(nonce=2, era_block=chain.block, batch_id="2026-12-05-0123456789ab")
    asyncio.run(payer.sign(second))
    assert journal.payout_signed(first.call_hash).operation_id == second.operation_id
    # The call is signed again, under another announcement: the withdrawn one's answer stays refused.
    assert refused(payer, first) == ("announcement_conflict", 409)
    assert asyncio.run(payer.sign(second)).cached
    assert journal.payout_state(first.operation_id) == "withdrawn"
    assert journal.payout_state(second.operation_id) == "signed"
    assert journal.payout_state("0" * 64) is None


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
    # A withdrawn batch keeps its room until its day is over: its removal may never be sent.
    asyncio.run(payer.sign(request("withdraw", call_hash=batch_hash(((MINER_B, 60 * ALPHA),)), nonce=3,
                                   era_block=chain.block)))
    assert refused(payer, request(transfers=((MINER_A, 55 * ALPHA),), nonce=4, era_block=chain.block)) == (
        "day_ceiling_exceeded", 409)
    asyncio.run(payer.sign(request(transfers=((MINER_A, 40 * ALPHA),), nonce=4, era_block=chain.block)))


def test_withdrawals_never_sent_do_not_free_the_day(journal):
    # A client that asks for each removal and keeps it to itself leaves every announcement on the
    # chain, where any account executes it once matured: each still counts.
    payer, chain = signer(journal)
    for n in range(2):
        batch = ((MINER_A if n else MINER_B, 50 * ALPHA),)
        asyncio.run(payer.sign(request("announce", batch, nonce=2 * n)))
        asyncio.run(payer.sign(request("withdraw", call_hash=batch_hash(batch), nonce=2 * n + 1)))
    assert refused(payer, request(transfers=((MINER_A, ALPHA),), nonce=4)) == ("day_ceiling_exceeded", 409)
    assert journal.payout_window_used_rao(after_block=HEAD - DAY_BLOCKS) == 100 * ALPHA


def test_a_delay_under_the_window_is_never_configured():
    with pytest.raises(ValueError, match="at least the ceiling's window"):
        config(min_delay_blocks=DAY_BLOCKS - 1)


# --- what is still announced --------------------------------------------------------------------


def lands(chain, req) -> None:
    """The chain lists the announcement of ``req`` for the collector."""
    chain.announcements = [*chain.announcements, {"real": COLLECTOR, "call_hash": req.call_hash}]


def leaves(chain, req) -> None:
    """Executed, removed or rejected: the chain lists it no more."""
    chain.announcements = [a for a in chain.announcements if a["call_hash"] != req.call_hash]


def test_days_of_announcements_left_unexecuted_do_not_add_up(journal):
    # Each day passes the day's ceiling on its own. Left unexecuted they would all stand on the
    # chain together, where any account executes them once matured.
    payer, chain = signer(journal)
    days = []
    for day in range(3):
        chain.block = HEAD + day * DAY_BLOCKS
        days.append(request(transfers=((MINER_A, 60 * ALPHA - day),), nonce=day, era_block=chain.block))
        asyncio.run(payer.sign(days[-1]))
        lands(chain, days[-1])
    chain.block = HEAD + 3 * DAY_BLOCKS
    # 180 alpha less 3 rao stand announced: the fourth day's 60 would make 240, against 200.
    assert refused(payer, request(transfers=((MINER_A, 60 * ALPHA - 3),), nonce=3, era_block=chain.block)) == (
        "open_ceiling_exceeded", 409)
    assert len(journal.payout_recent()) == 3 and len(chain.signed) == 3
    # What fits is announced, to the rao; one rao more is not.
    asyncio.run(payer.sign(request(transfers=((MINER_B, 20 * ALPHA + 3),), nonce=3, era_block=chain.block)))
    assert refused(payer, request(transfers=((MINER_B, 1),), nonce=4, era_block=chain.block)) == (
        "open_ceiling_exceeded", 409)
    # The first day's batch is executed: the chain lists it no more, and its room is back.
    leaves(chain, days[0])
    asyncio.run(payer.sign(request(transfers=((MINER_A, 60 * ALPHA - 4),), nonce=4, era_block=chain.block)))
    assert payer.status()["chain"] == {
        "block_number": chain.block, "listed": 2, "unknown": [],
        "open_rao": 140 * ALPHA, "open": "140.000000000",
    }


def test_an_announcement_is_open_until_it_can_no_longer_land(journal):
    payer, chain = signer(journal, max_per_day_rao=60 * ALPHA, max_open_rao=60 * ALPHA)
    assert payer.status()["chain"] is None
    asyncio.run(payer.sign(request(transfers=((MINER_A, 60 * ALPHA),))))
    # Not on the chain yet, but its signature may still be included.
    assert journal.payout_open_rao(block_number=HEAD + 64, listed_calls=[]) == 60 * ALPHA
    chain.block = HEAD + 64
    assert refused(payer, request(transfers=((MINER_B, 1),), nonce=1, era_block=chain.block)) == (
        "day_ceiling_exceeded", 409)
    # Past its era with nothing on the chain, it never landed: it is open no more.
    assert journal.payout_open_rao(block_number=HEAD + 65, listed_calls=[]) == 0
    # A day later the day has room again, and nothing stands in the way.
    chain.block = HEAD + DAY_BLOCKS
    asyncio.run(payer.sign(request(transfers=((MINER_B, 60 * ALPHA),), nonce=1, era_block=chain.block)))


def test_a_withdrawn_batch_the_chain_still_lists_is_open_beyond_its_day(journal):
    payer, chain = signer(journal, max_open_rao=100 * ALPHA)
    kept = request(transfers=((MINER_A, 60 * ALPHA),))
    asyncio.run(payer.sign(kept))
    lands(chain, kept)
    # Its removal is signed and never sent. A day later the announcement stands, matured.
    asyncio.run(payer.sign(request("withdraw", call_hash=kept.call_hash, nonce=1)))
    chain.block = HEAD + DAY_BLOCKS
    assert journal.payout_window_used_rao(after_block=chain.block - DAY_BLOCKS) == 0
    assert refused(payer, request(transfers=((MINER_B, 41 * ALPHA),), nonce=2, era_block=chain.block)) == (
        "open_ceiling_exceeded", 409)
    asyncio.run(payer.sign(request(transfers=((MINER_B, 40 * ALPHA),), nonce=2, era_block=chain.block)))
    # Sent at last, or executed by anyone: once the chain lists it no more, it is open no more.
    leaves(chain, kept)
    assert journal.payout_open_rao(block_number=chain.block, listed_calls=[]) == 40 * ALPHA


def test_a_batch_withdrawn_before_it_landed_is_open_while_it_may_still_land(journal):
    payer, chain = signer(journal)
    early = request(transfers=((MINER_A, 60 * ALPHA),))
    asyncio.run(payer.sign(early))
    # Withdrawn before its announcement was seen on the chain: the announcement may still be
    # included, and would then stand with no removal behind it.
    asyncio.run(payer.sign(request("withdraw", call_hash=early.call_hash, nonce=1)))
    assert journal.payout_open_rao(block_number=HEAD + 64, listed_calls=[]) == 60 * ALPHA
    assert journal.payout_open_rao(block_number=HEAD + 65, listed_calls=[]) == 0


def test_less_open_than_a_day_is_never_configured():
    with pytest.raises(ValueError, match="max_open_rao is at least"):
        config(max_open_rao=100 * ALPHA - 1)
    assert config(max_open_rao=100 * ALPHA).max_open_rao == 100 * ALPHA


@pytest.mark.parametrize("stranger", [
    {"real": COLLECTOR, "call_hash": "0x" + "cd" * 32},  # a call no row of this journal names
    {"real": MINER_B, "call_hash": "0x" + "cd" * 32},    # an announcement for another account
])
def test_nothing_is_announced_beside_an_announcement_the_journal_does_not_know(journal, stranger):
    # Only the payer's key puts an announcement on the payer's list: one this journal never recorded
    # was signed outside the service, or under a journal that was lost. What is open is then unknown.
    payer, chain = signer(journal)
    known = request()
    asyncio.run(payer.sign(known))
    lands(chain, known)
    chain.announcements = [*chain.announcements, stranger]
    assert refused(payer, request(transfers=((MINER_B, ALPHA),), nonce=1)) == (
        "unknown_announcement_on_chain", 409)
    assert len(journal.payout_recent()) == 1 and len(chain.signed) == 1
    seen = payer.status()["chain"]
    assert (seen["listed"], seen["open_rao"], seen["unknown"]) == (2, 10 * ALPHA, [stranger])
    # What was announced here is still executed.
    chain.block = HEAD + DAY_BLOCKS
    asyncio.run(payer.sign(request("execute", nonce=1, era_block=chain.block)))
    # The stranger gone from the chain, the service announces again.
    chain.announcements = [a for a in chain.announcements if a != stranger]
    asyncio.run(payer.sign(request(transfers=((MINER_B, ALPHA),), nonce=2, era_block=chain.block)))
    assert payer.status()["chain"]["unknown"] == []


def test_a_call_the_chain_lists_twice_is_neither_executed_nor_announced_beside(journal):
    # The service announces a call once at a time: a second announcement of it was signed
    # elsewhere. The chain executes only the announcements past their delay, so the one made
    # later would stay, executable again.
    payer, chain = signer(journal)
    twice = request()
    asyncio.run(payer.sign(twice))
    lands(chain, twice)
    lands(chain, twice)
    chain.block = HEAD + DAY_BLOCKS
    assert refused(payer, request("execute", nonce=1, era_block=chain.block)) == (
        "announced_more_than_once", 409)
    seen = payer.status()["chain"]
    assert seen["unknown"] == [{"real": COLLECTOR, "call_hash": twice.call_hash, "listed": 2}]
    # Each copy may be executed: both count.
    assert (seen["listed"], seen["open_rao"]) == (2, 20 * ALPHA)
    assert refused(payer, request(transfers=((MINER_B, ALPHA),), nonce=1, era_block=chain.block)) == (
        "unknown_announcement_on_chain", 409)
    assert len(chain.signed) == 1
    # Its removal takes every copy off the chain; the call is then announced anew.
    asyncio.run(payer.sign(request("withdraw", call_hash=twice.call_hash, nonce=1, era_block=chain.block)))
    leaves(chain, twice)
    asyncio.run(payer.sign(request(transfers=((MINER_B, ALPHA),), nonce=2, era_block=chain.block)))
    assert payer.status()["chain"]["unknown"] == []


def test_a_call_listed_once_is_executed_as_before_and_counts_once(journal):
    payer, chain = signer(journal)
    once = request()
    asyncio.run(payer.sign(once))
    lands(chain, once)
    assert journal.payout_open_rao(block_number=HEAD + DAY_BLOCKS, listed_calls=[once.call_hash]) == 10 * ALPHA
    assert journal.payout_open_rao(
        block_number=HEAD + DAY_BLOCKS, listed_calls=[once.call_hash, once.call_hash]) == 20 * ALPHA
    chain.block = HEAD + DAY_BLOCKS
    asyncio.run(payer.sign(request("execute", nonce=1, era_block=chain.block)))
    assert payer.status()["chain"]["unknown"] == []


def test_a_call_whose_announcement_was_never_signed_here_is_not_known(journal):
    payer, chain = signer(journal)
    chain.fail_sign = True
    with pytest.raises(RuntimeError, match="the node went away"):
        asyncio.run(payer.sign(request()))
    assert [row.state for row in journal.payout_recent()] == ["unsigned"]
    chain.fail_sign = False
    # The chain lists that very call: this service signed nothing for it.
    chain.announcements = [{"real": COLLECTOR, "call_hash": request().call_hash}]
    chain.block = HEAD + 65
    assert refused(payer, request(transfers=((MINER_B, ALPHA),), nonce=1, era_block=chain.block)) == (
        "unknown_announcement_on_chain", 409)


@pytest.mark.parametrize("proxies", [
    [],
    [{"delegate": MINER_A, "proxy_type": "Transfer", "delay": DAY_BLOCKS}],
    [{"delegate": PAYER, "proxy_type": "Any", "delay": DAY_BLOCKS}],
    [{"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY_BLOCKS - 1}],
    [{"delegate": PAYER, "proxy_type": "Transfer", "delay": 0}],
    [{"delegate": PAYER, "proxy_type": "Transfer", "delay": None}],
    [{"delegate": PAYER, "proxy_type": "Transfer", "delay": True}],
    # A second Transfer proxy without the delay would let an execution through at once.
    [{"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY_BLOCKS},
     {"delegate": PAYER, "proxy_type": "Transfer", "delay": 0}],
    # One proxy and no other, of whatever type or delay.
    [{"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY_BLOCKS},
     {"delegate": PAYER, "proxy_type": "Any", "delay": DAY_BLOCKS}],
    [{"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY_BLOCKS},
     {"delegate": PAYER, "proxy_type": "Transfer", "delay": 2 * DAY_BLOCKS}],
])
def test_nothing_is_announced_or_executed_without_the_payers_delayed_proxy(journal, proxies):
    payer, chain = signer(journal)
    transfers = ((MINER_A, 10 * ALPHA),)
    asyncio.run(payer.sign(request("announce", transfers)))
    chain.proxies = proxies
    other = ((MINER_B, 10 * ALPHA),)
    for req in (request("announce", other, nonce=1), request("execute", transfers, nonce=1)):
        assert refused(payer, req) == ("payer_proxy_not_as_required", 409)
    assert len(chain.signed) == 1 and len(journal.payout_recent()) == 1
    # Its own announcement the payer still removes, proxy or not.
    asyncio.run(payer.sign(request("withdraw", call_hash=batch_hash(transfers), nonce=1)))
    assert chain.signed[-1][0] == "withdraw"


def test_the_collectors_other_delegates_are_its_own_business(journal):
    payer, chain = signer(journal)
    chain.proxies = [{"delegate": MINER_B, "proxy_type": "NonTransfer", "delay": 0},
                     {"delegate": PAYER, "proxy_type": "Transfer", "delay": 2 * DAY_BLOCKS}]
    asyncio.run(payer.sign(request()))
    assert chain.signed == [("announce", request().call_hash, 0)]


def test_one_call_is_announced_once_at_a_time(journal):
    payer, chain = signer(journal)
    first = request()
    asyncio.run(payer.sign(first))
    # The same call at another nonce, while the first announcement may still be included.
    assert refused(payer, request(nonce=1)) == ("announcement_in_flight", 409)
    chain.block = HEAD + 64
    assert refused(payer, request(nonce=1, era_block=chain.block)) == ("announcement_in_flight", 409)
    # Past its era, the chain says whether it landed. Listed: it is executed, not announced again.
    chain.block = HEAD + 65
    chain.announcements = [{"real": COLLECTOR, "call_hash": first.call_hash}]
    assert refused(payer, request(nonce=1, era_block=chain.block)) == ("already_announced", 409)
    assert len(chain.signed) == 1 and len(journal.payout_recent()) == 1
    # The same hash announced for another account is not this collector's, nor this journal's: the
    # payer's key signed it somewhere else, and nothing more is announced while it stands.
    chain.announcements = [{"real": MINER_B, "call_hash": first.call_hash}]
    assert refused(payer, request(nonce=2, era_block=chain.block)) == ("unknown_announcement_on_chain", 409)
    chain.announcements = []
    # Not listed: it never landed, or is gone. It is closed, and the call is announced again.
    again = request(nonce=1, era_block=chain.block, batch_id="2026-12-05-0123456789ab")
    asyncio.run(payer.sign(again))
    assert [(row.state, row.batch_id) for row in journal.payout_recent()] == [
        ("signed", "2026-12-05-0123456789ab"), ("closed", BATCH)]
    # Two rows name the call, and the chain would execute both announcements as one: it is open once.
    assert journal.payout_open_rao(block_number=chain.block, listed_calls=[first.call_hash]) == 10 * ALPHA
    # The closed one no longer counts, and the call is executed under the new announcement.
    assert journal.payout_window_used_rao(after_block=0) == 10 * ALPHA
    assert journal.payout_signed(first.call_hash).operation_id == again.operation_id
    chain.block += DAY_BLOCKS
    asyncio.run(payer.sign(request("execute", nonce=2, era_block=chain.block)))
    # The first request again: its announcement is closed, and the answer kept for it is given no more.
    assert refused(payer, first) == ("announcement_conflict", 409) and len(chain.signed) == 3


def test_a_call_withdrawn_while_its_announcement_may_still_land_is_not_announced_again(journal):
    payer, chain = signer(journal)
    first = request()
    asyncio.run(payer.sign(first))
    # Its removal is signed before the announcement was seen on the chain, and may never be sent.
    asyncio.run(payer.sign(request("withdraw", call_hash=first.call_hash, nonce=1)))
    # The same call at the removal's own nonce: were both announcements included, the chain would
    # list the call twice. Refused for as long as the first may still land.
    again = {"nonce": 1, "batch_id": "2026-12-05-0123456789ab"}
    assert refused(payer, request(**again)) == ("announcement_in_flight", 409)
    chain.block = HEAD + 64
    assert refused(payer, request(era_block=chain.block, **again)) == ("announcement_in_flight", 409)
    assert chain.signed == [("announce", first.call_hash, 0), ("withdraw", first.call_hash, 1)]
    assert [row.state for row in journal.payout_recent()] == ["withdrawn"]
    # Past its era the chain says whether it landed. Listed: it is removed, not announced beside.
    chain.block = HEAD + 65
    lands(chain, first)
    assert refused(payer, request(era_block=chain.block, **again)) == ("already_announced", 409)
    leaves(chain, first)
    # Not listed: the call is announced again. The withdrawn announcement is not closed: it stays
    # withdrawn, and counts for its day beside the new one.
    asyncio.run(payer.sign(request(era_block=chain.block, **again)))
    assert [row.state for row in journal.payout_recent()] == ["signed", "withdrawn"]
    assert journal.payout_window_used_rao(after_block=0) == 20 * ALPHA
    assert journal.payout_open_rao(block_number=chain.block, listed_calls=[]) == 10 * ALPHA


def test_the_same_call_takes_the_place_of_its_stale_announcement(journal):
    payer, chain = signer(journal, max_per_day_rao=10 * ALPHA, max_per_batch_rao=10 * ALPHA)
    asyncio.run(payer.sign(request()))
    chain.block = HEAD + 65
    # Another call finds the day full: an announcement that may have landed counts for its day.
    assert refused(payer, request(transfers=((MINER_B, ALPHA),), nonce=1, era_block=chain.block)) == (
        "day_ceiling_exceeded", 409)
    assert [row.state for row in journal.payout_recent()] == ["signed"]
    # The whole day's ceiling is the stale announcement: the same call takes its place.
    asyncio.run(payer.sign(request(nonce=1, era_block=chain.block)))
    assert [row.state for row in journal.payout_recent()] == ["signed", "closed"]
    assert journal.payout_window_used_rao(after_block=0) == 10 * ALPHA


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
    for current, miner in ((HEAD - 64, MINER_A), (HEAD + 5, MINER_B)):
        asyncio.run(payer.sign(request(transfers=((miner, ALPHA),), era_block=current, nonce=current)))


@pytest.mark.parametrize("period", [4, 8, 64, 256])
@pytest.mark.parametrize("action", ["announce", "execute", "withdraw"])
def test_the_era_a_pass_asks_for_is_one_the_service_signs(journal, action, period):
    """The pass begins its eras a few blocks before its head (``PayoutConfig.birth_block``): the service signs them
    as it is, its own head at the pass's, behind it or ahead of it."""
    from reliquary.ledger.payout import PayoutConfig

    era_block = PayoutConfig(netuid=81, collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT,
                             era_period=period).birth_block(HEAD)
    payer, chain = signer(journal)
    if action != "announce":
        asyncio.run(payer.sign(request()))
    for nonce, block in enumerate((HEAD, HEAD - 5, HEAD + period // 2), start=1):
        chain.block = block
        transfers = ((MINER_A, ALPHA + nonce),) if action == "announce" else ((MINER_A, 10 * ALPHA),)
        asyncio.run(payer.sign(request(action, transfers, nonce=nonce, era_block=era_block, era_period=period,
                                       call_hash=request().call_hash if action == "withdraw" else None)))
        assert chain.signed[-1][0] == action and chain.signed[-1][2] == nonce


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
        transfers=[(MINER_A, 10 * ALPHA)], block_number=HEAD, expires_block=HEAD + 64, batch_id=BATCH,
        plan_digest=PLAN, window_blocks=DAY_BLOCKS, max_window_rao=100 * ALPHA,
    )
    first.payout_mark(row, state="signed")
    first.close()
    second = SignerJournal(path)
    # The day's ceiling, and what may stand announced, are this very batch: counted twice by
    # either, the retry would be refused.
    payer, chain = signer(second, max_per_day_rao=10 * ALPHA, max_per_batch_rao=10 * ALPHA,
                          max_open_rao=10 * ALPHA)
    answer = asyncio.run(payer.sign(req))
    assert not answer.cached and chain.signed == [("announce", req.call_hash, 0)]
    assert len(second.payout_recent()) == 1
    assert second.payout_window_used_rao(after_block=0) == 10 * ALPHA
    second.close()


def test_an_announcement_withdrawn_while_its_answer_was_lost_is_not_signed_again(tmp_path):
    path = str(tmp_path / "journal.sqlite")
    first = SignerJournal(path)
    req = request()
    # The service died after recording and signing the announcement, before its answer was kept.
    first.reserve(operation_id=req.operation_id, kind="payout-sign", payload_digest=req.operation_id)
    row = first.payout_record(
        operation_id=req.operation_id, netuid=81, call_hash=req.call_hash,
        transfers=[(MINER_A, 10 * ALPHA)], block_number=HEAD, expires_block=HEAD + 64, batch_id=BATCH,
        plan_digest=PLAN, window_blocks=DAY_BLOCKS, max_window_rao=100 * ALPHA,
    )
    first.payout_mark(row, state="signed")
    first.close()
    second = SignerJournal(path)
    payer, chain = signer(second)
    # Its removal is signed first: from then on the same announcement is refused, before any signature.
    asyncio.run(payer.sign(request("withdraw", call_hash=req.call_hash, nonce=1)))
    assert refused(payer, req) == ("announcement_conflict", 409)
    assert chain.signed == [("withdraw", req.call_hash, 1)]
    assert [r.state for r in second.payout_recent()] == ["withdrawn"]
    second.close()


# --- the route --------------------------------------------------------------------------------


def app(journal, payout):
    return create_payout_app(payout)


def test_the_route_is_closed_unless_the_payer_is_configured(journal):
    with TestClient(app(journal, None)) as client:
        answer = client.post("/v1/payout/sign", json=request().model_dump())
        assert (answer.status_code, answer.json()["detail"]) == (403, "payout_operation_disabled")
        assert client.get("/v1/payout/sign/status").json() == {"config": {"mode": "disabled"}, "recent": []}


def test_the_payout_service_and_the_validators_signer_serve_nothing_of_each_other(journal):
    from reliquary.signer.service import SignerPolicy, create_signer_app

    payer, _ = signer(journal)
    served = sorted(route.path for route in create_payout_app(payer).routes)
    assert served == ["/v1/payout/sign", "/v1/payout/sign/status"]
    validators = create_signer_app(
        policy=SignerPolicy(network="test", netuid=81, repo_id="owner/repo"),
        backend=SimpleNamespace(hotkey_address=HOTKEY), journal=journal,
    )
    assert not [route.path for route in validators.routes if "payout" in route.path]
    with TestClient(validators) as client:
        assert client.post("/v1/payout/sign", json=request().model_dump()).status_code == 404
        assert client.get("/v1/payout/sign/status").status_code == 404
    with TestClient(create_payout_app(payer)) as client:
        for path in ("/v1/checkpoints/sign", "/v1/weights/set", "/v1/gamma/link/sign"):
            assert client.post(path, json={}).status_code == 404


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
        down = client.post("/v1/payout/sign",
                           json=request(transfers=((MINER_B, 10 * ALPHA),), nonce=1).model_dump())
        assert (down.status_code, down.json()["detail"]) == (503, "payout_signing_failed")
        status = client.get("/v1/payout/sign/status").json()
        one = client.get("/v1/payout/sign/status", params={"limit": 1}).json()
        assert client.get("/v1/payout/sign/status", params={"limit": 101}).status_code == 422
    assert status["config"]["payer"] == PAYER and status["config"]["max_per_day"] == "100.000000000"
    assert [(row["state"], row["total"]) for row in status["recent"]] == [
        ("unsigned", "10.000000000"), ("signed", "10.000000000")]
    # Each announcement is shown with what its hash stands for, and the client's names for it.
    shown = status["recent"][1]
    assert shown["transfers"] == [{"coldkey": MINER_A, "amount_rao": 10 * ALPHA}]
    assert (shown["batch_id"], shown["plan_digest"], shown["call_hash"], shown["total_rao"]) == (
        BATCH, PLAN, request().call_hash, 10 * ALPHA)
    assert (shown["block_number"], shown["expires_block"]) == (HEAD, HEAD + 64)
    assert [row["state"] for row in one["recent"]] == ["unsigned"]


# --- end to end: the ledger's remote signer against the service's own composition ---------------


RATE_LIMITED = "Historical work rate limit exceeded"
# The fewest zero bytes the runtime decodes as an empty ``(Vec<_>, Balance)``: no proxy, no announcement (a compact
# length of zero, then a u64 deposit of zero; read with the runtime of Finney's finalized head, 2026-12-05).
EMPTY_BYTES = 9
# The node answers its finalized head with that block's hash.
_HASH_OF_BLOCK = object()


class _Item:
    """A storage item as the runtime's metadata describes it: its value's type, its modifier, its default."""

    def __init__(self, function, modifier="Default"):
        self.function = function
        self.value = {"modifier": modifier}
        self.value_object = {"default": SimpleNamespace(value_object=b"default:" + function.encode())}

    def get_value_type_string(self):
        return f"Value<{self.function}>"


class Substrate:
    """A chain that composes calls and builds extrinsics the same way for whoever asks.

    Its storage is read with ``state_getStorage`` and decoded by the runtime's types. ``errors``: the
    items whose read the node answers with an error (the error itself), ``unset``: the ones it answers
    are not set, ``answer``: what it answers instead of a value, for the items named there.
    """

    def __init__(self, proxies=None) -> None:
        self.substrate = self
        self.block = HEAD
        self.proxies = proxies if proxies is not None else [
            {"delegate": PAYER, "proxy_type": {"Transfer": None}, "delay": DAY_BLOCKS}]
        self.announcements: list = []
        self.errors: dict = {}
        self.unset: set = set()
        self.answer: dict = {}
        self.items = {("Proxy", "Proxies"), ("Proxy", "Announcements")}
        self.optional: set = set()
        self.answered: list = []
        self.read: list = []
        # The block hash each read was made at.
        self.read_at: list = []
        # What the node answers for its finalized head, when it is not the head's hash.
        self.finalized = _HASH_OF_BLOCK

    def head_hash(self) -> str:
        return f"0x{self.block:064x}"

    async def get_chain_finalised_head(self):
        return self.head_hash() if self.finalized is _HASH_OF_BLOCK else self.finalized

    async def get_block_number(self, head):
        # Given no hash, a node answers for its best block.
        return self.block + 2 if head is None else self.block

    async def get_block_hash(self, block):
        return f"0xhash{block}"

    async def query(self, module, name, params, block_hash=None):
        raise AssertionError("query decodes a node's error as the item's default: the signer reads "
                             "storage with state_getStorage")

    async def init_runtime(self, block_hash=None):
        items, optional = self.items, self.optional

        def pallet(module):
            def function(name):
                if (module, name) not in items:
                    return None
                return _Item(name, "Optional" if name in optional else "Default")
            return SimpleNamespace(get_storage_function=function)

        return SimpleNamespace(block_hash=block_hash, metadata=SimpleNamespace(get_metadata_pallet=pallet))

    async def create_storage_key(self, module, function, params, block_hash=None):
        key = json.dumps([module, function, params])
        return SimpleNamespace(to_hex=lambda: key)

    async def rpc_request(self, method, params):
        assert method == "state_getStorage", method
        (module, name, args), block_hash = json.loads(params[0]), params[1]
        assert block_hash in (self.head_hash(), None), block_hash
        assert (module, name, args) in (("Proxy", "Proxies", [COLLECTOR]), ("Proxy", "Announcements", [PAYER]))
        self.read.append(name)
        self.read_at.append(block_hash)
        if name in self.errors:
            raise self.errors[name]
        if name in self.answer:
            return self.answer[name]
        if name in self.unset:
            return {"jsonrpc": "2.0", "id": 1, "result": None}
        value = (self.proxies, 93_000_000) if name == "Proxies" else (self.announcements, 104_000_000)
        self.answered.append(value)
        return {"jsonrpc": "2.0", "id": 1, "result": "0x" + (len(self.answered) - 1).to_bytes(4, "big").hex()}

    async def decode_scale(self, type_string, data, runtime=None):
        assert runtime is not None and type_string.startswith("Value<")
        if data.startswith(b"default:"):
            assert type_string == f"Value<{data[8:].decode()}>"
            return ([], 0)
        if data == bytes(EMPTY_BYTES):
            # What the runtime decodes from nine zero bytes: an empty list and a zero deposit.
            return ([], 0)
        if len(data) != 4 or int.from_bytes(data, "big") >= len(self.answered):
            raise ValueError(f"{data!r} does not decode as {type_string}")
        return SimpleNamespace(value=self.answered[int.from_bytes(data, "big")])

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


class CountedKey:
    """The payer's key, counting the signatures it gives."""

    def __init__(self, keypair) -> None:
        self.keypair, self.signed = keypair, 0

    def __getattr__(self, name):
        return getattr(self.keypair, name)

    def sign(self, data):
        self.signed += 1
        return self.keypair.sign(data)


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

    async def sign(self, *, netuid, action, call_hash, transfers, nonce, era_block, era_period,
                   batch_id=None, plan_digest=None):
        req = request(action, transfers, call_hash=call_hash, nonce=nonce, era_block=era_block,
                      era_period=era_period, netuid=netuid, batch_id=batch_id, plan_digest=plan_digest)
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
        # ... and that the pass has named: the service keeps the journal's own name for it.
        with pytest.raises(po.PayoutError, match="no batch of this pass"):
            asyncio.run(remote.sign_announcement(call_hash, **era))
        remote.label_batch(call_hash.upper().replace("0X", "0x"), batch_id=BATCH, plan_digest=PLAN)
        announced = asyncio.run(remote.sign_announcement(call_hash, **era))
        assert (journal.payout_signed(call_hash).batch_id, journal.payout_signed(call_hash).plan_digest) == (
            BATCH, PLAN)
        # Asked again while the chain does not list it, it is the same extrinsic, to be sent. Once the
        # chain lists it the service says so, and the signer marks it: the pass does not send it again.
        again = asyncio.run(remote.sign_announcement(call_hash, **era))
        assert (again.extrinsic_hash, again.on_chain, announced.on_chain) == (
            announced.extrinsic_hash, False, False)
        substrate.announcements = [{"real": COLLECTOR, "call_hash": call_hash, "height": HEAD + 1}]
        standing = asyncio.run(remote.sign_announcement(call_hash, **era))
        assert (standing.extrinsic_hash, standing.on_chain) == (announced.extrinsic_hash, True)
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
        assert remote.client.asked == ["announce", "announce", "announce", "execute", "withdraw", "execute"]


def test_an_announcement_composed_ahead_is_asked_of_the_service_before_anything_more_is_asked_of_the_node(journal):
    events = []

    class Node(Substrate):
        """The node the pass asks. The service asks its own."""

        async def compose_call(self, module, function, params):
            events.append(("node", function))
            return await super().compose_call(module, function, params)

        async def create_signed_extrinsic(self, **kwargs):
            events.append(("node", "create_signed_extrinsic"))
            return await super().create_signed_extrinsic(**kwargs)

    class Client(RouteClient):
        async def sign(self, **kwargs):
            events.append(("service", kwargs["action"]))
            return await super().sign(**kwargs)

    payer = PayoutSigner(config=config(), backend=ChainBackend(Substrate()), journal=journal)
    transfers = [po.Transfer(coldkey=MINER_A, amount_rao=10 * ALPHA, obligation_ids=("a",))]
    era = {"nonce": 7, "era_block": HEAD, "era_period": 64}
    with TestClient(app(journal, payer)) as http:
        remote = RemotePayerSigner(Node(), Client(http), payer=PAYER, netuid=81, collector_coldkey=COLLECTOR,
                                   collector_hotkey=COLLECTOR_HOT)
        _, call_hash = asyncio.run(remote.inner_call(transfers))
        del events[:]
        # Naming the batch and composing its announcement ask nothing of the service: it keeps nothing of a
        # batch whose signature is never asked for.
        remote.label_batch(call_hash, batch_id=BATCH, plan_digest=PLAN)
        assert asyncio.run(remote.prepare_announcement(call_hash)) is None
        assert events == [("node", "announce")] and journal.payout_signed(call_hash) is None
        # The signature is then asked for at once: the request is the first thing that leaves.
        del events[:]
        announced = asyncio.run(remote.sign_announcement(call_hash, **era))
        assert events == [("service", "announce"), ("node", "create_signed_extrinsic")]
        assert json.loads(announced.payload.call.text) == ["Proxy", "announce",
                                                           {"real": COLLECTOR, "call_hash": call_hash}]
        assert journal.payout_signed(call_hash).batch_id == BATCH
        # Not composed ahead, the node is asked first: the call composed ahead was spent.
        del events[:]
        again = asyncio.run(remote.sign_announcement(call_hash, **era))
        assert events == [("node", "announce"), ("service", "announce"), ("node", "create_signed_extrinsic")]
        assert again.extrinsic_hash == announced.extrinsic_hash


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
        remote.label_batch(call_hash, batch_id=BATCH, plan_digest=PLAN)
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
    assert view.announcements == ()
    # The payer's announcements, in the shapes a node decodes an account and a hash to.
    raw = bytes(range(32))
    substrate.announcements = [
        {"real": COLLECTOR, "call_hash": "0x" + raw.hex().upper(), "height": HEAD - 5},
        {"real": (tuple(bt.Keypair(ss58_address=MINER_B).public_key),), "call_hash": (tuple(raw),),
         "height": HEAD - 4},
    ]
    assert asyncio.run(session.view()).announcements == (
        {"real": COLLECTOR, "call_hash": "0x" + raw.hex(), "height": HEAD - 5},
        {"real": MINER_B, "call_hash": "0x" + raw.hex(), "height": HEAD - 4})
    for unreadable in ([{"real": COLLECTOR, "call_hash": "0x12"}], ["not a mapping"], None):
        substrate.announcements = unreadable
        with pytest.raises(RuntimeError, match="unreadable"):
            asyncio.run(session.view())


def _node_errors():
    from async_substrate_interface.errors import StateDiscardedError, SubstrateRequestException

    return [SubstrateRequestException(RATE_LIMITED), StateDiscardedError("0x" + "ee" * 32)]


@pytest.mark.parametrize("error", _node_errors(), ids=["rate-limited", "state-discarded"])
def test_a_payout_is_refused_while_the_node_answers_the_payers_announcements_with_an_error(journal, error):
    """``Proxy.Proxies`` reads, ``Proxy.Announcements`` is answered with an error: the service refuses and
    signs nothing. Taken for no announcement, the error would let it announce while the chain lists an
    announcement this journal does not know, and execute a call the chain lists twice."""
    substrate, key = Substrate(), CountedKey(PAYER_KEY)
    payer = PayoutSigner(config=config(), backend=ChainBackend(substrate, keypair=key), journal=journal)
    transfers = [po.Transfer(coldkey=MINER_A, amount_rao=10 * ALPHA, obligation_ids=("a",))]
    era = {"nonce": 7, "era_block": HEAD, "era_period": 64}
    failed = r"refused to (announce|execute) this batch: payout_signing_failed \(HTTP 503\). Nothing was signed"
    with TestClient(app(journal, payer)) as http:
        remote = RemotePayerSigner(substrate, RouteClient(http), payer=PAYER, netuid=81,
                                   collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT)
        _, call_hash = asyncio.run(remote.inner_call(transfers))
        remote.label_batch(call_hash, batch_id=BATCH, plan_digest=PLAN)
        # The chain lists an announcement of the payer this journal does not know: no announcement is signed.
        substrate.announcements = [{"real": MINER_B, "call_hash": "0x" + "11" * 32, "height": HEAD - 3}]
        with pytest.raises(po.PayoutError, match="unknown_announcement_on_chain"):
            asyncio.run(remote.sign_announcement(call_hash, **era))
        # The node answers its read with an error: that is not read as no announcement.
        substrate.errors["Announcements"] = error
        del substrate.read[:]
        with pytest.raises(po.PayoutError, match=failed):
            asyncio.run(remote.sign_announcement(call_hash, **era))
        assert substrate.read == ["Proxies", "Announcements"]
        assert key.signed == 0 and journal.payout_signed(call_hash) is None
        # Read once more, the same request is answered from what the node answers.
        substrate.errors.clear()
        substrate.announcements = []
        announced = asyncio.run(remote.sign_announcement(call_hash, **era))
        assert key.signed == 1 and journal.payout_signed(call_hash).batch_id == BATCH

        # The chain lists the call twice: an execution would leave a copy short of its delay executable.
        substrate.block += DAY_BLOCKS
        later = {"nonce": 8, "era_block": substrate.block, "era_period": 64}
        copy = {"real": COLLECTOR, "call_hash": call_hash}
        substrate.announcements = [{**copy, "height": HEAD + 1}, {**copy, "height": HEAD + 2}]
        with pytest.raises(po.PayoutError, match="announced_more_than_once"):
            asyncio.run(remote.sign_announced(transfers, **later))
        substrate.errors["Announcements"] = error
        del substrate.read[:]
        with pytest.raises(po.PayoutError, match=failed):
            asyncio.run(remote.sign_announced(transfers, **later))
        assert substrate.read == ["Proxies", "Announcements"] and key.signed == 1
        # The proxy is read with an error as well: refused as the node's failure, not as a proxy missing.
        substrate.errors = {"Proxies": error}
        del substrate.read[:]
        with pytest.raises(po.PayoutError, match=failed):
            asyncio.run(remote.sign_announced(transfers, **later))
        assert substrate.read == ["Proxies"] and key.signed == 1
        # Read without an error and once, the call is executed.
        substrate.errors.clear()
        substrate.announcements = [{**copy, "height": HEAD + 1}]
        executed = asyncio.run(remote.sign_announced(transfers, **later))
        assert key.signed == 2 and executed.extrinsic_hash != announced.extrinsic_hash


@pytest.mark.parametrize("value", [[0] * EMPTY_BYTES, [], EMPTY_BYTES, "0" * (2 * EMPTY_BYTES + 2), "0x000", "0xzz"],
                         ids=["list", "empty-list", "number", "no-prefix", "odd-length", "not-hex"])
def test_a_payout_is_refused_while_the_node_answers_a_value_that_is_not_hex(journal, value):
    """``result`` must be an explicit null or prefixed hex of whole bytes. Turned into bytes, a list ``[0]``, the
    number 9 or twenty zeros without their prefix (the first two dropped) read as nine zero bytes, which the
    runtime decodes as no announcement: the service signed an announcement beside one this journal does not
    know."""
    substrate, key = Substrate(), CountedKey(PAYER_KEY)
    payer = PayoutSigner(config=config(), backend=ChainBackend(substrate, keypair=key), journal=journal)
    transfers = [po.Transfer(coldkey=MINER_A, amount_rao=10 * ALPHA, obligation_ids=("a",))]
    era = {"nonce": 7, "era_block": HEAD, "era_period": 64}
    failed = r"refused to (announce|execute) this batch: payout_signing_failed \(HTTP 503\). Nothing was signed"
    with TestClient(app(journal, payer)) as http:
        remote = RemotePayerSigner(substrate, RouteClient(http), payer=PAYER, netuid=81,
                                   collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT)
        _, call_hash = asyncio.run(remote.inner_call(transfers))
        remote.label_batch(call_hash, batch_id=BATCH, plan_digest=PLAN)
        substrate.announcements = [{"real": MINER_B, "call_hash": "0x" + "11" * 32, "height": HEAD - 3}]
        substrate.answer = {"Announcements": {"jsonrpc": "2.0", "id": 1, "result": value}}
        with pytest.raises(po.PayoutError, match=failed):
            asyncio.run(remote.sign_announcement(call_hash, **era))
        assert key.signed == 0 and journal.payout_signed(call_hash) is None
        # Answered as a value, the same request is judged on it: refused while the chain lists one this journal
        # does not know, signed once it does not.
        substrate.answer = {}
        with pytest.raises(po.PayoutError, match="unknown_announcement_on_chain"):
            asyncio.run(remote.sign_announcement(call_hash, **era))
        substrate.announcements = []
        asyncio.run(remote.sign_announcement(call_hash, **era))
        assert key.signed == 1 and journal.payout_signed(call_hash).batch_id == BATCH
        # An execution while the chain lists the call twice, read as a value that is not hex: not signed.
        substrate.block += DAY_BLOCKS
        copy = {"real": COLLECTOR, "call_hash": call_hash}
        substrate.announcements = [{**copy, "height": HEAD + 1}, {**copy, "height": HEAD + 2}]
        substrate.answer = {"Announcements": {"jsonrpc": "2.0", "id": 1, "result": value}}
        later = {"nonce": 8, "era_block": substrate.block, "era_period": 64}
        with pytest.raises(po.PayoutError, match=failed):
            asyncio.run(remote.sign_announced(transfers, **later))
        assert key.signed == 1


@pytest.mark.parametrize("head", [None, "", "0x", "0x12", "0x" + "zz" * 32, "22" * 32, "0x" + "22" * 33, 5,
                                  b"\x22" * 32], ids=lambda head: repr(head)[:12])
def test_the_view_reads_nothing_without_a_finalized_hash(head):
    """Given no hash, a node reads the block number, the runtime and the storage at its best block, which may
    not be finalized. Anything but a block hash for the finalized head is refused before any read."""
    substrate = Substrate()
    session = _ChainSession(substrate, PAYER_KEY, config())
    substrate.finalized = head
    with pytest.raises(RuntimeError, match=rf"^the node gave no finalized head: it answered {re.escape(repr(head))}$"):
        asyncio.run(session.view())
    assert substrate.read == []
    substrate.finalized = _HASH_OF_BLOCK
    assert asyncio.run(session.view()).block_number == HEAD
    assert substrate.read == ["Proxies", "Announcements"]
    assert substrate.read_at == [substrate.head_hash()] * 2


def test_the_view_reads_an_unset_item_as_its_default_and_refuses_what_the_node_did_not_answer():
    substrate = Substrate()
    session = _ChainSession(substrate, PAYER_KEY, config())
    # Not set at the head, an item is the runtime's default: no announcement, no proxy (refused by the caller).
    substrate.unset = {"Announcements"}
    assert asyncio.run(session.view()).announcements == ()
    substrate.unset = {"Proxies", "Announcements"}
    assert asyncio.run(session.view()).proxies == ()
    # An item with no default reads as nothing, which is not a value the view takes.
    substrate.optional = {"Proxies"}
    with pytest.raises(RuntimeError, match="the collector's proxies are unreadable"):
        asyncio.run(session.view())
    substrate.unset, substrate.optional = set(), set()
    for name in ("Proxies", "Announcements"):
        for error in _node_errors():
            substrate.errors = {name: error}
            with pytest.raises(RuntimeError, match=rf"^Proxy\.{name} could not be read at the finalized head: "
                                                   r"the node answered an error \("):
                asyncio.run(session.view())
        substrate.errors = {}
        for odd in ({"jsonrpc": "2.0"}, {"error": {"message": "no"}, "result": None}, None, "0x00"):
            substrate.answer = {name: odd}
            with pytest.raises(RuntimeError, match=rf"^Proxy\.{name} could not be read at the finalized head: "
                                                   r"the node answered (?!an error)"):
                asyncio.run(session.view())
        # A value is an explicit null or hex with its prefix and whole bytes: nothing else is taken for one.
        for value in ([], [0, 0, 0, 0], 0, 5, True, {}, "", "00000000", "0x000", "0xzz", "0x 00", " 0x00", "0X00"):
            substrate.answer = {name: {"jsonrpc": "2.0", "result": value}}
            with pytest.raises(RuntimeError, match=rf"^Proxy\.{name} could not be read at the finalized head: the "
                                                   rf"node answered {re.escape(repr(value))} as its value, not null "
                                                   r"or hex$"):
                asyncio.run(session.view())
        # Hex the item's type does not decode.
        substrate.answer = {name: {"jsonrpc": "2.0", "result": "0xffffffff"}}
        with pytest.raises(RuntimeError, match=rf"^Proxy\.{name} at the finalized head does not decode as "
                                               rf"Value<{name}>$"):
            asyncio.run(session.view())
        substrate.answer = {}
        substrate.items = {("Proxy", "Proxies"), ("Proxy", "Announcements")} - {("Proxy", name)}
        with pytest.raises(RuntimeError, match=rf"^the runtime at the finalized head has no storage Proxy\.{name}$"):
            asyncio.run(session.view())
        substrate.items = {("Proxy", "Proxies"), ("Proxy", "Announcements")}
    assert asyncio.run(session.view()).proxies == (
        {"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY_BLOCKS},)


# --- the client and the command ---------------------------------------------------------------


def http_client(handler):
    """A payout client whose requests go to ``handler`` instead of the signer's mTLS port."""
    import httpx

    from reliquary.signer.payout_client import PayoutSignerClient

    client = object.__new__(PayoutSignerClient)
    client.base_url, client.expected_payer = "https://signer.internal:8445", PAYER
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
    ask = dict(netuid=81, action="announce", call_hash=wanted.call_hash, batch_id=BATCH, plan_digest=PLAN,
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


def _plain(output: str) -> str:
    """A command's output as plain words: a terminal that has colours (CI's) gets a refusal in a box, each
    option's name in colours of its own."""
    return " ".join(re.sub(r"[│╭╮╰╯─]", " ", re.sub(r"\x1b\[[0-9;]*m", "", output)).split())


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
    assert result.exit_code == 2 and "--signing-service" in _plain(result.output)


def test_the_signing_service_needs_its_client_certificate(monkeypatch, tmp_path):
    import typer

    from reliquary.ledger import cli

    names = ("RELIQUARY_PAYOUT_SIGNER_URL", "RELIQUARY_PAYOUT_SIGNER_CA", "RELIQUARY_PAYOUT_SIGNER_CERT",
             "RELIQUARY_PAYOUT_SIGNER_KEY")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    # The validator signer's client settings are not the payout service's: they are not read.
    for name in ("RELIQUARY_SIGNER_URL", "RELIQUARY_SIGNER_CA", "RELIQUARY_SIGNER_CERT", "RELIQUARY_SIGNER_KEY"):
        monkeypatch.setenv(name, "https://signer.internal:8444")
    build = lambda: cli._remote_signer(None, netuid=81, collector_coldkey=COLLECTOR,  # noqa: E731
                                       collector_hotkey=COLLECTOR_HOT, payer=PAYER)
    with pytest.raises(typer.BadParameter, match="RELIQUARY_PAYOUT_SIGNER_URL is required"):
        build()
    for name in names:
        monkeypatch.setenv(name, str(tmp_path / "missing.pem"))
    monkeypatch.setenv("RELIQUARY_PAYOUT_SIGNER_URL", "http://signer.internal:8445")
    with pytest.raises(typer.BadParameter, match="https://"):
        build()
    monkeypatch.setenv("RELIQUARY_PAYOUT_SIGNER_URL", "https://signer.internal:8445")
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
        "import reliquary.signer.payout_server, reliquary.signer.payout_keygen, reliquary.signer.payout_burn\n"
        "from reliquary.signer.payout_sign import _ChainSession, BittensorPayoutBackend\n"
        "from reliquary.signer.payout_burn import SubtensorBurnChain\n"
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
    assert any(path.endswith("signer/payout_burn.py") for path in loaded)
    assert "reliquary/payout_burn_account.py" in loaded
    for name in ("payout_sign.py", "payout_burn.py"):
        source = (root / "reliquary" / "signer" / name).read_text()
        assert not re.search(r"^\s*(from|import) reliquary\.(ledger|constants)", source.replace(
            "from reliquary.ledger import watch_proof\n", ""), re.M)
    # The validator's signer loads nothing of the payer: its process cannot sign a payout.
    for name in ("service.py", "server.py", "backend.py"):
        assert "payout" not in (root / "reliquary" / "signer" / name).read_text()


# --- the payer's key ----------------------------------------------------------------------------


def test_the_key_is_created_once_and_only_its_address_is_printed(tmp_path, monkeypatch, capsys):
    import stat

    from reliquary.signer import payout_keygen
    from reliquary.signer.payout_sign import BittensorPayoutBackend

    monkeypatch.setenv("BT_WALLET_PATH", str(tmp_path / "wallets"))
    monkeypatch.setenv("BT_WALLET_NAME", "payer")
    monkeypatch.setenv("RELIQUARY_PAYOUT_SIGNER_KEY_NAME", "payer-key")
    payout_keygen.main()
    printed = capsys.readouterr()
    address = printed.out.strip()
    # One line on the standard output, an address; a word on the other. No seed, no phrase.
    assert printed.out == address + "\n" and printed.err == "created\n"
    assert bt.Keypair(ss58_address=address).ss58_address == address
    key_file = tmp_path / "wallets" / "payer" / "hotkeys" / "payer-key"
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(key_file.parent.stat().st_mode) == 0o700
    assert sorted(path.name for path in (tmp_path / "wallets").rglob("*") if path.is_file()) == ["payer-key"]
    secrets = json.loads(key_file.read_text())
    for value in (secrets["privateKey"], secrets["secretSeed"]):
        assert value.removeprefix("0x") not in printed.out + printed.err
    # A key that exists is never replaced: the same address again.
    before = key_file.read_bytes()
    payout_keygen.main()
    again = capsys.readouterr()
    assert (again.out, again.err) == (address + "\n", "already there\n") and key_file.read_bytes() == before
    # It is the key the service loads, and an sr25519 one.
    live = config(payer=address, key_name="payer-key")
    backend = BittensorPayoutBackend(wallet_name="payer", wallet_path=str(tmp_path / "wallets"),
                                     network="test", config=live)
    assert backend.payer_address == address
    with pytest.raises(RuntimeError, match="not RELIQUARY_PAYOUT_SIGNER_PAYER"):
        BittensorPayoutBackend(wallet_name="payer", wallet_path=str(tmp_path / "wallets"), network="test",
                               config=config(key_name="payer-key"))


@pytest.mark.parametrize("missing", ["BT_WALLET_PATH", "BT_WALLET_NAME", "RELIQUARY_PAYOUT_SIGNER_KEY_NAME"])
def test_the_key_is_not_created_without_its_three_settings(tmp_path, monkeypatch, missing):
    from reliquary.signer import payout_keygen

    values = {"BT_WALLET_PATH": str(tmp_path / "wallets"), "BT_WALLET_NAME": "payer",
              "RELIQUARY_PAYOUT_SIGNER_KEY_NAME": "payer"}
    for name, value in values.items():
        monkeypatch.setenv(name, "" if name == missing else value)
    with pytest.raises(SystemExit, match=f"{missing} is required"):
        payout_keygen.main()
    monkeypatch.setenv(missing, values[missing])
    monkeypatch.setenv("RELIQUARY_PAYOUT_SIGNER_KEY_NAME", "../coldkey")
    with pytest.raises(SystemExit, match="the key's name must be"):
        payout_keygen.main()
    assert not (tmp_path / "wallets").exists()


# --- the transfer of the collector's surplus to the burn account ------------------------------


def test_a_transfer_to_the_pinned_burn_account_is_signed_alone_in_its_batch(journal, monkeypatch):
    from reliquary import payout_burn_account

    payer, chain = signer(journal)
    both = request(transfers=((MINER_A, ALPHA), (MINER_B, ALPHA)))
    monkeypatch.setattr(payout_burn_account, "PAYOUT_BURN_COLDKEY", MINER_B)
    assert refused(payer, both) == ("burn_transfer_not_alone", 403)
    assert chain.sessions == 0 and journal.payout_recent() == []
    asyncio.run(payer.sign(request(transfers=((MINER_B, ALPHA),))))
    # No account pinned: nothing is a burn transfer.
    monkeypatch.setattr(payout_burn_account, "PAYOUT_BURN_COLDKEY", None)
    asyncio.run(payer.sign(request(transfers=((MINER_A, ALPHA), (MINER_B, ALPHA)), nonce=1)))
    assert [action for action, _, _ in chain.signed] == ["announce", "announce"]


def test_the_status_says_what_the_ceilings_leave_for_one_more_announcement(journal):
    payer, chain = signer(journal, max_per_day_rao=100 * ALPHA, max_per_batch_rao=60 * ALPHA,
                          max_open_rao=120 * ALPHA)
    assert payer.status()["room"] is None
    first = request(transfers=((MINER_A, 50 * ALPHA),))
    asyncio.run(payer.sign(first))
    lands(chain, first)
    assert payer.status()["room"] == {
        "block_number": HEAD, "day_used_rao": 50 * ALPHA, "day_left_rao": 50 * ALPHA, "open_rao": 50 * ALPHA,
        "open_left_rao": 70 * ALPHA, "max_per_batch_rao": 60 * ALPHA, "left_rao": 50 * ALPHA}
    # A day later the day's room is back; what stands announced still counts against the open ceiling.
    chain.block = HEAD + DAY_BLOCKS + 1
    second = request(transfers=((MINER_B, 60 * ALPHA),), nonce=1, era_block=chain.block)
    asyncio.run(payer.sign(second))
    room = payer.status()["room"]
    assert (room["day_left_rao"], room["open_left_rao"], room["left_rao"]) == (40 * ALPHA, 10 * ALPHA, 10 * ALPHA)
    # What the status says is what the service then signs: one rao more is refused.
    third = (MINER_A, room["left_rao"] + 1)
    assert refused(payer, request(transfers=(third,), nonce=2, era_block=chain.block)) == ("open_ceiling_exceeded", 409)
    asyncio.run(payer.sign(request(transfers=((MINER_A, room["left_rao"]),), nonce=2, era_block=chain.block)))


class _StatusClient:
    def __init__(self, answer):
        self.answer = answer

    async def status(self, limit):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.mark.parametrize("answer, expected", [
    ({"room": None}, None),
    ({}, None),
    ({"room": {"left_rao": 0}}, 0),
    ({"room": {"left_rao": 7 * ALPHA, "day_left_rao": 9 * ALPHA}}, 7 * ALPHA),
    ({"room": {"left_rao": -1}}, po.PayoutError),
    ({"room": {"left_rao": True}}, po.PayoutError),
    ({"room": {"left_rao": "7"}}, po.PayoutError),
    ({"room": {}}, po.PayoutError),
    ({"room": 7}, po.PayoutError),
    (ConnectionError("no answer"), ConnectionError),
])
def test_the_pass_reads_the_services_room_from_its_status(answer, expected):
    remote = object.__new__(RemotePayerSigner)
    remote.client = _StatusClient(answer)
    if isinstance(expected, type) and issubclass(expected, Exception):
        with pytest.raises(expected):
            asyncio.run(remote.burn_room())
    else:
        assert asyncio.run(remote.burn_room()) == expected


def test_burn_execution_and_cached_signatures_require_the_watch(journal, monkeypatch):
    import time

    from reliquary import payout_burn_account
    from reliquary.ledger import watch_proof as wp

    monkeypatch.setattr(payout_burn_account, "PAYOUT_BURN_COLDKEY", MINER_B)
    payer, chain = signer(journal)
    transfers = ((MINER_B, ALPHA),)
    announced = request(transfers=transfers)
    asyncio.run(payer.sign(announced))
    chain.announcements = [{"real": COLLECTOR, "call_hash": announced.call_hash, "height": HEAD}]
    chain.block += DAY_BLOCKS
    status = "rejected"

    async def reading():
        now = time.time()
        return {"read_at": now, "monotonic_at": wp.boot_clock(), "github_at": now, "clock_skew_seconds": 0,
                "observation": {"at": now, "at_utc": wp._utc(now), "run_created_at": wp._utc(now),
                                "collector": COLLECTOR, "payer": PAYER, "run_id": 3, "block": chain.block,
                                "burn": {"hash": announced.call_hash, "block": HEAD, "amount_rao": ALPHA,
                                         "verdict": status}}}

    monkeypatch.setattr(wp, "read", reading)
    execution = request("execute", transfers, nonce=1, era_block=chain.block)
    assert refused(payer, execution) == ("burn_watch_not_approved", 409)
    assert [kind for kind, _, _ in chain.signed] == ["announce"]
    status = "approved"
    execution = request("execute", transfers, nonce=1, era_block=chain.block - 1)
    assert asyncio.run(payer.sign(execution)).action == "execute"
    status = "rejected"
    assert refused(payer, execution) == ("burn_watch_not_approved", 409)
