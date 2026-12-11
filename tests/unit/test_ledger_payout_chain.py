"""The payer's chain adapter refuses what it cannot trust: a block number the
node has no hash for, a storage read the node answers with an error (which the
SDK's query decodes as the empty default), a value that decodes as that default
where it cannot be one, a block that cannot be fetched, a zero time; and an
extrinsic's outcome is read from its events, never assumed."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import hashlib
import json
import re
from types import SimpleNamespace

import pytest

from reliquary.ledger import payout as po
from reliquary.ledger import payout_chain as pc

COLLECTOR, COLLECTOR_HOT = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY", "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"
COLLECTOR_PUBLIC = "0xd43593c715fdd31c61141abd04a99fd6822c8558854ccde39a5684e7a56da27d"
PAYER = "5DAAnrj7VHTznn2AWBemMuyBwZWs6FNFjdyVXUeYum3PTXFy"


# What each storage item reads as when the node says it is not set, as the runtime defines it.
DEFAULTS = {"Account": {"nonce": 0, "consumers": 0, "providers": 0, "sufficients": 0, "data": {}},
            "Proxies": ([], 0), "Announcements": ([], 0), "SubnetOwner": pc.ZERO_ACCOUNT,
            "SubnetOwnerHotkey": pc.ZERO_ACCOUNT}
DISCARDED = "Client error: UnknownBlock: State already discarded for 0x" + "ee" * 32
# The fewest zero bytes the runtime decodes as an empty ``(Vec<_>, Balance)``: no proxy, no announcement (a compact
# length of zero, then a u64 deposit of zero; read with the runtime of Finney's finalized head, 2026-12-05).
EMPTY_BYTES = 9


class _Undecodable(Exception):
    """What the runtime's decoder raises for bytes it cannot decode: not a ``ValueError``."""


class _Item:
    """A storage item as the runtime's metadata describes it: its value's type, its modifier, its default."""

    def __init__(self, function, modifier="Default"):
        self.function = function
        self.value = {"modifier": modifier}
        self.value_object = {"default": SimpleNamespace(value_object=b"default:" + function.encode())}

    def get_value_type_string(self):
        return f"Value<{self.function}>"


class _Types:
    """The runtime's types, for what the read of a block asks them: each extrinsic, which the block holds decoded."""

    type_registry = {"types": {}}

    def __init__(self, node):
        self.node = node

    def create_scale_object(self, name, data, metadata=None):
        assert name == "Extrinsic"
        extrinsic = self.node.extrinsics[data.data[0]]
        extrinsic.decode = lambda check_remaining: None
        return extrinsic


class _Substrate:
    """A node read as the SDK reads it. Its storage is read with ``state_getStorage`` and decoded by the
    runtime's types; ``errors``: the items whose read the node answers with an error, ``unset``: the ones it
    says are not set. The SDK's ``query``, which decodes an error as the item's default, is never used, and
    neither is its ``get_block`` (``chain.read_block``)."""

    def __init__(self, *, hashes=None, account=None, owner=COLLECTOR, owner_hotkey=None, blocks=None, events=(),
                 proxies=([], 0), announcements=([], 0), errors=(), unset=(), items=None, optional=()):
        self.hashes, self.proxies, self.asked = ({} if hashes is None else hashes), proxies, []
        self.announcements = announcements
        self.account = {"nonce": 7, "consumers": 0, "providers": 1, "sufficients": 0, "data": {}} \
            if account is None else account
        self.owner, self.owner_hotkey, self.blocks, self.events = owner, owner_hotkey, blocks or {}, events
        self.errors, self.unset, self.items = set(errors), set(unset), items
        # The items the runtime keeps as optional: with no default of their own.
        self.optional = set(optional)
        self.queries, self.answered = [], []
        # What the node answers for its finalized head.
        self.head = "0x" + "ab" * 32

    async def get_block_hash(self, number):
        held = self.blocks.get(number, {}).get("header", {}).get("hash", f"0x{number:064x}")
        return self.hashes.get(number, held)

    async def get_chain_finalised_head(self):
        return self.head

    async def get_block_number(self, block_hash):
        # Given no hash, a node answers for its best block.
        return 102 if block_hash is None else 100

    async def query(self, module, storage, params, block_hash=None):
        raise AssertionError(f"{module}.{storage} was read with the SDK's query, which decodes an error as a default")

    def _value(self, storage):
        if storage == "Proxies":
            return self.proxies
        if storage == "Announcements":
            return self.announcements
        if storage == "Account":
            return self.account
        if storage == "SubnetOwner":
            return self.owner
        if storage == "SubnetOwnerHotkey":
            return self.owner_hotkey or pc.ZERO_ACCOUNT
        raise AssertionError(storage)

    async def init_runtime(self, block_hash=None):
        items, optional = self.items, self.optional

        def pallet(module):
            def function(name):
                modifier = "Optional" if name in optional else "Default"
                return _Item(name, modifier) if items is None or name in items else None
            return SimpleNamespace(get_storage_function=function)

        return SimpleNamespace(block_hash=block_hash, metadata=SimpleNamespace(get_metadata_pallet=pallet),
                               runtime_config=_Types(self))

    async def create_storage_key(self, module, function, params, block_hash=None):
        key = json.dumps([module, function, params])
        return SimpleNamespace(to_hex=lambda: key)

    async def rpc_request(self, method, params):
        if method == "chain_getBlock":
            block = {await self.get_block_hash(n): held for n, held in self.blocks.items()}.get(params[0])
            if block is None:
                return {"result": None}
            self.extrinsics = block["extrinsics"]
            return {"result": {"block": {**block, "extrinsics": [f"0x{i:02x}" for i in range(len(self.extrinsics))]}}}
        assert method == "state_getStorage", method
        (module, storage, args), block_hash = json.loads(params[0]), params[1]
        self.queries.append((module, storage, block_hash))
        self.asked.append((storage, list(args)))
        if storage in self.errors:
            from async_substrate_interface.errors import SubstrateRequestException

            raise SubstrateRequestException(DISCARDED)
        if storage in self.unset:
            return {"jsonrpc": "2.0", "result": None}
        self.answered.append(self._value(storage))
        return {"jsonrpc": "2.0", "result": "0x" + (len(self.answered) - 1).to_bytes(4, "big").hex()}

    async def decode_scale(self, type_string, data, runtime=None):
        assert runtime is not None and type_string.startswith("Value<")
        if data.startswith(b"default:"):
            assert type_string == f"Value<{data[8:].decode()}>"
            return SimpleNamespace(value=DEFAULTS[data[8:].decode()])
        if type_string in ("Value<Proxies>", "Value<Announcements>") and data == bytes(EMPTY_BYTES):
            return SimpleNamespace(value=([], 0))
        if len(data) != 4 or int.from_bytes(data, "big") >= len(self.answered):
            raise _Undecodable(f"{data!r} does not decode as {type_string}")
        return SimpleNamespace(value=self.answered[int.from_bytes(data, "big")])


class _Subtensor:
    def __init__(self, substrate, *, moment=1_795_000_000.0):
        self.substrate, self.moment, self.calls = substrate, moment, []

    async def get_stake(self, coldkey, hotkey, netuid, block_hash=None):
        self.stake_of = coldkey
        self.calls.append(("get_stake", block_hash))
        return SimpleNamespace(rao=5)

    async def get_hotkey_owner(self, hotkey, block_hash=None):
        self.calls.append(("get_hotkey_owner", block_hash))
        return COLLECTOR

    async def get_timestamp(self, block_hash=None):
        return dt.datetime.fromtimestamp(self.moment, tz=dt.timezone.utc)


def _chain(substrate, **kwargs):
    return pc.SubtensorPayoutChain(_Subtensor(substrate, **kwargs), netuid=81, collector_coldkey=COLLECTOR,
                                   collector_hotkey=COLLECTOR_HOT)


def test_every_read_is_made_at_the_blocks_hash():
    substrate = _Substrate()
    chain = _chain(substrate)
    assert asyncio.run(chain.payer_nonce(42)) == 7
    assert asyncio.run(chain.collector_stake_rao(42)) == 5 and asyncio.run(chain.hotkey_owner(COLLECTOR_HOT, 42))
    assert substrate.queries == [("System", "Account", f"0x{42:064x}")]
    assert chain.subtensor.calls == [("get_stake", f"0x{42:064x}"), ("get_hotkey_owner", f"0x{42:064x}")]


def test_a_block_the_node_has_no_hash_for_is_refused_not_read_at_its_best_state():
    chain = _chain(_Substrate(hashes={42: None}))
    for read in (chain.payer_nonce(42), chain.collector_stake_rao(42), chain.hotkey_owner(COLLECTOR_HOT, 42),
                 chain.subnet_owner(42)):
        with pytest.raises(po.ChainReadError):
            asyncio.run(read)


@pytest.mark.parametrize("account", [
    {"nonce": 0, "consumers": 0, "providers": 0, "sufficients": 0, "data": {}},   # the empty default
    {"providers": 1},
    "not an account",
])
def test_an_account_read_that_decodes_as_the_empty_default_is_refused(account):
    with pytest.raises(po.ChainReadError):
        asyncio.run(_chain(_Substrate(account=account)).payer_nonce(1))


def test_the_subnet_owner_must_read_set_and_its_hotkey_may_be_unset():
    assert asyncio.run(_chain(_Substrate(owner=COLLECTOR)).subnet_owner(1)) == (COLLECTOR, None)
    assert asyncio.run(_chain(_Substrate(owner=COLLECTOR, owner_hotkey=COLLECTOR_HOT)).subnet_owner(1)) == (
        COLLECTOR, COLLECTOR_HOT)
    with pytest.raises(po.ChainReadError):
        asyncio.run(_chain(_Substrate(owner=pc.ZERO_ACCOUNT)).subnet_owner(1))


def test_a_zero_block_time_is_refused():
    with pytest.raises(po.ChainReadError):
        asyncio.run(_chain(_Substrate(), moment=0.0)._time(5))


def test_an_extrinsic_is_never_declared_absent_from_a_block_not_fetched():
    chain = _chain(_Substrate(blocks={10: {"extrinsics": [], "header": {"hash": "0x10"}}}))
    assert asyncio.run(chain.find_extrinsic("0xab", 10, 10)) is None
    with pytest.raises(po.ChainReadError):
        asyncio.run(chain.find_extrinsic("0xab", 10, 11))


@pytest.mark.parametrize("events, success", [
    ([{"event": {"module_id": "System", "event_id": "ExtrinsicSuccess", "attributes": {}}}], True),
    ([{"event": {"module_id": "System", "event_id": "ExtrinsicFailed", "attributes": {}}}], False),
    ([], None),                                       # what an events read that errored decodes to
])
def test_an_extrinsics_outcome_is_read_from_its_events(monkeypatch, events, success):
    import async_substrate_interface.async_substrate as asi

    class Receipt:
        def __init__(self, substrate, **kwargs):
            pass

        @property
        async def triggered_events(self):
            return events

        @property
        async def total_fee_amount(self):
            return 9

        @property
        async def error_message(self):
            return {"name": "AmountTooLow"}

    monkeypatch.setattr(asi, "AsyncExtrinsicReceipt", Receipt)
    block = {"extrinsics": [SimpleNamespace(extrinsic_hash=bytes.fromhex("ab"))], "header": {"hash": "0x10"}}
    found = asyncio.run(_chain(_Substrate(blocks={10: block})).find_extrinsic("0xAB", 10, 10))
    assert found.block_number == 10 and found.success is success
    assert found.fee_rao == (None if success is None else 9)
    assert (found.error is not None) is (success is False)


def test_find_nonce_names_what_the_collectors_key_signed():
    other = SimpleNamespace(value={"address": COLLECTOR_HOT, "nonce": 3}, extrinsic_hash=b"\x01")
    mine = SimpleNamespace(value={"address": COLLECTOR, "nonce": 3,
                                  "call": {"call_module": "SubtensorModule", "call_function": "add_stake"}},
                           extrinsic_hash=b"\x02")
    blocks = {10: {"extrinsics": [other], "header": {"hash": "0x10"}},
              11: {"extrinsics": [other, mine], "header": {"hash": "0x11"}}}
    found = asyncio.run(_chain(_Substrate(blocks=blocks)).find_nonce(3, 10, 11))
    assert found == {"block_number": 11, "block_hash": "0x11", "index": 1, "extrinsic_hash": "0x02",
                     "call": "SubtensorModule.add_stake"}
    assert asyncio.run(_chain(_Substrate(blocks=blocks)).find_nonce(4, 10, 11)) is None


def test_the_signer_composes_one_batch_all_of_transfer_stake_at_the_nonce_and_era_given():
    composed = []

    class Subtensor:
        def __init__(self):
            self.substrate = self

        async def compose_call(self, module, function, params):
            composed.append((module, function, params))
            return (module, function)

        async def create_signed_extrinsic(self, *, call, keypair, era, nonce):
            composed.append(("signed", call, era, nonce))
            return SimpleNamespace(extrinsic_hash=bytes.fromhex("cd"))

    wallet = SimpleNamespace(coldkeypub=SimpleNamespace(ss58_address=COLLECTOR), coldkey="key")
    signer = pc.WalletSigner(Subtensor(), wallet, netuid=81, collector_hotkey=COLLECTOR_HOT)
    transfers = [po.Transfer(coldkey="5A", amount_rao=10, obligation_ids=("x",)),
                 po.Transfer(coldkey="5B", amount_rao=20, obligation_ids=("y",))]
    signed = asyncio.run(signer.sign(transfers, nonce=4, era_block=1000, era_period=64))
    assert signed.extrinsic_hash == "0xcd" and (signed.nonce, signed.era_block, signed.era_period) == (4, 1000, 64)
    assert composed[:2] == [
        ("SubtensorModule", "transfer_stake", {"destination_coldkey": "5A", "hotkey": COLLECTOR_HOT,
                                               "origin_netuid": 81, "destination_netuid": 81, "alpha_amount": 10}),
        ("SubtensorModule", "transfer_stake", {"destination_coldkey": "5B", "hotkey": COLLECTOR_HOT,
                                               "origin_netuid": 81, "destination_netuid": 81, "alpha_amount": 20})]
    assert composed[2][:2] == ("Utility", "batch_all") and len(composed[2][2]["calls"]) == 2
    assert composed[3] == ("signed", ("Utility", "batch_all"), {"period": 64, "current": 1000}, 4)


def test_the_alpha_price_is_the_chains_and_a_zero_price_is_refused():
    class Subtensor(_Subtensor):
        def __init__(self, substrate, rao):
            super().__init__(substrate)
            self.rao = rao

        async def get_subnet_price(self, netuid, block_hash=None):
            self.calls.append(("get_subnet_price", netuid, block_hash))
            return SimpleNamespace(rao=self.rao)

    chain = pc.SubtensorPayoutChain(Subtensor(_Substrate(), 5_000_000), netuid=81, collector_coldkey=COLLECTOR,
                                    collector_hotkey=COLLECTOR_HOT)
    assert asyncio.run(chain.alpha_price_rao(42)) == 5_000_000
    assert chain.subtensor.calls == [("get_subnet_price", 81, f"0x{42:064x}")]
    zero = pc.SubtensorPayoutChain(Subtensor(_Substrate(), 0), netuid=81, collector_coldkey=COLLECTOR,
                                   collector_hotkey=COLLECTOR_HOT)
    with pytest.raises(po.ChainReadError):
        asyncio.run(zero.alpha_price_rao(42))


def test_the_per_extrinsic_weight_limit_is_read_from_the_runtime():
    class Substrate(_Substrate):
        def __init__(self, value):
            super().__init__()
            self.value = value

        async def get_constant(self, module, name, block_hash=None):
            assert (module, name) == ("System", "BlockWeights")
            return SimpleNamespace(value=self.value)

    weights = {"per_class": {"normal": {"max_extrinsic": {"ref_time": 2_599_892_000_000, "proof_size": 5_000}}}}
    assert asyncio.run(_chain(Substrate(weights)).max_extrinsic_weight()) == (2_599_892_000_000, 5_000)
    assert asyncio.run(_chain(Substrate({"per_class": {}})).max_extrinsic_weight()) is None


@pytest.mark.parametrize("message, refused", [
    ("Invalid Transaction", True),
    ("Unknown Transaction Validity", True),
    ("Priority is too low: (10 vs 20)", True),
    ("Immediately Dropped", True),
    ("Transaction Already Imported", False),      # in the pool: its fate is the chain's to tell
    ("Transaction is temporarily banned", False),
    # A rate limit on a submission is the submission's fate, judged as any other: not a read to ask again.
    ("Historical work rate limit exceeded", False),
])
@pytest.mark.parametrize("reason", [{}, {"data": None}, {"data": ""}, {"data": "Transaction has a bad signature"},
                                    {"data": "Invalid Transaction"}])
def test_a_submission_the_pool_refuses_raises_pool_rejected_with_the_nodes_reason(message, refused, reason):
    from async_substrate_interface.errors import SubstrateRequestException

    raised, requests = _submit({"error": {"code": 1010, "message": message, **reason}})
    # The message alone says whether the pool refused it; the reason is said after it.
    assert type(raised) is (po.PoolRejected if refused else SubstrateRequestException)
    assert str(raised) == message + (f": {reason['data']}" if reason.get("data") else "")
    assert requests == [SUBMISSION]


# What the node is sent: the extrinsic's bytes, once.
SUBMISSION = ("author_submitExtrinsic", ["0xc0de"])


async def submit_to_a_node(answer, requests):
    """A submission through the SDK's own client to a node on a local socket, which adds each request it receives to
    ``requests`` and gives it ``answer`` (None: it never answers)."""
    from async_substrate_interface.async_substrate import AsyncSubstrateInterface
    from websockets.asyncio.server import serve

    async def node(socket):
        async for frame in socket:
            request = json.loads(frame)
            requests.append((request["method"], request["params"]))
            if answer is not None:
                await socket.send(json.dumps({"jsonrpc": "2.0", "id": request["id"], **answer}))

    async with serve(node, "127.0.0.1", 0) as server:
        substrate = AsyncSubstrateInterface(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}", _mock=False)
        try:
            await _chain(substrate).submit(po.SignedBatch(extrinsic_hash="0xab", nonce=0, era_block=1, era_period=64,
                                                          payload=SimpleNamespace(data="0xc0de")))
        finally:
            await substrate.close()


def _submit(answer):
    """(What ``submit`` raised on ``answer``, or None; the requests the node received.)"""
    requests = []
    try:
        asyncio.run(submit_to_a_node(answer, requests))
    except Exception as exc:  # noqa: BLE001 - what the caller judges
        return exc, requests
    return None, requests


@pytest.mark.parametrize("outcome", ["accepted", "bad_proof", "other_birth", "timeout_after_submit"])
def test_bad_proof_retries_only_the_same_validated_extrinsic(monkeypatch, outcome):
    import bittensor

    birth, final = "0x" + "a1" * 32, "0x" + "b2" * 32
    calls = []

    class Substrate:
        def __init__(self, name):
            self.name, self.ws = name, contextlib.nullcontext(SimpleNamespace(ws="the socket"))

        async def get_block_hash(self, block):
            assert block == 91
            return "0x" + "c3" * 32 if self.name == "finney" and outcome == "other_birth" else birth

        def make_payload(self, key, method, params):
            assert key == "submit"
            return method, params

        async def _make_rpc_request(self, requests):
            calls.extend((self.name, method, params) for method, params in requests)
            if self.name == "archive":
                return {"submit": [{"error": {"message": "Invalid Transaction",
                                             "data": "Transaction has a bad signature"}}]}
            if outcome == "timeout_after_submit":
                raise TimeoutError
            return {"submit": [{"result": "0x" + "d4" * 32}]}

        async def rpc_request(self, method, params):
            calls.append((self.name, method, params))
            if method == "chain_getFinalizedHead":
                return {"result": final}
            assert (method, params) == ("state_call", [
                "TaggedTransactionQueue_validate_transaction", "0x02c0de" + final[2:], final,
            ])
            return {"result": "0x010004" if outcome == "bad_proof" else "0x0001"}

    class Finney:
        def __init__(self, *, network):
            assert network == "finney"
            self.substrate = Substrate(network)

        async def initialize(self):
            return None

        async def close(self):
            return None

    monkeypatch.setattr(bittensor, "AsyncSubtensor", Finney)
    chain = pc.SubtensorPayoutChain(SimpleNamespace(substrate=Substrate("archive")), netuid=81,
                                   collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT, retry_bad_proof=True)
    signed = po.SignedBatch(extrinsic_hash="0x00", nonce=6, era_block=91, era_period=64,
                            payload=SimpleNamespace(data="0xc0de"))
    if outcome == "accepted":
        asyncio.run(chain.submit(signed))
    elif outcome == "timeout_after_submit":
        with pytest.raises(TimeoutError):
            asyncio.run(chain.submit(signed))
    else:
        with pytest.raises(po.PoolRejected, match="Finney could not validate"):
            asyncio.run(chain.submit(signed))
    sends = [(name, params) for name, method, params in calls if method == "author_submitExtrinsic"]
    assert sends == ([("archive", ["0xc0de"]), ("finney", ["0xc0de"])]
                     if outcome in ("accepted", "timeout_after_submit") else [("archive", ["0xc0de"])])


@pytest.mark.parametrize("outcome", ["taken", "refused", "not_opened", "cut"])
def test_a_node_that_is_only_read_sends_nothing_itself(monkeypatch, outcome):
    """``send_on``: the transaction goes once, on that network's own node; the one read is never asked."""
    import bittensor

    calls = []

    class Finney:
        def __init__(self, *, network):
            assert network == "finney"
            self.substrate, self.ws = self, contextlib.nullcontext(SimpleNamespace(ws="the socket"))

        async def initialize(self):
            calls.append("opened")
            if outcome == "not_opened":
                raise ConnectionError("refused")

        async def close(self):
            calls.append("closed")

        def make_payload(self, key, method, params):
            return method, params

        async def _make_rpc_request(self, requests):
            calls.extend(requests)
            if outcome == "cut":
                raise ConnectionError("the connection was cut")
            if outcome == "refused":
                return {"submit": [{"error": {"message": "Invalid Transaction", "data": "Transaction is outdated"}}]}
            return {"submit": [{"result": "0x" + "d4" * 32}]}

    monkeypatch.setattr(bittensor, "AsyncSubtensor", Finney)
    # The node read answers nothing: any request to it would raise.
    chain = pc.SubtensorPayoutChain(SimpleNamespace(substrate=SimpleNamespace()), netuid=81, collector_coldkey=COLLECTOR,
                                    collector_hotkey=COLLECTOR_HOT, retry_bad_proof=True, send_on="finney")
    signed = po.SignedBatch(extrinsic_hash="0x00", nonce=6, era_block=91, era_period=64,
                            payload=SimpleNamespace(data="0xc0de"))
    raised = None
    try:
        asyncio.run(chain.submit(signed))
    except Exception as exc:  # noqa: BLE001 - what the pass judges
        raised = exc
    sent = [("author_submitExtrinsic", ["0xc0de"])]
    assert calls == ["opened", *(sent if outcome != "not_opened" else []), "closed"]
    if outcome == "taken":
        assert raised is None
    elif outcome == "cut":
        # It may have been taken: not a refusal, the pass reads the chain for its fate.
        assert isinstance(raised, ConnectionError)
    else:
        assert isinstance(raised, po.PoolRejected)
        assert str(raised) == ("Invalid Transaction: Transaction is outdated" if outcome == "refused" else
                               "finney, which it is sent on, could not be opened (ConnectionError)")


@pytest.mark.parametrize("cut", ["closed", "dropped"])
@pytest.mark.parametrize("second", [
    {"error": {"code": 1010, "message": "Invalid Transaction", "data": "Transaction is outdated"}},
    {"error": {"code": 1014, "message": "Priority is too low: (10 vs 10)"}},
    {"result": "0x" + "ab" * 32},
])
def test_a_refusal_of_a_transaction_sent_again_after_a_cut_is_no_refusal(cut, second):
    """The node takes the transaction, and its connection is cut before its answer: the SDK sends it again by itself on
    another one. What the node then refuses is the second one, since it holds the first."""
    from async_substrate_interface.async_substrate import AsyncSubstrateInterface
    from async_substrate_interface.errors import SubstrateRequestException
    from websockets.asyncio.server import serve

    requests = []

    async def node(socket):
        async for frame in socket:
            request = json.loads(frame)
            requests.append((request["method"], request["params"]))
            if len(requests) == 1:
                if cut == "closed":
                    await socket.close(code=1011)
                else:
                    socket.transport.abort()
                return
            await socket.send(json.dumps({"jsonrpc": "2.0", "id": request["id"], **second}))

    async def submit():
        async with serve(node, "127.0.0.1", 0) as server:
            substrate = AsyncSubstrateInterface(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}", _mock=False)
            try:
                await _chain(substrate).submit(po.SignedBatch(extrinsic_hash="0xab", nonce=0, era_block=1,
                                                              era_period=64, payload=SimpleNamespace(data="0xc0de")))
            finally:
                await substrate.close()

    if "result" in second:
        asyncio.run(submit())
    else:
        with pytest.raises(SubstrateRequestException, match="sent again after its connection was cut") as raised:
            asyncio.run(submit())
        assert not isinstance(raised.value, po.PoolRejected) and second["error"]["message"] in str(raised.value)
    assert requests == [SUBMISSION, SUBMISSION]


def test_a_submission_the_node_takes_is_sent_once_with_the_bytes_the_sdk_sends():
    from async_substrate_interface.async_substrate import AsyncSubstrateInterface
    from scalecodec.base import ScaleBytes

    assert _submit({"result": "0x" + "ab" * 32}) == (None, [SUBMISSION])
    # The SDK's own submission gives the node the same request.
    asked = []

    class Extrinsic:
        data, extrinsic_hash = ScaleBytes("0xc0de"), b"\xab" * 32

    async def rpc_request(method, params):
        asked.append((method, params))
        return {"result": "0x" + "ab" * 32}

    async def by_the_sdk(monkeypatch):
        import async_substrate_interface.async_substrate as sdk

        monkeypatch.setattr(sdk, "GenericExtrinsic", Extrinsic)
        substrate = AsyncSubstrateInterface("ws://127.0.0.1:1", _mock=True)
        substrate.rpc_request = rpc_request
        await substrate.submit_extrinsic(Extrinsic())

    with pytest.MonkeyPatch.context() as monkeypatch:
        asyncio.run(by_the_sdk(monkeypatch))
    assert asked == [SUBMISSION] and str(Extrinsic.data) == "0xc0de"


@pytest.mark.parametrize("answer", [{}, {"error": None}, {"error": "Invalid Transaction"}, {"error": {"code": 1010}},
                                    {"error": {"message": 1010}}, {"result": "0xab", "error": {"code": 1}}])
def test_an_answer_to_a_submission_that_says_neither_is_no_refusal(answer):
    from async_substrate_interface.errors import SubstrateRequestException

    # Its fate is the chain's to tell: the batch is neither taken for sent nor for never sent.
    raised, requests = _submit(answer)
    assert type(raised) is SubstrateRequestException and "the node's answer to the submission reads" in str(raised)
    assert requests == [SUBMISSION]


def test_a_node_that_never_answers_a_submission_is_waited_for_a_limited_time(monkeypatch):
    monkeypatch.setattr(pc, "READ_TIMEOUT_SECONDS", 0.5)
    raised, requests = _submit(None)
    # It may have taken it: no refusal.
    assert type(raised) is TimeoutError and requests == [SUBMISSION]


@pytest.mark.parametrize("data, said", [
    ("x" * pc.NODE_TEXT_CHARS, "x" * pc.NODE_TEXT_CHARS),
    ("x" * (pc.NODE_TEXT_CHARS + 1), "x" * (pc.NODE_TEXT_CHARS - 3) + "..."),
    ("two\n lines\tand \x1b[31m a colour", "two lines and ?[31m a colour"),
    ({"Custom": 3}, '{"Custom": 3}'),
    (0, "0"),
])
def test_a_nodes_reason_is_kept_on_one_bounded_line(data, said):
    raised, _ = _submit({"error": {"code": 1010, "message": "Invalid Transaction", "data": data}})
    assert type(raised) is po.PoolRejected and str(raised) == f"Invalid Transaction: {said}"
    # The message is bounded too, and still judged whole.
    raised, _ = _submit({"error": {"message": "Priority is too low: " + "9" * 5_000, "data": data}})
    assert type(raised) is po.PoolRejected and len(str(raised)) <= 2 * pc.NODE_TEXT_CHARS + 2


def test_the_signer_weighs_a_batch_with_the_public_key_only():
    asked = {}

    class Subtensor:
        def __init__(self):
            self.substrate = self

        async def compose_call(self, module, function, params):
            return (module, function, len(params.get("calls", [])))

        async def get_payment_info(self, *, call, keypair, era, nonce):
            asked.update(call=call, keypair=keypair, era=era, nonce=nonce)
            return {"class": "normal", "partialFee": 10, "weight": {"ref_time": 183_420_000_000, "proof_size": 9_000}}

    wallet = SimpleNamespace(coldkeypub=SimpleNamespace(ss58_address=COLLECTOR), coldkey="locked")
    signer = pc.WalletSigner(Subtensor(), wallet, netuid=81, collector_hotkey=COLLECTOR_HOT)
    transfers = [po.Transfer(coldkey="5A", amount_rao=10, obligation_ids=("x",)),
                 po.Transfer(coldkey="5B", amount_rao=20, obligation_ids=("y",))]
    assert asyncio.run(signer.declared_weight(transfers, nonce=4, era_block=1000, era_period=64)) == (
        183_420_000_000, 9_000)
    assert asked == {"call": ("Utility", "batch_all", 2), "keypair": wallet.coldkeypub,
                     "era": {"period": 64, "current": 1000}, "nonce": 4}


# -- a payer that signs as the collector's proxy -------------------------------------------------------------------------


def _payer_chain(substrate):
    return pc.SubtensorPayoutChain(_Subtensor(substrate), netuid=81, collector_coldkey=COLLECTOR,
                                   collector_hotkey=COLLECTOR_HOT, payer=PAYER)


def test_a_payers_nonce_and_extrinsics_are_the_ones_read_and_the_stake_stays_the_collectors():
    by_collector = SimpleNamespace(value={"address": COLLECTOR, "nonce": 3}, extrinsic_hash=b"\x01")
    by_payer = SimpleNamespace(value={"address": PAYER, "nonce": 3,
                                      "call": {"call_module": "Proxy", "call_function": "proxy"}},
                               extrinsic_hash=b"\x02")
    substrate = _Substrate(blocks={10: {"extrinsics": [by_collector, by_payer], "header": {"hash": "0x10"}}})
    chain = _payer_chain(substrate)
    assert asyncio.run(chain.payer_nonce(42)) == 7 and substrate.asked == [("Account", [PAYER])]
    assert asyncio.run(chain.collector_stake_rao(42)) == 5 and chain.subtensor.stake_of == COLLECTOR
    assert asyncio.run(chain.find_nonce(3, 10, 10)) == {
        "block_number": 10, "block_hash": "0x10", "index": 1, "extrinsic_hash": "0x02", "call": "Proxy.proxy"}
    # With no payer, the collector's coldkey is the account that signs.
    direct = _Substrate()
    assert asyncio.run(_chain(direct).payer_nonce(42)) == 7 and direct.asked == [("Account", [COLLECTOR])]


def test_the_collectors_proxies_are_read_at_the_blocks_hash_with_delegates_as_ss58():
    stored = ([{"delegate": PAYER, "proxy_type": "Transfer", "delay": 0},
               {"delegate": COLLECTOR_PUBLIC, "proxy_type": {"Staking": ()}, "delay": 5}], 126_000_000)
    substrate = _Substrate(proxies=stored)
    assert asyncio.run(_payer_chain(substrate).collector_proxies(42)) == [
        {"delegate": PAYER, "proxy_type": "Transfer", "delay": 0},
        {"delegate": COLLECTOR, "proxy_type": "Staking", "delay": 5}]
    assert substrate.queries == [("Proxy", "Proxies", f"0x{42:064x}")] and substrate.asked == [("Proxies", [COLLECTOR])]
    assert asyncio.run(_chain(_Substrate(proxies=[[], 0])).collector_proxies(1)) == []
    with pytest.raises(po.ChainReadError):
        asyncio.run(_chain(_Substrate(hashes={42: None})).collector_proxies(42))


@pytest.mark.parametrize("stored", [None, [], "none", ([{"delegate": PAYER}],), (["not a definition"], 0), ({}, 0)])
def test_proxies_that_do_not_read_as_definitions_and_a_deposit_are_refused(stored):
    with pytest.raises(po.ChainReadError):
        asyncio.run(_chain(_Substrate(proxies=stored)).collector_proxies(1))


def test_the_proxy_signer_wraps_the_same_batch_in_one_proxy_call_as_the_collectors_coldkey():
    composed, asked = [], {}

    class Subtensor:
        def __init__(self):
            self.substrate = self

        async def compose_call(self, module, function, params):
            composed.append((module, function, params))
            return (module, function)

        async def create_signed_extrinsic(self, *, call, keypair, era, nonce):
            composed.append(("signed", call, keypair, era, nonce))
            return SimpleNamespace(extrinsic_hash=bytes.fromhex("ef"))

        async def get_payment_info(self, *, call, keypair, era, nonce):
            asked.update(call=call, keypair=keypair)
            return {"weight": {"ref_time": 200_000_000_000, "proof_size": 9_500}}

    wallet = SimpleNamespace(coldkeypub=SimpleNamespace(ss58_address=PAYER), coldkey="the payer's key")
    signer = pc.ProxySigner(Subtensor(), wallet, netuid=81, collector_coldkey=COLLECTOR,
                            collector_hotkey=COLLECTOR_HOT)
    # The stake that moves is the collector's; the key that signs is the payer's.
    assert (signer.coldkey, signer.account) == (COLLECTOR, PAYER)
    transfers = [po.Transfer(coldkey="5A", amount_rao=10, obligation_ids=("x",)),
                 po.Transfer(coldkey="5B", amount_rao=20, obligation_ids=("y",))]
    signed = asyncio.run(signer.sign(transfers, nonce=4, era_block=1000, era_period=64))
    assert signed.extrinsic_hash == "0xef" and signed.nonce == 4
    assert [c[:2] for c in composed[:3]] == [("SubtensorModule", "transfer_stake")] * 2 + [("Utility", "batch_all")]
    assert all(c[2]["hotkey"] == COLLECTOR_HOT and c[2]["origin_netuid"] == c[2]["destination_netuid"] == 81
               for c in composed[:2])
    assert composed[3] == ("Proxy", "proxy", {"real": COLLECTOR, "force_proxy_type": "Transfer",
                                              "call": ("Utility", "batch_all")})
    assert composed[4] == ("signed", ("Proxy", "proxy"), "the payer's key", {"period": 64, "current": 1000}, 4)
    # The weight a batch is cut to is the whole proxy call's, asked with the payer's public key only.
    assert asyncio.run(signer.declared_weight(transfers, nonce=4, era_block=1000, era_period=64)) == (
        200_000_000_000, 9_500)
    assert asked == {"call": ("Proxy", "proxy"), "keypair": wallet.coldkeypub}
    # The collector's own wallet signs directly, never as its own proxy.
    own = SimpleNamespace(coldkeypub=SimpleNamespace(ss58_address=COLLECTOR), coldkey="k")
    with pytest.raises(po.PayoutError):
        pc.ProxySigner(Subtensor(), own, netuid=81, collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT)
    assert pc.WalletSigner(Subtensor(), own, netuid=81, collector_hotkey=COLLECTOR_HOT).account == COLLECTOR


# -- a payer whose proxy has a delay ----------------------------------------------------------------------------------

CALL_HASH = "0x" + "ab" * 32


def test_the_payers_announcements_are_read_at_the_blocks_hash_after_its_account():
    as_bytes = tuple(bytes.fromhex("cd" * 32))
    stored = ([{"real": COLLECTOR_PUBLIC, "call_hash": CALL_HASH.upper().replace("0X", "0x"), "height": 40},
               {"real": COLLECTOR, "call_hash": (as_bytes,), "height": 41}], 104_000_000)
    substrate = _Substrate(announcements=stored)
    assert asyncio.run(_payer_chain(substrate).payer_announcements(42)) == [
        {"real": COLLECTOR, "call_hash": CALL_HASH, "height": 40},
        {"real": COLLECTOR, "call_hash": "0x" + "cd" * 32, "height": 41}]
    # The announcements are the payer's, read at the block's hash, after its account at the same block.
    assert substrate.asked == [("Account", [PAYER]), ("Announcements", [PAYER])]
    assert {q[2] for q in substrate.queries} == {f"0x{42:064x}"}
    assert asyncio.run(_payer_chain(_Substrate()).payer_announcements(42)) == []


@pytest.mark.parametrize(("standing", "deposit", "frozen", "available", "required"), [
    (0, 0, 0, 160_000_000 - 500, 172_000_000),
    (2, 172_000_000, 0, 160_000_000 - 500, 136_000_000),
    (2, 160_000_000, 200_000_000, 120_000_000, 148_000_000),
])
def test_payer_announcement_funds_use_the_existing_deposit_and_finalized_state(
        standing, deposit, frozen, available, required):
    class Substrate(_Substrate):
        async def get_constant(self, pallet, name, *, block_hash):
            assert block_hash == f"0x{42:064x}"
            values = {
                ("Proxy", "AnnouncementDepositBase"): 36_000_000,
                ("Proxy", "AnnouncementDepositFactor"): 68_000_000,
                ("Balances", "ExistentialDeposit"): 500,
            }
            return SimpleNamespace(value=values[pallet, name])

    announcement = {"real": COLLECTOR, "call_hash": CALL_HASH, "height": 40}
    data = {"free": 160_000_000, "reserved": deposit, "frozen": frozen}
    substrate = Substrate(announcements=([announcement] * standing, deposit), account={"data": data})
    assert asyncio.run(_payer_chain(substrate).payer_announcement_funds(42, 2)) == (available, required)
    assert {q[2] for q in substrate.queries} == {f"0x{42:064x}"}


def test_no_announcement_at_all_is_not_trusted_from_a_node_whose_account_read_is_a_default():
    # None at all is also what a node's error decodes to: the account read at that block refuses it first.
    empty = {"nonce": 0, "consumers": 0, "providers": 0, "sufficients": 0, "data": {}}
    with pytest.raises(po.ChainReadError):
        asyncio.run(_payer_chain(_Substrate(account=empty)).payer_announcements(42))


@pytest.mark.parametrize("stored", [
    None, [], "none", ([{"real": COLLECTOR}],), (["not an announcement"], 0), ({}, 0),
    ([{"real": COLLECTOR, "call_hash": "0xab", "height": 40}], 0),                  # not a 32-byte hash
    ([{"real": COLLECTOR, "call_hash": CALL_HASH, "height": None}], 0),
    ([{"real": COLLECTOR, "call_hash": CALL_HASH, "height": True}], 0),
    ([{"real": COLLECTOR, "call_hash": CALL_HASH, "height": 0}], 0),
    ([{"real": COLLECTOR, "call_hash": CALL_HASH, "height": 43}], 0),               # after the block read at
    ([{"real": pc.ZERO_ACCOUNT, "call_hash": CALL_HASH, "height": 40}], 0),
])
def test_announcements_that_do_not_read_as_such_are_refused(stored):
    with pytest.raises(po.ChainReadError):
        asyncio.run(_payer_chain(_Substrate(announcements=stored)).payer_announcements(42))


# -- a node's error is never read as the storage's default ---------------------------------------------------------


READS = {
    "Account": lambda chain: chain.payer_nonce(42),
    "Proxies": lambda chain: chain.collector_proxies(42),
    "Announcements": lambda chain: chain.payer_announcements(42),
    "SubnetOwner": lambda chain: chain.subnet_owner(42),
    "SubnetOwnerHotkey": lambda chain: chain.subnet_owner(42),
}


@pytest.mark.parametrize("item", sorted(READS))
def test_a_storage_read_the_node_answers_with_an_error_is_refused_not_read_as_its_default(item):
    """A node that pruned a block's state answers its storage reads with an error, which the SDK's ``query``
    decodes as the item's empty default: no announcement, no proxy. Each read here raises instead."""
    substrate = _Substrate(errors={item})
    with pytest.raises(po.ChainReadError) as refused:
        asyncio.run(READS[item](_payer_chain(substrate)))
    module = {"Account": "System", "Proxies": "Proxy", "Announcements": "Proxy"}.get(item, "SubtensorModule")
    assert str(refused.value) == (f"{module}.{item} could not be read at block 42: the node answered an error "
                                  f"({DISCARDED})")
    assert substrate.asked[-1][0] == item


def test_the_payers_account_read_at_a_block_does_not_vouch_for_its_announcements_read_there():
    """The account's read succeeds, the announcements' read at the same block fails: the announcements are
    not taken as none."""
    substrate = _Substrate(errors={"Announcements"},
                           announcements=([{"real": COLLECTOR, "call_hash": CALL_HASH, "height": 40}], 1))
    chain = _payer_chain(substrate)
    assert asyncio.run(chain.payer_nonce(42)) == 7
    with pytest.raises(po.ChainReadError, match="Proxy.Announcements could not be read at block 42"):
        asyncio.run(chain.payer_announcements(42))
    assert substrate.asked == [("Account", [PAYER]), ("Account", [PAYER]), ("Announcements", [PAYER])]


@pytest.mark.parametrize("item, read", [
    ("Announcements", []),
    ("Proxies", []),
    ("SubnetOwnerHotkey", (COLLECTOR, None)),
    ("Account", po.ChainReadError),
    ("SubnetOwner", po.ChainReadError),
])
def test_an_item_the_node_says_is_not_set_reads_as_its_default(item, read):
    """Only the node's answer that an item is not set reads as its default; where that default cannot be the
    chain's (an account that pays, a subnet's owner), it is refused as before."""
    chain = _payer_chain(_Substrate(unset={item}))
    if read is po.ChainReadError:
        with pytest.raises(po.ChainReadError):
            asyncio.run(READS[item](chain))
    else:
        assert asyncio.run(READS[item](chain)) == read


@pytest.mark.parametrize("item", ["Announcements", "Proxies"])
def test_an_unset_item_the_runtime_keeps_as_optional_is_nothing_and_is_refused(item):
    """An item the runtime keeps as optional has no default of its own: unset, it reads as nothing, never as the
    empty pair a default decodes to, and the reader refuses nothing as no announcement or no proxy."""
    substrate = _Substrate(unset={item}, optional={item})
    with pytest.raises(po.ChainReadError, match=r" read None at block 42: not \("):
        asyncio.run(READS[item](_payer_chain(substrate)))


def test_a_storage_read_is_keyed_and_decoded_by_the_runtime_of_its_block():
    substrate = _Substrate(announcements=([{"real": COLLECTOR, "call_hash": CALL_HASH, "height": 40}], 1))
    assert asyncio.run(_payer_chain(substrate).payer_announcements(42)) == [
        {"real": COLLECTOR, "call_hash": CALL_HASH, "height": 40}]
    assert substrate.queries == [("System", "Account", f"0x{42:064x}"), ("Proxy", "Announcements", f"0x{42:064x}")]
    # A runtime with no such item, an answer with no result, bytes that are not hex: refused.
    with pytest.raises(po.ChainReadError, match="has no storage Proxy.Announcements"):
        asyncio.run(_payer_chain(_Substrate(items={"Account"})).payer_announcements(42))

    class Odd(_Substrate):
        def __init__(self, answer):
            super().__init__()
            self.answer = answer

        async def rpc_request(self, method, params):
            if json.loads(params[0])[1] == "Account":
                return await super().rpc_request(method, params)
            return self.answer

    for answer in ({"jsonrpc": "2.0"}, {"error": {"message": "no"}, "result": None}, None, "0x00",
                   {"result": "0xzz"}):
        with pytest.raises(po.ChainReadError):
            asyncio.run(_payer_chain(Odd(answer)).payer_announcements(42))


class _Answering(_Substrate):
    """A node that answers ``answer`` for one item and reads every other as it is stored."""

    def __init__(self, item, answer, **kwargs):
        super().__init__(**kwargs)
        self.item, self.answer = item, answer

    async def rpc_request(self, method, params):
        if json.loads(params[0])[1] == self.item:
            self.queries.append(tuple(json.loads(params[0])[:2]) + (params[1],))
            return self.answer
        return await super().rpc_request(method, params)


@pytest.mark.parametrize("item", sorted(READS))
def test_a_stored_value_that_is_not_null_or_hex_is_refused(item):
    """A value is an explicit null or a string of hex with its ``0x`` and whole bytes. Anything else is refused: turned
    into bytes, a list of nine zeros, the number 9 or twenty zeros without their prefix read as an empty
    ``(Vec, Balance)``: no announcement standing, no proxy."""
    for value in ([0] * EMPTY_BYTES, [], EMPTY_BYTES, 0, True, {}, "", "0" * (2 * EMPTY_BYTES + 2), "0x000", "0xzz",
                  "0x 00", " 0x00", "0X00"):
        chain = _payer_chain(_Answering(item, {"jsonrpc": "2.0", "id": 1, "result": value}))
        with pytest.raises(po.ChainReadError, match=rf"^\w+\.{item} could not be read at block 42: the node answered "
                                                     rf"{re.escape(repr(value))} as its value, not null or hex$"):
            asyncio.run(READS[item](chain))
    # Hex the runtime does not decode: its decoder's own error is not a ValueError, and is still refused.
    chain = _payer_chain(_Answering(item, {"jsonrpc": "2.0", "id": 1, "result": "0xffffffff"}))
    with pytest.raises(po.ChainReadError, match=rf"^\w+\.{item} at block 42 does not decode as Value<{item}>$"):
        asyncio.run(READS[item](chain))


@pytest.mark.parametrize("item", ["Announcements", "Proxies"])
def test_a_stored_value_reads_as_the_runtime_decodes_its_bytes(item):
    """Prefixed hex is decoded as it is: the empty ``(Vec, Balance)`` the runtime reads from nine zero bytes."""
    chain = _payer_chain(_Answering(item, {"jsonrpc": "2.0", "id": 1, "result": "0x" + "00" * EMPTY_BYTES}))
    assert asyncio.run(READS[item](chain)) == []


@pytest.mark.parametrize("head", [None, "", "0x", "0x12", "0x" + "zz" * 32, "ab" * 32, "0x" + "ab" * 33, 5,
                                  b"\xab" * 32], ids=lambda head: repr(head)[:12])
def test_the_finalized_block_is_read_only_from_a_block_hash(head):
    """Given no hash, a node answers for its best block, which may not be finalized: anything but a block hash for
    the finalized head is refused, and no block number is read for it."""
    substrate = _Substrate()
    chain = _payer_chain(substrate)
    assert asyncio.run(chain.finalized_block()) == 100
    substrate.head = head
    with pytest.raises(po.ChainReadError, match=rf"^the node gave no finalized head: it answered "
                                                 rf"{re.escape(repr(head))}$"):
        asyncio.run(chain.finalized_block())


def test_a_hash_is_read_from_each_decoded_shape_or_not_at_all():
    raw = bytes(range(32))
    for shape in (raw, bytearray(raw), "0x" + raw.hex(), raw.hex().upper(), tuple(raw), [list(raw)],
                  SimpleNamespace(value=((tuple(raw),),))):
        assert pc.hash_hex(shape) == "0x" + raw.hex()
    for shape in (None, 5, "0x12", raw[:31], tuple(raw[:31]), (256,) * 32, (True,) * 32, "zz" * 32):
        assert pc.hash_hex(shape) is None


def test_the_proxy_signer_composes_an_announcement_ahead_and_signs_that_one_without_asking_the_node_again():
    asked = []

    class Subtensor:
        def __init__(self):
            self.substrate = self

        async def compose_call(self, module, function, params):
            asked.append((module, function, params))
            return (function, params["call_hash"], len(asked))

        async def create_signed_extrinsic(self, *, call, keypair, era, nonce):
            asked.append(("signed", call))
            return SimpleNamespace(extrinsic_hash=bytes.fromhex("ef"))

    wallet = SimpleNamespace(coldkeypub=SimpleNamespace(ss58_address=PAYER), coldkey="the payer's key")
    signer = pc.ProxySigner(Subtensor(), wallet, netuid=81, collector_coldkey=COLLECTOR,
                            collector_hotkey=COLLECTOR_HOT)
    era = {"nonce": 4, "era_block": 1000, "era_period": 64}
    one, other = "0xAB" + "cd" * 31, "0x" + "ef" * 32
    # Composed ahead: the node is asked then, and nothing is signed.
    assert asyncio.run(signer.prepare_announcement(one)) is None
    assert asked == [("Proxy", "announce", {"real": COLLECTOR, "call_hash": one})]
    # Signed: that very call, and the node is asked nothing more. The hash is matched whatever its case.
    asyncio.run(signer.sign_announcement(one.lower(), **era))
    assert asked[1:] == [("signed", ("announce", one, 1))]
    # It is spent: a second signature of the same hash composes anew.
    del asked[:]
    asyncio.run(signer.sign_announcement(one, **era))
    assert asked == [("Proxy", "announce", {"real": COLLECTOR, "call_hash": one}), ("signed", ("announce", one, 1))]
    # A call composed for one hash is not signed for another, and waits for its own.
    del asked[:]
    asyncio.run(signer.prepare_announcement(one))
    asyncio.run(signer.sign_announcement(other, **era))
    asyncio.run(signer.sign_announcement(one, **era))
    assert asked == [("Proxy", "announce", {"real": COLLECTOR, "call_hash": one}),
                     ("Proxy", "announce", {"real": COLLECTOR, "call_hash": other}),
                     ("signed", ("announce", other, 2)), ("signed", ("announce", one, 1))]


def test_the_proxy_signer_announces_a_batch_by_its_hash_then_executes_or_removes_it():
    composed, weighed = [], {}
    encoded = b"\x0b\x02the batch"

    class Subtensor:
        sdk_hash = hashlib.blake2b(encoded, digest_size=32).digest()

        def __init__(self):
            self.substrate = self

        async def compose_call(self, module, function, params):
            composed.append((module, function, params))
            if function == "batch_all":
                return SimpleNamespace(data=SimpleNamespace(data=bytearray(encoded)), call_hash=self.sdk_hash,
                                       name="batch")
            return (module, function)

        async def create_signed_extrinsic(self, *, call, keypair, era, nonce):
            composed.append(("signed", call, keypair, era, nonce))
            return SimpleNamespace(extrinsic_hash=bytes.fromhex("ef"))

        async def get_payment_info(self, *, call, keypair, era, nonce):
            weighed.update(call=call, keypair=keypair)
            return {"weight": {"ref_time": 210_000_000_000, "proof_size": 9_900}}

    wallet = SimpleNamespace(coldkeypub=SimpleNamespace(ss58_address=PAYER), coldkey="the payer's key")
    subtensor = Subtensor()
    signer = pc.ProxySigner(subtensor, wallet, netuid=81, collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT)
    transfers = [po.Transfer(coldkey="5A", amount_rao=10, obligation_ids=("x",))]
    # The hash announced is the runtime's of the batch alone: BlakeTwo256 of its encoding. Nothing is signed.
    call, call_hash = asyncio.run(signer.inner_call(transfers))
    assert call == "0x" + encoded.hex() and call_hash == "0x" + hashlib.blake2b(encoded, digest_size=32).hexdigest()
    assert not any(c[0] == "signed" for c in composed)
    era = {"nonce": 4, "era_block": 1000, "era_period": 64}
    del composed[:]
    asyncio.run(signer.sign_announcement(call_hash, **era))
    assert composed == [("Proxy", "announce", {"real": COLLECTOR, "call_hash": call_hash}),
                        ("signed", ("Proxy", "announce"), "the payer's key", {"period": 64, "current": 1000}, 4)]
    del composed[:]
    asyncio.run(signer.sign_announced(transfers, **era))
    assert [c[:2] for c in composed[:2]] == [("SubtensorModule", "transfer_stake"), ("Utility", "batch_all")]
    module, function, params = composed[2]
    # Executed as the payer's own announcement, under its Transfer proxy alone, with the batch itself.
    assert (module, function) == ("Proxy", "proxy_announced") and params["call"].name == "batch"
    assert {k: v for k, v in params.items() if k != "call"} == {
        "delegate": PAYER, "real": COLLECTOR, "force_proxy_type": "Transfer"}
    assert composed[3][:2] == ("signed", ("Proxy", "proxy_announced"))
    del composed[:]
    asyncio.run(signer.sign_withdrawal(call_hash, **era))
    assert composed[0] == ("Proxy", "remove_announcement", {"real": COLLECTOR, "call_hash": call_hash})
    # A batch is cut to the weight of its execution, asked with the public key only.
    assert asyncio.run(signer.announced_weight(transfers, **era)) == (210_000_000_000, 9_900)
    assert weighed == {"call": ("Proxy", "proxy_announced"), "keypair": wallet.coldkeypub}
    # A hash that is not the SDK's own of the same call, or an encoding that cannot be read, announces nothing.
    subtensor.sdk_hash = b"\x00" * 32
    with pytest.raises(po.PayoutError, match="not the SDK's own"):
        asyncio.run(signer.inner_call(transfers))
    subtensor.compose_call = lambda *a, **k: asyncio.sleep(0, result=("Utility", "batch_all"))
    with pytest.raises(po.PayoutError, match="could not be read"):
        asyncio.run(signer.inner_call(transfers))


def test_an_announcements_call_hash_stays_a_hash_in_its_event_and_accounts_stay_accounts():
    raw = bytes.fromhex(CALL_HASH[2:])
    public = bytes.fromhex(COLLECTOR_PUBLIC[2:])
    named = {"event": {"module_id": "Proxy", "event_id": "Announced",
                       "attributes": {"real": tuple(public), "proxy": PAYER, "call_hash": (tuple(raw),)}}}
    assert pc.normalize_event(named) == {"module": "Proxy", "event": "Announced", "attributes": {
        "real": COLLECTOR, "proxy": PAYER, "call_hash": CALL_HASH}}
    listed = {"module_id": "Proxy", "event_id": "Announced", "attributes": [COLLECTOR_PUBLIC, PAYER, "0x" + raw.hex()]}
    assert pc.normalize_event(listed)["attributes"] == [COLLECTOR, PAYER, CALL_HASH]
    # Elsewhere 32 bytes are an account, as before; a hash that cannot be read is kept as decoded.
    moved = {"module_id": "SubtensorModule", "event_id": "StakeTransferred",
             "attributes": [COLLECTOR_PUBLIC, tuple(public), COLLECTOR_HOT, 81, 81, 5]}
    assert pc.normalize_event(moved)["attributes"][:2] == [COLLECTOR, COLLECTOR]
    odd = {"module_id": "Proxy", "event_id": "Announced", "attributes": {"real": COLLECTOR, "call_hash": "0x12"}}
    assert pc.normalize_event(odd)["attributes"]["call_hash"] == "0x12"


def test_a_burn_is_one_burn_alpha_signed_by_the_collectors_coldkey_and_a_payer_cannot_sign_one():
    composed = []

    class Subtensor:
        def __init__(self):
            self.substrate = self

        async def compose_call(self, module, function, params):
            composed.append((module, function, params))
            return (module, function)

        async def create_signed_extrinsic(self, *, call, keypair, era, nonce):
            composed.append(("signed", call, keypair, era, nonce))
            return SimpleNamespace(extrinsic_hash=bytes.fromhex("ab"))

    own = SimpleNamespace(coldkeypub=SimpleNamespace(ss58_address=COLLECTOR), coldkey="the collector's key")
    signer = pc.WalletSigner(Subtensor(), own, netuid=81, collector_hotkey=COLLECTOR_HOT)
    signed = asyncio.run(signer.sign_burn(123, nonce=7, era_block=1000, era_period=64))
    assert (signed.extrinsic_hash, signed.nonce) == ("0xab", 7)
    assert composed == [("SubtensorModule", "burn_alpha", {"hotkey": COLLECTOR_HOT, "amount": 123, "netuid": 81}),
                        ("signed", ("SubtensorModule", "burn_alpha"), "the collector's key",
                         {"period": 64, "current": 1000}, 7)]
    # burn_alpha burns the signer's own stake and a Transfer proxy does not allow it: a payer signs none.
    del composed[:]
    payer = SimpleNamespace(coldkeypub=SimpleNamespace(ss58_address=PAYER), coldkey="the payer's key")
    proxy = pc.ProxySigner(Subtensor(), payer, netuid=81, collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT)
    with pytest.raises(po.PayoutError, match="a payer cannot burn"):
        asyncio.run(proxy.sign_burn(123, nonce=7, era_block=1000, era_period=64))
    assert composed == []


def test_a_blocks_time_is_read_at_its_hash_and_a_zero_time_is_refused():
    substrate = _Substrate()
    assert asyncio.run(_chain(substrate).block_time(42)) == 1_795_000_000.0
    with pytest.raises(po.ChainReadError):
        asyncio.run(_chain(_Substrate(), moment=0.0).block_time(42))
    with pytest.raises(po.ChainReadError):
        asyncio.run(_chain(_Substrate(hashes={42: None})).block_time(42))


def test_an_extrinsics_signer_and_call_are_read_from_its_block_or_refused():
    burn = SimpleNamespace(value={"address": COLLECTOR_PUBLIC, "nonce": 12,
                                  "call": {"call_module": "SubtensorModule", "call_function": "burn_alpha"}},
                           extrinsic_hash=b"\x02")
    inherent = SimpleNamespace(value={"call": {"call_module": "Timestamp", "call_function": "set"}},
                               extrinsic_hash=b"\x03")
    blocks = {11: {"extrinsics": [inherent, burn], "header": {"hash": "0x11"}}, 12: {"extrinsics": [], "header": {}}}
    chain = _chain(_Substrate(blocks=blocks))
    assert asyncio.run(chain.extrinsic_origin("0x02", 11)) == {
        "signer": COLLECTOR, "call": "SubtensorModule.burn_alpha", "nonce": 12}
    assert asyncio.run(chain.extrinsic_origin("0x02", 12)) is None
    with pytest.raises(po.ChainReadError, match="no signer and call"):
        asyncio.run(chain.extrinsic_origin("0x03", 11))       # unsigned: nobody's burn
    with pytest.raises(po.ChainReadError):
        asyncio.run(chain.extrinsic_origin("0x02", 13))       # a block that cannot be fetched


def _encoded(raw, *, call=("Proxy", "proxy_announced"), signer=PAYER, digest=None, args=None):
    """An extrinsic as a decoded block holds it: its bytes, their hash, who signed it and its outermost call."""
    value = {"call": {"call_module": call[0], "call_function": call[1]}} if call else {}
    if args is not None:
        value["call"]["call_args"] = [{"name": name, "value": held} for name, held in args.items()]
    if signer:
        value["address"] = signer
    return SimpleNamespace(data=SimpleNamespace(data=bytearray(raw)), value=value,
                           extrinsic_hash=hashlib.blake2b(raw, digest_size=32).digest() if digest is None else digest)


def test_the_extrinsics_of_a_block_that_hold_given_bytes_are_read_with_their_events_and_no_fee(monkeypatch):
    import async_substrate_interface.async_substrate as asi

    built = []

    class Receipt:
        def __init__(self, substrate, **kwargs):
            built.append(kwargs)

        @property
        async def triggered_events(self):
            return [{"event": {"module_id": "Proxy", "event_id": "ProxyExecuted", "attributes": {"result": {"Ok": ()}}}},
                    {"event": {"module_id": "System", "event_id": "ExtrinsicSuccess", "attributes": {}}}]

        @property
        async def total_fee_amount(self):
            raise AssertionError("another account's fee is not this journal's to read")

        @property
        async def error_message(self):
            raise AssertionError("it succeeded")

    monkeypatch.setattr(asi, "AsyncExtrinsicReceipt", Receipt)
    call = bytes(range(40, 90))
    inherent = _encoded(b"\x0b\x01", call=("Timestamp", "set"), signer=None)
    theirs = _encoded(b"\x84 signature and extra " + call,
                      args={"delegate": {"Id": PAYER}, "real": COLLECTOR, "force_proxy_type": "Transfer",
                            "call": {"call_module": "Utility", "call_function": "batch_all"}})
    remark = _encoded(b"\x84 a remark that quotes " + call + b" in passing", call=("System", "remark"), signer=COLLECTOR)
    other = _encoded(b"\x84 something else entirely", call=("Balances", "transfer_keep_alive"))
    block = {"extrinsics": [inherent, theirs, remark, other], "header": {"hash": "0x10"}}
    chain = _chain(_Substrate(blocks={10: block}))
    found = asyncio.run(chain.extrinsics_holding(10, ["0x" + call.hex(), "ab" * 32]))
    assert [(x["index"], x["call"], x["signer"]) for x in found] == [
        (1, "Proxy.proxy_announced", PAYER), (2, "System.remark", COLLECTOR)]
    first = found[0]
    # The accounts the outermost call names, decoded; a call that names none has none.
    assert (first["delegate"], first["real"]) == (PAYER, COLLECTOR)
    assert (found[1]["delegate"], found[1]["real"]) == (None, None)
    assert first["bytes"] == "0x" + bytes(theirs.data.data).hex() and bytes.fromhex(first["bytes"][2:]).endswith(call)
    assert first["extrinsic_hash"] == "0x" + hashlib.blake2b(bytes(theirs.data.data), digest_size=32).hexdigest()
    inclusion = first["inclusion"]
    assert (inclusion.block_number, inclusion.block_hash, inclusion.success, inclusion.fee_rao) == (10, "0x10", True,
                                                                                                    None)
    assert po.proxy_results(inclusion.events) == [(True, {"Ok": ()})]
    # Events are read only of the extrinsics that hold the bytes, each at its own index in the block.
    assert [(kwargs["extrinsic_idx"], kwargs["block_hash"], kwargs["block_number"]) for kwargs in built] == [
        (1, "0x10", 10), (2, "0x10", 10)]
    # A hash is looked for the same way; what no extrinsic holds finds none.
    assert asyncio.run(chain.extrinsics_holding(10, ["0x" + "ab" * 32])) == []


def test_a_block_whose_extrinsics_cannot_be_trusted_is_refused_not_searched(monkeypatch):
    import async_substrate_interface.async_substrate as asi

    class Receipt:
        def __init__(self, substrate, **kwargs):
            pass

        @property
        async def triggered_events(self):
            return []

    monkeypatch.setattr(asi, "AsyncExtrinsicReceipt", Receipt)
    needle = b"the announced call"

    def search(extrinsics, needles=("0x" + needle.hex(),), block=10):
        chain = _chain(_Substrate(blocks={10: {"extrinsics": extrinsics, "header": {"hash": "0x10"}}}))
        return asyncio.run(chain.extrinsics_holding(block, needles))

    with pytest.raises(po.ChainReadError, match="could not be fetched"):
        search([], block=11)
    # Bytes that are not the ones the extrinsic's hash is of, even on an extrinsic that does not hold the needle.
    with pytest.raises(po.ChainReadError, match="does not read as the bytes its hash is of"):
        search([_encoded(b"\x84 something else", digest=b"\x00" * 32)])
    with pytest.raises(po.ChainReadError, match="does not read as the bytes its hash is of"):
        search([SimpleNamespace(extrinsic_hash=b"\x01" * 32, value={})])
    # One that holds the needle and whose call cannot be read.
    with pytest.raises(po.ChainReadError, match="has no call that can be read"):
        search([_encoded(b"\x84 " + needle, call=None)])
    for needles in ((), ("0x",), ("not hex",)):
        with pytest.raises(po.ChainReadError):
            search([], needles=needles)
    # An extrinsic that holds it and whose events say nothing: found, its outcome unreadable.
    (found,) = search([_encoded(b"\x84 " + needle)])
    assert found["inclusion"].success is None and found["inclusion"].events == ()


# -- a block read whole, as a settlement scans it ----------------------------------------------------------------------


class _Node(_Substrate):
    """A node that answers ``chain_getBlock`` and the events of a block."""

    def __init__(self, *, body, events, **kwargs):
        super().__init__(**kwargs)
        self.body, self.block_events, self.requests = body, events, []

    async def rpc_request(self, method, params):
        if method == "state_getStorage":
            return await super().rpc_request(method, params)
        self.requests.append((method, list(params)))
        return self.body

    async def get_events(self, block_hash=None):
        self.requests.append(("events", block_hash))
        return self.block_events


def _kept(*extrinsics, number="0xa", parent=f"0x{9:064x}"):
    """A block as ``chain_getBlock`` answers it: its header, and its extrinsics in hex."""
    return {"result": {"block": {"header": {"number": number, "parentHash": parent},
                                 "extrinsics": ["0x" + raw.hex() for raw in extrinsics]}}}


_TIME, _THEIRS = b"\x0b\x01 the time", b"\x84 signed, then the call"
_SET = {"phase": "ApplyExtrinsic", "extrinsic_idx": 0,
        "event": {"module_id": "System", "event_id": "ExtrinsicSuccess", "attributes": {}}}
_MOVED = {"phase": "ApplyExtrinsic", "extrinsic_idx": 1, "module_id": "SubtensorModule",
          "event_id": "StakeTransferred", "attributes": (COLLECTOR, PAYER, COLLECTOR_HOT, 81, 81, 5)}
_BLOCKWIDE = {"phase": "Initialization", "extrinsic_idx": None, "module_id": "SubtensorModule",
              "event_id": "EpochRan", "attributes": {"netuid": 81}}


def test_a_block_is_read_whole_with_the_hash_and_bytes_of_each_extrinsic_and_every_event():
    node = _Node(body=_kept(_TIME, _THEIRS), events=[_BLOCKWIDE, _SET, _MOVED])
    read = asyncio.run(_chain(node).block_read(10))
    # Each extrinsic as the node keeps it: its bytes, and the hash they have. Nothing is decoded.
    assert read["extrinsics"] == [
        {"extrinsic_hash": "0x" + hashlib.blake2b(raw, digest_size=32).hexdigest(), "bytes": "0x" + raw.hex()}
        for raw in (_TIME, _THEIRS)]
    # Every event, with the extrinsic it belongs to, None for one that belongs to none.
    assert read["events"] == [
        {"index": None, "module": "SubtensorModule", "event": "EpochRan", "attributes": {"netuid": 81}},
        {"index": 0, "module": "System", "event": "ExtrinsicSuccess", "attributes": {}},
        {"index": 1, "module": "SubtensorModule", "event": "StakeTransferred",
         "attributes": [COLLECTOR, PAYER, COLLECTOR_HOT, 81, 81, 5]}]
    # Both are asked at the block's hash, which the read names, with the hash of its parent.
    block_hash = f"0x{10:064x}"
    assert sorted(node.requests, key=str) == sorted([("chain_getBlock", [block_hash]), ("events", block_hash)], key=str)
    assert (read["hash"], read["parent_hash"]) == (block_hash, f"0x{9:064x}")


def test_a_block_read_names_its_hash_and_its_parents_in_lower_case_hex():
    node = _Node(body=_kept(_TIME, parent=tuple(range(32))), events=[_SET], hashes={10: "0x" + "AB" * 32})
    read = asyncio.run(_chain(node).block_read(10))
    assert (read["hash"], read["parent_hash"]) == ("0x" + "ab" * 32, "0x" + bytes(range(32)).hex())
    assert asyncio.run(_chain(node).block_hash(10)) == "0x" + "ab" * 32


@pytest.mark.parametrize("given", ["0x10", "0x" + "zz" * 32, "0x" + "ab" * 33])
def test_a_block_whose_hash_is_not_one_is_not_read(given):
    node = _Node(body=_kept(_TIME), events=[_SET], hashes={10: given})
    with pytest.raises(po.ChainReadError, match=f"the node's hash for block 10 is not one: {re.escape(repr(given))}"):
        asyncio.run(_chain(node).block_read(10))
    assert node.requests == []
    with pytest.raises(po.ChainReadError, match="the node's hash for block 10 is not one"):
        asyncio.run(_chain(node).block_hash(10))


@pytest.mark.parametrize(("body", "events", "why"), [
    (None, [_SET], "block 10 could not be read as the node keeps it"),
    ({"result": None}, [_SET], "block 10 could not be read as the node keeps it"),
    ({"result": {"block": None}}, [_SET], "block 10 could not be read as the node keeps it"),
    ({"result": {"block": {"extrinsics": ["0x0401"]}}}, [_SET], "block 10 could not be read as the node keeps it"),
    (_kept(_TIME, number="0xb"), [_SET], "block 10 could not be read as the node keeps it"),
    (_kept(_TIME, number="ten"), [_SET], "block 10 could not be read as the node keeps it"),
    (_kept(), [_SET], "block 10 could not be read as the node keeps it"),
    (_kept(_TIME, b""), [_SET], "block 10 could not be read as the node keeps it"),
    ({"result": {"block": {"header": {"number": "0xa"}, "extrinsics": ["0x04zz"]}}}, [_SET],
     "block 10 could not be read as the node keeps it"),
    ({"result": {"block": {"header": {"number": "0xa"}, "extrinsics": "0x0401"}}}, [_SET],
     "block 10 could not be read as the node keeps it"),
    # A node that has dropped a block's state answers with no events.
    (_kept(_TIME), [], "the events of block 10 could not be read"),
    (_kept(_TIME), None, "the events of block 10 could not be read"),
    (_kept(_TIME), ["an event"], "an event of block 10 reads 'an event'"),
    (_kept(_TIME), [{**_SET, "extrinsic_idx": 1}], "an event of block 10 belongs to extrinsic 1, which the block "
                                                   "does not hold"),
    (_kept(_TIME), [{**_SET, "extrinsic_idx": -1}], "belongs to extrinsic -1"),
    (_kept(_TIME, _THEIRS), [{**_SET, "extrinsic_idx": True}], "belongs to extrinsic True"),
    (_kept(_TIME), [{**_SET, "extrinsic_idx": "0"}], "belongs to extrinsic '0'"),
    # A header that names no parent the scan can link the block to.
    (_kept(_TIME, parent=None), [_SET], "block 10's header names no parent hash that can be read"),
    (_kept(_TIME, parent="0x12"), [_SET], "block 10's header names no parent hash that can be read"),
])
def test_a_block_that_does_not_read_whole_is_refused_not_scanned(body, events, why):
    with pytest.raises(po.ChainReadError) as refused:
        asyncio.run(_chain(_Node(body=body, events=events)).block_read(10))
    assert why in str(refused.value)


@pytest.mark.parametrize("where", ["hash", "body", "events", "storage"])
def test_a_read_the_node_refuses_for_its_rate_limit_is_chain_rate_limited(where):
    from async_substrate_interface.errors import SubstrateRequestException

    limited = SubstrateRequestException("Historical work rate limit exceeded")

    class Limited(_Node):
        async def get_block_hash(self, number):
            if where == "hash":
                raise limited
            return await super().get_block_hash(number)

        async def rpc_request(self, method, params):
            if (where, method) in (("body", "chain_getBlock"), ("storage", "state_getStorage")):
                raise limited
            return await super().rpc_request(method, params)

        async def get_events(self, block_hash=None):
            if where == "events":
                raise limited
            return await super().get_events(block_hash)

    chain = _chain(Limited(body=_kept(_TIME), events=[_SET]))
    read = chain.payer_announcements(42) if where == "storage" else chain.block_read(10)
    with pytest.raises(po.ChainRateLimited, match="the node refused the read for its rate limit: Historical work "
                                                  "rate limit exceeded") as refused:
        asyncio.run(read)
    assert refused.value.__cause__ is limited and isinstance(refused.value, po.ChainReadError)


def test_a_node_error_that_is_not_its_rate_limit_is_not_a_read_to_wait_out():
    from async_substrate_interface.errors import SubstrateRequestException

    other = SubstrateRequestException("Client error: Execution failed: Other: Exhausted resources")

    class Failing(_Node):
        async def rpc_request(self, method, params):
            if method == "chain_getBlock":
                raise other
            return await super().rpc_request(method, params)

    with pytest.raises(SubstrateRequestException) as raised:
        asyncio.run(_chain(Failing(body=_kept(_TIME), events=[_SET])).block_read(10))
    assert raised.value is other and not isinstance(raised.value, po.ChainRateLimited)


def test_a_block_the_node_has_no_hash_for_is_not_read_whole():
    node = _Node(body=_kept(_TIME), events=[_SET], hashes={10: None})
    with pytest.raises(po.ChainReadError, match="the node has no hash for block 10"):
        asyncio.run(_chain(node).block_read(10))
    assert node.requests == []


# -- the proxy calls of an extrinsic, as the scan attributes an execution ------------------------------------------------


def _call(module, function, **args):
    return {"call_module": module, "call_function": function,
            "call_args": [{"name": name, "value": value} for name, value in args.items()]}


def _scale(value):
    """What the fake runtime encodes a call to."""
    return b"call:" + json.dumps(value, sort_keys=True, default=str).encode()


def _plain(value):
    if isinstance(value, dict) and "call_module" in value:
        return {"call_module": value["call_module"], "call_function": value["call_function"],
                "call_args": {a["name"]: _plain(a["value"]) for a in value["call_args"]}}
    return [_plain(item) for item in value] if isinstance(value, list) else value


def _bytes_of(call):
    return _scale(_plain(call))


def _decoded(call):
    """A call as the decoder gives it: with its index, a hash of its own, and each argument's type."""
    if isinstance(call, list):
        return [_decoded(item) for item in call]
    if not isinstance(call, dict) or "call_module" not in call:
        return call
    return {**call, "call_index": "0x1000", "call_hash": "0x" + "ee" * 32,
            "call_args": [{**a, "type": "RuntimeCall", "value": _decoded(a["value"])} for a in call["call_args"]]}


def _call_hash(call):
    return "0x" + hashlib.blake2b(_bytes_of(call), digest_size=32).hexdigest()


class _Decoding(_Substrate):
    """A node whose runtime encodes a decoded call back to its bytes; one of the pallet ``Unknown`` or
    ``Unencodable`` it cannot."""

    async def init_runtime(self, block_hash=None):
        runtime = await super().init_runtime(block_hash)
        types = runtime.runtime_config

        def scale(name, *data, metadata=None):
            if name == "Extrinsic":
                return types.create_scale_object(name, *data, metadata=metadata)
            assert name == "Call" and metadata is runtime.metadata

            def encode(value):
                if value["call_module"] == "Unknown":
                    raise ValueError("no such call in this runtime")
                if value["call_module"] == "Unencodable":
                    raise NotImplementedError("the encoder does not take this call")
                if "call_index" in json.dumps(value) or not isinstance(value["call_args"], dict):
                    raise NotImplementedError("the encoder takes a call as module, function and arguments by name")
                return SimpleNamespace(data=_scale(value))
            return SimpleNamespace(encode=encode)

        runtime.runtime_config = SimpleNamespace(type_registry=types.type_registry, create_scale_object=scale)
        return runtime


INNER = _call("SubtensorModule", "transfer_stake", destination_coldkey=PAYER, hotkey=COLLECTOR_HOT, origin_netuid=81,
              destination_netuid=81, alpha_amount=5)
OTHER_INNER = _call("Balances", "transfer_keep_alive", dest=PAYER, value=7)


def _proxy_calls(call, *, raw=None, signer=PAYER, index=0, digest=None):
    raw = b"\x84 signed " + (raw if raw is not None else _bytes_of(INNER))
    extrinsic = SimpleNamespace(data=SimpleNamespace(data=bytearray(raw)), value={"address": signer, "call": call},
                                extrinsic_hash=hashlib.blake2b(raw, digest_size=32).digest() if digest is None
                                else digest)
    chain = _chain(_Decoding(blocks={10: {"extrinsics": [extrinsic], "header": {"hash": "0x10"}}}))
    return asyncio.run(chain.proxy_calls(10, index))


def test_a_proxy_call_is_attributed_to_the_account_it_runs_for_with_the_hash_of_the_call_it_runs():
    assert _proxy_calls(_call("Proxy", "proxy", real={"Id": COLLECTOR_PUBLIC}, force_proxy_type=None, call=INNER)) == [
        {"call": "Proxy.proxy", "real": COLLECTOR, "delegate": PAYER, "call_hash": _call_hash(INNER)}]
    # An announced call names its delegate; whoever signs it.
    assert _proxy_calls(_call("Proxy", "proxy_announced", delegate=PAYER, real=COLLECTOR, force_proxy_type=None,
                              call=INNER), signer="5Stranger") == [
        {"call": "Proxy.proxy_announced", "real": COLLECTOR, "delegate": PAYER, "call_hash": _call_hash(INNER)}]
    # One whose delegate does not read names none: its signer is not its delegate.
    assert _proxy_calls(_call("Proxy", "proxy_announced", delegate=7, real=COLLECTOR, force_proxy_type=None,
                              call=INNER), signer="5Stranger") == [
        {"call": "Proxy.proxy_announced", "real": COLLECTOR, "delegate": None, "call_hash": _call_hash(INNER)}]


def test_nested_proxy_calls_are_told_inner_first_and_a_batchs_in_its_order():
    middle = _call("Proxy", "proxy", real=COLLECTOR, force_proxy_type=None, call=INNER)
    nested = _call("Proxy", "proxy", real=PAYER, force_proxy_type=None, call=middle)
    # The runtime's bytes of a call hold those of the call it nests.
    assert _proxy_calls(nested, raw=_bytes_of(middle) + _bytes_of(INNER), signer="5Stranger") == [
        {"call": "Proxy.proxy", "real": COLLECTOR, "delegate": PAYER, "call_hash": _call_hash(INNER)},
        {"call": "Proxy.proxy", "real": PAYER, "delegate": "5Stranger", "call_hash": _call_hash(middle)}]
    second = _call("Proxy", "proxy", real=PAYER, force_proxy_type=None, call=OTHER_INNER)
    for batch in ("batch", "batch_all", "force_batch"):
        calls = [_call("Proxy", "proxy", real=COLLECTOR, force_proxy_type=None, call=INNER), OTHER_INNER, second]
        assert _proxy_calls(_call("Utility", batch, calls=calls), raw=_bytes_of(INNER) + _bytes_of(OTHER_INNER)) == [
            {"call": "Proxy.proxy", "real": COLLECTOR, "delegate": PAYER, "call_hash": _call_hash(INNER)},
            {"call": "Proxy.proxy", "real": PAYER, "delegate": PAYER, "call_hash": _call_hash(OTHER_INNER)}]
    # A call that nests none runs no proxy call.
    assert _proxy_calls(OTHER_INNER) == []


def test_a_nested_call_is_hashed_from_its_own_bytes_not_from_the_hash_the_decoder_gives_it():
    """The decoder gives each call it decodes an index, a hash and its arguments' types; the encoder takes none of
    them, at any depth, and the hash the decoder gives a nested call is not its own when anything follows it."""
    first = _call("Proxy", "proxy", real=COLLECTOR, force_proxy_type="Staking", call=INNER)
    second = _call("Proxy", "proxy", real=PAYER, force_proxy_type="Staking", call=OTHER_INNER)
    outer = _call("Proxy", "proxy", real=PAYER, force_proxy_type="Any",
                  call=_call("Utility", "force_batch", calls=[first, second]))
    raw = b"".join(_bytes_of(c) for c in (outer, first, INNER, second, OTHER_INNER,
                                           _call("Utility", "force_batch", calls=[first, second])))
    assert _proxy_calls(_decoded(outer), raw=raw, signer="5Stranger") == [
        {"call": "Proxy.proxy", "real": COLLECTOR, "delegate": PAYER, "call_hash": _call_hash(INNER)},
        {"call": "Proxy.proxy", "real": PAYER, "delegate": PAYER, "call_hash": _call_hash(OTHER_INNER)},
        {"call": "Proxy.proxy", "real": PAYER, "delegate": "5Stranger",
         "call_hash": _call_hash(_call("Utility", "force_batch", calls=[first, second]))}]


@pytest.mark.parametrize("call, raw", [
    # A call of another pallet that runs a call for an account: its origin cannot be followed.
    (_call("Utility", "as_derivative", index=0, call=_call("Proxy", "proxy", real=COLLECTOR, call=INNER)), None),
    (_call("Multisig", "as_multi_threshold_1", other_signatories=[], call=INNER), None),
    (_call("Utility", "batch", calls=[_call("Sudo", "sudo", call=INNER)]), None),
    # A proxy call whose account is not one, or whose call is not one.
    (_call("Proxy", "proxy", real=5, call=INNER), None),
    (_call("Proxy", "proxy", real=COLLECTOR, call="0x1234"), None),
    (_call("Proxy", "proxy", call=INNER), None),
    # A call the runtime does not encode back, or whose bytes the extrinsic does not hold.
    (_call("Proxy", "proxy", real=COLLECTOR, call=_call("Unknown", "call")), None),
    (_call("Proxy", "proxy", real=COLLECTOR, call=_call("Unencodable", "call")), None),
    (_call("Proxy", "proxy", real=COLLECTOR, call=INNER), b"other bytes"),
    (_call("Utility", "batch", calls="not a list"), None),
    # A batch one of whose calls the decoder left as bytes: what it runs cannot be read.
    (_call("Utility", "batch_all", calls=[_call("Proxy", "proxy", real=COLLECTOR, call=INNER), "0x0700"]), None),
    # A call of another pallet that runs a list of calls.
    (_call("Scheduler", "schedule_batch", when=10, calls=[_call("Proxy", "proxy", real=COLLECTOR, call=INNER)]), None),
], ids=["as_derivative", "multisig", "sudo in a batch", "real not an account", "call not a call", "no real",
        "not encoded back", "the encoder's own refusal", "not in the bytes", "calls not a list", "a call in a batch not decoded",
        "a list of calls in another pallet"])
def test_an_extrinsic_whose_proxy_calls_cannot_be_attributed_reads_as_none(call, raw):
    assert _proxy_calls(call, raw=raw) is None


def test_an_extrinsic_that_is_not_the_one_its_hash_names_is_refused_and_one_out_of_the_block_is_none():
    with pytest.raises(po.ChainReadError, match="extrinsic 0 of block 10 does not read as the bytes its hash is of"):
        _proxy_calls(_call("Proxy", "proxy", real=COLLECTOR, call=INNER), digest=b"\x00" * 32)
    assert _proxy_calls(_call("Proxy", "proxy", real=COLLECTOR, call=INNER), index=1) is None
    assert _proxy_calls(_call("Proxy", "proxy", real=COLLECTOR, call=INNER), index=-1) is None


def test_a_32_entry_list_of_non_bytes_is_not_an_account():
    """A subnet with 32 UIDs emits ``IncentiveAlphaEmittedToMiners`` with 32 emission amounts: read as a public key,
    the scan raised ``bytes must be in range(0, 256)`` on every run from block 9691073 (netuid 136, 2026-12-10)."""
    from reliquary.ledger.payout_chain import normalize_event, ss58

    emissions = [0] * 24 + [118799999640] + [0] * 7
    assert ss58(emissions) == emissions
    assert ss58(list(range(32))).startswith("5")
    event = {"module_id": "SubtensorModule", "event_id": "IncentiveAlphaEmittedToMiners",
             "attributes": {"netuid": 136, "emissions": emissions}}
    normalized = normalize_event(event)
    assert normalized is not None
