"""The archive node the payout commands read, and the second one they turn to (``reliquary.ledger.archive_node``)."""
import asyncio
import contextlib
import json
import logging
import time
from datetime import datetime, timezone

import bittensor as bt
import pytest
from async_substrate_interface.errors import SubstrateRequestException

from reliquary.ledger import archive_node as an
from reliquary.ledger import cli, payout, plan_check

KEY = "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0"
SECOND = f"wss://bittensor.provider.example/ws?apikey={KEY}"
HEAD = "0x" + "ab" * 32


class _Connection:
    def __init__(self):
        self.sent, self.answers = [], {}

    async def send(self, payload):
        self.sent.append((asyncio.get_running_loop().time(), payload))
        return len(self.sent)

    async def send_batch(self, payloads):
        return [await self.send(payload) for payload in payloads]

    async def retrieve(self, item_id):
        return self.answers.get(item_id)


class _Node:
    """A node as the SDK opens it: its last final block is ``age`` seconds old. ``fails``: what its opening raises;
    ``silent``: it never answers."""

    def __init__(self, age=0.0, *, fails=None, silent=False):
        self.age, self.fails, self.silent = age, fails, silent
        self.substrate, self.ws, self.chain_endpoint = self, _Connection(), "as the SDK names it"
        self.opened = self.closed = 0

    async def initialize(self):
        self.opened += 1
        if self.silent:
            await asyncio.Event().wait()
        if self.fails is not None:
            raise self.fails

    async def close(self):
        self.closed += 1

    async def get_chain_finalised_head(self):
        return HEAD

    async def get_block_number(self, block_hash):
        return 9_696_000

    async def get_block_hash(self, number):
        return HEAD

    async def get_timestamp(self, block_hash=None):
        return datetime.fromtimestamp(time.time() - self.age, tz=timezone.utc)


def _opened(monkeypatch, first, second=None, *, network="archive"):
    """(the node ``opened`` gives or what it raises, what it says), with ``second`` behind the address named; None: no
    address is named."""
    nodes, said = {"archive": first, "finney": first, "wss://a.node": first, SECOND: second}, []
    if second is None:
        monkeypatch.setenv(an.ARCHIVE_BACKUP_VARIABLE, "  ")
    else:
        monkeypatch.setenv(an.ARCHIVE_BACKUP_VARIABLE, SECOND + "\n")
    monkeypatch.setattr(bt, "AsyncSubtensor", lambda network: nodes[network])
    try:
        found = asyncio.run(an.opened(network, said.append))
    except Exception as exc:
        found = exc
    assert KEY not in json.dumps([said, str(found)]) and SECOND not in json.dumps([said, str(found)])
    return found, said


def test_with_no_second_node_named_the_first_is_opened_whatever_its_age(monkeypatch):
    first = _Node(age=12_000)
    assert _opened(monkeypatch, first) == (first, []) and (first.opened, first.closed) == (1, 0)
    failing = _Node(fails=ConnectionError("refused"))
    found, said = _opened(monkeypatch, failing)
    assert found is failing.fails and said == []


@pytest.mark.parametrize("network", ["finney", "wss://a.node"])
def test_only_the_archive_node_has_a_second_one(monkeypatch, network):
    first, second = _Node(age=12_000), _Node()
    assert _opened(monkeypatch, first, second, network=network) == (first, []) and second.opened == 0


@pytest.mark.parametrize("age", [0, 60, an.ARCHIVE_LATE_SECONDS - 5])
def test_the_first_is_read_while_its_last_final_block_is_recent(monkeypatch, age):
    first, second = _Node(age=age), _Node()
    assert _opened(monkeypatch, first, second) == (first, [])
    assert (first.closed, second.opened) == (0, 0)


def test_a_late_first_node_leaves_the_second_to_be_read_at_its_pace(monkeypatch):
    first, second = _Node(age=12_300), _Node(age=45)
    plain = second.ws.send
    found, said = _opened(monkeypatch, first, second)
    assert found is second and (first.closed, second.closed) == (1, 0)
    assert said == ["the archive node has a last final block 205 min old: the second one is read, which has a last "
                    "final block 1 min old"]
    # Its requests are paced, and the SDK says its name where it would say its address.
    assert second.ws.send != plain and second.chain_endpoint == an.BACKUP_NAME
    assert first.ws.send == _Connection.send.__get__(first.ws)


@pytest.mark.parametrize("first, why", [
    (_Node(fails=ConnectionError()), "ConnectionError: no message"),
    (_Node(fails=SubstrateRequestException("Internal error")), "SubstrateRequestException: Internal error"),
    (_Node(silent=True), "TimeoutError: no message"),
])
def test_a_first_node_that_does_not_answer_leaves_the_second_to_be_read(monkeypatch, first, why):
    monkeypatch.setattr(an, "CHOICE_TIMEOUT_SECONDS", 0.2)
    second = _Node(age=45)
    found, said = _opened(monkeypatch, first, second)
    assert found is second and (first.closed, second.closed) == (1, 0)
    assert said == [f"the archive node could not be read ({why}): the second one is read, which has a last final block "
                    "1 min old"]


@pytest.mark.parametrize("second, why", [
    (_Node(fails=ConnectionError(f"refused at {SECOND}, key {KEY}")),
     "could not be read (ConnectionError: refused at <the second archive node>, key <key>)"),
    # The chain itself stopped: the second node is no better. It is one second older here, because these nodes date
    # their block as they answer: with equal ages, the one that takes longer to answer would look newer.
    (_Node(age=12_301), "has a last final block 205 min old"),
])
def test_a_late_first_node_is_still_read_when_the_second_is_no_better(monkeypatch, second, why):
    first = _Node(age=12_300)
    found, said = _opened(monkeypatch, first, second)
    assert found is first and (first.closed, second.closed) == (0, 1)
    assert said == [f"the archive node has a last final block 205 min old, and is read all the same: the second {why}"]


def test_two_nodes_that_fail_are_both_said(monkeypatch):
    first, second = _Node(fails=ConnectionError("down")), _Node(fails=PermissionError("HTTP 401"))
    found, said = _opened(monkeypatch, first, second)
    assert isinstance(found, an.ArchiveUnavailable) and said == [] and (first.closed, second.closed) == (1, 1)
    assert str(found) == ("neither archive node can be read: the first could not be read (ConnectionError: down); the "
                          "second could not be read (PermissionError: HTTP 401)")


def test_a_pass_sends_nothing_through_the_second_node(monkeypatch):
    monkeypatch.setenv(an.ARCHIVE_BACKUP_VARIABLE, SECOND)
    monkeypatch.setattr(bt, "AsyncSubtensor", lambda network: _Node())
    read = {"netuid": 81, "collector_coldkey": "5Cold", "collector_hotkey": "5Hot", "payer": "5Payer"}
    assert cli._payout_chain(an.backup_node(), **read).send_on == "finney"
    assert cli._payout_chain(_Node(), **read, retry_bad_proof=True).send_on is None


def test_the_payout_commands_open_their_node_there_and_say_the_choice(monkeypatch, capsys):
    first, second = _Node(age=12_300), _Node(age=45)
    nodes = {"archive": first, SECOND: second}
    monkeypatch.setenv(an.ARCHIVE_BACKUP_VARIABLE, SECOND)
    monkeypatch.setattr(bt, "AsyncSubtensor", lambda network: nodes[network])
    assert asyncio.run(cli._subtensor("archive")) is second
    printed = capsys.readouterr()
    assert printed.out == "" and "the second one is read" in printed.err and KEY not in printed.err


# --- the pace -----------------------------------------------------------------------------------------------------------

def test_requests_are_sent_no_faster_than_the_pace_in_their_order():
    async def run():
        node = _Node()
        an.pace(node, 50.0)
        loop = asyncio.get_running_loop()
        began = loop.time()
        await asyncio.gather(*(node.ws.send(number) for number in range(4)))
        await node.ws.send_batch([4, 5])
        await node.ws.send(6)
        await asyncio.sleep(0.1)
        # An idle connection sends at once.
        idle = loop.time()
        await node.ws.send(7)
        return began, idle, node.ws.sent

    began, idle, sent = asyncio.run(run())
    assert [payload for _, payload in sent] == list(range(8))
    at = [moment - began for moment, _ in sent]
    for moment, least in zip(at, (0, 0.02, 0.04, 0.06, 0.08, 0.08, 0.12)):
        assert moment >= least - 0.002, at
    assert sent[-1][0] - idle < 0.02


def test_a_request_given_up_while_it_waits_is_never_sent():
    async def run():
        node = _Node()
        an.pace(node, 5.0)
        await node.ws.send("sent")
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(node.ws.send("given up"), timeout=0.01)
        await node.ws.send("next")
        return [payload for _, payload in node.ws.sent]

    assert asyncio.run(run()) == ["sent", "next"]


def test_the_sdks_own_node_is_paced_and_never_names_its_address(monkeypatch):
    # The SDK's object itself, not opened: the attributes ``backup_node`` replaces are the ones it sends through.
    from async_substrate_interface.async_substrate import Websocket

    monkeypatch.setenv(an.ARCHIVE_BACKUP_VARIABLE, SECOND)
    node = an.backup_node()
    connection = node.substrate.ws
    assert isinstance(connection, Websocket) and connection.ws_url == SECOND
    assert {"send", "send_batch", "retrieve"} <= set(vars(connection))
    assert KEY not in f"{node} {node!r}" and an.BACKUP_NAME in str(node)


def test_the_pace_leaves_room_for_the_host_and_the_watch_at_once(monkeypatch):
    # The provider's free plan, 2026-12-11: 40 requests a second for the key they share.
    for unset in (None, "", "  "):
        monkeypatch.delenv(an.BACKUP_RATE_VARIABLE, raising=False)
        if unset is not None:
            monkeypatch.setenv(an.BACKUP_RATE_VARIABLE, unset)
        assert 2 * an.backup_rate() == 2 * an.BACKUP_REQUESTS_PER_SECOND <= 40


def test_the_second_node_is_asked_at_the_rate_given(monkeypatch):
    # A provider's public address takes less than its free plan: the pace is the environment's.
    node, paces = _Node(), []
    monkeypatch.setenv(an.ARCHIVE_BACKUP_VARIABLE, SECOND)
    monkeypatch.setenv(an.BACKUP_RATE_VARIABLE, " 4.5\n")
    monkeypatch.setattr(bt, "AsyncSubtensor", lambda network: node)
    monkeypatch.setattr(an, "pace", lambda subtensor, per_second: paces.append((subtensor, per_second)))
    assert an.backup_node() is node and paces == [(node, 4.5)]


@pytest.mark.parametrize("rate", ["0", "-1", "nan", "inf", "fast", "4,5", SECOND])
def test_a_rate_that_is_not_one_leaves_the_first_node_to_be_read(monkeypatch, rate):
    # Never asked at a guess. What the variable holds is not said: ``_opened`` checks it for the address and the key.
    monkeypatch.setenv(an.BACKUP_RATE_VARIABLE, rate)
    first, second = _Node(age=12_300), _Node()
    found, said = _opened(monkeypatch, first, second)
    assert found is first and second.opened == 0
    assert said == ["the archive node has a last final block 205 min old, and is read all the same: the second could "
                    "not be read (ValueError: PAYOUT_ARCHIVE_BACKUP_RATE is not a number of requests a second above 0)"]


# --- the key -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("address, keys", [
    (SECOND, [KEY]), ("wss://n.provider.example/0f1e2d3c4b5a6978", ["0f1e2d3c4b5a6978"]),
    ("wss://n.provider.example:443/ws", []), ("", []), (None, []),
])
def test_a_key_is_found_where_an_address_holds_it(monkeypatch, address, keys):
    monkeypatch.delenv(an.ARCHIVE_BACKUP_VARIABLE, raising=False)
    if address is not None:
        monkeypatch.setenv(an.ARCHIVE_BACKUP_VARIABLE, address)
    assert an.backup_keys() == keys
    text = f"GET {address} failed (apikey {KEY})"
    for key in keys:
        assert key not in an.masked(text) and key not in plan_check.redact(text)
    if not keys:
        assert KEY in an.masked(text)


def test_the_key_is_taken_out_of_the_second_nodes_errors_as_they_come_in(monkeypatch):
    monkeypatch.setenv(an.ARCHIVE_BACKUP_VARIABLE, SECOND)
    node = _Node()
    read = {"jsonrpc": "2.0", "id": "b", "result": {"block": KEY}}
    node.ws.answers = {"a": {"id": "a", "error": {"code": -32029, "message": f"key {KEY}: \"Too Many\" at {SECOND}"}},
                       "b": read}
    an.mask_errors(node)
    assert asyncio.run(node.ws.retrieve("a")) == {
        "id": "a", "error": {"code": -32029, "message": 'key <key>: "Too Many" at <the second archive node>'}}
    # What the chain says is not touched, and no answer yet is no answer.
    assert asyncio.run(node.ws.retrieve("b")) is read and asyncio.run(node.ws.retrieve("c")) is None


@pytest.mark.parametrize("cut", ["closed", "dropped"])
def test_a_cut_connection_is_logged_without_the_address(monkeypatch, caplog, cut):
    """The SDK's own node and connection, cut on its first request by a real server: it opens another and asks again.
    Nothing the SDK, its client or the socket library logs holds the address or the key, with all three at DEBUG."""
    from websockets.asyncio.server import serve

    asked = []

    async def answer(connection):
        async for message in connection:
            asked.append((connection.request.path, json.loads(message)["method"]))
            if len(asked) == 1:
                if cut == "closed":
                    await connection.close(code=1011, reason=f"past the limit of {KEY}")
                else:
                    connection.transport.abort()
                return
            await connection.send(json.dumps({"jsonrpc": "2.0", "id": json.loads(message)["id"], "result": "0x01"}))

    async def run():
        async with serve(answer, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setenv(an.ARCHIVE_BACKUP_VARIABLE, f"ws://127.0.0.1:{port}/ws?apikey={KEY}")
            async with an.backup_node().substrate.ws as connection:
                item = await connection.send({"jsonrpc": "2.0", "method": "chain_getBlockHash", "params": [1]})
                for _ in range(500):
                    if (found := await connection.retrieve(item)) is not None:
                        break
                    await asyncio.sleep(0.01)
                await connection.shutdown()
                return found

    for library in ("bittensor", "async_substrate_interface", "websockets"):
        monkeypatch.setattr(logging.getLogger(library), "level", logging.DEBUG)
        # The SDK's own logger hands nothing to the root one.
        monkeypatch.setattr(logging.getLogger(library), "handlers", [caplog.handler])
        monkeypatch.setattr(logging.getLogger(library), "propagate", False)
    caplog.set_level(logging.DEBUG)
    assert asyncio.run(run())["result"] == "0x01"
    assert asked == [(f"/ws?apikey={KEY}", "chain_getBlockHash")] * 2, "asked again on a second connection"
    assert KEY not in caplog.text and "apikey" not in caplog.text


def test_a_receipt_quotes_a_nodes_error_without_the_key(monkeypatch, tmp_path):
    # Receipts are public, and never rewritten: what the provider answers may name the key it refused.
    monkeypatch.setenv(an.ARCHIVE_BACKUP_VARIABLE, SECOND)
    receipt = {"pass_day": "2026-12-11", "mode": "execute", "as_of": 1_796_000_000.0,
               "stopped": f"the pass raised SubstrateRequestException('the key {KEY} is past its daily limit')",
               "batches": [{"detail": f"refused by the node's transaction pool, never sent: {SECOND}"}]}
    written = payout.write_receipt(receipt, tmp_path).read_text()
    assert KEY not in written and json.loads(written) == {
        **receipt, "stopped": "the pass raised SubstrateRequestException('the key <key> is past its daily limit')",
        "batches": [{"detail": "refused by the node's transaction pool, never sent: <the second archive node>"}]}
    monkeypatch.delenv(an.ARCHIVE_BACKUP_VARIABLE)
    assert json.loads(payout.write_receipt(receipt, tmp_path).read_text()) == receipt
