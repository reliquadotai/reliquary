"""The scan of the collector's coldkey: every finalized block read once, by hash, linked to the one before it, from
the first block an open batch needs to the head; what those blocks hold of the collector kept in the journal; and
what a pass reads there before it signs an execution."""

from __future__ import annotations

import asyncio
import json

import pytest

from reliquary.ledger import payout as po
from reliquary.ledger import payout_scan as ps

def _account(seed):
    from scalecodec.utils.ss58 import ss58_encode

    return ss58_encode(bytes([seed]) * 32, ss58_format=42)


COLLECTOR, PAYER, OTHER = _account(1), _account(2), _account(3)
COLD_A, COLD_B, COLD_Z = _account(10), _account(11), _account(12)
CALL_HASH = "0x" + "c1" * 32
OK, ERR = {"Ok": ()}, {"Err": {"Module": {"index": 7, "error": "0x09000000"}}}


def _hash(number):
    return f"0x{number:064x}"


def _sent(origin, to, amount=5, name="StakeTransferred"):
    fields = [origin, to, "5Hot", 81, 81, amount] if name == "StakeTransferred" else \
        [origin, to, "5Hot", "5HotB", 81, 81, amount]
    return {"module": "SubtensorModule", "event": name, "attributes": fields}


def _executed(result=OK):
    return {"module": "Proxy", "event": "ProxyExecuted", "attributes": {"result": result}}


class ScanChain:
    """A finalized chain read block by block. A block's hash is its number's unless ``hashes`` says otherwise;
    its parent is the hash of the block before it unless ``parents`` says otherwise. ``events``: each block's
    events, with the index of the extrinsic they belong to; ``decoded``: the proxy calls an extrinsic decodes to
    (none unless said, None for one that does not decode)."""

    def __init__(self, head=1_000):
        self.head = head
        self.events: dict[int, list[tuple[int | None, dict]]] = {}
        self.hashes: dict[int, str] = {}
        self.parents: dict[int, str] = {}
        self.unread: set[int] = set()
        self.decoded: dict[tuple[int, int], list | None] = {}
        self.read: list[int] = []
        self.asked: list[tuple[int, int]] = []
        self.limited = 0
        # The payer's announcements: (the block it was made in, the block it left the chain in or None, the
        # account it is for, its call's hash). The batch's own stands from block 900.
        self.announced: list[tuple[int, int | None, str, str]] = [(900, None, COLLECTOR, CALL_HASH)]
        self.ahead: list[int] = []          # the finalized heads the node reads next, one per read

    def hash_of(self, number):
        return self.hashes.get(number, _hash(number))

    def add(self, number, *events, index=0):
        self.events.setdefault(number, []).extend((index, event) for event in events)

    async def finalized_block(self):
        if self.ahead:
            self.head = self.ahead.pop(0)
        return self.head

    async def payer_announcements(self, block):
        return [{"real": real, "call_hash": call_hash, "height": height}
                for height, gone, real, call_hash in self.announced if height <= block and (gone is None or block < gone)]

    async def block_hash(self, number):
        return self.hash_of(number)

    async def block_read(self, number):
        assert number <= self.head, f"block {number} is past the finalized head {self.head}"
        if self.limited:
            self.limited -= 1
            raise po.ChainRateLimited("Historical work rate limit exceeded")
        if number in self.unread:
            raise po.ChainReadError(f"block {number} could not be fetched")
        self.read.append(number)
        held = self.events.get(number, [])
        count = max([1] + [index + 1 for index, _ in held if index is not None])
        return {"hash": self.hash_of(number), "parent_hash": self.parents.get(number, self.hash_of(number - 1)),
                "extrinsics": [{"extrinsic_hash": f"0x{number:032x}{i:032x}", "bytes": "0x00"} for i in range(count)],
                "events": [{"index": index, **event} for index, event in held]}

    async def proxy_calls(self, number, index):
        self.asked.append((number, index))
        return self.decoded.get((number, index), [])


@pytest.fixture()
def journal(tmp_path):
    handle = po.Journal(tmp_path / "payer.sqlite")
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal", payer=PAYER)
    yield handle
    handle.close()


def _config(collector=COLLECTOR):
    return po.PayoutConfig(netuid=81, collector_coldkey=collector, collector_hotkey="5Hot", payer=PAYER,
                           payer_delay=7_200)


def _open(journal, batch_id, announced_block, *, state=po.BATCH_ANNOUNCED, extrinsic_hash=None, transfers=(),
          block_number=None):
    """A batch of the journal, as its row holds it."""
    with journal._transaction() as db:
        db.execute("INSERT INTO payout_batches(batch_id, pass_day, state, transfers, extrinsic_hash, announced_block, "
                   "block_number, created_at, updated_at) VALUES(?,?,?,?,?,?,?,0,0)",
                   (batch_id, "2026-12-05", state, json.dumps(list(transfers)), extrinsic_hash, announced_block,
                    block_number))


def _landed_in_its_log(journal, batch_id, block):
    """A batch whose row names no block, and whose log keeps the announcement that landed in ``block``."""
    _open(journal, batch_id, None)
    with journal._transaction() as db:
        db.execute("UPDATE payout_batches SET call_hash=? WHERE batch_id=?", (CALL_HASH, batch_id))
        db.execute("INSERT INTO payout_extrinsics(batch_id, stage, outcome, nonce, spent, extrinsic_hash, block_number, "
                   "at) VALUES(?,?,?,?,?,?,?,0)", (batch_id, po.STAGE_ANNOUNCE, "landed", 1, 1, "0x" + "ab" * 32, block))


def _batch(announced_block=900, *, to=(COLD_A, COLD_B), call_hash=CALL_HASH, payer=PAYER):
    return {"batch_id": "b1", "announced_block": announced_block, "call_hash": call_hash, "payer": payer,
            "transfers": [{"coldkey": c, "amount_rao": 10, "obligation_ids": [c]} for c in to]}


def _scan(journal, chain, **kwargs):
    return asyncio.run(ps.scan(journal, chain, _config(), **kwargs))


def _kinds(journal, first=0, last=10**9, collector=COLLECTOR):
    return [(f["block_number"], f["event_index"], f["kind"]) for f in ps.findings(journal, collector, first, last)]


# -- the cursor -----------------------------------------------------------------------------------------------------


def test_a_first_scan_with_no_open_batch_reads_the_head_and_holds_it(journal):
    chain = ScanChain(head=1_000)
    done = _scan(journal, chain)
    assert chain.read == [1_000]
    assert ps.coverage(journal, COLLECTOR) == ps.Coverage(1_000, _hash(1_000), 1_000, _hash(1_000))
    assert done["caught_up"] and (done["read_back"], done["read_forward"]) == (0, 0)


def test_a_first_scan_begins_at_the_first_block_an_open_batch_needs_and_reads_to_the_head(journal):
    _open(journal, "b1", 960)
    _open(journal, "b0", 950, state=po.BATCH_FINALIZED)       # settled: it needs nothing
    chain = ScanChain(head=1_000)
    done = _scan(journal, chain)
    assert sorted(chain.read) == list(range(960, 1_001))
    assert ps.coverage(journal, COLLECTOR) == ps.Coverage(960, _hash(960), 1_000, _hash(1_000))
    assert done["caught_up"] and done["read_forward"] == 40


def test_the_first_block_a_batch_needs_is_the_one_the_gate_asks_for_its_log_included(journal):
    _landed_in_its_log(journal, "b1", 955)
    _open(journal, "b2", 970)
    assert ps.first_needed(journal) == 955 == po.announced_in(journal.batches("batch_id='b1'")[0])
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    assert ps.coverage(journal, COLLECTOR).start_block == 955


def test_a_first_scan_never_begins_past_the_block_it_reads_to(journal):
    # A batch announced at a block past the head a node gives (one that lags): the scan begins at that head.
    _open(journal, "b1", 1_005)
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    assert chain.read == [1_000] and ps.coverage(journal, COLLECTOR).start_block == 1_000


def test_the_next_scan_reads_only_the_blocks_after_the_cursor(journal):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head, chain.read = 1_040, []
    done = _scan(journal, chain)
    assert sorted(chain.read) == list(range(1_001, 1_041)) and done["read_forward"] == 40
    assert ps.coverage(journal, COLLECTOR).cursor_block == 1_040


def test_a_scan_never_reads_past_the_head_nor_past_until(journal):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_050
    _scan(journal, chain, until=1_020)
    assert ps.coverage(journal, COLLECTOR).cursor_block == 1_020
    _scan(journal, chain, until=2_000)
    assert ps.coverage(journal, COLLECTOR).cursor_block == 1_050


def test_a_scan_reads_at_most_its_limit_and_the_next_one_goes_on(journal):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_100
    done = _scan(journal, chain, max_blocks=37)
    assert done["read_forward"] == 37 and not done["caught_up"]
    assert ps.coverage(journal, COLLECTOR).cursor_block == 1_037
    done = _scan(journal, chain, max_blocks=1_000)
    assert done["caught_up"] and ps.coverage(journal, COLLECTOR).cursor_block == 1_100


def test_a_scan_reads_blocks_in_groups_and_keeps_each_whole_group_it_checked(journal):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_040
    chain.unread = {1_020}
    with pytest.raises(po.ChainReadError):
        _scan(journal, chain)
    # The first group (1,001 to 1,016) was read and checked; the second holds the block that failed.
    assert ps.coverage(journal, COLLECTOR).cursor_block == 1_000 + po.SCAN_GROUP
    chain.unread = set()
    _scan(journal, chain)
    assert ps.coverage(journal, COLLECTOR).cursor_block == 1_040


def test_a_scan_waits_out_the_nodes_rate_limit(journal, monkeypatch):
    monkeypatch.setattr(po, "RATE_LIMIT_PAUSE_SECONDS", 0.0)
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head, chain.limited = 1_010, 3
    _scan(journal, chain)
    assert ps.coverage(journal, COLLECTOR).cursor_block == 1_010
    chain.head, chain.limited = 1_011, po.RATE_LIMIT_REFUSALS
    with pytest.raises(po.PayoutError, match="rate limit"):
        _scan(journal, chain)
    assert ps.coverage(journal, COLLECTOR).cursor_block == 1_010


def test_a_cursor_whose_block_the_node_hashes_otherwise_stops_the_scan(journal):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head, chain.read = 1_010, []
    chain.hashes[1_000] = "0x" + "ee" * 32
    with pytest.raises(ps.ScanBroken, match="the node's hash of block 1000 is 0xee"):
        _scan(journal, chain)
    assert chain.read == [] and ps.coverage(journal, COLLECTOR).cursor_block == 1_000


@pytest.mark.parametrize("broken", [1_001, 1_016, 1_017, 1_030])
def test_a_block_whose_parent_is_not_the_block_before_it_stops_the_scan(journal, broken):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_030
    chain.parents[broken] = "0x" + "dd" * 32
    with pytest.raises(ps.ScanBroken, match=f"block {broken}'s parent is 0xdd"):
        _scan(journal, chain)
    # Nothing of the group that holds it is kept: the cursor stays at the last group checked whole.
    assert ps.coverage(journal, COLLECTOR).cursor_block == 1_000 + po.SCAN_GROUP * ((broken - 1_001) // po.SCAN_GROUP)


def test_a_scan_reads_back_to_a_batch_announced_before_its_start_linking_each_block(journal):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    _open(journal, "b1", 950)
    chain.read = []
    done = _scan(journal, chain)
    assert done["read_back"] == 50 and done["caught_up"]
    assert ps.coverage(journal, COLLECTOR) == ps.Coverage(950, _hash(950), 1_000, _hash(1_000))
    assert set(range(950, 1_000)) <= set(chain.read)


def test_reading_back_is_bounded_and_goes_on_at_the_next_scan(journal):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    _open(journal, "b1", 900)
    done = _scan(journal, chain, max_blocks=30)
    assert done["read_back"] == 30 and not done["caught_up"]
    assert ps.coverage(journal, COLLECTOR).start_block == 970
    _scan(journal, chain)
    assert ps.coverage(journal, COLLECTOR).start_block == 900


def test_reading_back_stops_where_the_blocks_do_not_link(journal):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    _open(journal, "b1", 950)
    chain.parents[1_000] = "0x" + "dd" * 32        # the start's parent is not the block before it
    with pytest.raises(ps.ScanBroken, match="block 1000's parent is 0xdd"):
        _scan(journal, chain)
    assert ps.coverage(journal, COLLECTOR).start_block == 1_000
    chain.parents.clear()
    chain.hashes[1_000] = "0x" + "ee" * 32          # the node's start is another block
    with pytest.raises(ps.ScanBroken):
        _scan(journal, chain)
    assert ps.coverage(journal, COLLECTOR).start_block == 1_000


def test_reading_back_stops_where_the_nodes_start_block_is_not_the_one_kept(journal):
    _open(journal, "b0", 960)
    chain = ScanChain(head=1_000)
    _scan(journal, chain)                           # blocks 960 to 1000: the cursor is not the start
    _open(journal, "b1", 950)
    chain.hashes[960] = "0x" + "ee" * 32            # the node's block 960 is another one, its parent 959 as before
    with pytest.raises(ps.ScanBroken, match="the node's block 960 is 0xee.*not .* the one the scan begins at"):
        _scan(journal, chain)
    assert ps.coverage(journal, COLLECTOR).start_block == 960 and _kinds(journal, 0, 959) == []


def test_a_scan_is_kept_per_collector(journal):
    chain = ScanChain(head=1_000)
    chain.add(1_000, _sent(COLLECTOR, COLD_A))
    _scan(journal, chain)
    assert ps.coverage(journal, "5Another") is None and ps.findings(journal, "5Another", 0, 10**9) == []
    assert _kinds(journal) == [(1_000, 0, ps.KIND_MOVED)]


# -- what a block holds of the collector -------------------------------------------------------------------------


def test_each_event_of_the_collector_is_kept_and_those_of_others_are_not(journal):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_001
    chain.add(1_001,
              _sent(COLLECTOR, COLD_A),                                       # 0 moved
              _sent(COLLECTOR, COLLECTOR),                                      # 1 position: its own coldkey
              _sent(OTHER, COLD_A),                                           # 2 another's: nothing
              _sent(COLLECTOR, COLD_B, name="StakeAndHotkeyTransferred"),     # 3 moved
              {"module": "Balances", "event": "Transfer", "attributes": {"from": COLLECTOR, "to": COLD_A,
                                                                         "amount": 7}},                   # 4 moved
              {"module": "Balances", "event": "Transfer", "attributes": [OTHER, COLLECTOR, 7]},       # 5 nothing
              {"module": "SubtensorModule", "event": "StakeRemoved",
               "attributes": [COLLECTOR, "5Hot", 1, 1, 81]},                                          # 6 position
              {"module": "SubtensorModule", "event": "AlphaBurned", "attributes": [OTHER, "5Hot", 1, 81]},  # 7
              {"module": "SubtensorModule", "event": "ColdkeySwapped", "attributes": [COLLECTOR, "5New"]},  # 8
              {"module": "Proxy", "event": "Announced",
               "attributes": {"real": COLLECTOR, "proxy": OTHER, "call_hash": CALL_HASH.upper()}},    # 9 announced
              {"module": "Proxy", "event": "Announced",
               "attributes": {"real": OTHER, "proxy": PAYER, "call_hash": CALL_HASH}},               # 10 nothing
              _sent(OTHER, COLLECTOR),                                          # 11 sent to it: nothing
              {"module": "Balances", "event": "Transfer", "attributes": [COLLECTOR, COLLECTOR, 7]})   # 12 position
    _scan(journal, chain)
    found = ps.findings(journal, COLLECTOR, 1_001, 1_001)
    assert [(f["event_index"], f["kind"]) for f in found] == [
        (0, ps.KIND_MOVED), (1, ps.KIND_POSITION), (3, ps.KIND_MOVED), (4, ps.KIND_MOVED), (6, ps.KIND_POSITION),
        (8, ps.KIND_COLDKEY), (9, ps.KIND_ANNOUNCED), (12, ps.KIND_POSITION)]
    assert [f.get("to") for f in found if f["kind"] == ps.KIND_MOVED] == [COLD_A, COLD_B, COLD_A]
    (announced,) = [f for f in found if f["kind"] == ps.KIND_ANNOUNCED]
    assert announced["call_hash"] == CALL_HASH and announced["delegate"] == OTHER
    assert {f["block_hash"] for f in found} == {_hash(1_001)}


def test_a_proxy_execution_whose_extrinsic_moved_nothing_of_the_collectors_is_passed_over(journal):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_001
    chain.add(1_001, _sent(OTHER, COLD_A), _executed(), index=0)
    chain.add(1_001, _executed(), index=1)
    chain.decoded[(1_001, 0)] = chain.decoded[(1_001, 1)] = None     # would be ambiguous if read
    _scan(journal, chain)
    assert chain.asked == [] and _kinds(journal, 1_001, 1_001) == []


def test_a_proxy_execution_that_moved_the_collectors_funds_is_attributed(journal):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_001
    chain.add(1_001, _sent(COLLECTOR, COLD_A), _executed(OK), index=1)
    chain.decoded[(1_001, 1)] = [{"call": "Proxy.proxy", "real": COLLECTOR, "delegate": OTHER,
                                  "call_hash": CALL_HASH.upper()}]
    _scan(journal, chain)
    assert chain.asked == [(1_001, 1)]
    (moved, executed) = ps.findings(journal, COLLECTOR, 1_001, 1_001)
    assert moved["kind"] == ps.KIND_MOVED and executed["kind"] == ps.KIND_EXECUTED
    assert (executed["call_hash"], executed["delegate"], executed["call"]) == (CALL_HASH, OTHER, "Proxy.proxy")
    assert executed["extrinsic_index"] == 1 and executed["extrinsic_hash"] == f"0x{1_001:032x}{1:032x}"


def test_nested_proxy_executions_are_paired_in_order_and_only_the_collectors_are_kept(journal):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_001
    chain.add(1_001, _sent(COLLECTOR, COLD_A), _executed(OK), _executed(OK), _executed(OK))
    chain.decoded[(1_001, 0)] = [
        {"call": "Proxy.proxy", "real": OTHER, "delegate": "5Third", "call_hash": "0x" + "ab" * 32},
        {"call": "Proxy.proxy", "real": COLLECTOR, "delegate": OTHER, "call_hash": CALL_HASH},
        {"call": "Proxy.proxy", "real": OTHER, "delegate": "5Third", "call_hash": "0x" + "cd" * 32}]
    _scan(journal, chain)
    executed = [f for f in ps.findings(journal, COLLECTOR, 1_001, 1_001) if f["kind"] == ps.KIND_EXECUTED]
    assert [(f["event_index"], f["call_hash"]) for f in executed] == [(2, CALL_HASH)]
    # In the order they are told: the first call is the first execution's.
    chain.head = 1_002
    chain.add(1_002, _sent(COLLECTOR, COLD_A), _executed(OK), _executed(OK), _executed(OK))
    chain.decoded[(1_002, 0)] = [
        {"call": "Proxy.proxy", "real": COLLECTOR, "delegate": OTHER, "call_hash": CALL_HASH},
        {"call": "Proxy.proxy", "real": OTHER, "delegate": "5Third", "call_hash": "0x" + "ab" * 32},
        {"call": "Proxy.proxy", "real": OTHER, "delegate": "5Third", "call_hash": "0x" + "cd" * 32}]
    _scan(journal, chain)
    executed = [f for f in ps.findings(journal, COLLECTOR, 1_002, 1_002) if f["kind"] == ps.KIND_EXECUTED]
    assert [(f["event_index"], f["call_hash"]) for f in executed] == [(1, CALL_HASH)]


@pytest.mark.parametrize("event", [
    _sent(COLLECTOR, COLLECTOR),
    {"module": "SubtensorModule", "event": "StakeMoved", "attributes": [COLLECTOR, "5Hot", 81, "5HotB", 81, 3]},
    {"module": "SubtensorModule", "event": "ColdkeySwapped", "attributes": [COLLECTOR, "5New"]},
])
def test_a_proxy_execution_beside_any_change_of_the_collectors_funds_is_attributed(journal, event):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_001
    chain.add(1_001, event, _executed(OK))
    chain.decoded[(1_001, 0)] = [{"call": "Proxy.proxy", "real": COLLECTOR, "delegate": PAYER, "call_hash": CALL_HASH}]
    _scan(journal, chain)
    assert chain.asked == [(1_001, 0)] and _kinds(journal, 1_001, 1_001)[-1] == (1_001, 1, ps.KIND_EXECUTED)


@pytest.mark.parametrize("failure, why", [
    ("err", "an execution in its extrinsic did not succeed or does not read"),
    ("unread", "an execution in its extrinsic did not succeed or does not read"),
    ("no result", "an execution in its extrinsic did not succeed or does not read"),
    ("BatchInterrupted", "a call in its extrinsic failed without failing it (Utility.BatchInterrupted)"),
    ("ItemFailed", "a call in its extrinsic failed without failing it (Utility.ItemFailed)"),
])
def test_executions_in_an_extrinsic_where_a_call_failed_without_failing_it_are_not_paired(journal, failure, why):
    # A proxy call that failed leaves no event of its own, and the execution of a call the scan cannot read (an EVM
    # call, for one) could take its place: even as many executions as proxy calls cannot be paired.
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_001
    executed = {"err": _executed(ERR), "unread": _executed("unread"),
                "no result": {"module": "Proxy", "event": "ProxyExecuted", "attributes": {}}}.get(failure, _executed())
    chain.add(1_001, _sent(COLLECTOR, COLD_A), _executed(), executed, index=1)
    if failure in ps.FAILED_INSIDE:
        chain.add(1_001, {"module": "Utility", "event": failure, "attributes": {}}, index=1)
    chain.add(1_001, {"module": "Utility", "event": "ItemFailed", "attributes": {}}, index=0)    # another extrinsic
    chain.decoded[(1_001, 1)] = [{"call": "Proxy.proxy", "real": OTHER, "delegate": "5Third",
                                  "call_hash": "0x" + "ab" * 32}] * 2
    _scan(journal, chain)
    found = [(f["event_index"], f["kind"], f.get("why")) for f in ps.findings(journal, COLLECTOR, 1_001, 1_001)]
    assert found == [(0, ps.KIND_MOVED, None), (1, ps.KIND_AMBIGUOUS, why), (2, ps.KIND_AMBIGUOUS, why)]
    assert chain.asked == []


def test_executions_beside_a_failure_in_another_extrinsic_are_paired(journal):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_001
    chain.add(1_001, _executed(ERR), {"module": "Utility", "event": "BatchInterrupted", "attributes": {}}, index=0)
    chain.add(1_001, _sent(COLLECTOR, COLD_A), _executed(), index=1)
    chain.decoded[(1_001, 1)] = [{"call": "Proxy.proxy", "real": COLLECTOR, "delegate": PAYER, "call_hash": CALL_HASH}]
    _scan(journal, chain)
    assert _kinds(journal, 1_001, 1_001) == [(1_001, 2, ps.KIND_MOVED), (1_001, 3, ps.KIND_EXECUTED)]


@pytest.mark.parametrize("decoded, index, why", [
    (None, 0, "its extrinsic does not decode to calls that can be attributed"),
    ([], 0, "its extrinsic decodes to 0 proxy call(s) for 1 execution(s)"),
    ([{"call": "Proxy.proxy", "real": COLLECTOR, "delegate": OTHER, "call_hash": CALL_HASH}] * 2, 0,
     "its extrinsic decodes to 2 proxy call(s) for 1 execution(s)"),
    (None, None, "they belong to no extrinsic"),
])
def test_a_proxy_execution_that_moved_the_collectors_funds_and_cannot_be_paired_is_ambiguous(journal, decoded,
                                                                                              index, why):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_001
    chain.add(1_001, _sent(COLLECTOR, COLD_A), _executed(), index=index)
    if index is not None:
        chain.decoded[(1_001, index)] = decoded
    _scan(journal, chain)
    (_, ambiguous) = ps.findings(journal, COLLECTOR, 1_001, 1_001)
    assert ambiguous["kind"] == ps.KIND_AMBIGUOUS and ambiguous["why"] == why
    assert chain.asked == ([] if index is None else [(1_001, index)])


def test_an_event_whose_fields_do_not_read_is_ambiguous_whoever_it_names(journal):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_001
    chain.add(1_001, {"module": "SubtensorModule", "event": "StakeTransferred", "attributes": [COLLECTOR, COLD_A]},
              {"module": "SubtensorModule", "event": "StakeTransferred", "attributes": [OTHER, COLD_A]},
              {"module": "Proxy", "event": "Announced", "attributes": [COLLECTOR]},
              {"module": "Balances", "event": "Transfer", "attributes": "a text"})
    _scan(journal, chain)
    assert [(f["event_index"], f["kind"], f["why"]) for f in ps.findings(journal, COLLECTOR, 1_001, 1_001)] == [
        (0, ps.KIND_AMBIGUOUS, "StakeTransferred whose fields do not read"),
        (1, ps.KIND_AMBIGUOUS, "StakeTransferred whose fields do not read"),
        (2, ps.KIND_AMBIGUOUS, "Announced whose fields do not read"),
        (3, ps.KIND_AMBIGUOUS, "Transfer whose fields do not read")]


def _field(name):
    """A value that reads, for a field of an event the scan keeps."""
    return CALL_HASH if name == "call_hash" else COLD_A if "key" in name or name in ("from", "to", "real", "proxy") \
        else 1


@pytest.mark.parametrize("module, name", list(ps._KEPT))
def test_any_event_the_scan_reads_whose_origin_does_not_read_as_an_account_is_ambiguous(journal, module, name):
    names = ps._KEPT[(module, name)]
    rest = [_field(field) for field in names[1:]]
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_001
    chain.add(1_001, {"module": module, "event": name, "attributes": ["5Collector", *rest]},
              {"module": module, "event": name, "attributes": [OTHER, *rest]},
              {"module": module, "event": name, "attributes": [COLLECTOR, *rest]})
    _scan(journal, chain)
    found = [(f["event_index"], f["kind"], f.get("why")) for f in ps.findings(journal, COLLECTOR, 1_001, 1_001)]
    assert found[0] == (0, ps.KIND_AMBIGUOUS, f"{name} whose {names[0]} does not read as an account")
    assert [index for index, _, _ in found] == [0, 2] and found[1][1] != ps.KIND_AMBIGUOUS


@pytest.mark.parametrize("origin", ["missing", None, "", b"\x01" * 32, {"Id": COLLECTOR}, "0x" + "01" * 32,
                                    COLLECTOR[:20] + ("B" if COLLECTOR[20] != "B" else "C") + COLLECTOR[21:],
                                    COLLECTOR.lower()])
def test_a_transfer_whose_origin_does_not_read_is_ambiguous_even_beside_the_collector(journal, origin):
    # The collector named in the clear, but not where the origin is read: whose transfer it is cannot be told.
    attributes = {"source": COLLECTOR, "to": COLD_A, "amount": 7} if origin == "missing" else \
        {"from": origin, "to": COLD_A, "amount": 7}
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_001
    chain.add(1_001, {"module": "Balances", "event": "Transfer", "attributes": attributes})
    _scan(journal, chain)
    assert [(f["kind"], f["why"]) for f in ps.findings(journal, COLLECTOR, 1_001, 1_001)] == [
        (ps.KIND_AMBIGUOUS, "Transfer whose from does not read as an account")]


@pytest.mark.parametrize("event, why", [
    ({"module": "Proxy", "event": "Announced", "attributes": {"real": COLLECTOR, "proxy": "5Other",
                                                              "call_hash": CALL_HASH}}, "delegate or call hash"),
    ({"module": "Proxy", "event": "Announced", "attributes": {"real": COLLECTOR, "proxy": OTHER,
                                                              "call_hash": "0x" + "c1" * 31}}, "delegate or call hash"),
    ({"module": "Proxy", "event": "Announced", "attributes": {"real": COLLECTOR, "proxy": OTHER,
                                                              "call_hash": None}}, "delegate or call hash"),
    (_sent(COLLECTOR, "5ColdA"), "destination, amount or subnet"),
    (_sent(COLLECTOR, COLD_A, amount="5"), "destination, amount or subnet"),
    (_sent(COLLECTOR, COLD_A, amount=True), "destination, amount or subnet"),
    (_sent(COLLECTOR, COLD_A, amount=-1), "destination, amount or subnet"),
    ({"module": "SubtensorModule", "event": "StakeTransferred",
      "attributes": [COLLECTOR, COLD_A, "5Hot", None, 81, 5]}, "destination, amount or subnet"),
    ({"module": "SubtensorModule", "event": "StakeAndHotkeyTransferred",
      "attributes": [COLLECTOR, COLD_A, "5Hot", "5HotB", "81", 81, 5]}, "destination, amount or subnet"),
    ({"module": "Balances", "event": "Transfer", "attributes": {"from": COLLECTOR, "to": None, "amount": 7}},
     "destination, amount or subnet"),
    ({"module": "Balances", "event": "Transfer", "attributes": {"from": COLLECTOR, "to": COLD_A, "amount": 7.0}},
     "destination, amount or subnet"),
])
def test_an_event_of_the_collector_whose_other_fields_do_not_read_is_ambiguous(journal, event, why):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_001
    chain.add(1_001, event)
    _scan(journal, chain)
    assert [(f["kind"], f["why"]) for f in ps.findings(journal, COLLECTOR, 1_001, 1_001)] == [
        (ps.KIND_AMBIGUOUS, f"{event['event']} of the collector whose {why} does not read")]


def test_an_account_in_another_ss58_format_is_read_as_the_account_it_names(journal):
    from scalecodec.utils.ss58 import ss58_encode

    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_001
    chain.add(1_001, _sent(ss58_encode(bytes([1]) * 32, ss58_format=0), ss58_encode(bytes([10]) * 32, ss58_format=2)),
              {"module": "SubtensorModule", "event": "ColdkeySwapped", "attributes": [COLLECTOR, "5New"]})
    _scan(journal, chain)
    (moved, swapped) = ps.findings(journal, COLLECTOR, 1_001, 1_001)
    assert (moved["kind"], moved["to"]) == (ps.KIND_MOVED, COLD_A)
    assert (swapped["kind"], swapped["to"]) == (ps.KIND_COLDKEY, None)       # stopped, whatever it moved to


def test_a_collector_named_in_another_ss58_format_is_read_as_the_same_account(journal):
    from scalecodec.utils.ss58 import ss58_encode

    collector = ss58_encode(bytes([1]) * 32, ss58_format=0)
    chain = ScanChain(head=1_001)
    chain.add(1_001, _sent(COLLECTOR, COLD_A), _executed(OK))
    chain.decoded[(1_001, 0)] = [{"call": "Proxy.proxy", "real": COLLECTOR, "delegate": PAYER, "call_hash": CALL_HASH}]
    asyncio.run(ps.scan(journal, chain, _config(collector)))
    assert [f["kind"] for f in ps.findings(journal, collector, 1_001, 1_001)] == [ps.KIND_MOVED, ps.KIND_EXECUTED]


def test_a_collector_whose_coldkey_does_not_read_as_an_account_has_no_block_read(journal):
    chain = ScanChain(head=1_000)
    with pytest.raises(po.PayoutError, match="the collector's coldkey 5Collector does not read as an account"):
        asyncio.run(ps.scan(journal, chain, _config("5Collector")))
    assert ps.coverage(journal, "5Collector") is None


@pytest.mark.parametrize("call, kind", [
    ({"call": "Proxy.proxy", "real": "5Collector", "delegate": OTHER, "call_hash": CALL_HASH}, ps.KIND_AMBIGUOUS),
    ({"call": "Proxy.proxy", "real": None, "delegate": OTHER, "call_hash": CALL_HASH}, ps.KIND_AMBIGUOUS),
    ({"call": "Proxy.proxy", "real": COLLECTOR, "delegate": OTHER, "call_hash": "0x12"}, ps.KIND_AMBIGUOUS),
    ({"call": "Proxy.proxy", "real": COLLECTOR, "delegate": OTHER, "call_hash": None}, ps.KIND_AMBIGUOUS),
    ({"call": "Proxy.proxy", "real": OTHER, "delegate": PAYER, "call_hash": None}, None),
])
def test_a_paired_execution_whose_account_or_call_does_not_read_is_ambiguous(journal, call, kind):
    chain = ScanChain(head=1_000)
    _scan(journal, chain)
    chain.head = 1_001
    chain.add(1_001, _sent(COLLECTOR, COLD_A), _executed(OK))
    chain.decoded[(1_001, 0)] = [call]
    _scan(journal, chain)
    found = [(f["event_index"], f["kind"], f.get("why")) for f in ps.findings(journal, COLLECTOR, 1_001, 1_001)]
    assert found == [(0, ps.KIND_MOVED, None)] + (
        [] if kind is None else [(1, kind, "the account its call ran for, or the hash of that call, does not read")])


# -- what a pass reads before it signs ---------------------------------------------------------------------------


def _covered(journal, chain, first=900):
    _open(journal, "b1", first)
    _scan(journal, chain)
    return ps.coverage(journal, COLLECTOR)


def _verdict(journal, batch=None, *, first=900, tip=1_000, tip_hash=None, explained=()):
    return ps.verdict(journal, _config(), batch or _batch(first), first=first, tip=tip,
                      tip_hash=tip_hash or _hash(tip), explained=explained)


def test_a_batch_whose_blocks_are_all_read_and_hold_nothing_of_it_may_be_executed(journal):
    chain = ScanChain(head=1_000)
    chain.add(950, _sent(COLLECTOR, COLD_Z), _sent(COLLECTOR, COLLECTOR))     # elsewhere, or its own coldkey
    chain.add(960, {"module": "Proxy", "event": "Announced",
                    "attributes": {"real": COLLECTOR, "proxy": OTHER, "call_hash": CALL_HASH}})
    _covered(journal, chain)
    assert _verdict(journal) is None


@pytest.mark.parametrize("case", ["no scan", "starts after", "starts just after", "behind the head", "past the head",
                                  "another hash", "past the head, under its hash"])
def test_a_scan_that_does_not_cover_the_batch_up_to_the_head_defers_it(journal, case):
    chain = ScanChain(head=1_000)
    if case != "no scan":
        _covered(journal, chain, first={"starts after": 950, "starts just after": 901}.get(case, 900))
    tip = {"behind the head": 1_005, "past the head": 990, "past the head, under its hash": 990}.get(case, 1_000)
    # The cursor must be the head's block by its number and by its hash, each.
    tip_hash = {"another hash": "0x" + "ee" * 32, "past the head, under its hash": _hash(1_000)}.get(case)
    kind, why = _verdict(journal, tip=tip, tip_hash=tip_hash)
    assert kind == ps.DEFER and "It is not executed this pass, its obligations stay reserved" in why
    assert f"not every block from 900 to the head {tip}" in why


def test_a_change_of_the_collectors_coldkey_stops_the_pass(journal):
    chain = ScanChain(head=1_000)
    chain.add(990, {"module": "SubtensorModule", "event": "AllBalanceUnstakedAndTransferredToNewColdkey",
                    "attributes": [COLLECTOR, "5New", 10]})
    _covered(journal, chain)
    kind, why = _verdict(journal)
    assert kind == ps.STOP and "block 990, event 0" in why


def test_an_execution_of_the_batchs_call_suspends_it(journal):
    chain = ScanChain(head=1_000)
    chain.add(990, _sent(COLLECTOR, COLD_A), _executed(OK))
    chain.decoded[(990, 0)] = [{"call": "Proxy.proxy_announced", "real": COLLECTOR, "delegate": PAYER,
                                "call_hash": CALL_HASH}]
    _covered(journal, chain)
    kind, why = _verdict(journal)
    assert kind == ps.SUSPEND and "its call was executed for the collector in block 990, event 1" in why
    assert f"by {PAYER}" in why


def test_an_execution_of_another_call_or_for_another_account_does_not_suspend_the_batch(journal):
    chain = ScanChain(head=1_000)
    chain.add(980, _sent(COLLECTOR, COLD_Z), _executed(OK), _executed(OK))
    chain.decoded[(980, 0)] = [{"call": "Proxy.proxy_announced", "real": OTHER, "delegate": PAYER,
                                "call_hash": CALL_HASH},
                               {"call": "Proxy.proxy", "real": COLLECTOR, "delegate": PAYER,
                                "call_hash": "0x" + "cd" * 32}]
    chain.add(990, _sent(COLLECTOR, COLD_Z), _executed(OK))
    chain.decoded[(990, 0)] = [{"call": "Proxy.proxy", "real": COLLECTOR, "delegate": PAYER,
                                "call_hash": "0x" + "ab" * 32}]
    _covered(journal, chain)
    assert _verdict(journal) is None


def test_an_execution_that_cannot_be_told_suspends_the_batch_until_a_person_reconciles_it(journal):
    chain = ScanChain(head=1_000)
    chain.add(990, _sent(COLLECTOR, COLD_Z), _executed())
    chain.decoded[(990, 0)] = None
    _covered(journal, chain)
    kind, why = _verdict(journal)
    assert kind == ps.SUSPEND and "Proxy.ProxyExecuted in block 990, event 1 may be an execution" in why
    ps.reconcile(journal, _config(), _hash(990).upper().replace("0X", "0x"), 1, evidence="a staking call of ours")
    assert _verdict(journal) is None


def test_a_transfer_to_a_destination_that_nothing_explains_holds_the_batch(journal):
    chain = ScanChain(head=1_000)
    chain.add(950, _sent(COLLECTOR, COLD_A))
    chain.add(960, {"module": "Balances", "event": "Transfer", "attributes": [COLLECTOR, COLD_B, 3]}, index=2)
    _covered(journal, chain)
    kind, why = _verdict(journal)
    assert kind == ps.HOLD
    assert f"SubtensorModule.StakeTransferred to {COLD_A} in block 950, event 0" in why
    assert f"Balances.Transfer to {COLD_B} in block 960, event 0" in why
    ps.reconcile(journal, _config(), _hash(950), 0, evidence="paid by hand, receipt 12")
    kind, why = _verdict(journal)
    assert kind == ps.HOLD and COLD_A not in why
    ps.reconcile(journal, _config(), _hash(960), 0, evidence="paid by hand, receipt 13")
    assert _verdict(journal) is None


def test_the_block_the_batch_was_announced_in_is_read_too(journal):
    chain = ScanChain(head=1_000)
    chain.add(900, _sent(COLLECTOR, COLD_A), index=1)     # beside the announcement, in its block
    _covered(journal, chain, first=900)
    kind, why = _verdict(journal, first=900)
    assert kind == ps.HOLD and "in block 900, event 0" in why


SUCCESS = {"module": "System", "event": "ExtrinsicSuccess", "attributes": {}}


def _paid_by_b0(journal, chain, *, state=po.BATCH_FINALIZED, block_number=950, to=COLD_A, shared=False,
                success=True, digest=None):
    """Block 950: extrinsic 1 sends 5 to ``COLD_A``, and the journal holds batch b0's payment as that extrinsic."""
    chain.add(950, _sent(COLLECTOR, COLD_A), *([SUCCESS] if success else []), index=1)
    _open(journal, "b1", 900, transfers=[{"coldkey": COLD_A, "amount_rao": 10, "obligation_ids": ["o1"]}])
    _open(journal, "b0", 800, state=state, extrinsic_hash=digest or f"0x{950:032x}{1:032x}", block_number=block_number,
          transfers=[{"coldkey": to, "amount_rao": 5, "obligation_ids": ["o1" if shared else "o0"]}])
    _scan(journal, chain)


def _explained_now(journal, chain, batch=None):
    batch = batch or _batch()
    return asyncio.run(ps.explained(journal, chain, _config(), batch, ps.findings(journal, COLLECTOR, 900, 1_000)))


@pytest.mark.parametrize("digest", [None, f"0X{950:032X}{1:032X}"])
def test_a_transfer_another_batch_paid_as_planned_in_its_block_does_not_hold_the_batch(journal, digest):
    chain = ScanChain(head=1_000)
    _paid_by_b0(journal, chain, digest=digest)
    assert _verdict(journal)[0] == ps.HOLD                  # not read: nothing is explained by a hash alone
    explained = _explained_now(journal, chain)
    assert explained == {(_hash(950), 0)} and _verdict(journal, explained=explained) is None


@pytest.mark.parametrize("case", ["mismatch", "shares an obligation", "another block", "failed", "not its transfers"])
def test_a_transfer_is_explained_by_another_batch_only_as_a_settlement_reads_it(journal, case):
    chain = ScanChain(head=1_000)
    _paid_by_b0(journal, chain, state=po.BATCH_MISMATCH if case == "mismatch" else po.BATCH_FINALIZED,
                shared=case == "shares an obligation", block_number=951 if case == "another block" else 950,
                success=case != "failed", to=COLD_B if case == "not its transfers" else COLD_A)
    explained = _explained_now(journal, chain)
    assert explained == set()
    kind, why = _verdict(journal, explained=explained)
    assert kind == ps.HOLD and f"StakeTransferred to {COLD_A} in block 950, event 0" in why


def test_only_a_stake_transfer_of_another_batchs_payment_is_explained_by_it(journal):
    chain = ScanChain(head=1_000)
    chain.add(950, {"module": "Balances", "event": "Transfer", "attributes": [COLLECTOR, COLD_A, 3]}, index=1)
    _paid_by_b0(journal, chain)
    assert _explained_now(journal, chain) == {(_hash(950), 1)}
    kind, why = _verdict(journal, explained=_explained_now(journal, chain))
    assert kind == ps.HOLD and f"Balances.Transfer to {COLD_A} in block 950, event 0" in why


def test_a_block_read_again_under_another_hash_explains_nothing(journal):
    chain = ScanChain(head=1_000)
    _paid_by_b0(journal, chain)
    chain.hashes[950] = "0x" + "ee" * 32
    with pytest.raises(ps.ScanBroken, match=f"the node's block 950 is 0x{'ee' * 32}, not {_hash(950)}"):
        _explained_now(journal, chain)


def test_the_gate_reads_what_another_batch_paid_before_it_holds_the_batch(journal):
    chain = ScanChain(head=1_000)
    _paid_by_b0(journal, chain)
    assert asyncio.run(ps.gate(journal, chain, _config(), _batch(), 1_000)) == (None, 1_000)
    with journal._transaction() as db:
        db.execute("UPDATE payout_batches SET state=? WHERE batch_id='b0'", (po.BATCH_MISMATCH,))
    (kind, why), _ = asyncio.run(ps.gate(journal, chain, _config(), _batch(), 1_000))
    assert kind == ps.HOLD and COLD_A in why


def test_only_the_blocks_from_the_batchs_announcement_to_the_head_are_read(journal):
    chain = ScanChain(head=1_000)
    chain.add(899, _sent(COLLECTOR, COLD_A),
              {"module": "SubtensorModule", "event": "ColdkeySwapped", "attributes": [COLLECTOR, "5New"]})
    _open(journal, "b0", 890)
    _covered(journal, chain)
    assert len(_kinds(journal, 0, 899)) == 2
    assert _verdict(journal) is None             # both before the batch's announcement
    chain.head = 1_010
    chain.add(1_005, _sent(COLLECTOR, COLD_B))
    _scan(journal, chain)
    assert _verdict(journal, tip=1_000)[0] == ps.DEFER      # the scan holds blocks past that head
    assert _verdict(journal, tip=1_010)[0] == ps.HOLD


# -- the gate a pass passes through ------------------------------------------------------------------------------


def _gate(journal, chain, tip, batch=None):
    return asyncio.run(ps.gate(journal, chain, _config(), batch or _batch(), tip))


def test_the_gate_brings_the_scan_to_the_head_the_pass_signs_at(journal):
    chain = ScanChain(head=1_000)
    _covered(journal, chain)
    chain.head = tip = 1_000 + ps.SCAN_CATCH_UP_BLOCKS
    assert _gate(journal, chain, tip) == (None, tip)
    assert ps.coverage(journal, COLLECTOR).cursor_block == tip


def test_the_gate_reads_on_to_a_finalized_head_the_scan_saw_past_the_passs(journal):
    chain = ScanChain(head=1_000)
    _covered(journal, chain)
    chain.head = 1_150                              # the node finalized more since the pass read its head
    chain.add(1_120, _sent(COLLECTOR, COLD_A))      # in a block past the pass's head
    (kind, why), head = _gate(journal, chain, 1_100)
    assert (kind, head) == (ps.HOLD, 1_150) and "in block 1120, event 0" in why
    assert ps.coverage(journal, COLLECTOR).cursor_block == 1_150 and max(chain.read) == 1_150


def test_the_gate_reads_on_to_a_head_the_node_finalized_while_it_read(journal):
    chain = ScanChain(head=1_000)
    _covered(journal, chain)
    chain.head, chain.ahead = 1_100, [1_100, 1_120]     # read by the scan, then by the gate once it read
    assert _gate(journal, chain, 1_100) == (None, 1_120)
    assert ps.coverage(journal, COLLECTOR).cursor_block == 1_120


def test_a_head_the_scan_saw_finalized_is_not_forgotten_when_the_node_then_reads_an_older_one(journal):
    chain = ScanChain(head=1_000)
    _covered(journal, chain)
    chain.head, chain.ahead = 1_100, [1_150, 1_100]     # the scan reads 1150 finalized, the next read 1100
    (kind, why), head = _gate(journal, chain, 1_100)
    assert (kind, head) == (ps.DEFER, 1_150) and "not every block from 900 to the head 1150" in why


def test_the_gate_defers_a_batch_while_the_head_moves_on_each_time_the_scan_reaches_it(journal):
    chain = ScanChain(head=1_000)
    _covered(journal, chain)
    chain.head, chain.ahead = 1_100, list(range(1_101, 1_101 + 2 * ps.GATE_ROUNDS))
    (kind, why), head = _gate(journal, chain, 1_100)
    assert kind == ps.DEFER and head == 1_100 + 2 * ps.GATE_ROUNDS
    assert f"moved past the blocks the scan read each of the {ps.GATE_ROUNDS} times it was brought to it" in why
    assert ps.coverage(journal, COLLECTOR).cursor_block == head - 2


def test_the_gate_reads_at_most_its_limit_over_every_head_it_reads_to(journal):
    chain = ScanChain(head=1_000)
    _covered(journal, chain)
    tip = 1_000 + ps.SCAN_CATCH_UP_BLOCKS
    chain.head = tip + 50
    (kind, why), head = _gate(journal, chain, tip)
    assert (kind, head) == (ps.DEFER, tip + 50) and f"not every block from 900 to the head {tip + 50}" in why
    assert ps.coverage(journal, COLLECTOR).cursor_block == tip


def test_the_gate_defers_a_batch_the_scan_cannot_bring_to_the_head(journal):
    chain = ScanChain(head=1_000)
    _covered(journal, chain)
    chain.head = 1_000 + ps.SCAN_CATCH_UP_BLOCKS + 1
    (kind, why), _ = _gate(journal, chain, chain.head)
    assert kind == ps.DEFER and "not every block from 900" in why
    chain.unread = {chain.head}
    (kind, why), _ = _gate(journal, chain, chain.head)
    assert kind == ps.DEFER and f"could not be brought to the head {chain.head}" in why
    chain.unread = set()
    chain.hashes[ps.coverage(journal, COLLECTOR).cursor_block] = "0x" + "ee" * 32
    (kind, why), _ = _gate(journal, chain, chain.head)
    assert kind == ps.DEFER and f"the node's hash of block {1_000 + ps.SCAN_CATCH_UP_BLOCKS} is 0xee" in why


def test_a_scan_short_of_the_head_defers_at_the_passs_head_without_reading_on(journal):
    chain = ScanChain(head=1_000)
    _covered(journal, chain)
    tip = 1_000 + ps.SCAN_CATCH_UP_BLOCKS + 1
    chain.head, chain.ahead = tip, [tip + 50, tip + 50]     # the node has moved on: a short scan does not follow it
    (kind, why), head = _gate(journal, chain, tip)
    assert (kind, head) == (ps.DEFER, tip) and f"not every block from 900 to the head {tip}" in why


def test_the_gate_defers_a_batch_whose_announcement_block_the_journal_does_not_hold(journal):
    chain = ScanChain(head=1_000)
    (kind, why), head = _gate(journal, chain, 1_000, _batch(None))
    assert (kind, head) == (ps.DEFER, 1_000) and "does not hold the block its announcement landed in" in why
    assert chain.read == []


# -- the batch's episode, as the chain shows it --------------------------------------------------------------------


@pytest.mark.parametrize("kept", [False, True])
def test_the_gate_covers_the_episode_from_the_oldest_copy_that_stood_when_the_journal_announced(journal, kept):
    chain = ScanChain(head=1_000)
    chain.announced.insert(0, (850, None, COLLECTOR, CALL_HASH))     # an older copy of the batch's call
    chain.add(870, _sent(COLLECTOR, COLD_A))                          # after it, before the journal's
    if kept:
        _open(journal, "b0", 800)               # the scan already holds those blocks, for another batch
    _covered(journal, chain)
    assert (ps.coverage(journal, COLLECTOR).start_block, len(_kinds(journal, 870, 870))) == \
        ((800, 1) if kept else (900, 0))
    (kind, why), head = _gate(journal, chain, 1_000)
    assert (kind, head) == (ps.HOLD, 1_000) and "in block 870, event 0" in why
    assert ps.coverage(journal, COLLECTOR).start_block == (800 if kept else 850)


def test_a_scan_reads_back_to_the_block_it_is_asked_for_with_no_open_batch(journal):
    chain = ScanChain(head=1_000)
    assert _scan(journal, chain, since=850)["start_block"] == 850
    assert ps.coverage(journal, COLLECTOR).start_block == 850 and min(chain.read) == 850


def test_a_transfer_another_batch_paid_before_the_journals_announcement_is_explained_in_the_episode(journal):
    chain = ScanChain(head=1_000)
    chain.announced.insert(0, (850, None, COLLECTOR, CALL_HASH))
    chain.add(870, _sent(COLLECTOR, COLD_A), {"module": "System", "event": "ExtrinsicSuccess", "attributes": {}},
              index=1)
    _open(journal, "b0", 800, state=po.BATCH_FINALIZED, extrinsic_hash=f"0x{870:032x}{1:032x}", block_number=870,
          transfers=[{"coldkey": COLD_A, "amount_rao": 5, "obligation_ids": ["o0"]}])
    _covered(journal, chain)
    assert _gate(journal, chain, 1_000) == (None, 1_000)


def test_a_gate_that_cannot_read_back_to_the_episodes_first_block_defers_at_once(journal):
    chain = ScanChain(head=1_000)
    chain.announced.insert(0, (200, None, COLLECTOR, CALL_HASH))      # more blocks back than a pass reads
    _covered(journal, chain)
    chain.ahead = [1_000, 1_001, 1_002, 1_003, 1_004, 1_005, 1_006]     # and a head that moves on
    (kind, why), head = _gate(journal, chain, 1_000)
    assert (kind, head) == (ps.DEFER, 1_000) and "not every block from 200 to the head 1000" in why
    assert ps.coverage(journal, COLLECTOR).start_block == 900 - ps.SCAN_CATCH_UP_BLOCKS


def test_a_copy_of_another_call_or_for_another_account_does_not_begin_the_episode(journal):
    chain = ScanChain(head=1_000)
    chain.announced[:0] = [(850, None, OTHER, CALL_HASH), (860, None, COLLECTOR, "0x" + "ab" * 32)]
    chain.add(870, _sent(COLLECTOR, COLD_A))
    _covered(journal, chain)
    assert _gate(journal, chain, 1_000) == (None, 1_000)
    assert ps.coverage(journal, COLLECTOR).start_block == 900


@pytest.mark.parametrize("case, said", [
    ("stood before the oldest copy", "before the oldest of those too (block(s) 840 at block 849)"),
    ("not at its block", "at block 900, where this journal holds its announcement, the chain shows its call "
                         "announced in block(s) none"),
    ("another payer", f"was announced by payer {OTHER}, and the chain is read here for payer {PAYER}"),
])
def test_the_gate_defers_a_batch_whose_episode_has_no_beginning_the_chain_shows(journal, case, said):
    chain = ScanChain(head=1_000)
    if case == "stood before the oldest copy":
        chain.announced[:0] = [(840, 860, COLLECTOR, CALL_HASH), (850, None, COLLECTOR, CALL_HASH)]
    if case == "not at its block":
        chain.announced = [(905, None, COLLECTOR, CALL_HASH)]
    (kind, why), head = _gate(journal, chain, 1_000, _batch(payer=OTHER if case == "another payer" else PAYER))
    assert (kind, head) == (ps.DEFER, 1_000) and "the chain does not show where its episode begins" in why
    assert said in why and "its obligations stay reserved" in why and chain.read == []


# -- a person's word -----------------------------------------------------------------------------------------------


def test_a_finding_is_reconciled_once_with_its_evidence_and_the_journal_keeps_the_decision(journal):
    chain = ScanChain(head=1_000)
    chain.add(950, _sent(COLLECTOR, COLD_A), _sent(COLLECTOR, COLLECTOR),
              {"module": "SubtensorModule", "event": "ColdkeySwapped", "attributes": [COLLECTOR, "5New"]})
    chain.add(950, _sent(COLLECTOR, COLD_Z), _executed(OK), index=1)
    chain.decoded[(950, 1)] = [{"call": "Proxy.proxy", "real": COLLECTOR, "delegate": PAYER, "call_hash": CALL_HASH}]
    _covered(journal, chain)
    with pytest.raises(po.PayoutError, match="--evidence"):
        ps.reconcile(journal, _config(), _hash(950), 0, evidence="  ")
    with pytest.raises(po.PayoutError, match="no finding of the collector at block"):
        ps.reconcile(journal, _config(), _hash(951), 0, evidence="x")
    with pytest.raises(po.PayoutError, match="no finding of the collector"):
        ps.reconcile(journal, _config("5Another"), _hash(950), 0, evidence="x")
    for event, kind in ((1, ps.KIND_POSITION), (2, ps.KIND_COLDKEY), (4, ps.KIND_EXECUTED)):
        with pytest.raises(po.PayoutError, match=f"a finding of kind {kind} is not reconciled"):
            ps.reconcile(journal, _config(), _hash(950), event, evidence="x")
    done = ps.reconcile(journal, _config(), _hash(950), 0, evidence=" paid by hand ")
    assert done == {"collector": COLLECTOR, "block_hash": _hash(950), "event_index": 0, "reconciled": "paid by hand"}
    with pytest.raises(po.PayoutError, match="reconciled already: paid by hand"):
        ps.reconcile(journal, _config(), _hash(950), 0, evidence="again")
    decisions = journal.db.execute("SELECT kind, target, decision, evidence FROM payout_decisions").fetchall()
    assert ("scan", f"{_hash(950)}:0", "reconciled", "paid by hand") in decisions
    (moved,) = [f for f in ps.findings(journal, COLLECTOR, 950, 950) if f["event_index"] == 0]
    assert moved["kind"] == ps.KIND_MOVED and moved["reconciled"] == "paid by hand"
    # The same block kept again (its hash and its events) keeps the person's decision and what was first found.
    read = asyncio.run(chain.block_read(950))
    again = asyncio.run(ps.classify(chain, COLLECTOR, 950, read))
    ps._store(journal, COLLECTOR, [950], [read], [[{**item, "to": "5Else"} for item in again]])
    assert ps.findings(journal, COLLECTOR, 950, 950)[0] == {**moved}


def test_a_block_number_that_names_two_blocks_among_the_findings_reconciles_nothing(journal):
    chain = ScanChain(head=1_000)
    chain.add(950, _sent(COLLECTOR, COLD_A))
    _covered(journal, chain)
    # A finding kept under another hash at the same number (a journal restored beside another chain, say).
    other = "0x" + "fe" * 32
    ps._store(journal, COLLECTOR, [950], [{"hash": other}],
              [[{"event_index": 0, "extrinsic_index": 0, "kind": ps.KIND_MOVED, "to": COLD_B}]])
    with pytest.raises(po.PayoutError, match="block 950 names 2 blocks: give its hash"):
        ps.reconcile(journal, _config(), 950, 0, evidence="paid by hand")
    assert [f["reconciled"] for f in ps.findings(journal, COLLECTOR, 950, 950)] == [None, None]
    assert ps.reconcile(journal, _config(), other, 0, evidence="paid by hand")["block_hash"] == other


def test_what_a_finding_keeps_is_its_detail_as_json(journal):
    chain = ScanChain(head=1_000)
    chain.add(950, _sent(COLLECTOR, COLD_A, amount=12))
    _covered(journal, chain)
    (row,) = journal.db.execute("SELECT detail FROM payout_scan_findings").fetchall()
    assert json.loads(row[0]) == {"amount": 12, "event": "SubtensorModule.StakeTransferred",
                                  "extrinsic_hash": f"0x{950:032x}{0:032x}", "netuid": 81, "to": COLD_A}


# -- the command and its timer -------------------------------------------------------------------------------------


def _command(monkeypatch, tmp_path, chain, *open_batches):
    from reliquary.ledger import cli

    class _Subtensor:
        async def close(self):
            return None

    async def fake_subtensor(network):
        return _Subtensor()

    monkeypatch.setattr(cli, "_subtensor", fake_subtensor)
    monkeypatch.setattr(cli, "_payout_chain", lambda subtensor, **kwargs: chain)
    path = tmp_path / "journal.sqlite"
    handle = po.Journal(path)
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal", payer=PAYER)
    for batch_id, block in open_batches:
        _open(handle, batch_id, block)
    handle.close()
    return cli, path


def _run(cli, *args):
    from typer.testing import CliRunner

    return CliRunner().invoke(cli.ledger_app, ["scan", *args])


def test_the_scan_command_reads_at_most_its_limit_under_the_journals_lock(tmp_path, monkeypatch):
    chain = ScanChain(head=2_500)
    cli, path = _command(monkeypatch, tmp_path, chain, ("b1", 900))
    hot = ["--collector-hotkey", "5Hot", "--journal", str(path)]
    first = _run(cli, *hot, "--max-blocks", "1000")
    assert first.exit_code == 0, first.output
    assert first.output.strip() == ("the scan holds blocks 900 to 1899 (0 read back, 999 read forward); the "
                                    "finalized head is 2500. The next run goes on")
    second = _run(cli, *hot)                            # 1,200 blocks by default: enough
    assert second.exit_code == 0, second.output
    assert second.output.strip() == ("the scan holds blocks 900 to 2500 (0 read back, 601 read forward); the "
                                     "finalized head is 2500")
    # A pass holds the journal: nothing is read.
    held, chain.head, chain.read = po.Journal(path), 2_510, []
    busy = _run(cli, *hot)
    held.close()
    assert busy.exit_code == cli.EXIT_BUSY and chain.read == []
    # Blocks that no longer link: a person looks. A read that failed: the next run reads again.
    chain.hashes[2_500] = "0x" + "ee" * 32
    broken = _run(cli, *hot)
    assert broken.exit_code == cli.EXIT_STOPPED and "the scan stopped: the node's hash of block 2500" in broken.output
    chain.hashes.clear()
    chain.unread = {2_505}
    failed = _run(cli, *hot)
    assert failed.exit_code == 1 and "the scan read nothing more: block 2505 could not be fetched" in failed.output
    for wrong in (["--journal", str(path)], [*hot, "--max-blocks", "0"]):
        assert _run(cli, *wrong).exit_code == 2


def test_the_scan_command_reconciles_a_finding_by_its_block_number_or_hash(tmp_path, monkeypatch):
    chain = ScanChain(head=1_000)
    chain.add(950, _sent(COLLECTOR, COLD_A))
    chain.add(960, _sent(COLLECTOR, COLD_B))
    cli, path = _command(monkeypatch, tmp_path, chain, ("b1", 900))
    assert _run(cli, "--collector-hotkey", "5Hot", "--journal", str(path)).exit_code == 0
    by_number = _run(cli, "--journal", str(path), "--reconcile", "950:0", "--evidence", "paid by hand, receipt 12")
    assert by_number.exit_code == 0, by_number.output
    assert f"block {_hash(950)}, event 0: reconciled (paid by hand, receipt 12)" in by_number.output
    # A pass holds the journal: nothing is reconciled.
    held = po.Journal(path)
    busy = _run(cli, "--journal", str(path), "--reconcile", f"{_hash(960)}:0", "--evidence", "receipt 13")
    held.close()
    assert busy.exit_code == cli.EXIT_BUSY
    by_hash = _run(cli, "--journal", str(path), "--reconcile", f"{_hash(960)}:0", "--evidence", "receipt 13")
    assert by_hash.exit_code == 0, by_hash.output
    for wrong in (["--reconcile", "950", "--evidence", "x"], ["--reconcile", "950:x", "--evidence", "x"],
                  ["--reconcile", "951:0"], ["--reconcile", "951:0", "--evidence", "x"],
                  ["--reconcile", "950:0", "--evidence", "again"]):
        refused = _run(cli, "--journal", str(path), *wrong)
        assert refused.exit_code == 2, (wrong, refused.output)
    handle = po.Journal(path)
    try:
        assert [f["reconciled"] for f in ps.findings(handle, COLLECTOR, 0, 10**9)] == ["paid by hand, receipt 12",
                                                                                     "receipt 13"]
    finally:
        handle.close()


def test_the_timer_runs_the_scan_between_the_passes():
    """The pass starts at 12:10 and 13:40 UTC and exits 4 when it finds the journal held: the scan runs at 2, 17,
    32 and 47 past the hour and is stopped after 6 minutes, so it never holds the journal at 10 or 40 past."""
    from pathlib import Path

    docker = Path(__file__).resolve().parents[2] / "docker"
    timer = (docker / "reliquary-payout-scan.timer").read_text()
    service = (docker / "reliquary-payout-scan.service").read_text()
    starts = [2, 17, 32, 47]
    assert "OnCalendar=*-*-* *:02,17,32,47:00 UTC" in timer and "AccuracySec=1s" in timer
    assert "TimeoutStartSec=360" in service and "SuccessExitStatus=4" in service
    assert "ledger scan --collector-hotkey ${PAYOUT_COLLECTOR_HOTKEY}" in service
    passes = (docker / "reliquary-payout.timer").read_text()
    for minute in (10, 40):
        assert f":{minute}:00 UTC" in passes
        assert not any(start <= minute < start + 6 for start in starts)
