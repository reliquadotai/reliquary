"""The public receipts can be checked by anyone, with no credential: against themselves, their index
line, and the blocks they name. Receipts here come from real passes over the fake delayed chain."""

from __future__ import annotations

import asyncio
import copy
import json

import pytest

from reliquary.ledger import payout as po
from reliquary.ledger import receipts as rc

from reliquary.ledger.receipts import INDEX_KEY, PUBLIC_PREFIX, index_entry, merge_index, receipt_batches
from reliquary.ledger.verify import NotAnObject, check_receipt, public_url, read_public, verify
from tests.unit.test_ledger_payout import (
    DAY_BLOCKS, OWNERS, PAID, DelayChain, _delay_pass, _ledger,
)
from tests.unit.test_ledger_payout import payer_journal  # noqa: F401  (fixture)
from tests.unit.test_ledger_payout import _named_accounts  # noqa: F401  (autouse fixture: named accounts)


def _published(payer_journal):
    """Two executed passes of a delayed payer, as ``ledger publish`` would put them: the announcement's
    receipt, then the payment's, and the index over both. Also the chain's blocks."""
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    announced = _delay_pass(obligations, payer_journal, chain)
    chain.head += DAY_BLOCKS
    paid = _delay_pass(obligations, payer_journal, chain)
    receipts = {f"{PUBLIC_PREFIX}transfers/{r['pass_day']}/{name}.json": json.loads(json.dumps(r))
                for name, r in (("announce", announced), ("pay", paid))}
    index = merge_index(None, [index_entry(r, key) for key, r in receipts.items()])
    blocks: dict[int, set[str]] = {}
    for receipt in (announced, paid):
        for batch in receipt["batches"]:
            for e in (batch.get("announcement") or {}).get("extrinsics") or []:
                blocks.setdefault(e["block_number"], set()).add(e["extrinsic_hash"].lower())
            if batch.get("block_number"):
                blocks.setdefault(batch["block_number"], set()).add(batch["extrinsic_hash"].lower())
    return index, receipts, blocks


def _reader(blocks):
    async def read(number):
        return blocks.get(number, set())
    return read


def test_published_receipts_of_a_delayed_payer_check_out_against_the_chain(payer_journal):
    index, receipts, blocks = _published(payer_journal)
    verdict = asyncio.run(verify(index, receipts, blocks=_reader(blocks)))
    assert verdict.ok, verdict.problems
    assert verdict.receipts == 2 and verdict.paid_batches == 1 and verdict.announced_batches == 1
    # The payment, and its announcement: the paying receipt names it in its history, the announcing one as the
    # batch's own extrinsic. Each is found once.
    assert verdict.extrinsics_found == 2


def test_an_extrinsic_that_is_not_in_its_block_is_a_problem(payer_journal):
    index, receipts, blocks = _published(payer_journal)
    for hashes in blocks.values():
        hashes.clear()
    verdict = asyncio.run(verify(index, receipts, blocks=_reader(blocks)))
    assert not verdict.ok and any("is not in block" in p for p in verdict.problems)


def test_a_block_that_cannot_be_read_is_unread_not_a_problem(payer_journal):
    index, receipts, _ = _published(payer_journal)

    async def unreadable(number):
        return None

    verdict = asyncio.run(verify(index, receipts, blocks=unreadable))
    assert verdict.ok and not verdict.complete and verdict.unread and verdict.extrinsics_found == 0
    assert verdict.to_dict()["complete"] is False


def _paying(receipts):
    return next(r for r in receipts.values() if r["paid"]["transfers"])


@pytest.mark.parametrize("tamper, problem", [
    (lambda r: r["paid"].update(rao=r["paid"]["rao"] + 1), "add up to"),
    (lambda r: r["batches"][0]["transfers"][0].update(amount_rao=0), "positive amount"),
    (lambda r: r["batches"][0]["transfers"][0].update(coldkey=""), "without a coldkey"),
    (lambda r: r["batches"][0].update(extrinsic_hash=None), "no extrinsic hash"),
    (lambda r: r["batches"][0]["announcement"].update(executable_from_block=1), "not announcement"),
    (lambda r: r["batches"][0].update(block_number=r["batches"][0]["announcement"]["announced_block"]),
     "before its announcement's delay"),
    (lambda r: r.update(mode=po.MODE_DRY_RUN), "not a 'dry-run'"),
])
def test_a_receipt_that_contradicts_itself_is_a_problem(payer_journal, tamper, problem):
    _, receipts, _ = _published(payer_journal)
    receipt = copy.deepcopy(_paying(receipts))
    assert check_receipt(receipt) == []
    tamper(receipt)
    assert any(problem in p for p in check_receipt(receipt)), check_receipt(receipt)


def test_a_batch_paid_on_an_older_copy_is_judged_by_the_announcements_it_consumed(payer_journal):
    # A batch settled on an execution read on the chain keeps its own announcement's block, and names apart the
    # blocks of the announcements that execution consumed: an older copy may be executed before the journal's own
    # was executable. Its payment is judged by those, each past the delay.
    _, receipts, _ = _published(payer_journal)
    receipt = copy.deepcopy(_paying(receipts))
    batch = receipt["batches"][0]
    announcement = batch["announcement"]
    own, delay = announcement["announced_block"], announcement["delay"]
    older = own - 50
    batch["block_number"] = older + delay
    assert [p for p in check_receipt(receipt) if "before its announcement's delay had passed" in p]
    announcement["consumed_blocks"] = [older]
    assert check_receipt(receipt) == []
    label = f"batch {batch['batch_id']}"
    for consumed in ([older, own], [older + 1]):
        announcement["consumed_blocks"] = consumed
        assert check_receipt(receipt) == [
            f"{receipt['pass_day']}: {label}: paid at block {older + delay}, before the delay of the announcement(s) "
            f"it consumed had passed (block(s) {', '.join(map(str, consumed))}, delay {delay})"] or \
            any("before the delay of the announcement(s) it consumed had passed" in p for p in check_receipt(receipt))
    announcement["consumed_blocks"] = [older]
    announcement["delay"] = None
    assert any("before the delay of the announcement(s) it consumed had passed (block(s) " + str(older) + ", delay None)"
               in p for p in check_receipt(receipt)), check_receipt(receipt)
    announcement["delay"] = delay
    for consumed in ([], "12", [0], [True], [older, None], 5, [float(older)], {"block": older}):
        announcement["consumed_blocks"] = consumed
        assert any(f"the blocks of the announcements its execution consumed read {consumed!r}, not a list of one "
                   "block or more" in p for p in check_receipt(receipt)), (consumed, check_receipt(receipt))
    announcement["consumed_blocks"] = [older]
    batch["state"] = po.BATCH_ANNOUNCED
    assert any("it names the announcements an execution consumed, and is not shown paid" in p
               for p in check_receipt(receipt)), check_receipt(receipt)


def test_an_index_line_that_differs_from_its_receipt_is_a_problem(payer_journal):
    index, receipts, _ = _published(payer_journal)
    entry = next(e for e in index["receipts"] if e["transfers"])
    asyncio.run(verify(index, receipts))
    entry["paid_batches"] = ["0x" + "00" * 32]
    verdict = asyncio.run(verify(index, receipts))
    assert any("different paid extrinsics" in p for p in verdict.problems)
    entry["rao"] = 1
    assert any("the index says 1 rao" in p for p in asyncio.run(verify(index, receipts)).problems)


def test_an_index_line_names_the_announcements_its_receipt_shows(payer_journal):
    index, receipts, _ = _published(payer_journal)
    (batch,) = payer_journal.batches()
    # The block each line was written at is the publisher's own word: these lines were built with none, and
    # the receipts are checked against the announcements a line names, whatever that block.
    names = [{"call_hash": batch["call_hash"], "announced_block": batch["announced_block"], "listed_block": None}]
    # The receipt of the pass that announced, and the one of the pass that paid: both name the announcement.
    assert [e["announced_batches"] for e in index["receipts"]] == [names, names]
    entry = index["receipts"][0]
    entry["announced_batches"] = [{**names[0], "announced_block": names[0]["announced_block"] + 1}]
    assert any("different announcements" in p for p in asyncio.run(verify(index, receipts)).problems)
    entry["announced_batches"] = []
    assert any("different announcements" in p for p in asyncio.run(verify(index, receipts)).problems)
    entry["announced_batches"] = [{**names[0], "listed_block": names[0]["announced_block"] + 3}]
    assert not any("different announcements" in p for p in asyncio.run(verify(index, receipts)).problems)
    # A line written before the index listed announcements has none to compare.
    del entry["announced_batches"]
    assert asyncio.run(verify(index, receipts)).ok


def test_a_receipt_listed_but_not_published_is_a_problem(payer_journal):
    index, receipts, _ = _published(payer_journal)
    receipts.pop(next(iter(receipts)))
    assert any("not published" in p for p in asyncio.run(verify(index, receipts)).problems)


def test_the_public_address_works_from_the_bucket_root_or_the_prefix_and_reads_only_listed_keys(payer_journal):
    index, receipts, _ = _published(payer_journal)
    key = next(iter(receipts))
    for base in ("https://pub.example/", "https://pub.example/reliquary/public/payouts"):
        assert public_url(base, key) == f"https://pub.example/{key}"
        assert public_url(base, INDEX_KEY) == f"https://pub.example/{INDEX_KEY}"
    index = copy.deepcopy(index)
    index["receipts"].append({"key": "elsewhere/secret.json"})
    index["receipts"].append({"key": f"{PUBLIC_PREFIX}../x.json"})
    served = {f"https://pub.example/{INDEX_KEY}": index,
              **{f"https://pub.example/{k}": r for k, r in receipts.items()}}
    asked = []

    def fetch(url):
        asked.append(url)
        return served[url]

    got_index, got = read_public("https://pub.example", fetch=fetch)
    assert got == receipts and got_index == index
    assert not any("secret" in url or ".." in url for url in asked)


def test_the_command_says_ok_or_exits_1(payer_journal, monkeypatch):
    from typer.testing import CliRunner

    from reliquary.ledger import cli, verify as vf

    index, receipts, _ = _published(payer_journal)
    monkeypatch.setattr(vf, "read_public", lambda base, **_: (index, receipts))
    result = CliRunner().invoke(cli.ledger_app, ["verify-receipts", "--base-url", "https://pub.example", "--no-chain"])
    assert result.exit_code == 0 and "OK" in result.output
    _paying(receipts)["paid"]["rao"] += 1
    result = CliRunner().invoke(cli.ledger_app, ["verify-receipts", "--base-url", "https://pub.example", "--no-chain",
                                                 "--json"])
    assert result.exit_code == 1 and json.loads(result.output)["ok"] is False


# -- contract offsets ---------------------------------------------------------------------------------------------

OID = "a" * 64


def _offset(oid=OID, gross=100, taken=40, **changes):
    return {"obligation_id": oid, "task_id": PAID, "hotkey": "5A", "gross_rao": gross, "offset_rao": taken, **changes}


def _with_offsets(payer_journal, *listed, published=None):
    index, receipts, _ = copy.deepcopy(published) if published is not None else _published(payer_journal)
    for receipt, offsets in zip(receipts.values(), listed):
        if offsets is None:
            receipt.pop("contract_offsets", None)
        else:
            receipt["contract_offsets"] = offsets
    return asyncio.run(verify(index, receipts))


def test_receipts_list_their_contract_offsets_and_older_ones_none(payer_journal):
    _, receipts, _ = _published(payer_journal)
    assert all(r["contract_offsets"] == [] for r in receipts.values())
    # Taken in part, and taken whole from an obligation no transfer pays; a receipt older than offsets lists none.
    verdict = _with_offsets(payer_journal, None, [_offset(), _offset("b" * 64, gross=70, taken=70)])
    assert verdict.ok, verdict.problems


@pytest.mark.parametrize("listed, problem", [
    ({"obligation_id": OID}, "not a list"),
    (["x"], "not an object"),
    ([_offset(oid="")], "names the obligation id ''"),
    ([_offset(oid=7)], "names the obligation id 7"),
    ([_offset(task_id=None)], "names the task id None"),
    ([_offset(hotkey="")], "names the hotkey ''"),
    ([_offset(gross=0, taken=0)], "not whole numbers"),
    ([_offset(taken=0)], "not whole numbers"),
    ([_offset(taken=101)], "not whole numbers"),
    ([_offset(taken=-1)], "not whole numbers"),
    ([_offset(gross=True, taken=True)], "not whole numbers"),
    ([_offset(taken=40.0)], "not whole numbers"),
    ([_offset(), _offset(taken=30)], "listed more than once"),
])
def test_a_contract_offset_that_does_not_read_is_a_problem(payer_journal, listed, problem):
    verdict = _with_offsets(payer_journal, listed)
    assert not verdict.ok and len(verdict.problems) == 1, verdict.problems
    assert problem in verdict.problems[0]


def test_an_obligation_taken_whole_and_paid_is_a_problem(payer_journal):
    published = _published(payer_journal)
    first = next(iter(published[1].values()))
    oid = next(oid for batch in receipt_batches(first) for t in batch.get("transfers") or []
               for oid in t["obligation_ids"])
    verdict = _with_offsets(payer_journal, [_offset(oid, gross=50, taken=50)], published=published)
    assert not verdict.ok and len(verdict.problems) == 1
    assert f"obligation {oid} was taken whole by a contract debt, and a transfer of the receipt pays it" in \
        verdict.problems[0]
    # Taken in part, it is paid what is left: no problem here (the watch checks the amount against the archives).
    assert _with_offsets(payer_journal, [_offset(oid, gross=50, taken=20)], published=published).ok


def test_what_a_debt_takes_never_moves_from_one_receipt_to_the_next(payer_journal):
    assert _with_offsets(payer_journal, [_offset()], [_offset()]).ok
    for moved in (_offset(taken=41), _offset(gross=101)):
        verdict = _with_offsets(payer_journal, [_offset()], [moved])
        assert not verdict.ok and len(verdict.problems) == 1
        assert "never moves once published" in verdict.problems[0]

def _announcing(index, receipts):
    """The announcing pass's receipt alone, and the index of it alone."""
    key, receipt = next((k, r) for k, r in receipts.items() if not r["paid"]["transfers"])
    return {**index, "receipts": [e for e in index["receipts"] if e["key"] == key]}, {key: receipt}, key, receipt


def test_the_announcing_receipt_names_its_announcement_as_the_batchs_own_extrinsic(payer_journal):
    index, receipts, blocks = _published(payer_journal)
    index, receipts, key, receipt = _announcing(index, receipts)
    (batch,) = receipt["batches"]
    assert batch["state"] == po.BATCH_ANNOUNCED and batch["stage"] == po.STAGE_ANNOUNCE
    assert batch["announcement"]["extrinsics"] == []
    verdict = asyncio.run(verify(index, receipts, blocks=_reader(blocks)))
    assert verdict.ok and verdict.extrinsics_found == 1, verdict.problems
    # Absent from the block it names: a problem.
    blocks[batch["block_number"]].discard(batch["extrinsic_hash"].lower())
    verdict = asyncio.run(verify(index, receipts, blocks=_reader(blocks)))
    assert verdict.problems == [f"{key} batch {batch['batch_id']} announcement: extrinsic "
                                f"{batch['extrinsic_hash'].lower()} is not in block {batch['block_number']}"]
    # Only an announced batch's own extrinsic at the stage of its announcement is its announcement: at another
    # stage (its execution, in flight) or in another state, it is not looked for as one.
    blocks[batch["block_number"]].add(batch["extrinsic_hash"].lower())
    for change in ({"stage": po.STAGE_EXECUTE}, {"stage": None}, {"state": "withdrawn"}):
        verdict = asyncio.run(verify(index, receipts | {key: {**receipt, "batches": [{**batch, **change}]}},
                                     blocks=_reader(blocks)))
        assert verdict.extrinsics_found == 0 and not any("announcement" in p for p in verdict.problems), change


def test_an_announcement_absent_from_its_block_is_a_problem_in_both_receipts_that_name_it(payer_journal):
    index, receipts, blocks = _published(payer_journal)
    (batch,) = payer_journal.batches()
    (announce,) = [e for e in payer_journal.history(batch["batch_id"]) if e["stage"] == po.STAGE_ANNOUNCE]
    blocks[announce["block_number"]].discard(announce["extrinsic_hash"].lower())
    verdict = asyncio.run(verify(index, receipts, blocks=_reader(blocks)))
    wrong = [p for p in verdict.problems if "announcement: extrinsic" in p]
    assert sorted(p.split(" ")[0] for p in wrong) == sorted(receipts)
    assert verdict.extrinsics_found == 1              # the payment
    # A batch's history is looked for whatever the batch's state: shown in another, it is read all the same.
    paying = _paying(receipts)
    paying["batches"][0]["state"] = "withdrawn"
    wrong = [p for p in asyncio.run(verify(index, receipts, blocks=_reader(blocks))).problems
             if "announcement: extrinsic" in p]
    assert sorted(p.split(" ")[0] for p in wrong) == sorted(receipts)


@pytest.mark.parametrize("tamper, problem", [
    (lambda a: a.update(extrinsics="0xabc"), "its announcement's extrinsics are not a list: '0xabc'"),
    (lambda a: a["extrinsics"].__setitem__(0, "0xabc"), "its announcement's extrinsic 0 is not an object: '0xabc'"),
    (lambda a: a["extrinsics"][0].update(block_number="12"), "its announcement's extrinsic 0 does not read"),
    (lambda a: a["extrinsics"][0].update(block_number=0), "its announcement's extrinsic 0 does not read"),
    (lambda a: a["extrinsics"][0].update(block_number=True), "its announcement's extrinsic 0 does not read"),
    (lambda a: a["extrinsics"][0].update(extrinsic_hash=7), "its announcement's extrinsic 0 does not read"),
    (lambda a: a["extrinsics"][0].update(extrinsic_hash=""), "its announcement's extrinsic 0 does not read"),
    (lambda a: a["extrinsics"][0].update(stage=None), "its announcement's extrinsic 0 does not read"),
], ids=["not a list", "not an object", "block as text", "block zero", "block a boolean", "hash a number",
        "hash empty", "no stage"])
def test_a_malformed_history_entry_is_a_problem_and_never_looked_for(payer_journal, tamper, problem):
    index, receipts, blocks = _published(payer_journal)
    receipt = _paying(receipts)
    (batch,) = receipt["batches"]
    tamper(batch["announcement"])
    asked = []

    async def read(number):
        asked.append(number)
        return blocks.get(number, set())

    verdict = asyncio.run(verify(index, receipts, blocks=read))
    label = f"batch {batch['batch_id']}: {problem}"
    assert any(label in p for p in verdict.problems), verdict.problems
    assert any(label in p for p in check_receipt(receipt))
    # What it does not read is not looked for in a block: the payment and the announcing receipt's own are.
    assert verdict.extrinsics_found == 2 and all(isinstance(n, int) and n > 0 for n in asked)


def test_a_history_entry_with_no_block_is_one_that_did_not_land(payer_journal):
    index, receipts, blocks = _published(payer_journal)
    (batch,) = _paying(receipts)["batches"]
    batch["announcement"]["extrinsics"].append({"stage": po.STAGE_ANNOUNCE, "outcome": "dropped", "nonce": 9,
                                                "extrinsic_hash": "0x" + "dd" * 32, "block_number": None})
    verdict = asyncio.run(verify(index, receipts, blocks=_reader(blocks)))
    assert verdict.ok and verdict.extrinsics_found == 2, verdict.problems


def test_a_payment_whose_hash_is_not_text_is_shown_paid_with_none(payer_journal):
    _, receipts, _ = _published(payer_journal)
    receipt = _paying(receipts)
    receipt["batches"][0]["extrinsic_hash"] = 7
    assert any("shown paid with no extrinsic hash" in p for p in check_receipt(receipt))


@pytest.mark.parametrize("tamper", [lambda e: e.update(extrinsic_hash=None), lambda e: e.update(block_number=None)],
                         ids=["no hash", "no block"])
def test_a_history_entry_said_to_have_landed_names_its_hash_and_its_block(payer_journal, tamper):
    index, receipts, blocks = _published(payer_journal)
    receipt = _paying(receipts)
    (batch,) = receipt["batches"]
    (entry,) = batch["announcement"]["extrinsics"]
    assert entry["outcome"] == "landed"
    tamper(entry)
    said = f"batch {batch['batch_id']}: its announcement's extrinsic 0 is said to have landed without its hash and its block"
    verdict = asyncio.run(verify(index, receipts, blocks=_reader(blocks)))
    assert any(said in p for p in verdict.problems) and any(said in p for p in check_receipt(receipt))
    assert verdict.extrinsics_found == 2           # the payment, and the announcing receipt's own
    # One that did not land may name no block, and is not looked for.
    entry.update(outcome="dropped", extrinsic_hash="0x" + "dd" * 32, block_number=None)
    assert not any("extrinsic 0" in p for p in check_receipt(receipt))


@pytest.mark.parametrize("stage, name", [(po.STAGE_EXECUTE, "execution"), (po.STAGE_WITHDRAW, "removal"),
                                         ("another", "another")])
def test_every_extrinsic_a_history_says_landed_is_looked_for_in_its_block(payer_journal, stage, name):
    index, receipts, blocks = _published(payer_journal)
    key, receipt = next((k, r) for k, r in receipts.items() if r["paid"]["transfers"])
    (batch,) = receipt["batches"]
    digest = "0x" + "ee" * 32
    batch["announcement"]["extrinsics"] += [
        {"stage": stage, "outcome": "landed", "nonce": 9, "extrinsic_hash": digest.upper().replace("0X", "0x"),
         "block_number": 77},
        {"stage": stage, "outcome": "refused by the pool", "nonce": 9, "extrinsic_hash": "0x" + "ef" * 32,
         "block_number": 78}]                       # did not land: not looked for
    verdict = asyncio.run(verify(index, receipts, blocks=_reader(blocks)))
    assert verdict.problems == [f"{key} batch {batch['batch_id']} {name}: extrinsic {digest} is not in block 77"]
    blocks[77] = {digest}
    verdict = asyncio.run(verify(index, receipts, blocks=_reader(blocks)))
    assert verdict.ok and verdict.extrinsics_found == 3, verdict.problems


@pytest.mark.parametrize("block", [None, 0, -3, "12", True])
def test_a_batch_shown_paid_names_the_block_it_landed_in(payer_journal, block):
    index, receipts, blocks = _published(payer_journal)
    receipt = _paying(receipts)
    (batch,) = receipt["batches"]
    batch["block_number"] = block
    asked = []

    async def read(number):
        asked.append(number)
        return blocks.get(number, set())

    verdict = asyncio.run(verify(index, receipts, blocks=read))
    said = f"batch {batch['batch_id']}: shown paid with no block it landed in ({block!r})"
    assert any(said in p for p in verdict.problems) and any(said in p for p in check_receipt(receipt))
    assert verdict.extrinsics_found == 1 and all(isinstance(n, int) and n > 0 for n in asked)


@pytest.mark.parametrize("change, problem", [
    ({"extrinsic_hash": None}, "shown announced with no extrinsic hash"),
    ({"extrinsic_hash": ""}, "shown announced with no extrinsic hash"),
    ({"extrinsic_hash": 7}, "shown announced with no extrinsic hash"),
    ({"announced_block": None}, "shown announced with no block its announcement landed in"),
    ({"announced_block": 0}, "shown announced with no block its announcement landed in"),
    ({"announced_block": "12"}, "shown announced with no block its announcement landed in"),
    ({"announcement": None}, "shown announced with no block its announcement landed in"),
], ids=["no hash", "empty hash", "hash a number", "no block", "block zero", "block as text", "no announcement"])
def test_a_batch_shown_announced_names_its_announcements_hash_and_block(payer_journal, change, problem):
    index, receipts, blocks = _published(payer_journal)
    index, receipts, key, receipt = _announcing(index, receipts)
    (batch,) = receipt["batches"]
    if "announced_block" in change:
        batch["announcement"].update(change)
    else:
        batch.update(change)
    asked = []

    async def read(number):
        asked.append(number)
        return blocks.get(number, set())

    verdict = asyncio.run(verify(index, receipts, blocks=read))
    assert any(f"{key} batch {batch['batch_id']}: {problem}" in p for p in verdict.problems), verdict.problems
    assert verdict.extrinsics_found == 0 and asked == []


@pytest.mark.parametrize("stage", ["execute", "withdraw"])
def test_a_batch_shown_announced_at_another_stage_is_not_held_to_its_announcements_extrinsic(payer_journal, stage):
    # An execution or a removal tried and not landed: the batch is still announced, and its own extrinsic is none.
    index, receipts, blocks = _published(payer_journal)
    index, receipts, key, receipt = _announcing(index, receipts)
    (batch,) = receipt["batches"]
    batch.update(stage=stage, extrinsic_hash=None, block_number=None)
    asked = []

    async def read(number):
        asked.append(number)
        return blocks.get(number, set())

    verdict = asyncio.run(verify(index, receipts, blocks=read))
    assert not any("shown announced" in p for p in verdict.problems + check_receipt(receipt)), verdict.problems
    assert verdict.extrinsics_found == 0 and asked == []


def test_the_announcing_receipts_own_extrinsic_is_looked_for_in_the_block_its_announcement_names(payer_journal):
    index, receipts, blocks = _published(payer_journal)
    index, receipts, key, receipt = _announcing(index, receipts)
    (batch,) = receipt["batches"]
    landed, digest = batch["announcement"]["announced_block"], batch["extrinsic_hash"].lower()
    assert batch["block_number"] == landed
    # A receipt that does not name the batch's block: its announcement's block is read.
    batch["block_number"] = None
    verdict = asyncio.run(verify(index, receipts, blocks=_reader(blocks)))
    assert verdict.ok and verdict.extrinsics_found == 1, verdict.problems
    # One that names another: a problem, and the announcement's block is the one read.
    batch["block_number"] = landed + 1
    blocks[landed + 1] = {digest}
    blocks[landed].discard(digest)
    verdict = asyncio.run(verify(index, receipts, blocks=_reader(blocks)))
    assert verdict.problems == [
        f"{key} batch {batch['batch_id']}: its announcement landed in block {landed}, and the batch names block "
        f"{landed + 1}",
        f"{key} batch {batch['batch_id']} announcement: extrinsic {digest} is not in block {landed}"]


def test_the_command_says_a_check_with_a_block_it_could_not_read_is_incomplete(payer_journal, monkeypatch):
    from typer.testing import CliRunner

    from reliquary.ledger import cli, verify as vf

    index, receipts, blocks = _published(payer_journal)
    unread = set(blocks)

    class _Subtensor:
        async def close(self):
            return None

    async def subtensor(network):
        return _Subtensor()

    async def read(number):
        return None if number in unread else blocks.get(number, set())

    monkeypatch.setattr(vf, "read_public", lambda base, **_: (index, receipts))
    monkeypatch.setattr(vf, "chain_blocks", lambda node: read)
    monkeypatch.setattr(cli, "_subtensor", subtensor)

    def run(*extra):
        return CliRunner().invoke(cli.ledger_app, ["verify-receipts", "--base-url", "https://pub.example", *extra])

    # No block read: nothing contradicts the receipts, and the check is not complete.
    text = run()
    assert text.exit_code == cli.EXIT_INCOMPLETE == 5, text.output
    assert text.output.strip().splitlines()[-1] == "INCOMPLETE" and "  unread: " in text.output
    said = json.loads(run("--json").output)
    assert run("--json").exit_code == 5 and (said["ok"], said["complete"]) == (True, False) and said["unread"]
    # One block unread is enough.
    unread = {min(blocks)}
    left = json.loads(run("--json").output)["unread"]
    assert run().exit_code == 5 and left and all(f"block {min(blocks)} could not be read" in u for u in left)
    # Every block read: OK.
    unread = set()
    done = run()
    assert done.exit_code == 0 and done.output.strip().splitlines()[-1] == "OK"
    assert json.loads(run("--json").output)["complete"] is True
    # A problem beside an unread block: NOT OK, exit 1, the block still said.
    unread = set(blocks)
    _paying(receipts)["paid"]["rao"] += 1
    wrong = run()
    assert wrong.exit_code == 1 and wrong.output.strip().splitlines()[-1] == "NOT OK" and "  unread: " in wrong.output
    said = json.loads(run("--json").output)
    assert (said["ok"], said["complete"]) == (False, False)
    # Without the chain, nothing is read and nothing is left unread.
    _paying(receipts)["paid"]["rao"] -= 1
    assert run("--no-chain").exit_code == 0


def test_an_announcement_that_is_not_an_object_is_a_problem(payer_journal):
    index, receipts, _ = _published(payer_journal)
    key, receipt = next((k, r) for k, r in receipts.items() if r["paid"]["transfers"])
    (batch,) = receipt["batches"]
    batch["announcement"] = "0xabc"
    assert (f"{receipt['pass_day']} batch {batch['batch_id']}: an announcement that is not an object: '0xabc'"
            in check_receipt(receipt))
    # Against its index line, what the receipt shows of its announcements does not read: said, never a crash.
    problems = asyncio.run(verify(index, receipts)).problems
    assert any(p.startswith(f"{key}: does not read as a receipt (") for p in problems), problems


@pytest.mark.parametrize("change, problem", [
    (lambda index: index["receipts"].append("x"), "index line 2 is not an object ('x')"),
    (lambda index: index["receipts"].append(None), "index line 2 is not an object (None)"),
    (lambda index: index["receipts"].append(dict(index["receipts"][0])), "the index does not read as the index"),
    (lambda index: index["receipts"].append({"key": "elsewhere/x.json"}), "the index does not read as the index"),
    (lambda index: index.update(schema="another"), "the index does not read as the index"),
    (lambda index: index["receipts"][0].update(as_of="soon"), "the index does not read as the index"),
], ids=["a line that is text", "a line that is null", "a key listed twice", "a key outside the prefix",
        "another schema", "a time that is not a number"])
def test_an_index_that_does_not_read_as_one_fails_and_its_receipts_are_still_verified(payer_journal, change,
                                                                                     problem):
    index, receipts, blocks = _published(payer_journal)
    assert asyncio.run(verify(index, receipts)).ok
    change(index)
    verdict = asyncio.run(verify(index, receipts, blocks=_reader(blocks)))
    assert not verdict.ok and any(problem in p for p in verdict.problems), verdict.problems
    assert verdict.receipts >= 2


def test_a_line_that_is_not_an_object_is_said_even_where_the_index_says_it_first(payer_journal):
    index, receipts, _ = _published(payer_journal)
    index["receipts"][1:1] = [7, "x"]
    problems = asyncio.run(verify(index, receipts)).problems
    assert [p for p in problems if p.startswith("index line")] == [
        "index line 1 is not an object (7): it names no receipt, and nothing is verified for it",
        "index line 2 is not an object ('x'): it names no receipt, and nothing is verified for it"]
    assert any(p.startswith("the index does not read as the index of published receipts:") for p in problems)


@pytest.mark.parametrize("index", ["x", 7, None, ["receipts"]])
def test_an_index_that_is_not_an_object_verifies_nothing_and_fails(index):
    verdict = asyncio.run(verify(index, {}))
    assert verdict.problems == [f"the index is not an object ({type(index).__name__}): no receipt it names is "
                                "verified"]
    assert verdict.receipts == 0 and not verdict.ok


@pytest.mark.parametrize("receipt", ["x", 7, None, ["a"]])
def test_a_published_receipt_that_is_not_an_object_is_a_problem(payer_journal, receipt):
    index, receipts, _ = _published(payer_journal)
    key = next(iter(receipts))
    receipts[key] = receipt
    problems = asyncio.run(verify(index, receipts)).problems
    if receipt is None:
        assert f"{key}: listed in the index, not published" in problems
    else:
        assert f"{key}: the published receipt is not an object ({type(receipt).__name__})" in problems


@pytest.mark.parametrize("tamper", [
    lambda r: r.update(batches=[7]),
    lambda r: r.update(paid=[1]),
    lambda r: r["batches"][0].update(transfers=[7]),
], ids=["a batch that is a number", "totals that are a list", "a transfer that is a number"])
def test_a_receipt_whose_parts_do_not_read_is_a_problem_not_a_crash(payer_journal, tamper):
    index, receipts, blocks = _published(payer_journal)
    key, receipt = next((k, r) for k, r in receipts.items() if r["paid"]["transfers"])
    tamper(receipt)
    verdict = asyncio.run(verify(index, receipts, blocks=_reader(blocks)))
    assert any(p.startswith(f"{key}: does not read as a receipt (") for p in verdict.problems), verdict.problems
    # The other receipt is verified all the same.
    assert verdict.receipts == 2 and verdict.extrinsics_found == 1


def test_the_public_reader_refuses_an_index_or_a_line_that_is_not_an_object_and_reads_each_receipt_once(
        payer_journal):
    """The watch's reading: an index or a line that is not an object, and nothing is read as the index lists (the
    watch says the receipts could not be read)."""
    index, receipts, _ = _published(payer_journal)
    for document in ("<html>not json</html>", 7, ["receipts"]):
        with pytest.raises(NotAnObject) as refused:
            read_public("https://pub.example", fetch=lambda url, document=document: document)
        assert refused.value.document == document and refused.value.line is None
        assert str(refused.value) == (f"the index at https://pub.example/{INDEX_KEY} is not an object "
                                      f"({type(document).__name__}): it lists no receipt")
    key = next(iter(receipts))
    index = copy.deepcopy(index)
    served = {f"https://pub.example/{INDEX_KEY}": index, **{f"https://pub.example/{k}": r for k, r in receipts.items()}}
    asked = []

    def fetch(url):
        asked.append(url)
        return served[url]

    index["receipts"] += [{"key": 7}, dict(index["receipts"][0])]
    got_index, got = read_public("https://pub.example", fetch=fetch)
    assert got == receipts and got_index == index
    assert asked.count(f"https://pub.example/{key}") == 1 and len(asked) == 1 + len(receipts)
    index["receipts"].append("x")
    asked.clear()
    with pytest.raises(NotAnObject) as refused:
        read_public("https://pub.example", fetch=fetch)
    assert str(refused.value) == (f"line 4 of the index at https://pub.example/{INDEX_KEY} is not an object (str): "
                                  "the receipts are not read as it lists them")
    assert refused.value.document is index and refused.value.line == 4 and asked == [f"https://pub.example/{INDEX_KEY}"]


def _serving(monkeypatch, index_body: bytes, receipts):
    """``fetch_bytes`` at https://pub.example: the index's bytes and each receipt as JSON; what was asked."""
    from reliquary.ledger import verify as vf

    served = {f"https://pub.example/{INDEX_KEY}": index_body,
              **{f"https://pub.example/{k}": json.dumps(r).encode() for k, r in receipts.items()}}
    asked = []

    def fetch_bytes(url, **_):
        asked.append(url)
        return served[url]

    monkeypatch.setattr(vf, "fetch_bytes", fetch_bytes)
    return asked


def _command(*extra):
    from typer.testing import CliRunner

    from reliquary.ledger import cli

    return CliRunner().invoke(cli.ledger_app, ["verify-receipts", "--base-url", "https://pub.example", "--no-chain",
                                               "--json", *extra])


def test_the_command_reads_the_index_as_the_publisher_and_the_pass_read_it(payer_journal, monkeypatch):
    index, receipts, _ = _published(payer_journal)
    asked = _serving(monkeypatch, json.dumps(index).encode(), receipts)
    result = _command()
    assert result.exit_code == 0 and json.loads(result.output)["receipts"] == 2, result.output
    assert len(asked) == 1 + len(receipts)


@pytest.mark.parametrize("body, problem", [
    (lambda index: json.dumps({**index, "receipts": [*index["receipts"], "x"]}),
     lambda index: rc.index_problem({**index, "receipts": [*index["receipts"], "x"]})),
    (lambda index: json.dumps({**index, "receipts": [*index["receipts"], index["receipts"][0]]}),
     lambda index: rc.index_problem({**index, "receipts": [*index["receipts"], index["receipts"][0]]})),
    (lambda index: json.dumps({**index, "schema": "another"}),
     lambda index: rc.index_problem({**index, "schema": "another"})),
    (lambda index: json.dumps(index["receipts"]), lambda index: rc.index_problem(index["receipts"])),
    (lambda index: "<html>not json</html>", lambda index: "it is not JSON"),
    (lambda index: '{"schema": ' + "9" * 5000 + "}",
     lambda index: "it is JSON that is not read here: a whole number too long, or values nested too deep"),
], ids=["a line that is not an object", "a key listed twice", "another schema", "a list", "not JSON",
        "a whole number too long"])
def test_the_command_fails_on_an_index_that_does_not_read_as_one_and_reads_no_receipt(payer_journal, monkeypatch,
                                                                                     body, problem):
    index, receipts, _ = _published(payer_journal)
    asked = _serving(monkeypatch, body(index).encode(), receipts)
    result = _command()
    assert result.exit_code == 1, result.output
    said = problem(index)
    assert said
    assert json.loads(result.output)["problems"] == [
        f"{INDEX_KEY} does not read as the index of published receipts: {said}: no receipt it names is verified"]
    assert asked == [f"https://pub.example/{INDEX_KEY}"]


# -- every extrinsic said to have landed, whatever the batch's state --------------------------------------------------

# Every state a batch is stored in.
STATES = (po.BATCH_PREPARED, po.BATCH_ANNOUNCING, po.BATCH_ANNOUNCED, po.BATCH_SUBMITTED, po.BATCH_WITHDRAWING,
          po.BATCH_FINALIZED, po.BATCH_FAILED, po.BATCH_EXPIRED, po.BATCH_BLOCKED, po.BATCH_FOREIGN, po.BATCH_UNKNOWN,
          po.BATCH_MISMATCH, po.BATCH_VOID, po.BATCH_WITHDRAWN, po.BATCH_SUSPENDED)
REMOVAL = "0x" + "cd" * 32


def test_the_states_tested_are_every_state_a_batch_is_stored_in():
    stored = {value for name, value in vars(po).items() if name.startswith("BATCH_") and isinstance(value, str)}
    never_stored = {po.BATCH_PENDING, po.BATCH_UNREADABLE, po.BATCH_REFUSED, po.BATCH_UNSENT}
    assert set(STATES) == stored - never_stored and len(STATES) == 15


def _alone(receipts, receipt):
    """One receipt, and the index of it alone, as a publisher writes it."""
    key = next(k for k, r in receipts.items() if r is receipt)
    return merge_index(None, [index_entry(receipt, key)]), {key: receipt}, key


def _shown(receipt, state):
    """The paying receipt's batch shown in ``state``: unless the state is a paid one, the receipt pays nothing."""
    (batch,) = receipt["batches"]
    batch["state"] = state
    if state not in po.PAID:
        receipt["paid"] = {**receipt["paid"], "batches": 0, "transfers": 0, "rao": 0}
    return batch


def _word(monkeypatch, index, receipts, read):
    """``verify-receipts`` over ``receipts``, its blocks read by ``read``: (its last line, its exit code)."""
    from typer.testing import CliRunner

    from reliquary.ledger import cli, verify as vf

    class _Subtensor:
        async def close(self):
            return None

    async def subtensor(network):
        return _Subtensor()

    monkeypatch.setattr(vf, "read_public", lambda base, **_: (index, receipts))
    monkeypatch.setattr(vf, "chain_blocks", lambda node: read)
    monkeypatch.setattr(cli, "_subtensor", subtensor)
    done = CliRunner().invoke(cli.ledger_app, ["verify-receipts", "--base-url", "https://pub.example"])
    return done.output.strip().splitlines()[-1], done.exit_code


def _three_ways(monkeypatch, index, receipts, blocks, digest, block):
    """The command's word with ``digest`` in its block, absent from it, and its block unread."""
    said = {}
    for case in ("present", "absent", "unread"):
        held = {n: set(h) for n, h in blocks.items()}
        if case == "absent":
            held[block].discard(digest)

        async def read(number, held=held, case=case):
            return None if case == "unread" and number == block else held.get(number, set())

        said[case] = _word(monkeypatch, index, receipts, read)
    return said


@pytest.mark.parametrize("state", STATES)
def test_a_removal_a_history_says_landed_is_looked_for_whatever_the_batchs_state(payer_journal, monkeypatch, state):
    index, receipts, blocks = _published(payer_journal)
    receipt = _paying(receipts)
    batch = _shown(receipt, state)
    removed_in = batch["block_number"] + 5
    batch["announcement"]["extrinsics"].append({
        "stage": po.STAGE_WITHDRAW, "outcome": "landed", "nonce": 1, "extrinsic_hash": REMOVAL,
        "block_number": removed_in, "fee_tao_rao": 1, "detail": "removed"})
    blocks[removed_in] = {REMOVAL}
    index, receipts, key = _alone(receipts, receipt)
    said = _three_ways(monkeypatch, index, receipts, blocks, REMOVAL, removed_in)
    assert said == {"present": ("OK", 0), "absent": ("NOT OK", 1), "unread": ("INCOMPLETE", 5)}, said
    verdict = asyncio.run(verify(index, receipts, blocks=_reader({**blocks, removed_in: set()})))
    assert f"{key} batch {batch['batch_id']} removal: extrinsic {REMOVAL} is not in block {removed_in}" in (
        verdict.problems)


@pytest.mark.parametrize("state", STATES)
def test_an_announcement_a_history_says_landed_is_looked_for_whatever_the_batchs_state(payer_journal, monkeypatch,
                                                                                       state):
    index, receipts, blocks = _published(payer_journal)
    receipt = _paying(receipts)
    batch = _shown(receipt, state)
    (announce,) = batch["announcement"]["extrinsics"]
    assert announce["outcome"] == "landed" and announce["stage"] == po.STAGE_ANNOUNCE
    index, receipts, _ = _alone(receipts, receipt)
    said = _three_ways(monkeypatch, index, receipts, blocks, announce["extrinsic_hash"].lower(),
                       announce["block_number"])
    assert said == {"present": ("OK", 0), "absent": ("NOT OK", 1), "unread": ("INCOMPLETE", 5)}, said


@pytest.mark.parametrize("state", [po.BATCH_WITHDRAWN, po.BATCH_SUSPENDED])
def test_the_removal_a_batch_shown_removed_holds_is_looked_for_in_its_block(payer_journal, monkeypatch, state):
    index, receipts, blocks = _published(payer_journal)
    receipt = _paying(receipts)
    batch = _shown(receipt, state)
    removed_in = batch["block_number"] + 5
    batch.update(stage=po.STAGE_WITHDRAW, extrinsic_hash=REMOVAL, block_number=removed_in)
    blocks[removed_in] = {REMOVAL}
    index, receipts, key = _alone(receipts, receipt)
    said = _three_ways(monkeypatch, index, receipts, blocks, REMOVAL, removed_in)
    assert said == {"present": ("OK", 0), "absent": ("NOT OK", 1), "unread": ("INCOMPLETE", 5)}, said
    verdict = asyncio.run(verify(index, receipts, blocks=_reader({**blocks, removed_in: set()})))
    assert f"{key} batch {batch['batch_id']} removal: extrinsic {REMOVAL} is not in block {removed_in}" in (
        verdict.problems)


@pytest.mark.parametrize("state", [po.BATCH_WITHDRAWN, po.BATCH_SUSPENDED])
@pytest.mark.parametrize("change, problem", [
    ({"extrinsic_hash": None}, "shown removed with no extrinsic hash"),
    ({"extrinsic_hash": ""}, "shown removed with no extrinsic hash"),
    ({"extrinsic_hash": 7}, "shown removed with no extrinsic hash"),
    ({"block_number": None}, "shown removed with no block its removal landed in (None)"),
    ({"block_number": 0}, "shown removed with no block its removal landed in (0)"),
    ({"block_number": "12"}, "shown removed with no block its removal landed in ('12')"),
    ({"block_number": True}, "shown removed with no block its removal landed in (True)"),
], ids=["no hash", "empty hash", "hash a number", "no block", "block zero", "block as text", "block a boolean"])
def test_a_batch_shown_removed_names_its_removals_hash_and_block(payer_journal, state, change, problem):
    index, receipts, blocks = _published(payer_journal)
    receipt = _paying(receipts)
    batch = _shown(receipt, state)
    batch.update({"stage": po.STAGE_WITHDRAW, "extrinsic_hash": REMOVAL, "block_number": batch["block_number"] + 5,
                  **change})
    index, receipts, key = _alone(receipts, receipt)
    asked = []

    async def read(number):
        asked.append(number)
        return blocks.get(number, {REMOVAL})

    verdict = asyncio.run(verify(index, receipts, blocks=read))
    assert f"{key} batch {batch['batch_id']}: {problem}" in verdict.problems, verdict.problems
    assert not verdict.ok and not any("removal: extrinsic" in p for p in verdict.problems)
    (announce,) = batch["announcement"]["extrinsics"]
    assert asked == [announce["block_number"]]                    # its history alone is read


@pytest.mark.parametrize("state", [s for s in STATES if s not in (po.BATCH_WITHDRAWN, po.BATCH_SUSPENDED)])
def test_a_batch_at_its_removal_in_another_state_is_not_held_to_a_landed_removal(payer_journal, state):
    # Its removal may not have landed (``withdrawing``), or the batch was settled otherwise since.
    index, receipts, blocks = _published(payer_journal)
    receipt = _paying(receipts)
    batch = _shown(receipt, state)
    batch.update(stage=po.STAGE_WITHDRAW, extrinsic_hash=None, block_number=None if state not in po.PAID
                 else batch["block_number"])
    index, receipts, _ = _alone(receipts, receipt)
    verdict = asyncio.run(verify(index, receipts, blocks=_reader(blocks)))
    assert not any("shown removed" in p or "removal" in p for p in verdict.problems), verdict.problems


@pytest.mark.parametrize("state", [po.BATCH_WITHDRAWN, po.BATCH_SUSPENDED])
@pytest.mark.parametrize("stage", [po.STAGE_ANNOUNCE, po.STAGE_EXECUTE, None])
def test_a_batch_shown_removed_at_another_stage_is_not_held_to_a_removal_of_its_own(payer_journal, state, stage):
    # Its own extrinsic is not a removal there: nothing is required of it, and no block is read for it.
    index, receipts, blocks = _published(payer_journal)
    receipt = _paying(receipts)
    batch = _shown(receipt, state)
    elsewhere = batch["block_number"] + 7
    batch.update(stage=stage, extrinsic_hash=REMOVAL, block_number=elsewhere)
    index, receipts, _ = _alone(receipts, receipt)
    asked = []

    async def read(number):
        asked.append(number)
        return blocks.get(number, set())

    verdict = asyncio.run(verify(index, receipts, blocks=read))
    assert not any("shown removed" in p or "removal" in p for p in verdict.problems), verdict.problems
    assert elsewhere not in asked
    batch.update(extrinsic_hash=None, block_number=None)
    verdict = asyncio.run(verify(index, receipts, blocks=read))
    assert not any("shown removed" in p or "removal" in p for p in verdict.problems), verdict.problems


@pytest.mark.parametrize("stage", [["withdraw"], {"withdraw": 1}, 7, None])
def test_a_landed_entry_whose_stage_does_not_read_is_a_problem_and_never_looked_for(payer_journal, stage):
    index, receipts, blocks = _published(payer_journal)
    receipt = _paying(receipts)
    (batch,) = receipt["batches"]
    elsewhere = batch["block_number"] + 9
    batch["announcement"]["extrinsics"].append({"stage": stage, "outcome": "landed", "extrinsic_hash": REMOVAL,
                                                "block_number": elsewhere})
    index, receipts, key = _alone(receipts, receipt)
    asked = []

    async def read(number):
        asked.append(number)
        return blocks.get(number, set())

    verdict = asyncio.run(verify(index, receipts, blocks=read))
    assert any(f"{key} batch {batch['batch_id']}: its announcement's extrinsic 1 does not read" in p
               for p in verdict.problems), verdict.problems
    assert elsewhere not in asked and verdict.complete
    assert not any("TypeError" in p or "unhashable" in p or "could not be checked" in p for p in verdict.problems)
    from reliquary.ledger.verify import _extrinsics

    assert all(digest != REMOVAL for _, digest, _ in _extrinsics(receipt))
