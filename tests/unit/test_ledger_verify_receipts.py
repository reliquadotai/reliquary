"""The public receipts can be checked by anyone, with no credential: against themselves, their index
line, and the blocks they name. Receipts here come from real passes over the fake delayed chain."""

from __future__ import annotations

import asyncio
import copy
import json

import pytest

from reliquary.ledger import payout as po
from reliquary.ledger.receipts import INDEX_KEY, PUBLIC_PREFIX, index_entry, merge_index
from reliquary.ledger.verify import check_receipt, public_url, read_public, verify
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
    # The payment, and its announcement as the paying receipt names it (and as the first one does).
    assert verdict.extrinsics_found >= 2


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
    assert verdict.ok and verdict.unread and verdict.extrinsics_found == 0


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
    monkeypatch.setattr(vf, "read_public", lambda base: (index, receipts))
    result = CliRunner().invoke(cli.ledger_app, ["verify-receipts", "--base-url", "https://pub.example", "--no-chain"])
    assert result.exit_code == 0 and "OK" in result.output
    _paying(receipts)["paid"]["rao"] += 1
    result = CliRunner().invoke(cli.ledger_app, ["verify-receipts", "--base-url", "https://pub.example", "--no-chain",
                                                 "--json"])
    assert result.exit_code == 1 and json.loads(result.output)["ok"] is False
