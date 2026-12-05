"""The public receipts can be checked by anyone, with no credential: against themselves, their index
line, and the blocks they name. Receipts here come from real passes over the fake delayed chain."""

from __future__ import annotations

import asyncio
import copy
import json

import pytest

from reliquary.ledger import payout as po
from reliquary.ledger.receipts import INDEX_KEY, PUBLIC_PREFIX, index_entry, merge_index, receipt_batches
from reliquary.ledger.verify import check_receipt, public_url, read_public, verify
from tests.unit.test_ledger_payout import (
    DAY_BLOCKS, OWNERS, PAID, DelayChain, _delay_pass, _ledger,
)
from tests.unit.test_ledger_payout import payer_journal  # noqa: F401  (fixture)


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
