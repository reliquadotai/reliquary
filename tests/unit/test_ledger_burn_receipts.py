import asyncio

import pytest

from reliquary.ledger import burn_receipts, payout, receipts, verify
from tests.unit.test_signer_payout_burn import BURN, HOTKEY, _config, _hash, _transfer

TRANSFER_BLOCK, BURN_BLOCK = 100, 130
TRANSFER_HASH, BURN_HASH = _hash(1), _hash(2)
CREDIT_RAO = 1_000_000


class FinalizedChain:
    def __init__(self, *, final_nonce=7, burned_rao=CREDIT_RAO - 1):
        self.final_nonce = final_nonce
        self.burned_rao = burned_rao

    async def account_nonce(self, account, block):
        assert account == BURN
        return 6 if block < BURN_BLOCK else self.final_nonce

    async def account_stake_rao(self, account, block):
        assert account == BURN
        return CREDIT_RAO if TRANSFER_BLOCK <= block < BURN_BLOCK else 0

    async def extrinsic_at(self, block, digest):
        if (block, digest) == (TRANSFER_BLOCK, TRANSFER_HASH):
            return _transfer(block, CREDIT_RAO)
        assert (block, digest) == (BURN_BLOCK, BURN_HASH)
        return {"block": block, "success": True, "events": [
            {"module": "SubtensorModule", "event": "AlphaBurned", "attributes": [BURN, HOTKEY, self.burned_rao, 81]}
        ]}

    async def block_read(self, block):
        assert block == BURN_BLOCK
        return {"hash": _hash(block), "extrinsics": [{"extrinsic_hash": BURN_HASH}],
                "events": [{"index": 0, "module": "SubtensorModule", "event": "AlphaBurned"}]}

    async def extrinsic_origin(self, digest, block):
        assert (block, digest) == (BURN_BLOCK, BURN_HASH)
        return {"signer": BURN, "call": "SubtensorModule.burn_alpha", "nonce": 6}

    async def block_time(self, block):
        return 1796817600.0

    async def finalized_block(self):
        return 200


def _move():
    return {"batch_id": "surplus", "state": payout.BATCH_FINALIZED, "kind": payout.KIND_BURN_TRANSFER,
            "extrinsic_hash": TRANSFER_HASH, "block_number": TRANSFER_BLOCK, "burn_rao": CREDIT_RAO,
            "transfers": [{"coldkey": BURN, "amount_rao": CREDIT_RAO, "obligation_ids": []}]}


def test_the_public_burn_receipt_verifies_both_extrinsics_and_needs_its_published_credit(tmp_path):
    chain = FinalizedChain()
    move = _move()
    found = asyncio.run(burn_receipts.observe_burn(
        move, through=200, payout=chain, burner=chain, config=_config(tmp_path)))
    assert found is not None
    (batch,) = found["batches"]
    assert batch["burn_credit"] == {"transfer_hash": TRANSFER_HASH, "transfer_block": TRANSFER_BLOCK,
                                   "credited_rao": CREDIT_RAO, "account": BURN}
    assert (batch["extrinsic_hash"], batch["block_number"], batch["burn_rao"], batch["nonce"]) == (
        BURN_HASH, BURN_BLOCK, CREDIT_RAO - 1, 6)

    move_receipt = payout.close_receipt({"schema": payout.PAYOUT_RECEIPT_SCHEMA, "mode": payout.MODE_EXECUTE,
                                        "pass_day": found["pass_day"], "as_of": found["as_of"] - 400,
                                        "unreported": [], "recovered": [], "batches": [move]})
    public = {receipts.receipt_key(found, "burn.json"): found}
    move_key = receipts.receipt_key(move_receipt, "move.json")
    public[move_key] = move_receipt

    async def blocks(block):
        return {TRANSFER_BLOCK: {TRANSFER_HASH}, BURN_BLOCK: {BURN_HASH}}[block]

    def check():
        index = {"schema": receipts.INDEX_SCHEMA,
                 "receipts": [receipts.index_entry(receipt, key) for key, receipt in sorted(public.items())]}
        return asyncio.run(verify.verify(index, public, blocks=blocks))

    verdict = check()
    assert verdict.ok and verdict.complete and verdict.extrinsics_found == 2
    del public[move_key]
    assert any("no matching published surplus transfer" in why for why in check().problems)


@pytest.mark.parametrize("overrides", [{"final_nonce": 6}, {"final_nonce": 8}, {"burned_rao": CREDIT_RAO - 2}])
def test_an_unburned_or_ambiguous_credit_gets_no_public_receipt(tmp_path, overrides):
    chain = FinalizedChain(**overrides)
    assert asyncio.run(burn_receipts.observe_burn(
        _move(), through=200, payout=chain, burner=chain, config=_config(tmp_path))) is None


def test_the_same_burn_receipt_can_be_published_again_after_an_interruption(tmp_path, monkeypatch):
    chain = FinalizedChain()
    monkeypatch.setattr(burn_receipts, "SubtensorPayoutChain", lambda *_args, **_kwargs: chain)
    monkeypatch.setattr(burn_receipts, "SubtensorBurnChain", lambda *_args: chain)
    sent = []

    async def listed(**_kwargs):
        return {TRANSFER_HASH}

    async def publish(paths, **_kwargs):
        sent.append([(path.name, path.read_bytes()) for path in paths])

    monkeypatch.setattr(burn_receipts, "published_batches", listed)
    monkeypatch.setattr(burn_receipts, "publish", publish)
    config = _config(tmp_path)
    for _ in range(2):
        asyncio.run(burn_receipts.publish_burn_receipts(
            [_move()], tmp_path, object(), config, bucket="public", credentials={}))
    assert len(sent[0]) == 1 and sent[0] == sent[1]

    import json

    receipt = json.loads(sent[0][0][1])
    (batch,) = receipt["batches"]
    assert asyncio.run(burn_receipts.check_burn_link(object(), receipt, batch)) is None
    batch["nonce"] += 1
    assert "nonce differs" in asyncio.run(burn_receipts.check_burn_link(object(), receipt, batch))
