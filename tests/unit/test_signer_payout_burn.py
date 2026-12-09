"""The burner (``reliquary.signer.payout_burn``): it burns, with the burn account's own key, what each transfer of the
collector's surplus credited, read on the chain; journals each signature before it is sent and settles it after a
restart without signing twice; runs one at a time; signs nothing it cannot pay the fee of; and stops on any gap
between its journal, the credits and the account's position or nonce."""

from __future__ import annotations

import asyncio
import json
import os
import stat

import pytest

from reliquary import payout_burn_account
from reliquary.signer import payout_burn as pb

COLLECTOR = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
HOTKEY = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"
BURN = "5FLSigC9HGRKVhB9FiEo4Y3koPsNmBmLJbpXg2mp1hXcS59Y"
STRANGER = "5DAAnrj7VHTznn2AWBemMuyBwZWs6FNFjdyVXUeYum3PTXFy"
ALPHA = 10**9
FEE = 274_000


def _config(tmp_path, **overrides):
    values = {"netuid": 81, "collector_coldkey": COLLECTOR, "collector_hotkey": HOTKEY, "account": BURN,
              "network": "test", "key_file": str(tmp_path / "key"), "state_dir": str(tmp_path / "state"),
              "payer": STRANGER}
    values.update(overrides)
    return pb.BurnConfig(**values)


def _hash(n: int) -> str:
    return f"0x{n:064x}"


def _transfer(block, alpha, *, real=COLLECTOR, signer=STRANGER, success=True, result=None, origin=COLLECTOR, destination=BURN,
              hotkey=HOTKEY, nets=(81, 81), removed=None, added=None, call="Proxy.proxy_announced", extra=()):
    """A finalized ``Proxy.proxy_announced`` that moved ``alpha`` of the collector's stake to the burn account, as
    ``BurnChain.extrinsic_at`` reads it (events of runtime 498, attributes in order)."""
    return {"block": block, "index": 2, "call": call, "real": real, "success": success, "signer": signer,
            "events": [
                {"module": "SubtensorModule", "event": "StakeRemoved",
                 "attributes": removed or [COLLECTOR, HOTKEY, 0, alpha, 81, 0]},
                {"module": "SubtensorModule", "event": "StakeAdded",
                 "attributes": added or [BURN, HOTKEY, 0, alpha, 81, 0]},
                {"module": "SubtensorModule", "event": "StakeTransferred",
                 "attributes": [origin, destination, hotkey, nets[0], nets[1], 0]},
                {"module": "Proxy", "event": "ProxyExecuted", "attributes": {"result": result or {"Ok": None}}},
                *extra,
                {"module": "System", "event": "ExtrinsicSuccess" if success else "ExtrinsicFailed", "attributes": []},
            ]}


class FakeChain:
    """The burn account on a chain: its nonce, free TAO and position; the extrinsics of each block; what the burner
    signs and sends. ``lands``: a burn sent is included in the next block (and that block finalized) when the run
    next reads the head; False, it stays unsent."""

    def __init__(self, *, head=1_000, position=0, free=10**9, nonce=0, lands=True):
        self.head, self.position, self.free, self.nonce, self.lands = head, position, free, nonce, lands
        self.blocks: dict[int, dict[str, dict]] = {}
        self.signed: list[dict] = []
        self.sent: list[dict] = []
        self.pending: list[dict] = []
        self.fee = FEE
        self.fee_eras = []
        self.outcome = None             # how the next burn lands: None, it burns what it asks
        self.on_submit = None

    def credit(self, block, alpha, digest, **kwargs):
        self.blocks.setdefault(block, {})[digest] = _transfer(block, alpha, **kwargs)
        self.position += alpha
        return {"block": block, "extrinsic_hash": digest, "batch_id": f"b-{block}"}

    def include(self, burn, block=None, *, amount=None, success=True, coldkey=BURN):
        block = self.head + 1 if block is None else block
        burned = burn["amount"] if amount is None else amount
        events = [{"module": "System", "event": "ExtrinsicSuccess" if success else "ExtrinsicFailed",
                   "attributes": []}]
        if success:
            events.insert(0, {"module": "SubtensorModule", "event": "AlphaBurned",
                              "attributes": [coldkey, HOTKEY, burned, 81]})
            self.position -= burned
        self.blocks.setdefault(block, {})[burn["hash"]] = {
            "block": block, "index": 1, "call": "SubtensorModule.burn_alpha", "real": None, "success": success,
            "events": events}
        self.nonce += 1
        self.free -= self.fee
        self.head = max(self.head, block)

    async def finalized_block(self):
        if self.lands:
            for burn in self.pending:
                self.include(burn, **(self.outcome or {}))
            self.pending = []
        return self.head

    async def account(self, account, block):
        assert account == BURN
        return {"nonce": self.nonce, "free_rao": self.free}

    async def stake_rao(self, coldkey, block):
        assert coldkey == BURN
        return self.position

    async def extrinsic_at(self, block, extrinsic_hash):
        return self.blocks.get(block, {}).get(extrinsic_hash)

    async def find_extrinsic(self, extrinsic_hash, first_block, last_block):
        for block in range(first_block, last_block + 1):
            found = self.blocks.get(block, {}).get(extrinsic_hash)
            if found is not None:
                return found
        return None

    async def burn_fee_rao(self, amount_rao, *, nonce, era_block, era_period):
        self.fee_eras.append((era_block, era_period))
        return self.fee

    async def sign_burn(self, amount_rao, *, nonce, era_block, era_period):
        burn = {"hash": _hash(0xB0000 + len(self.signed)), "amount": amount_rao, "nonce": nonce,
                "era_block": era_block, "era_period": era_period}
        self.signed.append(burn)
        return burn["hash"], burn

    async def submit(self, extrinsic):
        if self.on_submit is not None:
            self.on_submit(extrinsic)
        self.sent.append(extrinsic)
        self.pending.append(extrinsic)


@pytest.fixture()
def journal(tmp_path):
    handle = pb.BurnJournal(tmp_path / "burner.sqlite3", clock=lambda: 1_000.0)
    yield handle
    handle.db.close()


def _run(journal, chain, config, hints=(), **kwargs):
    async def sleep(_):
        chain.head += 1

    ticks = iter(range(10_000))
    return asyncio.run(pb.run_once(journal, chain, config, hints=hints, poll_seconds=12, wait_seconds=60,
                                   clock=lambda: next(ticks) * 12.0, sleep=sleep, **kwargs))


# -- configuration ------------------------------------------------------------------------------------------------


def _env(**overrides):
    env = {"RELIQUARY_PAYOUT_BURNER_MODE": "live", "RELIQUARY_PAYOUT_BURNER_NETUID": "81",
           "RELIQUARY_PAYOUT_BURNER_NETWORK": "finney", "RELIQUARY_PAYOUT_BURNER_COLLECTOR_COLDKEY": COLLECTOR,
           "RELIQUARY_PAYOUT_BURNER_COLLECTOR_HOTKEY": HOTKEY, "RELIQUARY_PAYOUT_BURNER_PAYER": STRANGER,
           "CREDENTIALS_DIRECTORY": "/run/credentials/burner"}
    env.update({f"RELIQUARY_PAYOUT_BURNER_{k}": v for k, v in overrides.items()})
    return {k: v for k, v in env.items() if v is not None}


def test_the_burner_is_disabled_unless_the_environment_says_live():
    assert pb.burn_config_from_env({}) is None
    assert pb.burn_config_from_env({"RELIQUARY_PAYOUT_BURNER_MODE": "disabled"}) is None
    with pytest.raises(RuntimeError, match="must be one of"):
        pb.burn_config_from_env({"RELIQUARY_PAYOUT_BURNER_MODE": "on"})


def test_a_release_that_pins_no_burn_account_does_not_run_the_burner(monkeypatch):
    monkeypatch.setattr(payout_burn_account, "PAYOUT_BURN_COLDKEY", None)
    with pytest.raises(RuntimeError, match="pins no burn account"):
        pb.burn_config_from_env(_env())


def test_a_live_burner_reads_the_pinned_account_and_its_key_from_the_credential(monkeypatch):
    monkeypatch.setattr(payout_burn_account, "PAYOUT_BURN_COLDKEY", BURN)
    config = pb.burn_config_from_env(_env())
    assert (config.account, config.netuid, config.collector_coldkey, config.collector_hotkey) == (
        BURN, 81, COLLECTOR, HOTKEY)
    assert config.key_file == "/run/credentials/burner/payout-burn-key"
    assert config.state_dir == "/var/lib/reliquary-payout-burner" and config.receipts_url is None
    for name, value, why in (("NETUID", "x81", "subnet number"), ("COLLECTOR_HOTKEY", "not-an-address", "ss58"),
                             ("NETWORK", "", "NETWORK is required"), ("RECEIPT_DAYS", "0", "number of days"),
                             ("RECEIPTS_URL", "http://example.org/r", "https")):
        with pytest.raises(RuntimeError, match=why):
            pb.burn_config_from_env(_env(**{name: value}))
    assert pb.burn_config_from_env(_env(RECEIPTS_URL="https://example.org/r")).receipts_url == "https://example.org/r"
    with pytest.raises(RuntimeError, match="KEY_FILE is required"):
        pb.burn_config_from_env({k: v for k, v in _env().items() if k != "CREDENTIALS_DIRECTORY"})
    # The burn account is an account of its own.
    monkeypatch.setattr(payout_burn_account, "PAYOUT_BURN_COLDKEY", HOTKEY)
    with pytest.raises(RuntimeError, match="an account of its own"):
        pb.burn_config_from_env(_env())


# -- what a credit is ---------------------------------------------------------------------------------------------


def test_a_transfer_is_a_credit_once_the_configured_payer_executed_it(tmp_path):
    config = _config(tmp_path)
    found = _transfer(500, 7 * ALPHA)
    assert found["signer"] == STRANGER
    assert pb.read_credit(found, config) == (7 * ALPHA, f"credited {7 * ALPHA} rao of α in block 500")
    # Attributes read by name as well as in order.
    named = _transfer(500, 7 * ALPHA)
    named["events"][2]["attributes"] = {"origin_coldkey": COLLECTOR, "destination_coldkey": BURN, "hotkey": HOTKEY,
                                        "origin_netuid": 81, "destination_netuid": 81, "tao": 0}
    assert pb.read_credit(named, config)[0] == 7 * ALPHA


@pytest.mark.parametrize("found, why", [
    (None, "does not hold"),
    (_transfer(5, ALPHA, call="SubtensorModule.transfer_stake"), "not Proxy.proxy_announced"),
    (_transfer(5, ALPHA, real=STRANGER), "not Proxy.proxy_announced for the collector"),
    (_transfer(5, ALPHA, signer=HOTKEY), "configured payer did not sign"),
    (_transfer(5, ALPHA, success=False), "did not succeed"),
    (_transfer(5, ALPHA, result={"Err": "NotEnoughStake"}), "did not run once and succeed"),
    (_transfer(5, ALPHA, destination=STRANGER), "not the collector's stake to the burn account"),
    (_transfer(5, ALPHA, origin=STRANGER), "not the collector's stake to the burn account"),
    (_transfer(5, ALPHA, hotkey=STRANGER), "not the collector's stake to the burn account"),
    (_transfer(5, ALPHA, nets=(81, 82)), "not the collector's stake to the burn account"),
    (_transfer(5, ALPHA, added=[BURN, HOTKEY, 0, ALPHA + 1, 81, 0]), "for 1000000000 removed"),
    (_transfer(5, 0), "for 0 removed"),
    (_transfer(5, ALPHA, added=[STRANGER, HOTKEY, 0, ALPHA, 81, 0]), "StakeAdded is not the burn account's"),
    (_transfer(5, ALPHA, removed=[STRANGER, HOTKEY, 0, ALPHA, 81, 0]), "StakeRemoved is not the collector's"),
    (_transfer(5, ALPHA, extra=[{"module": "SubtensorModule", "event": "StakeTransferred",
                                 "attributes": [COLLECTOR, BURN, HOTKEY, 81, 81, 0]}]), "2 StakeTransferred"),
])
def test_anything_but_one_transfer_of_the_collectors_stake_to_the_burn_account_is_not_a_credit(tmp_path, found, why):
    credit, reason = pb.read_credit(found, _config(tmp_path))
    assert credit is None and why in reason


# -- one run ------------------------------------------------------------------------------------------------------


def test_a_credit_is_burned_once_journaled_before_it_is_sent(tmp_path, journal):
    config = _config(tmp_path)
    chain = FakeChain()
    hint = chain.credit(990, 7 * ALPHA, _hash(1))

    def journaled(extrinsic):
        row = journal.credit(_hash(1))
        assert (row["state"], row["burn_hash"], row["nonce"], row["burn_rao"]) == (
            pb.SIGNED, extrinsic["hash"], 0, 7 * ALPHA)

    chain.on_submit = journaled
    report = _run(journal, chain, config, [hint])
    assert [s["amount"] for s in chain.signed] == [7 * ALPHA] and len(chain.sent) == 1
    assert report["signed"]["burn_rao"] == 7 * ALPHA and report["settled"][0]["state"] == pb.BURNED
    row = journal.credit(_hash(1))
    assert (row["state"], row["burned_rao"], row["batch_id"]) == (pb.BURNED, 7 * ALPHA, "b-990")
    assert journal.nonce() == 1 and chain.position == 0
    # Nothing more to burn: a second run signs nothing.
    again = _run(journal, chain, config, [hint])
    assert len(chain.signed) == 1 and again["signed"] is None and again["to_burn"] == 0


def test_it_burns_the_credit_never_the_balance(tmp_path, journal):
    config = _config(tmp_path)
    chain = FakeChain(position=600)       # a residue earlier burns left: never burned with a credit
    hint = chain.credit(990, 7 * ALPHA, _hash(1))
    _run(journal, chain, config, [hint])
    assert [s["amount"] for s in chain.signed] == [7 * ALPHA] and chain.position == 600


def test_credits_are_burned_oldest_first_one_per_run(tmp_path, journal):
    config = _config(tmp_path)
    chain = FakeChain()
    hints = [chain.credit(995, 3 * ALPHA, _hash(2)), chain.credit(990, 7 * ALPHA, _hash(1))]
    first = _run(journal, chain, config, hints)
    assert first["signed"]["transfer_hash"] == _hash(1) and first["to_burn"] == 2
    second = _run(journal, chain, config)
    assert second["signed"]["transfer_hash"] == _hash(2) and journal.nonce() == 2
    assert [s["nonce"] for s in chain.signed] == [0, 1]


def test_a_restart_settles_a_burn_that_landed_and_never_signs_a_second(tmp_path, journal):
    config = _config(tmp_path)
    chain = FakeChain(lands=False)
    hint = chain.credit(990, 7 * ALPHA, _hash(1))
    era = chain.head - 8
    report = _run(journal, chain, config, [hint])
    assert report["signed"] is not None and report["waiting"] is not None and journal.nonce() == 0
    assert chain.fee_eras == [(era, config.era_period)]
    assert chain.signed[0]["era_block"] == journal.credit(_hash(1))["era_block"] == era
    # It landed while the burner was down.
    chain.include(chain.pending.pop())
    after = _run(journal, chain, config, [hint])
    assert len(chain.signed) == 1 and after["settled"][0]["state"] == pb.BURNED and after["signed"] is None
    assert journal.nonce() == 1


def test_a_restart_waits_while_the_burns_era_is_open_then_signs_again_with_the_same_nonce(tmp_path, journal):
    config = _config(tmp_path)
    chain = FakeChain(lands=False)
    hint = chain.credit(990, 7 * ALPHA, _hash(1))
    _run(journal, chain, config, [hint])
    first = chain.signed[0]
    chain.pending.clear()                 # never sent: the node dropped it
    chain.head = first["era_block"] + first["era_period"]
    waiting = _run(journal, chain, config)
    assert len(chain.signed) == 1 and "era is open" in waiting["waiting"]
    chain.head += 1
    chain.lands = True
    again = _run(journal, chain, config)
    assert again["expired"] == [first["hash"]] and len(chain.signed) == 2
    assert chain.signed[1]["nonce"] == first["nonce"] == 0 and again["settled"][0]["state"] == pb.BURNED
    assert [d["kind"] for d in journal.decisions()] == ["start", "expired"]


def test_a_burn_whose_sending_failed_stays_signed_and_is_settled_by_the_next_run(tmp_path, journal):
    config = _config(tmp_path)
    chain = FakeChain(lands=False)
    hint = chain.credit(990, 7 * ALPHA, _hash(1))

    def broken(extrinsic):
        raise ConnectionError("the node closed the connection")

    chain.on_submit = broken
    report = _run(journal, chain, config, [hint])
    assert "closed the connection" in report["submit_error"] and journal.credit(_hash(1))["state"] == pb.SIGNED
    # It was sent after all.
    chain.include(chain.signed[0])
    chain.on_submit = None
    after = _run(journal, chain, config)
    assert after["settled"][0]["state"] == pb.BURNED and len(chain.signed) == 1


def test_a_signature_of_the_key_the_journal_did_not_make_stops_it(tmp_path, journal):
    config = _config(tmp_path)
    chain = FakeChain(nonce=1)
    hint = chain.credit(990, 7 * ALPHA, _hash(1))
    with pytest.raises(pb.BurnerStopped, match="before this journal existed"):
        _run(journal, chain, config, [hint])
    chain.nonce = 0
    _run(journal, chain, config, [hint])
    chain.nonce += 1                      # something else, signed with the burn account's key
    with pytest.raises(pb.BurnerStopped, match="this journal expects 1"):
        _run(journal, chain, config)
    assert len(chain.signed) == 1


def test_a_nonce_spent_by_another_extrinsic_than_the_burn_signed_stops_it(tmp_path, journal):
    config = _config(tmp_path)
    chain = FakeChain(lands=False)
    hint = chain.credit(990, 7 * ALPHA, _hash(1))
    _run(journal, chain, config, [hint])
    chain.pending.clear()
    chain.nonce += 1                      # the nonce went, the burn is in no block
    with pytest.raises(pb.BurnerStopped, match="other than the burn"):
        _run(journal, chain, config)
    assert len(chain.signed) == 1 and journal.credit(_hash(1))["state"] == pb.SIGNED


def test_one_run_at_a_time(tmp_path, monkeypatch):
    state = tmp_path / "state"
    with pb.burner_lock(state):
        assert stat.S_IMODE(os.stat(state).st_mode) == 0o700
        with pytest.raises(pb.BurnerBusy), pb.burner_lock(state):
            pass
        monkeypatch.setattr(payout_burn_account, "PAYOUT_BURN_COLDKEY", BURN)
        assert pb.main(["run"], _env(STATE_DIR=str(state))) == pb.EXIT_BUSY
        assert pb.main(["resolve", "--nonce", "1", "--evidence", "x"], _env(STATE_DIR=str(state))) == pb.EXIT_BUSY
    with pb.burner_lock(state):
        pass


def test_the_journal_is_the_burners_alone(tmp_path):
    handle = pb.BurnJournal(tmp_path / "burner.sqlite3")
    try:
        assert stat.S_IMODE(os.stat(tmp_path / "burner.sqlite3").st_mode) == 0o600
    finally:
        handle.db.close()


def test_the_journal_holds_one_signed_burn_at_a_time(journal):
    for n in (1, 2):
        journal.add(_hash(n), 990 + n, batch_id=None, credit_rao=ALPHA, state=pb.FOUND, detail="credited")
    journal.mark_signed(_hash(1), burn_hash=_hash(0xB1), nonce=0, era_block=1_000, era_period=64, burn_rao=ALPHA)
    with pytest.raises(pb.BurnerStopped, match="one at a time"):
        journal.mark_signed(_hash(2), burn_hash=_hash(0xB2), nonce=0, era_block=1_000, era_period=64, burn_rao=ALPHA)
    with pytest.raises(pb.BurnerStopped, match="not one to burn"):
        journal.settle(_hash(1), pb.BURNED, detail="burned", burned_rao=ALPHA, burn_block=1_001, spent=False)
        journal.mark_signed(_hash(1), burn_hash=_hash(0xB3), nonce=1, era_block=1_002, era_period=64,
                            burn_rao=ALPHA)
    assert [c["state"] for c in journal.credits()] == [pb.BURNED, pb.FOUND]


def test_nothing_is_signed_without_the_tao_for_its_fee(tmp_path, journal):
    config = _config(tmp_path)
    needed = 2 * FEE + pb.EXISTENTIAL_DEPOSIT_RAO
    chain = FakeChain(free=needed - 1)
    hint = chain.credit(990, 7 * ALPHA, _hash(1))
    with pytest.raises(pb.BurnerStopped, match="free TAO"):
        _run(journal, chain, config, [hint])
    assert chain.signed == [] and journal.credit(_hash(1))["state"] == pb.FOUND
    chain.free = needed
    assert _run(journal, chain, config)["settled"][0]["state"] == pb.BURNED


@pytest.mark.parametrize("position, outcome", [
    (7 * ALPHA - 2, "stop"),              # short of the credit by more than a rao a credit
    (7 * ALPHA - 1, 7 * ALPHA - 1),       # a rao short: the position is burned
    (7 * ALPHA, 7 * ALPHA),
    (7 * ALPHA + pb.RESIDUE_RAO, 7 * ALPHA),
    (7 * ALPHA + pb.RESIDUE_RAO + 1, "stop"),
])
def test_the_position_is_reconciled_with_the_credits_before_anything_is_signed(tmp_path, journal, position, outcome):
    config = _config(tmp_path)
    chain = FakeChain()
    hint = chain.credit(990, 7 * ALPHA, _hash(1))
    chain.position = position
    if outcome == "stop":
        with pytest.raises(pb.BurnerStopped, match="outside"):
            _run(journal, chain, config, [hint])
        assert chain.signed == []
    else:
        _run(journal, chain, config, [hint])
        assert [s["amount"] for s in chain.signed] == [outcome]
        assert journal.credit(_hash(1))["burned_rao"] == outcome


def test_stake_no_credit_explains_waits_and_signs_nothing(tmp_path, journal):
    config = _config(tmp_path)
    chain = FakeChain(position=7 * ALPHA)     # a transfer whose receipt is not published yet
    report = _run(journal, chain, config)
    assert "no credit read explains it" in report["waiting"] and chain.signed == []


def test_a_named_extrinsic_that_is_not_a_credit_stops_it_until_a_person_resolves_it(tmp_path, journal):
    config = _config(tmp_path)
    chain = FakeChain()
    chain.blocks[990] = {_hash(9): _transfer(990, ALPHA, destination=STRANGER)}
    with pytest.raises(pb.BurnerStopped, match="named as a burn transfer"):
        _run(journal, chain, config, [{"block": 990, "extrinsic_hash": _hash(9)}])
    hint = chain.credit(995, 7 * ALPHA, _hash(1))
    with pytest.raises(pb.BurnerStopped, match="is refused"):
        _run(journal, chain, config, [hint])
    with pytest.raises(ValueError, match="say what was read"):
        journal.resolve(_hash(9), pb.DISMISSED, evidence=" ")
    journal.resolve(_hash(9), pb.DISMISSED, evidence="block 990: a transfer to another account")
    assert _run(journal, chain, config, [hint])["settled"][0]["state"] == pb.BURNED
    with pytest.raises(ValueError, match="does not wait on a person"):
        journal.resolve(_hash(1), pb.FOUND, evidence="x")


@pytest.mark.parametrize("outcome, state", [
    ({"success": False}, pb.FAILED),
    ({"amount": 3 * ALPHA}, pb.MISMATCH),
    ({"coldkey": STRANGER}, pb.MISMATCH),
])
def test_a_burn_that_did_not_burn_what_it_asked_stops_it(tmp_path, journal, outcome, state):
    config = _config(tmp_path)
    chain = FakeChain()
    chain.outcome = outcome
    hint = chain.credit(990, 7 * ALPHA, _hash(1))
    with pytest.raises(pb.BurnerStopped, match=f"the burn of credit {_hash(1)}"):
        _run(journal, chain, config, [hint])
    assert journal.credit(_hash(1))["state"] == state and journal.nonce() == 1
    with pytest.raises(pb.BurnerStopped, match=f"is {state}"):
        _run(journal, chain, config)
    assert len(chain.signed) == 1


def test_a_failed_burn_resolved_as_found_is_burned_again_with_the_next_nonce(tmp_path, journal):
    config = _config(tmp_path)
    chain = FakeChain()
    chain.outcome = {"success": False}
    hint = chain.credit(990, 7 * ALPHA, _hash(1))
    with pytest.raises(pb.BurnerStopped):
        _run(journal, chain, config, [hint])
    journal.resolve(_hash(1), pb.FOUND, evidence="block 1001: burn_alpha failed, the stake is still there")
    chain.outcome = None
    report = _run(journal, chain, config)
    assert report["settled"][0]["state"] == pb.BURNED and [s["nonce"] for s in chain.signed] == [0, 1]


# -- where credits come from --------------------------------------------------------------------------------------


def test_published_receipts_name_the_burn_transfers_that_landed():
    base = "https://example.org"
    now = 1_765_000_000.0                  # 2025-12-06
    pages = {
        f"{base}/reliquary/public/payouts/index.json": {"receipts": [
            {"key": "reliquary/public/payouts/transfers/a.json", "pass_day": "2025-12-05"},
            {"key": "reliquary/public/payouts/transfers/old.json", "pass_day": "2025-10-01"},
            {"key": "reliquary/public/payouts/burns/b.json", "pass_day": "2025-12-05"},
            {"key": "reliquary/public/payouts/transfers/../x.json", "pass_day": "2025-12-05"},
        ]},
        f"{base}/reliquary/public/payouts/transfers/a.json": {
            "batches": [
                {"kind": "burn-transfer", "state": "finalized", "extrinsic_hash": _hash(1).upper().replace("0X", "0x"),
                 "block_number": 990, "batch_id": "b1", "burn_rao": ALPHA},
                {"kind": "transfers", "state": "finalized", "extrinsic_hash": _hash(2), "block_number": 991},
                {"kind": "burn-transfer", "state": "announced", "extrinsic_hash": _hash(3), "block_number": 992},
                {"kind": "burn-transfer", "state": "finalized", "extrinsic_hash": "0xbad", "block_number": 993},
            ],
            "recovered": [{"kind": "burn-transfer", "state": "mismatch", "extrinsic_hash": _hash(4),
                           "block_number": 980, "batch_id": "b0", "burn_rao": 5 * ALPHA},
                          {"kind": "burn-transfer", "state": "finalized", "extrinsic_hash": _hash(1),
                           "block_number": 990, "burn_rao": ALPHA}]},
    }
    read = []

    def fetch(url):
        read.append(url)
        return pages[url]

    found = pb.published_credits(base, days=21, now=now, fetch=fetch)
    assert found == [{"block": 980, "extrinsic_hash": _hash(4), "batch_id": "b0", "amount_rao": 5 * ALPHA,
                      "mismatch": True},
                     {"block": 990, "extrinsic_hash": _hash(1), "batch_id": "b1", "amount_rao": ALPHA}]
    assert read == [f"{base}/reliquary/public/payouts/index.json", f"{base}/reliquary/public/payouts/transfers/a.json"]
    # The base may name the receipts' folder itself.
    assert pb.published_credits(f"{base}/reliquary/public/payouts", days=21, now=now, fetch=fetch) == found


@pytest.mark.parametrize("difference", [1, 2])
def test_the_burner_stops_if_the_finalized_credit_differs_from_the_receipt(tmp_path, journal, difference):
    chain = FakeChain()
    hint = chain.credit(990, 10 * ALPHA + difference, _hash(1))
    hint["amount_rao"] = 10 * ALPHA
    if difference == 1:
        assert _run(journal, chain, _config(tmp_path), [hint])["settled"][0]["state"] == pb.BURNED
    else:
        with pytest.raises(pb.BurnerStopped, match="the chain credited"):
            _run(journal, chain, _config(tmp_path), [hint])
        assert journal.credit(_hash(1))["state"] == pb.REFUSED and not chain.signed


def test_a_person_names_a_credit_as_block_and_extrinsic():
    assert pb.parse_credit(f"990:{_hash(1).upper().replace('0X', '0x')}") == {
        "block": 990, "extrinsic_hash": _hash(1), "batch_id": None}
    for text in ("990", "0:" + _hash(1), "x:" + _hash(1), "990:0x12"):
        with pytest.raises(ValueError):
            pb.parse_credit(text)


# -- the command line ---------------------------------------------------------------------------------------------


def test_a_disabled_burner_says_so_and_does_nothing(capsys):
    assert pb.main(["run"], {}) == pb.EXIT_OK
    assert json.loads(capsys.readouterr().out) == {"mode": "disabled"}


def test_a_person_sets_the_nonce_and_resolves_a_credit_from_the_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(payout_burn_account, "PAYOUT_BURN_COLDKEY", BURN)
    env = _env(STATE_DIR=str(tmp_path / "state"))
    with pytest.raises(SystemExit):
        pb.main(["resolve", "--nonce", "2"], env)
    assert pb.main(["resolve", "--nonce", "2", "--evidence", "two transfers out, read on the chain"], env) == 0
    assert json.loads(capsys.readouterr().out)["nonce"] == 2
    journal = pb.BurnJournal(tmp_path / "state" / "burner.sqlite3")
    try:
        journal.add(_hash(9), 990, batch_id=None, credit_rao=None, state=pb.REFUSED, detail="not a credit")
    finally:
        journal.db.close()
    assert pb.main(["resolve", _hash(9), "dismissed", "--evidence", "a transfer elsewhere"], env) == 0
    shown = json.loads(capsys.readouterr().out)
    assert [c["state"] for c in shown["credits"]] == [pb.DISMISSED]
    assert [d["kind"] for d in shown["decisions"]] == ["resolve-nonce", "resolve"]
    with pytest.raises(SystemExit):
        pb.main(["run", "--credit", "990"], env)


def test_keygen_never_writes_a_seed_to_a_terminal(monkeypatch, capsys):
    pytest.importorskip("bittensor_wallet")
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    with pytest.raises(SystemExit, match="never to a terminal"):
        pb.main(["keygen"], {})
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    assert pb.main(["keygen"], {}) == pb.EXIT_OK
    out, err = capsys.readouterr()
    assert len(out) == 66 and out.startswith("0x") and err.strip().startswith("5")


def test_the_key_loaded_must_be_the_burn_accounts(tmp_path):
    pytest.importorskip("bittensor_wallet")
    key = tmp_path / "key"
    key.write_text("not a seed")
    with pytest.raises(RuntimeError, match="not a seed"):
        pb.load_key(str(key))
    key.write_text("0x" + "11" * 32)
    keypair = pb.load_key(str(key))
    with pytest.raises(RuntimeError, match="not the burn account's"):
        pb.SubtensorBurnChain(object(), keypair, _config(tmp_path))
    assert pb.SubtensorBurnChain(object(), keypair, _config(tmp_path, account=keypair.ss58_address))
