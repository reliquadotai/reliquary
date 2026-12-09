"""The collector's surplus, moved to the burn account by the payer (``pay-auto --burn``): announced after the
pass's payments, out of the surplus left once they are in flight, one transfer alone in its batch; executed by a
later pass only while that surplus is still there, withdrawn otherwise; settled like any batch when another
account executes it; one at a time, at most once a week, and never while the burn account holds a credit not
burned or has signed what the journal does not explain. The payments never wait on it."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from reliquary.ledger import obligations as ob
from reliquary.ledger import payout as po
from reliquary.ledger import surplus as sp
from tests.unit.test_ledger_payout import (
    COLLECTOR,
    COLLECTOR_HOT,
    DAY_BLOCKS,
    NOW,
    OWNERS,
    PAID,
    PASS_DAY,
    PAYER,
    WORK,
    DelayChain,
    FakeChain,
    FakeDelaySigner,
    _delay_pass,
    _config,
    _ledger,
    _pass,
    _sent,
    _states,
    _watching,
)
from tests.unit.test_ledger_payout import _named_accounts  # noqa: F401  (autouse fixture: named accounts)

ALPHA = 10**9
BURN = "5BurnAccount"
NO_PERIODS = sp.RailBound(first=WORK, last=WORK - 1, per_period_rao=0)
WEEK = 7 * 86_400


class BurnChain(DelayChain):
    """The delayed payer's chain, with the burn account: what a transfer to it credits, its nonce."""

    def __init__(self, *, stake_rao, buffer_rao=po.BURN_BUFFER_RAO, **kwargs):
        super().__init__(stake_rao=stake_rao + buffer_rao, **kwargs)
        self.burn_stake = 0
        self.burn_nonce = 0
        self.burn_reads = []

    async def account_nonce(self, account, block):
        assert account == BURN
        self.burn_reads.append(("nonce", block))
        return self.burn_nonce

    async def account_stake_rao(self, coldkey, block):
        assert coldkey == BURN
        self.burn_reads.append(("stake", block))
        return self.burn_stake

    def _credit(self, transfers, before):
        moved = before - self.stake
        if moved > 0:
            self.burn_stake += sum(int(getattr(t, "amount_rao", None) or t["amount_rao"]) for t in transfers
                                   if (getattr(t, "coldkey", None) or t["coldkey"]) == BURN)

    def _run(self, signed):
        before = self.stake
        super()._run(signed)
        self._credit(signed.payload.transfers, before)

    def by_another(self, batch, **kwargs):
        before = self.stake
        digest = super().by_another(batch, **kwargs)
        self._credit(batch["transfers"], before)
        return digest

    def burner_burns(self, amount=None):
        """The burner burns the credit: one signature of the burn account."""
        self.burn_stake -= self.burn_stake if amount is None else amount
        self.burn_nonce += 1


class RoomSigner(FakeDelaySigner):
    """The signing service's payer, whose status says what its ceilings leave."""

    def __init__(self, room):
        super().__init__()
        self.room = room

    async def burn_room(self):
        if isinstance(self.room, Exception):
            raise self.room
        return self.room


class DaySigner(FakeDelaySigner):
    """The signing service's payer under its day's ceiling (``payout_sign``): each announcement it signs stays in
    its day until a day of blocks has passed (a test takes it out), its status says what the day has left, and it
    refuses an announcement past that. Its status is read ``blocks`` after the pass's last announcement."""

    def __init__(self, ceiling, *, chain=None, blocks=0):
        super().__init__()
        self.ceiling, self.day, self.calls, self.chain, self.blocks = ceiling, [], {}, chain, blocks

    async def inner_call(self, transfers):
        call, call_hash = await super().inner_call(transfers)
        self.calls[call_hash] = sum(t.amount_rao for t in transfers)
        return call, call_hash

    async def burn_room(self):
        if self.chain is not None:
            self.chain.head += self.blocks
        return self.ceiling - sum(self.day)

    async def sign_announcement(self, call_hash, *, nonce, era_block, era_period):
        if sum(self.day) + self.calls[call_hash] > self.ceiling:
            raise po.PayoutError("the signing service refused to announce this batch: day_ceiling_exceeded")
        self.day.append(self.calls[call_hash])
        return await super().sign_announcement(call_hash, nonce=nonce, era_block=era_block, era_period=era_period)


def _rule(*, max_rao=10 * ALPHA, **overrides):
    values = {"account": BURN, "max_rao": max_rao, "bounds": {PAID: NO_PERIODS}}
    values.update(overrides)
    return po.BurnRule(**values)


# The journal's clock, which dates each reservation (the cadence is read on it): set to each pass's instant.
CLOCK = [NOW]


def _burn_pass(obligations, journal, chain, *, burn="rule", now=NOW, **kwargs):
    CLOCK[0] = now
    standing = [row for row in journal.announced() if row["kind"] == po.KIND_BURN_TRANSFER]
    if standing and "watch" not in kwargs:
        row = standing[0]
        kwargs["watch"] = _watching(kwargs.get("config") or _config(payer=PAYER, payer_delay=DAY_BLOCKS),
                                    now=now, block=chain.head,
                                    burn={"hash": row["call_hash"], "block": row["announced_block"],
                                          "amount_rao": row["burn_rao"], "verdict": "approved"})
    return _delay_pass(obligations, journal, chain, now=now, burn=_rule() if burn == "rule" else burn, **kwargs)


@pytest.fixture()
def payer_journal(tmp_path):
    CLOCK[0] = NOW
    handle = po.Journal(tmp_path / "payer.sqlite", clock=lambda: CLOCK[0])
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal", payer=PAYER)
    yield handle
    handle.close()


def _burn_batch(journal):
    """The first burn transfer the journal holds."""
    return journal.burn_transfers()[0]


def test_the_burn_transfers_announcement_is_signed_with_an_era_begun_before_the_head(payer_journal):
    chain, signer = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS), FakeDelaySigner()
    head = chain.head
    receipt = _burn_pass([], payer_journal, chain, signer=signer)
    assert [(b["kind"], b["state"]) for b in receipt["batches"]] == [(po.KIND_BURN_TRANSFER, po.BATCH_ANNOUNCED)]
    assert [s.era_block for s in signer.signed] == [head - po.BIRTH_LAG_BLOCKS]


def test_the_surplus_is_announced_after_the_payments_and_executed_once_its_delay_has_passed(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    owed = sum(o.amount_rao for o in obligations)
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    first = _burn_pass(obligations, payer_journal, chain)
    assert first["stopped"] is None
    # The payments first, then one transfer of the surplus, alone in its batch, to the burn account.
    payment, moved = first["batches"]
    assert payment["kind"] == po.KIND_TRANSFERS and moved["kind"] == po.KIND_BURN_TRANSFER
    assert (payment["state"], moved["state"]) == (po.BATCH_ANNOUNCED, po.BATCH_ANNOUNCED)
    assert _sent(chain) == [("announce", 0), ("announce", 1)]
    assert moved["transfers"] == [{"coldkey": BURN, "amount_rao": 10 * ALPHA, "obligation_ids": []}]
    burn = first["burn"]
    assert burn["planned_rao"] == 10 * ALPHA and burn["held"] is None and burn["batch_id"] == moved["batch_id"]
    # Computed once the payments were in flight: the stake less them.
    assert burn["in_flight_rao"] == owed and burn["surplus_rao"] == 100 * ALPHA - owed
    # Counted in flight until it is settled, beside the payments: nothing is paid out of it.
    assert payer_journal.in_flight_rao() == owed + 10 * ALPHA
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    # A pass before its delay has passed moves nothing more: one is in transit at a time.
    chain.head += 10
    between = _burn_pass(obligations, payer_journal, chain, now=NOW + 120)
    assert between["burn"]["planned_rao"] == 0 and "one is in transit at a time" in between["burn"]["held"]
    assert len(payer_journal.burn_transfers()) == 1
    chain.head += DAY_BLOCKS
    done = _burn_pass(obligations, payer_journal, chain, now=NOW + 86_400)
    assert done["stopped"] is None
    assert [(b["kind"], b["state"]) for b in done["batches"]] == [
        (po.KIND_TRANSFERS, po.BATCH_FINALIZED), (po.KIND_BURN_TRANSFER, po.BATCH_FINALIZED)]
    assert chain.burn_stake == 10 * ALPHA and chain.stake == po.BURN_BUFFER_RAO + 100 * ALPHA - owed - 10 * ALPHA
    # Paid is what miners got; the move is totalled apart.
    assert done["paid"]["rao"] == owed and done["moved_to_burn"]["rao"] == 10 * ALPHA
    assert done["moved_to_burn"]["batches"] == 1
    assert payer_journal.in_flight_rao() == 0 and len(payer_journal.moved_to_burn()) == 1
    # No other move this week (from Monday 00:00 UTC): the next cycle opens on Monday 11-30.
    held = _burn_pass(obligations, payer_journal, chain, now=NOW + 86_400 + 60)
    assert held["burn"]["planned_rao"] == 0
    assert f"burn transfer {moved['batch_id']} closed this cycle's move (monday)" in held["burn"]["held"]
    assert "the next cycle opens 2026-11-30 00:00 UTC" in held["burn"]["held"]


def test_a_dry_run_previews_the_move_with_its_planned_payments_in_flight_and_reserves_nothing(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    owed = sum(o.amount_rao for o in obligations)
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    preview = _burn_pass(obligations, payer_journal, chain, execute=False, burn=_rule(max_rao=1_000 * ALPHA))
    assert preview["burn"]["planned_rao"] == 100 * ALPHA - owed and preview["burn"]["in_flight_rao"] == owed
    assert payer_journal.burn_transfers() == [] and chain.submitted == []


@pytest.mark.parametrize("bound", [NO_PERIODS, sp.RailBound(first=WORK, last=WORK + 9, per_period_rao=5 * ALPHA)])
def test_a_dry_run_plans_the_move_the_execution_then_makes(payer_journal, bound):
    # What the collector-rail task keeps is what it is owed (no period bounded), or its bound (ten periods).
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    rule = _rule(max_rao=1_000 * ALPHA, bounds={PAID: bound})
    preview = _burn_pass(obligations, payer_journal, chain, execute=False, burn=rule)
    done = _burn_pass(obligations, payer_journal, chain, burn=rule)
    assert preview["burn"]["planned_rao"] == done["burn"]["planned_rao"] > 0
    assert (preview["burn"]["kept_rao"], preview["burn"]["in_flight_rao"]) == (
        done["burn"]["kept_rao"], done["burn"]["in_flight_rao"])


def test_the_owners_figure_and_the_signing_services_room_bound_the_move(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    receipt = _burn_pass(obligations, payer_journal, chain, signer=RoomSigner(3 * ALPHA),
                         burn=_rule(max_rao=50 * ALPHA))
    assert receipt["burn"]["planned_rao"] == 3 * ALPHA and receipt["burn"]["signer_room_rao"] == 3 * ALPHA
    # What the room left of the owner's figure, for a later pass of the week.
    assert receipt["burn"]["left_rao"] == 47 * ALPHA
    assert (_burn_batch(payer_journal)["burn_rao"], _burn_batch(payer_journal)["burn_left_rao"]) == (3 * ALPHA,
                                                                                                    47 * ALPHA)


@pytest.mark.parametrize(("room", "why"), [(ConnectionError("no answer"), "did not say what its ceilings leave"),
                                            (None, "has read no head since it started")])
def test_a_signing_service_that_does_not_say_its_room_holds_the_move_and_the_payments_go_on(payer_journal, room,
                                                                                            why):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    receipt = _burn_pass(obligations, payer_journal, chain, signer=RoomSigner(room))
    assert receipt["stopped"] is None and [b["kind"] for b in receipt["batches"]] == [po.KIND_TRANSFERS]
    assert receipt["burn"]["planned_rao"] == 0 and why in receipt["burn"]["held"]
    assert payer_journal.burn_transfers() == []


def test_the_next_pass_is_expected_to_announce_what_falls_due_by_its_instant_in_no_batch_yet(tmp_path):
    def journal_at(name):
        handle = po.Journal(tmp_path / name)
        handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal")
        return handle

    journal, reserved = journal_at("refused.sqlite"), journal_at("reserved.sqlite")
    today, tomorrow = _ledger({PAID: {"5A": 0.01}}), _ledger({PAID: {"5B": 0.02}}, work=WORK + 20)
    later, native = _ledger({PAID: {"5C": 0.03}}, work=WORK + 40), _ledger({"order-native": {"5A": 0.04}})
    every, rails, by = today + tomorrow + later + native, {PAID: WORK}, tomorrow[0].due_at

    def rao(obligations):
        return sum(o.amount_rao for o in obligations)

    # Due by the next pass's instant (a second before it, not), on the rail from its first period.
    assert po.next_pass_due_rao(every, journal, rails, by=by) == rao(today + tomorrow)
    assert po.next_pass_due_rao(every, journal, rails, by=by - 1) == rao(today)
    assert po.next_pass_due_rao(every, journal, {PAID: WORK + 1}, by=by) == rao(tomorrow)
    # Refused once, today's is due again in the journal, at the larger of the two amounts; listed or not.
    _pass(today, journal, FakeChain(stake_rao=50 * ALPHA, owners=OWNERS, on_submit="fail"))
    assert po.next_pass_due_rao(every, journal, rails, by=by) == rao(today + tomorrow)
    half = [replace(o, amount_rao=o.amount_rao // 2) for o in today]
    assert po.next_pass_due_rao([*half, *tomorrow], journal, rails, by=by) == rao(today + tomorrow)
    assert po.next_pass_due_rao(tomorrow, journal, rails, by=by) == rao(today + tomorrow)
    # Once a pass reserved it: in a batch, no longer expected.
    _pass(today, reserved, FakeChain(stake_rao=50 * ALPHA, owners=OWNERS))
    assert po.next_pass_due_rao(every, reserved, rails, by=by) == rao(tomorrow)
    journal.close()
    reserved.close()


def test_with_a_lead_the_next_pass_is_expected_to_announce_ahead_as_this_one_does(payer_journal):
    today, tomorrow = _ledger({PAID: {"5A": 0.01}}), _ledger({PAID: {"5B": 0.02}}, work=WORK + 20)
    later = _ledger({PAID: {"5C": 0.03}}, work=WORK + 40)
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    receipt = _burn_pass(today + tomorrow + later, payer_journal, chain, signer=RoomSigner(30 * ALPHA),
                         burn=_rule(max_rao=1_000 * ALPHA), announce_lead_seconds=86_400)
    # A day's lead: this pass announces what falls due by tomorrow's pass, the next what falls due by the one after.
    assert set(_states(payer_journal, today + tomorrow).values()) == {ob.RESERVED}
    ahead = sum(o.amount_rao for o in later)
    assert receipt["burn"]["next_pass_due_rao"] == ahead
    assert receipt["burn"]["planned_rao"] == 30 * ALPHA - ahead


@pytest.mark.parametrize("weekday", [0, None])
def test_the_move_leaves_the_next_passs_payments_room_in_the_signing_services_day(payer_journal, weekday):
    # Monday: what is due now, and what the next pass announces (a day of work later), known already.
    today, tomorrow = _ledger({PAID: {"5A": 0.01}}), _ledger({PAID: {"5B": 0.02}}, work=WORK + 20)
    paid, next_due = sum(o.amount_rao for o in today), sum(o.amount_rao for o in tomorrow)
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    # The move is announced 300 blocks (an hour) after the payments: the pass waited for them.
    signer = DaySigner(10 * ALPHA, chain=chain, blocks=300)
    monday = _burn_pass(today + tomorrow, payer_journal, chain, signer=signer,
                         burn=_rule(max_rao=1_000 * ALPHA, weekday=weekday))
    burn = monday["burn"]
    assert (burn["signer_room_rao"], burn["next_pass_due_rao"]) == (10 * ALPHA - paid, next_due)
    assert burn["planned_rao"] == 10 * ALPHA - paid - next_due and signer.day == [paid, burn["planned_rao"]]
    # Tuesday: Monday's payments have left the service's day and passed their delay; the move is an hour short
    # of its own, more than the pass waits, so it is still announced and in the day. The next pass's payments
    # fit beside it.
    signer.day.pop(0)
    chain.head = chain.announcements[0]["height"] + DAY_BLOCKS
    tuesday = _burn_pass(today + tomorrow, payer_journal, chain, signer=signer, now=NOW + 86_400,
                         day=PASS_DAY + timedelta(days=1))
    assert tuesday["stopped"] is None
    payments = [b for b in tuesday["batches"] if b["kind"] == po.KIND_TRANSFERS]
    assert [b["state"] for b in payments] == [po.BATCH_FINALIZED, po.BATCH_ANNOUNCED]
    assert sum(t["amount_rao"] for t in payments[1]["transfers"]) == next_due
    assert _burn_batch(payer_journal)["state"] == po.BATCH_ANNOUNCED
    assert signer.day == [burn["planned_rao"], next_due] and sum(signer.day) <= 10 * ALPHA


def test_work_that_settles_between_passes_has_room_under_the_signers_day_cap(payer_journal):
    today = _ledger({PAID: {"5A": 0.01}})
    tomorrow = _ledger({PAID: {"5B": 0.02}}, work=WORK + 20)
    paid, future_due = sum(o.amount_rao for o in today), sum(o.amount_rao for o in tomorrow)
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    signer = DaySigner(10 * ALPHA, chain=chain, blocks=300)
    first = _burn_pass(today, payer_journal, chain, signer=signer, burn=_rule(
        weekday=None, unsettled={PAID: future_due // 2},
        bounds={PAID: sp.RailBound(WORK, WORK, future_due - future_due // 2)}))
    assert first["burn"]["next_pass_due_rao"] == 0
    assert first["burn"]["next_pass_provision_rao"] == future_due
    assert first["burn"]["planned_rao"] == 10 * ALPHA - paid - future_due
    signer.day.pop(0)
    chain.head = chain.announcements[0]["height"] + DAY_BLOCKS
    second = _burn_pass(today + tomorrow, payer_journal, chain, signer=signer, now=NOW + 86_400,
                        day=PASS_DAY + timedelta(days=1))
    assert second["stopped"] is None
    assert [b["state"] for b in second["batches"]] == [po.BATCH_FINALIZED, po.BATCH_ANNOUNCED]
    assert signer.day == [first["burn"]["planned_rao"], future_due]


def test_a_move_another_account_executes_is_settled_from_the_chain_and_counts_as_moved(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    _burn_pass(obligations, payer_journal, chain)
    chain.head += DAY_BLOCKS
    moved = _burn_batch(payer_journal)
    theirs = chain.by_another(moved)
    assert chain.burn_stake == 10 * ALPHA
    receipt = _burn_pass(obligations, payer_journal, chain, now=NOW + 86_400)
    assert receipt["stopped"] is None
    (item,) = [a for a in receipt["announced"] if a["batch_id"] == moved["batch_id"]]
    assert item["status"] == "gone" and "by 5Stranger" in item["detail"] and theirs in item["detail"]
    settled = _burn_batch(payer_journal)
    assert (settled["state"], settled["extrinsic_hash"]) == (po.BATCH_FINALIZED, theirs)
    assert payer_journal.moved_to_burn()[0]["batch_id"] == moved["batch_id"]
    assert receipt["moved_to_burn"] == {**receipt["moved_to_burn"], "batches": 1, "rao": 10 * ALPHA}
    # Settled: no longer in flight, and the payer executed its payments only (nonces 0 and 1 announced them).
    assert _sent(chain) == [("announce", 0), ("announce", 1), ("execute", 2)]
    assert payer_journal.open_burn_transfers() == [] and payer_journal.in_flight_rao() == 0
    # It closed this week's move: the next one waits for Monday.
    assert "closed this cycle's move (monday)" in receipt["burn"]["held"]


@pytest.mark.parametrize("extra_nonce", [False, True])
def test_a_finalized_burn_withdrawal_race_holds_only_burns_while_the_payer_nonce_agrees(
        payer_journal, monkeypatch, extra_nonce):
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    _burn_pass([], payer_journal, chain)
    move = _burn_batch(payer_journal)
    chain.head += DAY_BLOCKS
    submit = chain.submit

    async def race(signed):
        if signed.payload.kind == "withdraw":
            chain.by_another(move)
        await submit(signed)

    monkeypatch.setattr(chain, "submit", race)
    _burn_pass([], payer_journal, chain, now=NOW + 86_400, watch=_watching(
        _config(payer=PAYER, payer_delay=DAY_BLOCKS), now=NOW + 86_400, block=chain.head))
    assert _burn_batch(payer_journal)["state"] == po.BATCH_UNKNOWN and chain.burn_stake == 10 * ALPHA
    chain.nonce += int(extra_nonce)
    receipt = _burn_pass(_ledger({PAID: {"5A": 0.01}}), payer_journal, chain, now=NOW + 86_400)
    if extra_nonce:
        assert "nonce" in receipt["stopped"] and not receipt["batches"]
    else:
        assert receipt["stopped"] is None
        assert [(b["kind"], b["state"]) for b in receipt["batches"]] == [(po.KIND_TRANSFERS, po.BATCH_ANNOUNCED)]
        assert move["batch_id"] in receipt["burn"]["held"] and receipt["burn"]["planned_rao"] == 0
    assert len(payer_journal.burn_transfers()) == 1


def test_a_move_short_of_its_surplus_when_due_is_withdrawn_never_executed(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    owed = sum(o.amount_rao for o in obligations)
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    _burn_pass(obligations, payer_journal, chain)
    chain.head += DAY_BLOCKS
    chain.stake -= 95 * ALPHA       # the stake fell (a burn of the coldkey, say): the surplus is not there now
    receipt = _burn_pass(obligations, payer_journal, chain, now=NOW + 86_400)
    first = _burn_batch(payer_journal)
    (item,) = [a for a in receipt["announced"] if a["batch_id"] == first["batch_id"]]
    assert item["status"] == "withdraw" and "never executed short of its surplus" in item["burn_check"]
    # The payments are executed (nonce 2), the move withdrawn (3), never executed; nothing reached the account.
    assert _sent(chain)[:4] == [("announce", 0), ("announce", 1), ("execute", 2), ("withdraw", 3)]
    assert chain.burn_stake == 0 and first["state"] == po.BATCH_WITHDRAWN
    # Once it is withdrawn, the pass announces what the surplus is now: its own delay again before it moves.
    again = payer_journal.burn_transfers()[1]
    assert _sent(chain)[4:] == [("announce", 4)] and again["state"] == po.BATCH_ANNOUNCED
    assert again["burn_rao"] == 5 * ALPHA - owed == receipt["burn"]["planned_rao"]


@pytest.mark.parametrize(("short", "state", "burned"), [(0, po.BATCH_FINALIZED, 10 * ALPHA),
                                                        (1, po.BATCH_WITHDRAWN, 0)])
def test_a_move_is_executed_while_its_surplus_is_its_amount_and_withdrawn_a_rao_short(payer_journal, short, state,
                                                                                    burned):
    obligations = _ledger({PAID: {"5A": 0.01}})
    owed = sum(o.amount_rao for o in obligations)
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    _burn_pass(obligations, payer_journal, chain)
    chain.head += DAY_BLOCKS
    # Once the payments are executed, the surplus besides the move is its 10 alpha, or a rao less.
    chain.stake -= 90 * ALPHA - owed + short
    receipt = _burn_pass(obligations, payer_journal, chain, now=NOW + 86_400)
    first = _burn_batch(payer_journal)
    (item,) = [a for a in receipt["announced"] if a["batch_id"] == first["batch_id"]]
    assert first["state"] == state and chain.burn_stake == burned
    assert ("never executed short" in item["burn_check"]) == (short != 0)


def test_a_pass_with_no_burn_rule_withdraws_a_standing_move(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    _burn_pass(obligations, payer_journal, chain)
    chain.head += DAY_BLOCKS
    CLOCK[0] = NOW + 86_400
    receipt = _delay_pass(obligations, payer_journal, chain, now=NOW + 86_400)
    (item,) = [a for a in receipt["announced"] if a["batch_id"] == _burn_batch(payer_journal)["batch_id"]]
    assert item["status"] == "withdraw" and "reads no burn rule" in item["burn_check"]
    # The payments executed (2), the move's announcement removed (3), nothing moved and nothing announced again.
    assert _sent(chain) == [("announce", 0), ("announce", 1), ("execute", 2), ("withdraw", 3)]
    assert _burn_batch(payer_journal)["state"] == po.BATCH_WITHDRAWN and chain.burn_stake == 0
    assert receipt["burn"] is None and len(payer_journal.burn_transfers()) == 1


def test_a_mature_move_is_withdrawn_when_what_the_collector_owes_cannot_be_known(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    _burn_pass(obligations, payer_journal, chain)
    chain.head += DAY_BLOCKS
    receipt = _burn_pass(obligations, payer_journal, chain, now=NOW + 86_400,
                         burn=_rule(cannot_know=("the task registry is not in the bucket",)))
    (item,) = [a for a in receipt["announced"] if a["batch_id"] == _burn_batch(payer_journal)["batch_id"]]
    assert item["status"] == "withdraw" and "registry" in item["burn_check"]
    assert _burn_batch(payer_journal)["state"] == po.BATCH_WITHDRAWN and chain.burn_stake == 0
    assert payer_journal.in_flight_rao() == 0


@pytest.mark.parametrize("alter", [None, "hash", "block", "amount_rao"])
@pytest.mark.parametrize("mature", [False, True])
def test_a_missing_or_wrong_watch_proof_withdraws_only_a_mature_burn(payer_journal, alter, mature):
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    _burn_pass([], payer_journal, chain)
    row = _burn_batch(payer_journal)
    chain.head += DAY_BLOCKS if mature else DAY_BLOCKS - 10
    now = NOW + 86_400
    proof = None if alter is None else {"hash": row["call_hash"], "block": row["announced_block"],
                                       "amount_rao": row["burn_rao"], "verdict": "approved", alter: 0}
    watch = _watching(_config(payer=PAYER, payer_delay=DAY_BLOCKS), now=now, block=chain.head, burn=proof)
    receipt = _burn_pass(_ledger({PAID: {"5A": 0.01}}), payer_journal, chain, now=now, watch=watch)
    assert receipt["stopped"] is None
    expected = [(po.KIND_TRANSFERS, po.BATCH_ANNOUNCED)]
    if mature:
        expected.append((po.KIND_BURN_TRANSFER, po.BATCH_WITHDRAWN))
    assert [(b["kind"], b["state"]) for b in receipt["batches"]] == expected
    assert _burn_batch(payer_journal)["state"] == expected[-1][1] and chain.burn_stake == 0
    assert len(payer_journal.burn_transfers()) == 1


def test_watch_recomputes_surplus_and_refuses_a_move_that_omitted_a_new_order(payer_journal, monkeypatch):
    from types import SimpleNamespace

    from reliquary import constants
    from reliquary.ledger import plan_check as pc, sources, watch as w

    monkeypatch.setattr(constants, "PAYOUT_BURN_COLDKEY", BURN)
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    first = _burn_pass([], payer_journal, chain, burn=_rule(max_rao=100 * ALPHA, weekday=None))
    assert first["burn"]["planned_rao"] == 100 * ALPHA
    chain.head += DAY_BLOCKS
    now = NOW + 86_400
    obligations = _ledger({PAID: {"5A": 0.01}})
    rails = {PAID: WORK}
    plan = pc.Plan({o.obligation_id: o for o in obligations}, rails, {}, None, chain.head, now)
    closing = ob.Closing(PAID, now - 60, {})
    view = sources.RegistryView({PAID: [ob.Ceiling(miner_alpha_per_period=147.6)]}, {}, [], [PAID],
                                collector_from=rails, period_ceilings={PAID: 0.05})

    async def registry():
        return view

    async def compose(transfers):
        _, digest = await FakeDelaySigner().inner_call([po.Transfer(coldkey, amount, ())
                                                        for coldkey, amount in transfers])
        return digest

    plan.burn_surplus_rao = asyncio.run(pc.read_burn_surplus(
        plan, SimpleNamespace(obligations=obligations, anomalies=[]), view, [], [],
        (sources.ClosingsRead({PAID: closing}), {}), chain=chain, registry=registry))
    assert plan.burn_surplus_rao == 100 * ALPHA - sum(o.amount_rao for o in obligations)
    observed = asyncio.run(w.check(
        head=chain.head, announcements=chain.announcements, proxies=None, receipts={"receipt": first},
        payer=PAYER, collector_coldkey=COLLECTOR, compose=compose, plan=plan))
    assert observed.burn["verdict"] == "rejected" and observed.verdict() == "allowed"
    assert any("above the independently computed surplus" in alert for alert in observed.alerts)
    watch = _watching(_config(payer=PAYER, payer_delay=DAY_BLOCKS), now=now, block=chain.head, burn=observed.burn)
    receipt = _burn_pass(obligations, payer_journal, chain, now=now, watch=watch,
                         burn=_rule(max_rao=100 * ALPHA, weekday=None))
    assert receipt["stopped"] is None
    assert _sent(chain) == [("announce", 0), ("announce", 1), ("withdraw", 2)]
    assert _burn_batch(payer_journal)["state"] == po.BATCH_WITHDRAWN and chain.burn_stake == 0


def test_watch_rejects_a_move_based_on_a_faulty_release_rule(payer_journal, monkeypatch):
    from types import SimpleNamespace

    from reliquary import constants
    from reliquary.ledger import plan_check as pc, sources, watch as w
    from reliquary.validator import corpus_periods as cp

    monkeypatch.setattr(constants, "PAYOUT_BURN_COLDKEY", BURN)
    monkeypatch.setattr(sp, "archive_drain_proofs", lambda *_args, **_kwargs: ({PAID}, {}))
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    rails = {PAID: cp.period_of(NOW)}
    view = sources.RegistryView({PAID: [ob.Ceiling(miner_alpha_per_period=100.0)]}, {}, [], [PAID],
                                collector_from=rails, ended_tasks=(PAID,), period_ceilings={PAID: 0.1})
    jobs = {PAID: (True, "drained", 1)}  # The validator reports a settled verdict, but no archive accounts for it.
    faulty, _ = sp.archive_drain_proofs([], {}, jobs, now=NOW)
    unsettled, bounds, _, _ = sp.reserve_terms(rails, view, [], settled=[], closings={}, jobs=jobs, drained=faulty,
                                                now=NOW)
    first = _burn_pass([], payer_journal, chain, collector=rails, burn=_rule(
        max_rao=100 * ALPHA, weekday=None, unsettled=unsettled, bounds=bounds))
    assert first["burn"]["planned_rao"] == 100 * ALPHA
    chain.head += DAY_BLOCKS
    now = NOW + 86_400
    plan = pc.Plan({}, rails, {}, None, chain.head, now)

    async def registry():
        return view

    async def compose(transfers):
        _, digest = await FakeDelaySigner().inner_call([po.Transfer(coldkey, amount, ())
                                                        for coldkey, amount in transfers])
        return digest

    plan.burn_surplus_rao = asyncio.run(pc.read_burn_surplus(
        plan, SimpleNamespace(anomalies=[]), view, [], [],
        (sources.ClosingsRead({}), jobs), chain=chain, registry=registry))
    assert plan.burn_surplus_rao < first["burn"]["planned_rao"]
    check = dict(head=chain.head, announcements=chain.announcements, proxies=None, receipts={"receipt": first},
                 payer=PAYER, collector_coldkey=COLLECTOR, compose=compose, plan=plan)
    observed = asyncio.run(w.check(**check))
    assert observed.burn["verdict"] == "rejected" and observed.verdict() == "allowed"

    plan.burn_surplus_rao = first["burn"]["planned_rao"]
    plan.closing_alerts = ["a collector-rail closing does not account for its debt"]
    closing_alert = asyncio.run(w.check(**check))
    assert closing_alert.burn is None and closing_alert.verdict() == "allowed"

    watch = _watching(_config(payer=PAYER, payer_delay=DAY_BLOCKS), now=now, block=chain.head, burn=observed.burn)
    _burn_pass([], payer_journal, chain, now=now, watch=watch)
    assert _burn_batch(payer_journal)["state"] == po.BATCH_WITHDRAWN and chain.burn_stake == 0


def test_the_burn_buffer_can_be_used_for_miner_payments(payer_journal):
    chain = BurnChain(stake_rao=100 * ALPHA, buffer_rao=0, owners=OWNERS)
    receipt = _burn_pass(_ledger({PAID: {"5A": 0.01}}), payer_journal, chain)
    assert receipt["stopped"] is None and receipt["planned"]["rao"] > 0
    assert receipt["burn"]["surplus_rao"] == 0 and not payer_journal.burn_transfers()
    assert _sent(chain) == [("announce", 0)]


def test_a_chain_that_cannot_be_read_for_the_move_holds_it_and_sends_the_payments(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)

    async def unreadable(account, block):
        raise po.ChainReadError("the node answered an error")

    chain.account_nonce = unreadable
    receipt = _burn_pass(obligations, payer_journal, chain)
    assert receipt["stopped"] is None and [b["kind"] for b in receipt["batches"]] == [po.KIND_TRANSFERS]
    assert "could not be read" in receipt["burn"]["held"] and payer_journal.burn_transfers() == []


def _moved_once(journal, chain, obligations):
    _burn_pass(obligations, journal, chain)
    chain.head += DAY_BLOCKS
    _burn_pass(obligations, journal, chain, now=NOW + 86_400)
    assert chain.burn_stake == 10 * ALPHA


def test_the_next_move_waits_for_the_burn_of_the_last_and_for_the_week(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    _moved_once(payer_journal, chain, obligations)
    later = NOW + 86_400 + WEEK
    held = _burn_pass(obligations, payer_journal, chain, now=later)
    assert "past the residue" in held["burn"]["held"] and "not burned yet" in held["burn"]["held"]
    chain.burner_burns()
    moved = _burn_pass(obligations, payer_journal, chain, now=later)
    assert moved["burn"]["planned_rao"] == 10 * ALPHA and moved["burn"]["held"] is None


def test_a_signature_of_the_burn_account_the_journal_does_not_explain_holds_the_next_move(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    _moved_once(payer_journal, chain, obligations)
    chain.burner_burns()
    chain.burn_nonce += 1           # a second signature: a refused burn made again, or something else
    later = NOW + 86_400 + WEEK
    held = _burn_pass(obligations, payer_journal, chain, now=later)
    assert "signed 2 extrinsic(s)" in held["burn"]["held"] and "burn-allow" in held["burn"]["held"]
    with pytest.raises(po.PayoutError):
        payer_journal.allow_burn_signatures(count=1, evidence=" ")
    assert payer_journal.allow_burn_signatures(count=1, evidence="block 21500: burn_alpha refused, made again") == 1
    moved = _burn_pass(obligations, payer_journal, chain, now=later)
    assert moved["burn"]["planned_rao"] == 10 * ALPHA


def test_a_credit_gone_without_a_burn_holds_the_next_move(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    _moved_once(payer_journal, chain, obligations)
    chain.burn_stake = 0            # gone, and the burn account signed nothing
    held = _burn_pass(obligations, payer_journal, chain, now=NOW + 86_400 + WEEK)
    assert "a credit left it without a burn" in held["burn"]["held"]


def test_the_journal_keeps_one_move_open_at_a_time_and_names_no_obligation(payer_journal):
    with pytest.raises(po.PayoutError, match="names no obligation"):
        payer_journal.reserve_burn_transfer("b1", po.date(2026, 11, 28),
                                            po.Transfer(coldkey=BURN, amount_rao=5, obligation_ids=("o1",)))
    with pytest.raises(po.PayoutError, match="positive"):
        payer_journal.reserve_burn_transfer("b1", po.date(2026, 11, 28), po.Transfer(BURN, 0, ()))
    for left in (-1, True, 1.5):
        with pytest.raises(po.PayoutError, match="whole number of rao"):
            payer_journal.reserve_burn_transfer("b1", po.date(2026, 11, 28), po.Transfer(BURN, 5, ()), left_rao=left)
    assert payer_journal.burn_transfers() == []
    payer_journal.reserve_burn_transfer("b1", po.date(2026, 11, 28), po.Transfer(BURN, 5, ()), left_rao=3)
    assert _burn_batch(payer_journal)["burn_left_rao"] == 3
    with pytest.raises(po.PayoutError, match="one is in transit at a time"):
        payer_journal.reserve_burn_transfer("b2", po.date(2026, 11, 28), po.Transfer(BURN, 5, ()))
    assert payer_journal.in_flight_rao() == 5 and payer_journal.burned_on(po.date(2026, 11, 28)) == 0


def _at(*when):
    return datetime(*when, tzinfo=timezone.utc).timestamp()


def test_a_cycle_opens_on_the_owners_day_at_midnight_utc_whatever_the_hour_of_the_pass():
    monday = po.burn_cycle(_at(2026, 12, 7), 0)
    assert po.burn_cycle(_at(2026, 12, 6, 23, 59, 59), 0) == monday - 1
    assert po.burn_cycle(_at(2026, 12, 13, 23, 59, 59), 0) == monday
    assert po.burn_cycle_opens(monday, 0) == _at(2026, 12, 7) and po.burn_cycle_opens(monday + 1, 0) == _at(2026, 12, 14)
    # A pass a minute earlier than last week's is in the next cycle all the same.
    assert po.burn_cycle(_at(2026, 12, 14, 12, 9), 0) == po.burn_cycle(_at(2026, 12, 7, 12, 10), 0) + 1
    tuesday = po.burn_cycle(_at(2026, 12, 8), 1)
    assert po.burn_cycle(_at(2026, 12, 7, 23, 59), 1) == tuesday - 1 and po.burn_cycle_opens(tuesday, 1) == _at(2026, 12, 8)
    # Daily: one cycle a UTC day.
    day = po.burn_cycle(_at(2026, 12, 8, 13), None)
    assert po.burn_cycle(_at(2026, 12, 7, 23, 59), None) == day - 1 and po.burn_cycle_opens(day, None) == _at(2026, 12, 8)
    assert [po.burn_day_name(d) for d in (0, 6, None)] == ["monday", "sunday", "daily"]
    assert po.BurnRule(account=BURN, max_rao=1).weekday == po.BURN_WEEKDAY == 0
    assert po.BurnRule(account=BURN, max_rao=1, weekday=None).weekday is None
    for bad in (7, -1, True, 0.0, "monday"):
        with pytest.raises(ValueError, match="weekday"):
            po.BurnRule(account=BURN, max_rao=1, weekday=bad)


def test_a_move_the_signing_services_room_cut_short_leaves_the_rest_to_a_later_pass_of_the_week(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    signer = RoomSigner(4 * ALPHA)
    monday = _at(2026, 11, 30, 12, 10)
    first = _burn_pass(obligations, payer_journal, chain, signer=signer, now=monday)
    assert (first["burn"]["planned_rao"], first["burn"]["left_rao"]) == (4 * ALPHA, 6 * ALPHA)
    assert _burn_batch(payer_journal)["burn_left_rao"] == 6 * ALPHA
    chain.head += DAY_BLOCKS
    tuesday = _burn_pass(obligations, payer_journal, chain, signer=signer, now=monday + 86_400)
    assert chain.burn_stake == 4 * ALPHA and tuesday["moved_to_burn"]["rao"] == 4 * ALPHA
    # Not before its credit is burned.
    assert "not burned yet" in tuesday["burn"]["held"]
    chain.burner_burns()
    signer.room = 50 * ALPHA
    rest = _burn_pass(obligations, payer_journal, chain, signer=signer, now=monday + 86_400 + 5_400)
    # The surplus as it then stands, up to the owner's figure: this one closes the week.
    assert rest["burn"]["held"] is None and (rest["burn"]["planned_rao"], rest["burn"]["left_rao"]) == (10 * ALPHA, 0)
    chain.head += DAY_BLOCKS
    _burn_pass(obligations, payer_journal, chain, signer=signer, now=monday + 2 * 86_400)
    chain.burner_burns()
    closed = _burn_pass(obligations, payer_journal, chain, signer=signer, now=monday + 2 * 86_400 + 60)
    assert len(payer_journal.moved_to_burn()) == 2 and closed["burn"]["planned_rao"] == 0
    assert "the next cycle opens 2026-12-07 00:00 UTC" in closed["burn"]["held"]
    # Next Monday, whatever the hour: the next cycle's move.
    following = _burn_pass(obligations, payer_journal, chain, signer=signer, now=_at(2026, 12, 7, 0, 5))
    assert following["burn"]["held"] is None and following["burn"]["planned_rao"] == 10 * ALPHA


def test_the_catchup_pass_pays_miners_without_announcing_a_new_daily_burn(payer_journal):
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    morning = _at(2026, 11, 28, 12, 10)
    catchup = _at(2026, 11, 28, 13, 40)
    rule = _rule(weekday=None)
    first = _burn_pass([], payer_journal, chain, now=morning, signer=RoomSigner(0), burn=rule)
    assert first["burn"]["planned_rao"] == 0
    second = _burn_pass(_ledger({PAID: {"5A": 0.01}}), payer_journal, chain, now=catchup,
                        signer=RoomSigner(100 * ALPHA), burn=rule)
    assert [(b["kind"], b["state"]) for b in second["batches"]] == [(po.KIND_TRANSFERS, po.BATCH_ANNOUNCED)]
    assert second["burn"]["held"] == "new daily burn announcements close at 13:00 UTC"
    assert not payer_journal.burn_transfers()


def test_the_catchup_pass_can_execute_a_mature_daily_burn(payer_journal):
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    burn = _rule(weekday=None)
    _burn_pass([], payer_journal, chain, now=_at(2026, 11, 28, 12, 10), burn=burn)
    chain.head += DAY_BLOCKS
    second = _burn_pass([], payer_journal, chain, now=_at(2026, 11, 29, 13, 40),
                        day=PASS_DAY + timedelta(days=1), burn=burn)
    assert [(b["kind"], b["state"]) for b in second["batches"]] == [(po.KIND_BURN_TRANSFER, po.BATCH_FINALIZED)]
    assert chain.burn_stake == 10 * ALPHA


def test_burn_release_evidence_survives_rebuilt_and_execution_receipts(payer_journal):
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    initial = {PAID: {"type": "drained", "settled": 2}}
    updated = {PAID: {"type": "closing", "closed_at": NOW + 600}}
    first = _burn_pass([], payer_journal, chain, burn=_rule(weekday=None, release_evidence=initial))
    announced = {"as_of": NOW, "orders": initial}
    assert first["batches"][0]["burn_release_evidence"] == {"announcement": announced}
    saved = _burn_batch(payer_journal)
    rebuilt = po.announcement_receipt(saved, payer_journal.meta())
    assert rebuilt["unreported"][0]["burn_release_evidence"] == {"announcement": announced}
    chain.head += DAY_BLOCKS
    after = NOW + 86_400
    second = _burn_pass([], payer_journal, chain, now=after, day=PASS_DAY + timedelta(days=1),
                        burn=_rule(weekday=None, release_evidence=updated))
    (execution,) = second["batches"]
    assert execution["burn_release_evidence"] == {
        "announcement": announced,
        "execution": {"as_of": after, "orders": updated, "extrinsic_hash": execution["extrinsic_hash"]},
    }
    assert po.announcement_receipt(_burn_batch(payer_journal), payer_journal.meta()) == rebuilt


def test_a_daily_cycle_waits_until_the_day_after_the_previous_move_settled(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    daily = _rule(weekday=None)
    _burn_pass(obligations, payer_journal, chain, burn=daily)
    chain.head += DAY_BLOCKS
    done = _burn_pass(obligations, payer_journal, chain, burn=daily, now=NOW + 86_400)
    assert chain.burn_stake == 10 * ALPHA and "closed this cycle" in done["burn"]["held"]
    chain.burner_burns()
    same_day = _burn_pass(obligations, payer_journal, chain, burn=daily, now=NOW + 86_400 + 60)
    assert same_day["burn"]["planned_rao"] == 0
    again = _burn_pass(obligations, payer_journal, chain, burn=daily, now=NOW + 2 * 86_400)
    assert again["burn"]["held"] is None and again["burn"]["planned_rao"] == 10 * ALPHA
    assert again["burn"]["day"] == "daily"


def test_a_burn_account_that_is_the_collectors_or_the_payers_is_refused(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    for account in (COLLECTOR, COLLECTOR_HOT, PAYER):
        with pytest.raises(po.PayoutError, match="an account of its own"):
            _burn_pass(obligations, payer_journal, chain, burn=_rule(account=account))
    with pytest.raises(ValueError):
        po.BurnRule(account=BURN, max_rao=-1)


def test_a_payer_without_a_delay_never_moves_the_surplus(tmp_path):
    from tests.unit.test_ledger_payout import FakeProxySigner, ProxyChain, _proxy_pass

    journal = po.Journal(tmp_path / "payer.sqlite")
    journal.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal", payer=PAYER)
    try:
        obligations = _ledger({PAID: {"5A": 0.01}})
        chain = ProxyChain(stake_rao=100 * ALPHA, owners=OWNERS)
        receipt = _proxy_pass(obligations, journal, chain, signer=FakeProxySigner(), burn=_rule())
        assert receipt["burn"]["planned_rao"] == 0 and "delay of 7200 blocks" in receipt["burn"]["held"]
        assert journal.burn_transfers() == []
    finally:
        journal.close()


def test_a_move_of_the_whole_surplus_is_executed_its_own_amount_not_counted_against_it(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    owed = sum(o.amount_rao for o in obligations)
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    whole = _rule(max_rao=1_000 * ALPHA)
    first = _burn_pass(obligations, payer_journal, chain, burn=whole)
    assert first["burn"]["planned_rao"] == 100 * ALPHA - owed
    chain.head += DAY_BLOCKS
    done = _burn_pass(obligations, payer_journal, chain, now=NOW + 86_400, burn=whole)
    (item,) = [a for a in done["announced"] if a["batch_id"] == _burn_batch(payer_journal)["batch_id"]]
    assert item["burn_watch"] == "approved" and _burn_batch(payer_journal)["state"] == po.BATCH_FINALIZED
    assert chain.burn_stake == 100 * ALPHA - owed and chain.stake == po.BURN_BUFFER_RAO


def test_the_payments_are_executed_before_the_move_whatever_order_the_journal_lists_them_in(payer_journal,
                                                                                         monkeypatch):
    class _Id:
        count = 0

        def __init__(self):
            _Id.count += 1
            # "…-burn-f…" sorts before "…-f…": the journal lists the move first.
            self.hex = f"f{_Id.count:031x}"

    monkeypatch.setattr(po.uuid, "uuid4", _Id)
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    _burn_pass(obligations, payer_journal, chain)
    assert [b["kind"] for b in payer_journal.batches()] == [po.KIND_BURN_TRANSFER, po.KIND_TRANSFERS]
    chain.head += DAY_BLOCKS
    done = _burn_pass(obligations, payer_journal, chain, now=NOW + 86_400)
    assert [(b["kind"], b["state"]) for b in done["batches"]] == [
        (po.KIND_TRANSFERS, po.BATCH_FINALIZED), (po.KIND_BURN_TRANSFER, po.BATCH_FINALIZED)]


# -- what a reader checks: the receipt, the watch, the plan check --------------------------------------------------


def _moved_and_published(journal, chain):
    """A pass that announced the payments and the move, then one that executed both: their receipts as published."""
    import json

    from reliquary.ledger.receipts import PUBLIC_PREFIX

    obligations = _ledger({PAID: {"5A": 0.01}})
    first = _burn_pass(obligations, journal, chain)
    chain.head += DAY_BLOCKS
    done = _burn_pass(obligations, journal, chain, now=NOW + 86_400)
    return {f"{PUBLIC_PREFIX}transfers/{r['pass_day']}/{n}.json": json.loads(json.dumps(r))
            for n, r in (("announce", first), ("execute", done))}


def test_a_receipt_with_a_move_checks_out_and_one_that_contradicts_it_does_not(payer_journal):
    import copy

    from reliquary.ledger.verify import check_receipt

    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    receipts = _moved_and_published(payer_journal, chain)
    for receipt in receipts.values():
        assert check_receipt(receipt) == [], check_receipt(receipt)
    done = list(receipts.values())[1]
    (index,) = [i for i, b in enumerate(done["batches"]) if b["kind"] == po.KIND_BURN_TRANSFER]
    for tamper, problem in (
            (lambda r: r["moved_to_burn"].update(rao=r["moved_to_burn"]["rao"] + 1), "moved to the burn account"),
            (lambda r: r.pop("moved_to_burn"), "moved to the burn account"),
            (lambda r: r["batches"][index]["transfers"][0].update(obligation_ids=["o1"]), "names no obligation"),
            (lambda r: r["batches"][index]["transfers"].append(dict(r["batches"][index]["transfers"][0])),
             "one transfer"),
            # A move is not a payment: counted as paid, the totals no longer add up.
            (lambda r: r["paid"].update(rao=r["paid"]["rao"] + 10 * ALPHA), "add up to")):
        tampered = copy.deepcopy(done)
        tamper(tampered)
        assert any(problem in p for p in check_receipt(tampered)), check_receipt(tampered)


def test_the_watch_alerts_on_a_credit_the_burner_has_not_burned_and_blocks_nothing(payer_journal):
    from reliquary.ledger import watch as w
    from reliquary.ledger.receipts import index_entry, merge_index
    from tests.unit.test_ledger_watch import BASE, _fetch, compose

    chain = BurnChain(stake_rao=100 * ALPHA, owners=OWNERS)
    receipts = _moved_and_published(payer_journal, chain)
    index = merge_index(None, [index_entry(r, k) for k, r in receipts.items()])

    def look(published=receipts, published_index=index):
        return asyncio.run(w.watch(base_url=BASE, chain=chain, compose=compose, payer=PAYER,
                                   collector_coldkey=COLLECTOR, fetch=_fetch(published_index, published),
                                   burn_account=BURN))

    fresh = look()
    assert fresh.alerts == [] and any("the burner burns it" in n for n in fresh.notes), fresh.notes
    chain.head += w.LATE_BLOCKS
    late = look()
    (alert,) = late.alerts
    assert "the burner has not burned it" in alert and late.verdict() == "allowed"
    chain.burner_burns()
    assert look().alerts == []
    # Stake no published move explains is an alert at once.
    chain.burn_stake = 5 * ALPHA
    (first_key,) = [k for k in receipts if k.endswith("announce.json")]
    only = {first_key: receipts[first_key]}
    unexplained = look(only, merge_index(None, [index_entry(r, k) for k, r in only.items()]))
    assert any("no published receipt moved any" in a for a in unexplained.alerts)
    # A watch that reads no burn account says nothing of it.
    quiet = asyncio.run(w.watch(base_url=BASE, chain=chain, compose=compose, payer=PAYER, collector_coldkey=COLLECTOR,
                                fetch=_fetch(index, receipts)))
    assert not any("burn account" in text for text in quiet.alerts + quiet.notes)


def test_the_plan_check_allows_one_transfer_to_the_pinned_burn_account_and_nothing_else(monkeypatch):
    from reliquary import constants
    from reliquary.ledger import plan_check as pc

    one = [{"coldkey": BURN, "amount_rao": 10 * ALPHA, "obligation_ids": []}]
    assert pc.check_burn_transfer(one, burn_account=BURN) == []
    assert "pins none" in pc.check_burn_transfer(one, burn_account=None)[0]
    assert "holds 2 transfer(s)" in pc.check_burn_transfer(one * 2, burn_account=BURN)[0]
    assert "not to the burn account" in pc.check_burn_transfer(
        [{**one[0], "coldkey": "5Elsewhere"}], burn_account=BURN)[0]
    assert "names obligations" in pc.check_burn_transfer([{**one[0], "obligation_ids": ["o"]}], burn_account=BURN)[0]
    for amount in (0, -1, True, "10", None):
        assert "positive" in pc.check_burn_transfer([{**one[0], "amount_rao": amount}], burn_account=BURN)[0]
    batch = {"kind": po.KIND_BURN_TRANSFER, "transfers": one}
    monkeypatch.setattr(constants, "PAYOUT_BURN_COLDKEY", BURN)
    assert pc.batch_alerts(batch, plan=None, announced_block=1, collector_coldkey=COLLECTOR, paid={},
                           elsewhere={}) == []
    monkeypatch.setattr(constants, "PAYOUT_BURN_COLDKEY", None)
    assert pc.batch_alerts(batch, plan=None, announced_block=1, collector_coldkey=COLLECTOR, paid={}, elsewhere={})
